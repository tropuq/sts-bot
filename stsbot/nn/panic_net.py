"""Lightweight per-turn anti-panic helper network (2026-12-03).

Predicts (P_tm_nopot(win), E[HP_end_tm_nopot / max_hp | won]) from a mid-fight battle state
(BOT.encode(bc, False) with non-Fairy potions masked out) plus 6 rollout/turn scalars
[p_rollout, hp_rollout / max_hp, score_rollout / 100, turn / 10, hp / max_hp, monster_hp / 500].

Used once per turn in NetBattle (only when holding >=1 non-Fairy potion) to measure the true
rollout panic gap: max(0, P_tm_nopot(win) - p_rollout).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stsbot.nn.battle_net import (
    HAND_SLOTS,
    PILE_GROUPS,
    Block,
    Mlp,
    _masked_mean_max,
    symlog,
)

ROLL_FEATS_DIM = 6


@dataclass
class PanicNetConfig:
    d: int = 64
    width: int = 192
    depth: int = 2
    dropout: float = 0.1


class PanicNet(nn.Module):
    def __init__(self, layout: dict, cfg: PanicNetConfig | None = None):
        super().__init__()
        cfg = cfg or PanicNetConfig()
        self.cfg = cfg
        self.layout = {k: v for k, v in layout.items() if not k.endswith("_names")}
        d = cfg.d
        L = self.layout

        self.card_id = nn.Embedding(L["card_vocab"], d)
        self.card_pile = nn.Embedding(L["pile_vocab"], d)
        self.card_cost = nn.Embedding(16, d)
        self.card_num = nn.Linear(6, d)
        self.card_mlp = Mlp(d, 2 * d, d)

        self.mon_id = nn.Embedding(L["monster_vocab"], d)
        self.mon_move = nn.Embedding(L["move_vocab"], d)
        self.mon_prev = nn.Embedding(L["move_vocab"], d)
        self.mon_num = nn.Linear(L["monster_floats"], d)
        self.mon_mlp = Mlp(d, 2 * d, d)

        self.relic = nn.EmbeddingBag(L["relic_vocab"], d, mode="sum", padding_idx=0)
        self.potion = nn.EmbeddingBag(L["potion_vocab"], d // 2, mode="sum", padding_idx=0)
        self.encounter = nn.Embedding(L["encounter_vocab"], d)
        self.room = nn.Embedding(L["room_vocab"], d)
        self.act = nn.Embedding(8, d)
        self.player = nn.Sequential(nn.Linear(L["player_floats"], d), nn.GELU(), nn.Linear(d, d))
        self.roll = nn.Sequential(nn.Linear(ROLL_FEATS_DIM, d), nn.GELU(), nn.Linear(d, d))

        n_in = 2 * d + d * (len(PILE_GROUPS) - 1) + 2 * d + d + d // 2 + d + d + d
        self.inp = nn.Linear(n_in, cfg.width)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg.width) for _ in range(cfg.depth))
        self.out_norm = nn.LayerNorm(cfg.width)
        self.head_win = nn.Linear(cfg.width, 1)
        self.head_hp = nn.Linear(cfg.width, 1)

    def forward(self, x: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        cards = x["cards"].long()
        cid, ups, pile, cost, flags, special, pos = cards.unbind(-1)
        cmask = cid > 0
        num = torch.stack([
            symlog(ups.float()), (flags & 1).float(), ((flags >> 1) & 1).float(), ((flags >> 2) & 1).float(),
            symlog(special.float()), symlog(pos.float()),
        ], -1)
        dev = cid.device.type
        dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else torch.float32
        ct = self.card_id(cid).to(dt) + self.card_pile(pile).to(dt) + self.card_cost(cost.clamp(0, 15)).to(dt)
        ct = ct + self.card_num(num).to(dt)
        h = ct[:, :HAND_SLOTS]
        h = h + self.card_mlp(h) * (pile[:, :HAND_SLOTS] == 1).unsqueeze(-1).to(h.dtype)
        ct = torch.cat([h, ct[:, HAND_SLOTS:]], 1)
        hand = _masked_mean_max(ct[:, :HAND_SLOTS], cmask[:, :HAND_SLOTS] & (pile[:, :HAND_SLOTS] == 1))
        groups = torch.stack([cmask & (pile >= lo) & (pile <= hi) for lo, hi in PILE_GROUPS[1:]], -1).to(ct.dtype)
        means = torch.einsum("bcg,bcd->bgd", groups, ct) / groups.sum(1).clamp(min=1.0).unsqueeze(-1)

        mid = x["monster_ids"].long()
        mf = symlog(x["monster_floats"].float())
        mmask = mid[..., 0] > 0
        mt = self.mon_id(mid[..., 0]) + self.mon_move(mid[..., 1]) + self.mon_prev(mid[..., 2]) + self.mon_num(mf)
        mt = mt + self.mon_mlp(mt)
        mons = _masked_mean_max(mt, mmask & (x["monster_floats"][..., 1] > 0))

        rel = self.relic(x["relics"].long())
        pot = self.potion(x["potions"].long())
        ctx = x["context"].long()
        enc = self.encounter(ctx[:, 0]) + self.room(ctx[:, 1]) + self.act(ctx[:, 2].clamp(0, 7))
        pl = self.player(symlog(x["player_floats"].float()))
        rf = self.roll(x["roll_feats"].float())

        feat = torch.cat([hand, means.flatten(1), mons, rel, pot, enc, pl, rf], -1)
        z = self.drop(self.inp(feat))
        for blk in self.blocks:
            z = self.drop(blk(z))
        z = self.out_norm(z)
        win_logit = self.head_win(z).squeeze(-1).float()
        hp_frac = torch.sigmoid(self.head_hp(z).squeeze(-1).float())
        return win_logit, hp_frac


def save_panic_net(path: str | Path, net: PanicNet, meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": net.state_dict(),
        "layout": net.layout,
        "cfg": asdict(net.cfg),
        "meta": meta or {},
    }, path)


_LOADED: dict[str, PanicNet] = {}
_LOAD_LOCK = threading.Lock()


def load_panic_net(path: str | Path, device: str = "cpu") -> PanicNet:
    key = f"{Path(path).resolve()}:{device}"
    net = _LOADED.get(key)
    if net is not None:
        return net
    with _LOAD_LOCK:
        net = _LOADED.get(key)
        if net is not None:
            return net
        ckpt = torch.load(path, map_location=device, weights_only=False)
        net = PanicNet(ckpt["layout"], PanicNetConfig(**ckpt["cfg"])).to(device)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        _LOADED[key] = net
        return net


def predict_turn(net: PanicNet, enc: dict[str, np.ndarray], roll_feats: np.ndarray,
                 fairy_potion_id: int | None = None) -> tuple[float, float]:
    """Predict (P_tm_nopot(win), E[HP_end_frac | won]) for a single encoded turn state on CPU."""
    pots = np.array(enc["potions"], copy=True)
    if fairy_potion_id is not None:
        pots = np.where(pots == fairy_potion_id, pots, 0)
    else:
        pots.fill(0)
    batch = {
        "cards": torch.from_numpy(np.ascontiguousarray(enc["cards"])),
        "monster_ids": torch.from_numpy(np.ascontiguousarray(enc["monster_ids"])),
        "monster_floats": torch.from_numpy(np.ascontiguousarray(enc["monster_floats"])),
        "relics": torch.from_numpy(np.ascontiguousarray(enc["relics"])),
        "potions": torch.from_numpy(np.ascontiguousarray(pots)),
        "context": torch.from_numpy(np.ascontiguousarray(enc["context"])),
        "player_floats": torch.from_numpy(np.ascontiguousarray(enc["player_floats"])),
        "roll_feats": torch.from_numpy(np.ascontiguousarray(roll_feats.reshape(1, -1), dtype=np.float32)),
    }
    with torch.no_grad():
        win_logit, hp_frac = net(batch)
        p_win = float(torch.sigmoid(win_logit)[0].item())
        hp_f = float(hp_frac[0].item())
    return p_win, hp_f
