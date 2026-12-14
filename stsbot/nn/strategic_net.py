"""Strategic network (PLAN.md 5.3, 14.2): how a run ends, from a state of the run.

Input: the arrays of stsbot.strategy.encode (deck, relics, potions, identifiers, numbers, map
features) and, optionally, the battle network's hint (PLAN.md 5.3): P(win) and HP after a few
typical fights with this deck.

Output: logits over how the run ends: on floor 0..59, or with the Heart killed (the last class).
Floors below the state's own floor cannot happen and are masked. Everything else comes from that
distribution: P(win), the expected floor, the chance to reach each act, and the training reward
the planners maximize (Reward: 1 for the Heart, progress * floor / 55 for a run that ends on a
floor). The reward can change without training again, since the network learns the distribution.

Targets are distributions too (TD(lambda), stsbot.strategy.play.td_targets), so the loss is the
cross-entropy with a soft target. Pairs of branches (two options of one decision played on to the end
of the run with one seed, stsbot.strategy.branch) add a loss on the difference of the two options'
values (pair_loss).

The network: card, relic and potion tokens plus one context token (numbers, map, hint and the
identifiers' embeddings) go through a small transformer; the context token's output, the mean of
the other tokens and the context go through an MLP trunk to the logits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stsbot.strategy.encode import KEYS, N_CLASSES, N_FLOORS, WIN_CLASS

MASKED = -1.0e4  # logit of an impossible class (not -inf: soft targets put a 0 there, and 0 * -inf is NaN)


@dataclass
class NetConfig:
    d: int = 128          # token width
    layers: int = 3       # transformer layers
    heads: int = 4
    ffn: int = 512
    width: int = 512      # trunk width
    depth: int = 2        # residual blocks in the trunk
    hint: int = 0         # length of the battle network's hint (0: no hint)


ACT3_CLEARED = 52  # the first floor past the act-3 bosses (50 and 51): an act-3 win without the keys, or act 4

# Our bot's chance to kill the Heart once its run got to a floor (floor, chance; linear in between), from
# the full-game evaluations of joint5-joint8 (7286 games, PLAN.md 14.2, "Propozycja: nagroda z szansy na
# Hearta"). Nearly all of the rise is at the act-3 bosses (floors 50 and 51) and the Heart.
HEART_CURVE = ((0, 0.013), (16, 0.013), (17, 0.014), (25, 0.015), (33, 0.016), (34, 0.022), (42, 0.024),
               (50, 0.028), (51, 0.051), (52, 0.126), (55, 0.127), (56, 0.139))


@dataclass
class Reward:
    """The training reward of a run's end (PLAN.md 5.3): 1 for the Heart, progress * floor / 55 else.

    act3_bonus is added to every end past the act-3 bosses (floor 52 and on, the Heart too).
    ziegler: David Ziegler's reward instead (compute_heart_reward in engine/silverbot/rl_train.py):
    floor / 190 up to 0.3, 0.05 a key once act 3 is cleared and 0.6 for the Heart. The classes do not
    know the keys: an end in act 4 has all 3, an act-3 win (floor 52) none.
    curve_share: that share of the progress part follows the chance to kill the Heart from the floor
    the run got to (curve, by default HEART_CURVE), scaled to 0 at its first point and 1 at its last;
    the rest stays floor / heart_floor. An end on the Heart's floor is still worth progress, the Heart 1."""
    progress: float = 0.5
    heart_floor: int = 55
    act3_bonus: float = 0.0
    ziegler: bool = False
    curve_share: float = 0.0
    curve: tuple | list | None = None

    def __post_init__(self):
        if not 0.0 <= self.curve_share <= 1.0:
            raise ValueError(f"reward.curve_share {self.curve_share} is not in 0..1")
        if self.curve_share and self.ziegler:
            raise ValueError("reward.curve_share does not go with reward.ziegler")
        pts = np.asarray(self.curve or HEART_CURVE, np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or np.any(np.diff(pts[:, 0]) <= 0) \
                or np.any(np.diff(pts[:, 1]) < 0) or pts[-1, 1] <= pts[0, 1]:
            raise ValueError("reward.curve: [floor, chance] pairs, floors rising, chances not falling")

    def vector(self) -> np.ndarray:
        floors = np.arange(N_CLASSES, dtype=np.float32)
        if self.ziegler:
            r = np.minimum(floors / 190.0, 0.3)
            r[ACT3_CLEARED + 1:] += 3 * 0.05
            r[WIN_CLASS] = min(56 / 190.0, 0.3) + 3 * 0.05 + 0.6
        else:
            r = np.minimum(floors, self.heart_floor) / self.heart_floor
            if self.curve_share:
                pts = np.asarray(self.curve or HEART_CURVE, np.float64)
                q = (np.interp(floors, pts[:, 0], pts[:, 1]) - pts[0, 1]) / (pts[-1, 1] - pts[0, 1])
                r = (1 - self.curve_share) * r + self.curve_share * q
            r = r * self.progress
            r[WIN_CLASS] = 1.0
        r[ACT3_CLEARED:] += self.act3_bonus
        return r.astype(np.float32)


class Mlp(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(self.norm(x))))


# The fused kernel, but not on ROCm: on Windows it fails in training with hipErrorInvalidValue,
# reported at a later operation, so the fallback in attend cannot catch it. Cleared also when the
# kernel raises on some other backend.
_SDPA = [torch.version.hip is None]


def attend(q, k, v, keep):
    """Attention over keys where keep is True. scaled_dot_product_attention, or the same in plain
    matrix products where a backend lacks it (ROCm, see _SDPA)."""
    if _SDPA[0]:
        try:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        except (RuntimeError, NotImplementedError):
            _SDPA[0] = False
    w = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    w = w.masked_fill(~keep, torch.finfo(w.dtype).min)
    return torch.softmax(w.float(), -1).to(v.dtype) @ v


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, keep):
        """x [B, T, D]; keep [B, T] bool (False: padding)."""
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = attend(q, k, v, keep[:, None, None, :])  # every token may look at every real token
        return x + self.out(y.transpose(1, 2).reshape(b, t, d))


class Layer(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int):
        super().__init__()
        self.attn = Attention(d, heads)
        self.mlp = Mlp(d, ffn, d)

    def forward(self, x, keep):
        x = self.attn(x, keep)
        return x + self.mlp(x)


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.mlp = Mlp(width, 2 * width, width)

    def forward(self, x):
        return x + self.mlp(x)


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


class StrategicNet(nn.Module):
    def __init__(self, layout: dict, cfg: NetConfig | None = None):
        super().__init__()
        cfg = cfg or NetConfig()
        self.cfg = cfg
        self.layout = {k: v for k, v in layout.items() if not k.endswith("_names")}
        L = self.layout
        d = cfg.d
        self.card_id = nn.Embedding(L["card_vocab"], d)
        self.card_up = nn.Embedding(16, d)
        self.card_misc = nn.Linear(1, d)
        self.relic_id = nn.Embedding(L["relic_vocab"], d)
        self.relic_num = nn.Linear(1, d)
        self.potion_id = nn.Embedding(L["potion_vocab"], d)
        self.kind = nn.Embedding(4, d)  # card, relic, potion, context
        self.ids = nn.ModuleList(nn.Embedding(n, d) for n in L["id_vocab"])
        n_ctx = L["n_scalars"] + L["n_map"] + cfg.hint
        self.ctx = nn.Sequential(nn.Linear(n_ctx, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.layers = nn.ModuleList(Layer(d, cfg.heads, cfg.ffn) for _ in range(cfg.layers))
        self.tok_norm = nn.LayerNorm(d)
        self.inp = nn.Linear(3 * d, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg.width) for _ in range(cfg.depth))
        self.out_norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, N_CLASSES)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """-> logits [B, N_CLASSES], impossible classes masked."""
        cards = x["cards"].long()
        relics = x["relics"].long()
        pots = x["potions"].long()
        dev = cards.device.type
        dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else torch.float32
        cid = cards[..., 0]
        ct = self.card_id(cid) + self.card_up(cards[..., 1].clamp(0, 15)) \
            + self.card_misc(symlog(cards[..., 2:3].float()) / 4.0) + self.kind.weight[0]
        rid = relics[..., 0]
        rt = self.relic_id(rid) + self.relic_num(symlog(relics[..., 1:2].float()) / 4.0) + self.kind.weight[1]
        pt = self.potion_id(pots) + self.kind.weight[2]
        ids = x["ids"].long()
        idsum = sum(emb(ids[:, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.ids))
        parts = [x["scalars"].float(), x["map"].float()]
        if self.cfg.hint:
            parts.append(x["hint"].float())
        ctx = self.ctx(torch.cat(parts, -1)) + idsum
        tok = torch.cat([(ctx + self.kind.weight[3]).unsqueeze(1), ct, rt, pt], 1).to(dt)
        keep = torch.cat([torch.ones_like(cid[:, :1], dtype=torch.bool), cid > 0, rid > 0, pots > 0], 1)
        for layer in self.layers:
            tok = layer(tok, keep)
        tok = self.tok_norm(tok)
        others = keep[:, 1:].unsqueeze(-1).to(tok.dtype)
        mean = (tok[:, 1:] * others).sum(1) / others.sum(1).clamp(min=1.0)
        h = self.inp(torch.cat([tok[:, 0], mean, ctx.to(tok.dtype)], -1))
        for b in self.blocks:
            h = b(h)
        logits = self.head(self.out_norm(h)).float()
        return mask_logits(logits, x["floor"].long().view(-1))


def mask_logits(logits: torch.Tensor, floor: torch.Tensor) -> torch.Tensor:
    """Classes of floors below the state's own floor cannot happen."""
    cls = torch.arange(N_CLASSES, device=logits.device)
    impossible = (cls[None, :] < floor[:, None]) & (cls[None, :] < N_FLOORS)
    return logits.masked_fill(impossible, MASKED)


# ---------------------------------------------------------------------------------- values
def probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits.float(), -1)


def expected_reward(p: np.ndarray, reward: np.ndarray) -> np.ndarray:
    """p [N, C] (probabilities) -> E[reward] [N]."""
    return p @ reward


def summary(p: np.ndarray) -> dict:
    """Readable numbers from outcome distributions [N, C]: P(win), expected end floor, P(reach act k)."""
    floors = np.arange(N_FLOORS)
    p_win = p[:, WIN_CLASS]
    end = (p[:, :N_FLOORS] * floors).sum(-1) + p_win * 56
    reach = {f"reach_act{a}": p[:, f:].sum(-1) for a, f in ((2, 17), (3, 34), (4, 52))}
    return {"p_win": p_win, "end_floor": end, **reach}


# ---------------------------------------------------------------------------------- training
def losses(logits: torch.Tensor, target: torch.Tensor, won: torch.Tensor | None = None) -> dict:
    """Soft-target cross-entropy; target [B, C] sums to 1. won (optional, bool [B]) for the Brier
    score of P(win) against the real result."""
    logp = F.log_softmax(logits.float(), -1)
    t = target.float()
    ce = -(t * logp).sum(-1).mean()
    with torch.no_grad():
        ent = -(t * torch.log(t.clamp(min=1e-8))).sum(-1).mean()
        p = logp.exp()
        out = {"total": ce, "ce": ce, "kl": ce - ent,
               "brier_win": ((p[:, WIN_CLASS] - t[:, WIN_CLASS]) ** 2).mean()}
        floors = torch.arange(N_FLOORS, device=p.device, dtype=p.dtype)
        e_pred = (p[:, :N_FLOORS] * floors).sum(-1) + p[:, WIN_CLASS] * 56
        e_tgt = (t[:, :N_FLOORS] * floors).sum(-1) + t[:, WIN_CLASS] * 56
        out["floor_err"] = (e_pred - e_tgt).abs().mean()
        if won is not None:
            out["brier_won"] = ((p[:, WIN_CLASS] - won.float()) ** 2).mean()
    return out


def pair_loss(logits_a: torch.Tensor, logits_b: torch.Tensor, end_a: torch.Tensor, end_b: torch.Tensor,
              reward: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The branches' pairs (stsbot.strategy.branch): ((v_a - v_b) - (r_a - r_b))^2 / scale^2, mean over
    the pairs, and v_a - v_b. v is a state's expected reward under the network (what the planners
    compare), r the reward of the class its branch's run ended in (end_a, end_b: long [B]).

    A regression of the difference, not a logistic loss on which side won: the best v_a - v_b is
    E[r_a - r_b], the same values the TD(lambda) cross-entropy aims at, so the two losses agree, and a
    pair that reached act 3 on one side only weighs more than a floor's difference. With one seed on
    both sides much of a run's luck is common to the two, so r_a - r_b is less noisy than either."""
    va = torch.softmax(logits_a.float(), -1) @ reward
    vb = torch.softmax(logits_b.float(), -1) @ reward
    dv = va - vb
    dr = reward[end_a] - reward[end_b]
    return (((dv - dr) / scale) ** 2).mean(), dv


def to_torch(x: dict[str, np.ndarray], device, hint: bool = False) -> dict[str, torch.Tensor]:
    x = trim(x, multiple=16 if torch.device(device).type == "cuda" else 1)
    keys = KEYS + (("hint",) if hint else ())
    return {k: torch.from_numpy(np.ascontiguousarray(x[k])).to(device, non_blocking=True) for k in keys}


def trim(x: dict[str, np.ndarray], multiple: int = 1) -> dict[str, np.ndarray]:
    """Cut the card and relic tokens to the longest list in the batch (they are packed at the front),
    rounded up to a multiple of `multiple`: fewer tensor shapes for the GPU allocator to cache (the
    padding tokens are masked, so the result is the same up to rounding)."""
    out = dict(x)
    for k in ("cards", "relics"):
        used = np.flatnonzero((x[k][..., 0] > 0).any(0))
        keep = int(used[-1]) + 1 if len(used) else 1
        keep = -(-keep // multiple) * multiple
        if keep < x[k].shape[1]:
            out[k] = x[k][:, :keep]
    return out


# ---------------------------------------------------------------------------------- checkpoints
def save_checkpoint(path, net: StrategicNet, meta: dict):
    from stsbot.fileio import replace_file
    tmp = str(path) + ".tmp"
    torch.save({"model": net.state_dict(), "net_config": asdict(net.cfg), "layout": net.layout, **meta}, tmp)
    replace_file(tmp, path)


def widen_hint(state: dict, net_config: dict, hint: int) -> tuple[dict, dict]:
    """The weights and shape of a network whose hint input grows to `hint` numbers, the new ones
    appended: they get zero weights, so the network gives what it gave before until training moves
    them (stsbot.strategy.hint's bosses; PLAN.md 14.2)."""
    old = net_config.get("hint", 0)
    if hint == old:
        return state, net_config
    if not 0 < old < hint:
        raise ValueError(f"the hint input can only grow from a hint (from {old} to {hint})")
    w = state["ctx.0.weight"]
    state = {**state, "ctx.0.weight": torch.cat([w, w.new_zeros(w.shape[0], hint - old)], 1)}
    return state, {**net_config, "hint": hint}


def load_checkpoint(path, layout: dict, device="cpu", hint: int | None = None) -> tuple[StrategicNet, dict]:
    """hint: widen the hint input to this length (widen_hint); None keeps the checkpoint's."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck["layout"].get("version") != layout["version"]:
        raise ValueError(f"{path}: encoder version {ck['layout'].get('version')} != {layout['version']}")
    state, ncfg = ck["model"], ck["net_config"]
    if hint is not None:
        state, ncfg = widen_hint(state, ncfg, hint)
    net = StrategicNet(layout, NetConfig(**ncfg)).to(device)
    net.load_state_dict(upgrade_state(net, state))
    net.eval()
    return net, {k: v for k, v in ck.items() if k != "model"}


def _widen_ctx(t: torch.Tensor, n_scalars: int, n_ctx: int) -> torch.Tensor:
    missing = n_ctx - t.shape[1]
    if missing <= 0:
        return t
    old = n_scalars - missing
    return torch.cat([t[:, :old], t.new_zeros(t.shape[0], missing), t[:, old:]], 1)


def upgrade_state(net: StrategicNet, state: dict) -> dict:
    """A state_dict from before scalars were added at the end of the encoder's
    (stsbot.strategy.encode.ADDED_SCALARS) for net: zero weights for the new scalars, so the network
    computes what it did."""
    w = state.get("ctx.0.weight")
    if w is None or w.shape[1] == net.ctx[0].in_features:
        return state
    state = dict(state)
    state["ctx.0.weight"] = _widen_ctx(w, net.layout["n_scalars"], net.ctx[0].in_features)
    return state


def upgrade_optimizer(net: StrategicNet, opt_state: dict) -> dict:
    """The same for an optimizer's state_dict (Adam's moments of the first context layer)."""
    idx = [name for name, _ in net.named_parameters()].index("ctx.0.weight")
    moments = opt_state["state"].get(idx) or {}
    for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        if k in moments:
            moments[k] = _widen_ctx(moments[k], net.layout["n_scalars"], net.ctx[0].in_features)
    return opt_state


def count_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


class StrategicEvaluator:
    """Outcome distributions for batches of encoded states, in chunks."""

    def __init__(self, net: StrategicNet | None, device: str = "cpu", max_rows: int = 2048):
        self.net = net
        self.device = torch.device(device)
        self.amp = self.device.type == "cuda"
        self.max_rows = max_rows
        self.calls = 0
        self.rows = 0

    def __call__(self, x: dict, ctx=None) -> np.ndarray:
        n = len(x["cards"])
        if n == 0:
            return np.zeros((0, N_CLASSES), np.float32)
        if self.net is None:
            # No network yet: every end from here on equally likely.
            logits = mask_logits(torch.zeros(n, N_CLASSES), torch.from_numpy(x["floor"].astype(np.int64)).view(-1))
            return probs(logits).numpy()
        out = []
        for i in range(0, n, self.max_rows):
            part = {k: v[i:i + self.max_rows] for k, v in x.items()}
            self.calls += 1
            self.rows += len(part["cards"])
            with torch.no_grad():
                t = to_torch(part, self.device, bool(self.net.cfg.hint))  # the net can change (reloads)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                    logits = self.net(t)
                out.append(probs(logits).cpu().numpy())
        return np.concatenate(out)
