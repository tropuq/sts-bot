"""Battle network (PLAN.md 5.2): predicts how a fight ends from a battle state.

Input: the arrays of slaythespire.bot.encode (cards, monsters, relics, potions, context, player).
Outputs (all from the state's point of view, under the current policy):
  hp        22 logits: bin 0 = the player dies, bins 1..21 = wins with HP / max HP of
            0, 0.05, ..., 1.0 (two-hot targets, as in C51)
  potions   5 logits: the potion in each slot is still there when the fight ends
  turns     log(1 + turns until the fight ends)              (auxiliary)
  next_hp   symlog(HP change over the coming enemy turn)     (auxiliary, end-of-turn states)

utility() turns the outputs into one number per state, in "HP units" like Ziegler's evaluation:
win_value * P(win) + hp_value * E[HP after the fight, with the act heal after a boss] +
potion_value * E[potions kept] (times P(win) with Utility.potions_if_won). The planner maximizes
it. PLAN.md 5.4 replaces it later with the value table of the strategic network.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HP_BINS = 21  # won-with-HP-fraction bins: 0, 0.05, ..., 1.0
HAND_SLOTS = 10  # the encoder writes the hand first: card tokens 0..9
INPUT_KEYS = ("cards", "monster_ids", "monster_floats", "relics", "potions", "context", "player_floats")

# Card piles in the encoder (bot::Pile) and how the network pools them: hand, draw pile (known
# top, unknown, known bottom), discard, exhaust, stasis. Inclusive ranges of pile codes.
PILE_GROUPS = ((1, 1), (2, 4), (5, 5), (6, 6), (7, 7))


@dataclass
class NetConfig:
    d: int = 128          # token width
    width: int = 384      # trunk width
    depth: int = 2        # residual blocks in the trunk
    adv: int = 0              # hidden units of the head for differences between moves (0: none)
    adv_grad: float = 0.0     # the share of that head's gradient the trunk gets


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


class Mlp(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(self.norm(x))))


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.mlp = Mlp(width, 2 * width, width)

    def forward(self, x):
        return x + self.mlp(x)


def _masked_mean_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """x [B, T, D], mask [B, T] -> [B, 2D] (zeros where the set is empty)."""
    m = mask.unsqueeze(-1).to(x.dtype)
    count = m.sum(1).clamp(min=1.0)
    mean = (x * m).sum(1) / count
    neg = torch.finfo(x.dtype).min
    mx = torch.where(m > 0, x, torch.full_like(x, neg)).amax(1)
    mx = torch.where(mask.any(1, keepdim=True), mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], -1)


class BattleNet(nn.Module):
    def __init__(self, layout: dict, cfg: NetConfig | None = None):
        super().__init__()
        cfg = cfg or NetConfig()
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
        self.player = nn.Sequential(nn.Linear(L["player_floats"], 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d))

        n_in = 2 * d + d * (len(PILE_GROUPS) - 1) + 2 * d + d + d // 2 + d + 2 * d
        self.inp = nn.Linear(n_in, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg.width) for _ in range(cfg.depth))
        self.out_norm = nn.LayerNorm(cfg.width)
        self.head_hp = nn.Linear(cfg.width, 1 + HP_BINS)
        self.head_potions = nn.Linear(cfg.width, L["max_potions"])
        self.head_turns = nn.Linear(cfg.width, 1)
        self.head_next_hp = nn.Linear(cfg.width, 1)
        if cfg.adv:
            self.add_advantage(cfg.adv, cfg.adv_grad)

    def add_advantage(self, hidden: int, grad: float = 0.0):
        """A head for the differences between moves, added to the utility and learned apart from
        the fight's result, so the level of P(win) stays with the result (scripts/az_battle.py
        train --q-head). It starts at zero; grad is the share of its gradient the trunk gets."""
        self.cfg.adv, self.cfg.adv_grad = hidden, grad
        self.head_adv = nn.Sequential(nn.Linear(self.cfg.width, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head_adv[-1].weight)
        nn.init.zeros_(self.head_adv[-1].bias)

    def forward(self, x: dict[str, torch.Tensor], features: bool = False) -> dict[str, torch.Tensor]:
        """The heads' outputs; with features also the trunk ("trunk", [B, width]), the hand's card
        tokens ("hand", [B, 10, d]) and the monster tokens ("monsters", [B, M, d]) for a policy head."""
        cards = x["cards"].long()                       # [B, C, 7]
        cid, ups, pile, cost, flags, special, pos = cards.unbind(-1)
        cmask = cid > 0
        num = torch.stack([
            symlog(ups.float()), (flags & 1).float(), ((flags >> 1) & 1).float(), ((flags >> 2) & 1).float(),
            symlog(special.float()), symlog(pos.float())], -1)
        # Card embeddings go to the autocast width at once: four float32 [batch x cards x width]
        # tensors would be the largest thing in the whole forward pass (gigabytes per big batch).
        dev = cid.device.type
        dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else torch.float32
        ct = self.card_id(cid).to(dt)
        ct = ct + self.card_pile(pile).to(dt)
        ct = ct + self.card_cost(cost.clamp(0, 15)).to(dt)
        ct = ct + self.card_num(num).to(dt)
        # Only the hand (always the first tokens, at most 10) goes through the per-card MLP; the
        # other piles are pooled embeddings. Keeps the cost per state small for big decks.
        h = ct[:, :HAND_SLOTS]
        h = h + self.card_mlp(h) * (pile[:, :HAND_SLOTS] == 1).unsqueeze(-1).to(h.dtype)
        ct = torch.cat([h, ct[:, HAND_SLOTS:]], 1)
        # The hand: mean and max of its tokens. The other piles: the mean of their embeddings, as
        # one batched matrix product, so no [batch x cards x width] copy is made per pile.
        hand = _masked_mean_max(ct[:, :HAND_SLOTS], cmask[:, :HAND_SLOTS] & (pile[:, :HAND_SLOTS] == 1))
        groups = torch.stack([cmask & (pile >= lo) & (pile <= hi) for lo, hi in PILE_GROUPS[1:]], -1).to(ct.dtype)
        means = torch.einsum("bcg,bcd->bgd", groups, ct) / groups.sum(1).clamp(min=1.0).unsqueeze(-1)
        pooled = [hand, means.flatten(1)]

        mid = x["monster_ids"].long()                   # [B, M, 3]
        mf = symlog(x["monster_floats"].float())        # [B, M, F]
        mmask = mid[..., 0] > 0
        mt = self.mon_id(mid[..., 0]) + self.mon_move(mid[..., 1]) + self.mon_prev(mid[..., 2]) + self.mon_num(mf)
        mt = mt + self.mon_mlp(mt)
        mons = _masked_mean_max(mt, mmask & (x["monster_floats"][..., 1] > 0))

        relics = self.relic(x["relics"].long())
        potions = self.potion(x["potions"].long())
        ctx = x["context"].long()
        context = self.encounter(ctx[:, 0]) + self.room(ctx[:, 1].clamp(0, self.layout["room_vocab"] - 1)) \
            + self.act(ctx[:, 2].clamp(0, 7))
        player = self.player(symlog(x["player_floats"].float()))

        h = self.inp(torch.cat(pooled + [mons, relics, potions, context, player], -1))
        for b in self.blocks:
            h = b(h)
        h = self.out_norm(h)
        out = {"hp": self.head_hp(h), "potions": self.head_potions(h),
               "turns": self.head_turns(h).squeeze(-1), "next_hp": self.head_next_hp(h).squeeze(-1)}
        if self.cfg.adv:
            g = self.cfg.adv_grad
            out["adv"] = self.head_adv(h.detach() + g * (h - h.detach())).squeeze(-1)
        if features:
            out.update(trunk=h, hand=ct[:, :HAND_SLOTS], monsters=mt)
        return out


# ---------------------------------------------------------------------------------- utility
@dataclass
class Utility:
    win_value: float = 53.0
    hp_value: float = 1.0
    potion_value: float = 11.0
    # Potions count only as far as the fight is won: E[potions kept] * P(win). The potion head
    # learns "still there at the end", lost fights included, but a potion is worth nothing after
    # a lost fight (PLAN.md 14.2, potions in a lost fight). Off: the utility the camps trained with.
    potions_if_won: bool = False
    heal_after_boss: bool = True


class FeatureIndex:
    """Positions of the named player floats the utility and the heuristic read."""

    def __init__(self, layout: dict):
        names = layout["player_float_names"]
        mnames = layout["monster_float_names"]
        self.p = {n: i for i, n in enumerate(names)}
        self.m = {n: i for i, n in enumerate(mnames)}


_HP_FRAC: dict = {}
_BLOOM_TOKEN: int | None = None


def _bloom_token() -> int:
    global _BLOOM_TOKEN
    if _BLOOM_TOKEN is None:
        import slaythespire as sts
        _BLOOM_TOKEN = int(sts.RelicId.MARK_OF_THE_BLOOM) + 1
    return _BLOOM_TOKEN


def utility(out: dict[str, torch.Tensor], x: dict[str, torch.Tensor], fi: FeatureIndex,
            u: Utility) -> torch.Tensor:
    pf = x["player_floats"].float()
    p = torch.softmax(out["hp"].float(), -1)
    p_won = 1.0 - p[:, 0]
    frac = _HP_FRAC.get(p.device)
    if frac is None:
        frac = torch.linspace(0.0, 1.0, HP_BINS, device=p.device)
        _HP_FRAC[p.device] = frac
    max_hp = pf[:, fi.p["max_hp"]]
    e_hp_won = (p[:, 1:] * frac).sum(-1) * max_hp
    # After the act boss the game heals 75% of the missing HP (A5+), all of it below A5 (unless Mark of the Bloom).
    boss = (pf[:, fi.p["room_boss"]] > 0) & u.heal_after_boss
    if "relics" in x:
        boss = boss & ~(x["relics"].long() == _bloom_token()).any(-1)
    a5 = pf[:, fi.p["asc_5"]] > 0
    healed = torch.where(a5, 0.25 * e_hp_won + 0.75 * max_hp * p_won, max_hp * p_won)
    e_hp_won = torch.where(boss, healed, e_hp_won)
    occupied = (x["potions"].long() > 1).float()
    kept = (torch.sigmoid(out["potions"].float()) * occupied).sum(-1)
    if isinstance(u.potions_if_won, torch.Tensor):  # one flag per row (stsbot.strategy.runner)
        kept = torch.where(u.potions_if_won, kept * p_won, kept)
    elif u.potions_if_won:
        kept = kept * p_won
    value = u.win_value * p_won + u.hp_value * e_hp_won + u.potion_value * kept
    return value + out["adv"].float() if "adv" in out else value


def heuristic_utility(x: dict[str, torch.Tensor], fi: FeatureIndex, u: Utility) -> torch.Tensor:
    """A hand-made guess used while the network is still untrained (PLAN.md 6.4, day 1):
    HP left after the incoming attack, enemy HP removed, potions kept."""
    pf = x["player_floats"].float()
    mf = x["monster_floats"].float()
    ending = pf[:, fi.p["ending_turn"]]
    hp = pf[:, fi.p["hp"]] - ending * pf[:, fi.p["unblocked_damage"]]
    alive = mf[..., fi.m["alive"]]
    mon_frac = (mf[..., fi.m["hp"]] * alive).sum(-1) / (mf[..., fi.m["max_hp"]] * mf[..., fi.m["present"]]).sum(-1).clamp(min=1.0)
    potions = (x["potions"].long() > 1).float().sum(-1)
    p_won = torch.sigmoid(4.0 * (hp / pf[:, fi.p["max_hp"]].clamp(min=1.0)) - 3.0 * mon_frac)
    return u.win_value * p_won + u.hp_value * hp.clamp(min=0.0) * p_won + u.potion_value * potions


# ---------------------------------------------------------------------------------- training
def hp_targets(dead: torch.Tensor, frac: torch.Tensor) -> torch.Tensor:
    """Two-hot targets over the 22 HP bins."""
    b = dead.shape[0]
    t = torch.zeros(b, 1 + HP_BINS, device=frac.device)
    pos = frac.clamp(0.0, 1.0) * (HP_BINS - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=HP_BINS - 1)
    w_hi = pos - lo.float()
    won = ~dead
    rows = torch.arange(b, device=frac.device)
    t[rows[won], 1 + lo[won]] += (1.0 - w_hi[won])
    t[rows[won], 1 + hi[won]] += w_hi[won]
    t[rows[dead], 0] = 1.0
    return t


def two_hot(dead: np.ndarray, frac: np.ndarray) -> np.ndarray:
    """hp_targets in numpy: [n] -> [n, 22] float32."""
    return hp_targets(torch.from_numpy(np.asarray(dead, np.bool_)),
                      torch.from_numpy(np.asarray(frac, np.float32))).numpy()


def losses(out: dict[str, torch.Tensor], y: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """y: dead [B] bool, hp_frac [B], potions_kept [B, 5] (-1 = no potion there), turns_left [B],
    next_hp [B] (NaN = no target). With targets of their own also hp_target [B, 22] and
    potions_target [B, 5]: the HP and potion heads learn those instead of the fight's own result, in
    every row (TD(lambda) targets, stsbot.battle.td_targets) or, given has_target [B] bool, in the rows
    it marks (targets from the deeper search, PLAN.md 5.1, two speeds); dead stays for the Brier score."""
    t_hp = hp_targets(y["dead"], y["hp_frac"])
    pk = y["potions_kept"].float()
    pmask = pk >= 0
    t_pot = pk.clamp(min=0.0)
    if "hp_target" in y:
        if "has_target" in y:
            has = y["has_target"][:, None]
            t_hp = torch.where(has, y["hp_target"].float(), t_hp)
            t_pot = torch.where(has, y["potions_target"].float(), t_pot)
        else:
            t_hp, t_pot = y["hp_target"].float(), y["potions_target"].float()
    l_hp = -(t_hp * F.log_softmax(out["hp"].float(), -1)).sum(-1).mean()
    l_pot = (F.binary_cross_entropy_with_logits(out["potions"].float(), t_pot, reduction="none")
             * pmask).sum() / pmask.sum().clamp(min=1)
    l_turns = F.smooth_l1_loss(out["turns"].float(), torch.log1p(y["turns_left"].float()))
    nh = y["next_hp"].float()
    nmask = ~torch.isnan(nh)
    l_next = (F.smooth_l1_loss(out["next_hp"].float(), symlog(torch.nan_to_num(nh)), reduction="none")
              * nmask).sum() / nmask.sum().clamp(min=1)
    total = l_hp + 0.5 * l_pot + 0.2 * l_turns + 0.2 * l_next
    with torch.no_grad():
        p_dead = torch.softmax(out["hp"].float(), -1)[:, 0]
        brier = ((p_dead - y["dead"].float()) ** 2).mean()
    return {"total": total, "hp": l_hp, "potions": l_pot, "turns": l_turns, "next_hp": l_next,
            "brier_dead": brier}


# ---------------------------------------------------------------------------------- encoder versions
# Version 1 of the battle encoder listed every relic with an id from 64 to 64 + V1_COPIES - 1 a
# second time as id + 64, and none of the relics from 128 on (PLAN.md 14.2). Version 2 lists each
# relic once, those from 128 on too. A version-1 network always summed both embedding rows of such
# a relic, so its version-2 copy gives the relic their sum and the relics from 128 on zero rows: it
# gives every state the outputs the old network gave it (up to float rounding). Rows are id + 1.
def v1_relic_copies(layout: dict) -> int:
    return layout["relic_vocab"] - 1 - 128


def upgrade_relic_rows(w: torch.Tensor, copies: int, moments: bool = False) -> torch.Tensor:
    """The version-2 relic embedding (or, with moments, Adam's moments of it) from version 1's.
    The two rows of a relic always got the same gradient, so a moment keeps the relic's own row."""
    w = w.clone()
    if not moments:
        w[65:65 + copies] += w[129:129 + copies]
    w[129:129 + copies] = 0
    return w


def upgrade_state_dict(sd: dict, from_version: int, layout: dict) -> dict:
    """A battle network's weights saved with encoder `from_version`, for the encoder of `layout`."""
    if from_version == layout["version"]:
        return sd
    if (from_version, layout["version"]) != (1, 2):
        raise ValueError(f"no conversion from encoder version {from_version} to {layout['version']}")
    return {**sd, "relic.weight": upgrade_relic_rows(sd["relic.weight"], v1_relic_copies(layout))}


def upgrade_optimizer_state(opt_state: dict, net: "BattleNet", from_version: int, layout: dict) -> dict:
    """An AdamW state saved with encoder `from_version`, for `net` on the encoder of `layout`."""
    if from_version == layout["version"]:
        return opt_state
    names = [n for n, _ in net.named_parameters()]
    i = names.index("relic.weight")
    state = dict(opt_state["state"])
    if i in state:
        copies = v1_relic_copies(layout)
        state[i] = {k: upgrade_relic_rows(v, copies, moments=True) if torch.is_tensor(v) and v.dim() == 2 else v
                    for k, v in state[i].items()}
    return {**opt_state, "state": state}


def upgrade_samples(d: dict, layout: dict) -> dict:
    """Samples of encoder version 1 (encoder_version 1, or none in shards written before version
    2) for version 2: the relic copies go; the relics from 128 on stay unknown."""
    if layout["version"] < 2 or "relics" not in d:
        return d
    v = d.get("encoder_version")
    old = np.ones(len(d["relics"]), bool) if v is None else np.asarray(v) < 2
    if not old.any():
        return d
    r = d["relics"]
    return {**d, "relics": np.where(old[:, None] & (r > 128), 0, r).astype(r.dtype)}


# ---------------------------------------------------------------------------------- checkpoints
def save_checkpoint(path, net: BattleNet, meta: dict):
    from stsbot.fileio import replace_file
    tmp = str(path) + ".tmp"
    torch.save({"model": net.state_dict(), "net_config": asdict(net.cfg), "layout": net.layout, **meta}, tmp)
    replace_file(tmp, path)


def load_checkpoint(path, layout: dict, device="cpu") -> tuple[BattleNet, dict]:
    """A checkpoint for the engine's encoder: one saved with encoder version 1 comes converted
    (meta["converted_from"] = 1), as upgrade_state_dict says."""
    ck = torch.load(path, map_location=device, weights_only=False)
    version = ck["layout"].get("version")
    try:
        sd = upgrade_state_dict(ck["model"], version, layout)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    net = BattleNet(layout, NetConfig(**ck["net_config"])).to(device)
    net.load_state_dict(sd)
    net.eval()
    meta = {k: v for k, v in ck.items() if k not in ("model",)}
    if version != layout["version"]:
        meta["converted_from"] = version
    return net, meta


def trim_cards(x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Cut the card tokens to the longest card list in the batch (the encoder packs them at the
    front), so short decks do not pay for 128 slots. Rows straight from the engine
    (EncodedRows.arrays) come with the number of cards in each, which saves looking."""
    cards = x["cards"]
    if "cards_used" in x:
        keep = max(HAND_SLOTS, int(x["cards_used"].max()) if len(cards) else 0)
    else:
        used = np.flatnonzero((cards[..., 0] > 0).any(0))
        keep = max(HAND_SLOTS, int(used[-1]) + 1 if len(used) else 0)
    return {**x, "cards": cards[:, :keep]} if keep < cards.shape[1] else x


def to_torch(x: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    x = trim_cards(x)
    return {k: torch.from_numpy(np.ascontiguousarray(x[k])).to(device, non_blocking=True) for k in INPUT_KEYS}


def forecast(net: BattleNet, x: dict[str, np.ndarray], device, amp: bool,
             max_rows: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """The network's forecast of how the fight ends from each row: (P of each HP bin [n, 22],
    P(the potion in each slot is still there) [n, 5]), float32. The bootstrap of TD(lambda) targets and
    the targets from the deeper search."""
    n = len(x["cards"])
    hp, pot = [np.zeros((0, 1 + HP_BINS), np.float32)], [np.zeros((0, net.layout["max_potions"]), np.float32)]
    with torch.no_grad():
        for i in range(0, n, max_rows):
            t = to_torch({k: v[i:i + max_rows] for k, v in x.items()}, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                out = net(t)
            hp.append(torch.softmax(out["hp"].float(), -1).cpu().numpy())
            pot.append(torch.sigmoid(out["potions"].float()).cpu().numpy())
    return np.concatenate(hp), np.concatenate(pot)


def count_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def lr_at(step: int, base: float, warmup: int) -> float:
    return base * min(1.0, (step + 1) / max(1, warmup))

