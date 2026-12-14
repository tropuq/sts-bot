"""The act judge (PLAN.md 14.2, "Nauka sieci strategicznej od końca", OD0 and on): from a state at a boundary of a
full game, as the player sees it, a network tells how likely the game is to pass the current stretch, to reach act 4
and to kill the Heart, when the rest of the game is played as the games it learnt from played it.

Boundaries (POINTS): an act's start (its first fight; act 1's is the game's first fight, past Neow), the first fight
past the act's chest (floor 9 of the act), the start of the act's boss (the first of act 3's two) and, for states
taken from a game rather than from logged fights, the rest site before the boss (pre_boss: B_k's state). A state is the
deck with its upgrades, relics, potions, HP, max HP, act, floor, the keys and the gold when known (a logged fight has
neither the red nor the blue key nor the gold: their columns say unknown, and the green key comes from the game's won
burning elite), and the boss when the state knows it (the boss point).

Four outputs (logits, OUTPUTS): passing the current stretch (to the next act; in act 4, killing the Heart), killing the
Heart given that pass (learnt on the passed rows only, so P(Heart) = P(pass) * P(Heart | pass): the plan's two factors),
the expected Heart (the fight judge's P(win) at the game's Heart fight, 0 without one: a soft label with less noise)
and reaching act 4.

Rows share the fight judge's tokens (stsbot.strategy.judge: card id * (MAX_UP + 1) + upgrades + 1, relic id + 1), so
one deck encoding serves both judges. The data and the measures: scripts/act_judge.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import slaythespire as sts
from stsbot.strategy import judge as J

POINTS = ("act_start", "after_chest", "boss", "pre_boss")
OUTPUTS = ("pass", "heart_given_pass", "exp_heart", "act4")
CHEST_FLOOR = {1: 9, 2: 26, 3: 43}       # the chest's floor of acts 1-3 in a full game
BOSS_FLOOR = {1: 16, 2: 33, 3: 50, 4: 56}  # the (first) boss's floor; act 4's is the Heart
BOSSES = {1: ("SLIME_BOSS", "THE_GUARDIAN", "HEXAGHOST"), 2: ("CHAMP", "AUTOMATON", "COLLECTOR"),
          3: ("TIME_EATER", "DONU_AND_DECA", "AWAKENED_ONE"), 4: ("THE_HEART",)}
# info's columns
ACT, POINT, FLOOR, HP, MAX_HP, GREEN, RED, BLUE, KEYS_KNOWN, GOLD, GOLD_KNOWN, BOSS = range(12)
N_INFO = 12
# see scalars(): act, point, floor (4), HP share, max HP, HP, deck size, the keys, keys known, gold and gold known,
# potions held, a count per potion id
N_SCAL = 4 + len(POINTS) + 4 + 4 + 3 + 1 + 2 + 1 + J.N_POTIONS
# Relic counters (Gemini's audit of 2026-11-30, item 4; PLAN.md 2.2): a relic whose counter (r.data) changes what it is
# worth (a spent Lizard Tail, an empty Omamori, a broken Maw Bank, Girya's lifts, Wing Boots' charges, ...) takes its
# own token per counter value when the state records the counter (boundary.state's relic_values, written from
# 2026-11-30 on); a state without it (older data) keeps the relic's plain token. Each counter token starts as a copy of
# its relic's plain token (make_act_judge, upgrade_state), so a network gives the same numbers as before until it
# learns from states with counters. (name, values 0..k-1; a higher counter takes the last one)
RELIC_COUNTERS = (("LIZARD_TAIL", 2), ("OMAMORI", 3), ("MAW_BANK", 2), ("GIRYA", 4), ("WING_BOOTS", 4),
                  ("NEOWS_LAMENT", 4), ("MATRYOSHKA", 3), ("TINY_CHEST", 4), ("HAPPY_FLOWER", 3), ("INCENSE_BURNER", 6),
                  ("INK_BOTTLE", 10), ("NUNCHAKU", 10), ("PEN_NIB", 10), ("SUNDIAL", 3))


def _counter_tokens():
    first, src, t = {}, [], J.N_RELICS + 1
    for name, k in RELIC_COUNTERS:
        first[name] = (t, k)
        src += [int(getattr(sts.RelicId, name)) + 1] * k
        t += k
    return first, np.array(src, np.int64), t


# the first counter token and the number of values per relic; each counter token's plain token; the table's size
COUNTER_TOKENS, COUNTER_SOURCE, N_RELIC_TOKENS = _counter_tokens()


def relic_token(name: str, values: dict) -> int:
    """The relic's token: its counter's (RELIC_COUNTERS) when the state records the counter, else its plain one."""
    c = COUNTER_TOKENS.get(name)
    if c is not None and name in values:
        return c[0] + min(max(int(values[name]), 0), c[1] - 1)
    return int(getattr(sts.RelicId, name)) + 1


def copy_counter_rows(weight):
    """Each counter token's row of a relic table (in place) as a copy of its relic's plain token's row."""
    import torch
    with torch.no_grad():
        weight[J.N_RELICS + 1:] = weight[torch.from_numpy(COUNTER_SOURCE).to(weight.device)]


def upgrade_state(state: dict) -> dict:
    """A checkpoint from before the relic counters in this layout: each act judge's relic table (a "...relic.weight" of
    J.N_RELICS + 1 rows) gets the counter tokens as copies of their relics' plain tokens, so the network gives the same
    numbers as before (on states with counters too)."""
    import torch
    out = dict(state)
    for k, t in state.items():
        if k.endswith("relic.weight") and t.dim() == 2 and t.shape[0] == J.N_RELICS + 1:
            out[k] = torch.cat([t, t[torch.from_numpy(COUNTER_SOURCE).to(t.device)]], 0)
    return out


@dataclass
class Rows:
    """States as arrays: cards and relics (the fight judge's tokens, 0 pads), potion ids (0: none), info (ACT, ...)."""
    cards: np.ndarray   # int16 [n, J.MAX_CARDS]
    relics: np.ndarray  # int16 [n, J.MAX_RELICS]
    pots: np.ndarray    # int8 [n, J.MAX_POTS]
    info: np.ndarray    # int16 [n, N_INFO]

    def __len__(self):
        return len(self.info)

    def take(self, idx) -> "Rows":
        return Rows(self.cards[idx], self.relics[idx], self.pots[idx], self.info[idx])


def empty(n: int) -> Rows:
    return Rows(np.zeros((n, J.MAX_CARDS), np.int16), np.zeros((n, J.MAX_RELICS), np.int16),
                np.zeros((n, J.MAX_POTS), np.int8), np.zeros((n, N_INFO), np.int16))


def concat(parts: list) -> Rows:
    return Rows(*(np.concatenate([getattr(r, f) for r in parts]) for f in ("cards", "relics", "pots", "info")))


def _flag(v) -> tuple[int, int]:
    """(value, known) of a key that may be unknown (None)."""
    return (0, 0) if v is None else (int(bool(v)), 1)


def put_state(rows: Rows, i: int, s: dict):
    """Row i from a state: {"deck": [[card name, upgrades]], "relics": [names], "potions": [names], "act", "point"
    (one of POINTS), "floor", "hp", "max_hp", "keys": {"green", "red", "blue"} (each 0/1 or None: unknown), "gold"
    (None: unknown), "boss" (an encounter name or None), "relic_values" ({name: counter}, optional: RELIC_COUNTERS)}."""
    toks = [int(getattr(sts.CardId, n)) * (J.MAX_UP + 1) + min(int(up), J.MAX_UP) + 1 for n, up in s["deck"]][:J.MAX_CARDS]
    rows.cards[i, :] = 0
    rows.cards[i, :len(toks)] = toks
    values = s.get("relic_values") or {}
    rel = [relic_token(n, values) for n in s["relics"]][:J.MAX_RELICS]
    rows.relics[i, :] = 0
    rows.relics[i, :len(rel)] = rel
    pots = [int(getattr(sts.Potion, n)) for n in s.get("potions") or ()]
    pots = [p for p in pots if p not in J._NO_POTION][:J.MAX_POTS]
    rows.pots[i, :] = 0
    rows.pots[i, :len(pots)] = pots
    keys = s.get("keys") or {}
    green, _ = _flag(keys.get("green", 0))
    red, red_known = _flag(keys.get("red"))
    blue, blue_known = _flag(keys.get("blue"))
    gold = s.get("gold")
    boss = s.get("boss")
    rows.info[i] = (s["act"], POINTS.index(s["point"]), s["floor"], s["hp"], s["max_hp"], green, red, blue,
                    int(red_known and blue_known), 0 if gold is None else min(int(gold), 30000), int(gold is not None),
                    0 if boss is None else int(getattr(sts.MonsterEncounter, boss)) + 1)


def fight_state(f: dict, point: str, green: bool) -> dict:
    """The state of a logged fight's start (real_builder --log-fights: stsbot.strategy.judge.game_spec plus the
    result) at a boundary: green whether the game has won its burning elite before this fight; the boss only at the
    boss point."""
    return {"deck": f["deck"], "relics": f["relics"], "potions": f.get("potions") or [], "act": int(f["act"]),
            "point": point, "floor": int(f["floor"]), "hp": int(f["hp"]), "max_hp": int(f["max_hp"]),
            "keys": {"green": int(bool(green)), "red": None, "blue": None}, "gold": None,
            "boss": f["encounter"] if point == "boss" else None}


def boss_specs(s: dict) -> list:
    """Fight judge specs of the state's act bosses at its HP (its known boss alone at the boss point; act 4: the
    Heart): the simple measure the act judge is compared with (the fight judge's P(win) against the boss)."""
    k = int(s["act"])
    names = [s["boss"]] if s.get("boss") else list(BOSSES[k])
    return [{"deck": s["deck"], "relics": s["relics"], "potions": s.get("potions") or [], "act": k, "kind": "boss",
             "floor": BOSS_FLOOR[k], "hp": s["hp"], "max_hp": s["max_hp"], "burning": False, "encounter": n, "n": 1}
            for n in names]


_FIRST_FLOOR: dict = {}


def scalars(info, pots, cards):
    """The scalar token's inputs (torch): act one-hot (1-4), point one-hot, floor in the act (four bins of the floor
    in the act and the floor / 55), HP share, max HP, HP, deck size, the three keys, keys known, gold, gold known,
    potions held, then a count per potion id."""
    import torch
    f = info.float()
    act = torch.nn.functional.one_hot((info[:, ACT].long() - 1).clamp(0, 3), 4).float()
    point = torch.nn.functional.one_hot(info[:, POINT].long().clamp(0, len(POINTS) - 1), len(POINTS)).float()
    ff = _FIRST_FLOOR.get(info.device)
    if ff is None:
        ff = torch.tensor([1.0, 18.0, 35.0, 55.0], device=info.device, dtype=torch.float)
        _FIRST_FLOOR[info.device] = ff
    first = ff[(info[:, ACT].long() - 1).clamp(0, 3)]
    rel = (f[:, FLOOR] - first).clamp(min=0)
    fl = torch.stack([rel / 17, (rel > 8).float(), (rel > 13).float(), f[:, FLOOR] / 55], 1)
    held = pots.long()
    n_held = (held != 0).sum(1, keepdim=True).float()
    counts = torch.zeros(len(info), J.N_POTIONS, device=info.device)
    counts.scatter_add_(1, held, torch.ones_like(held, dtype=torch.float))
    counts[:, 0] = 0.0  # id 0 pads
    share = f[:, HP:HP + 1] / f[:, MAX_HP:MAX_HP + 1].clamp(min=1)
    deck = (cards != 0).sum(1, keepdim=True).float()
    keys = f[:, GREEN:BLUE + 1]
    return torch.cat([act, point, fl, share, f[:, MAX_HP:MAX_HP + 1] / 100, f[:, HP:HP + 1] / 100, deck / 40, keys,
                      f[:, KEYS_KNOWN:KEYS_KNOWN + 1], f[:, GOLD:GOLD + 1] / 500, f[:, GOLD_KNOWN:GOLD_KNOWN + 1],
                      n_held / J.MAX_POTS, counts], 1)


V4_HEADS = ("start", "shop", "elite", "heart")  # multi-head V_4 output columns (n_out=4)


def make_act_judge(d: int = 96, layers: int = 3, heads: int = 4, n_out: int | None = None, multi_v4: bool = False):
    import torch
    from torch import nn

    from stsbot.nn.strategic_net import Layer

    out_dim = len(V4_HEADS) if multi_v4 else (len(OUTPUTS) if n_out is None else int(n_out))

    class ActJudge(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = {"d": d, "layers": layers, "heads": heads}
            if multi_v4:
                self.cfg["multi_v4"] = True
            elif n_out is not None and int(n_out) != len(OUTPUTS):
                self.cfg["n_out"] = int(n_out)
            self.card = nn.Embedding(J.N_CARDS * (J.MAX_UP + 1) + 1, d, padding_idx=0)
            self.relic = nn.Embedding(N_RELIC_TOKENS, d, padding_idx=0)  # plain tokens, then RELIC_COUNTERS'
            copy_counter_rows(self.relic.weight)
            self.boss = nn.Embedding(J.N_ENC + 1, d)  # 0: the boss is not known yet
            self.kind = nn.Embedding(3, d)
            self.scal = nn.Linear(N_SCAL, d)
            self.layers = nn.ModuleList([Layer(d, heads, 2 * d) for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, out_dim))

        def forward(self, cards, relics, pots, info):
            """[n, len(OUTPUTS)] logits."""
            cards, relics = cards.long(), relics.long()
            dev = cards.device.type
            dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else torch.float32
            s = self.scal(scalars(info, pots, cards)) + self.boss(info[:, BOSS].long().clamp(0, J.N_ENC))
            x = torch.cat([s[:, None] + self.kind.weight[0], self.card(cards) + self.kind.weight[1],
                           self.relic(relics) + self.kind.weight[2]], 1).to(dt)
            keep = torch.cat([torch.ones_like(cards[:, :1], dtype=torch.bool), cards != 0, relics != 0], 1)
            for layer in self.layers:
                x = layer(x, keep)
            return self.head(self.norm(x[:, 0])).float()

    return ActJudge()


def to_device(rows: Rows, device):
    import torch
    return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in (rows.cards, rows.relics, rows.pots, rows.info))


def trim(rows: Rows, multiple: int = 1) -> Rows:
    nc = max(1, int((rows.cards != 0).sum(1).max())) if len(rows) else 1
    nr = max(1, int((rows.relics != 0).sum(1).max())) if len(rows) else 1
    if multiple > 1:
        nc = min(rows.cards.shape[1], -(-nc // multiple) * multiple)
        nr = min(rows.relics.shape[1], -(-nr // multiple) * multiple)
    return Rows(rows.cards[:, :nc], rows.relics[:, :nr], rows.pots, rows.info)


def predict(nets, rows: Rows, device="cpu", chunk: int = 1024) -> np.ndarray:
    """[n, out_dim] probabilities, the mean over nets (one network or an ensemble)."""
    import torch
    nets = nets if isinstance(nets, (list, tuple)) else [nets]
    out_dim = int(nets[0].cfg.get("n_out", len(OUTPUTS))) if nets else len(OUTPUTS)
    if not len(rows):
        return np.zeros((0, out_dim), np.float32)
    cuda = torch.device(device).type == "cuda"
    mult = 16 if cuda else 1
    for net in nets:
        if net.training:  # Module.eval() walks every submodule: only when needed
            net.eval()
    total = np.zeros((len(rows), out_dim), np.float64)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        for i in range(0, len(rows), chunk):
            sl = slice(i, min(i + chunk, len(rows)))
            part = to_device(trim(rows.take(sl), mult), device)
            for net in nets:
                total[sl] += torch.sigmoid(net(*part)).float().cpu().numpy()
    return (total / len(nets)).astype(np.float32)


def p_heart(p: np.ndarray) -> np.ndarray:
    """P(Heart) from predict's columns: P(pass) * P(Heart | pass)."""
    return p[:, 0] * p[:, 1]


def save(net, path, extra: dict | None = None):
    import torch
    torch.save({"cfg": net.cfg, "state": net.state_dict(), **(extra or {})}, path)


def load(path, device="cpu"):
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    net = make_act_judge(**ck["cfg"]).to(device)
    net.load_state_dict(upgrade_state(ck["state"]))
    net.eval()
    return net
