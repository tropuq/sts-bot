"""The fight judge (PLAN.md 14.2, N2): from a fight's start as the player sees it (the deck with its upgrades, relics, HP,
max HP, potions, the encounter, act, room, floor and whether it is the map's burning elite) a network tells how often
Ziegler's search (MCTS 1000, what plays the fights of the small game and of real_builder's full games) wins the fight,
and the share of max HP it keeps (0 in a loss, so E[share | won] = kept / win).

It learns offline from the small game's played fights (data/builder/<run>/fights.jsonl, heart_builder --log-fights:
deck, relics, HP and potions, the encounter, the search's result) with scripts/fight_judge.py, and is checked there
against the battle network's forecast, on held-out fights and on full games' fights (scripts/forecast_check.py rows).

A fight is a fixed-width row of small integers (Rows): the whole data set fits on the GPU, and the network sees one
shape only (varying shapes grow the process's GPU memory, CLAUDE.md's traps). The card and relic tokens are the deck
builder's (stsbot.strategy.builder: card id * (MAX_UP + 1) + upgrades, relic id; 0 pads), so its embeddings could
start a builder network later (N2's step c).

A judge may have a third output (make_judge hp_bins, scripts/fight_judge.py hp-head): the distribution of the share of
max HP kept after a win, in hp_bins equal bins, learnt on a frozen judge's trunk so that its P(win) and E[share kept]
stay as they were. The fast game draws the HP after a won fight from it (Game._judge_fight, GameConfig.judge_hp), since
one mean HP after every win leaves out the wins that end at a few HP (checklists/siec-strategiczna.md, S2).

A judge's file may carry a per-encounter calibration (calib: encounter id -> [a, b], scripts/fight_judge.py calib):
predict and predict_with_hp then give sigmoid(a + b * logit(P)) on those encounters' rows (learning from the end's act
4: the Heart's P(win) on real act 4 decks, where the raw judge is overconfident), the HP head untouched.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

import slaythespire as sts
from stsbot.strategy.builder import MAX_UP

N_CARDS = len(sts.CardId.__members__)
N_RELICS = len(sts.RelicId.__members__)
N_ENC = len(sts.MonsterEncounter.__members__)
N_POTIONS = len(sts.Potion.__members__)
MAX_CARDS = 64  # the small game's decks have at most 52 cards
MAX_RELICS = 40  # and at most 30 relics
MAX_POTS = 5
ROOMS = ("hallway", "elite", "boss")
# info's columns
ACT, ROOM, FLOOR, HP, MAX_HP, BURNING, ENC, PLAYS = range(8)
N_INFO = 8
N_SCAL = 4 + len(ROOMS) + 7 + N_POTIONS  # see scalars()
_NO_POTION = (int(sts.Potion.INVALID), int(sts.Potion.EMPTY_POTION_SLOT))


@dataclass
class Rows:
    """Fights as arrays: cards and relics (tokens shifted by one, 0 pads), potion ids (0: none), info (ACT, ...)."""
    cards: np.ndarray   # int16 [n, MAX_CARDS]
    relics: np.ndarray  # int16 [n, MAX_RELICS]
    pots: np.ndarray    # int8 [n, MAX_POTS]
    info: np.ndarray    # int16 [n, N_INFO]

    def __len__(self):
        return len(self.info)

    def take(self, idx) -> "Rows":
        return Rows(self.cards[idx], self.relics[idx], self.pots[idx], self.info[idx])


def empty(n: int) -> Rows:
    return Rows(np.zeros((n, MAX_CARDS), np.int16), np.zeros((n, MAX_RELICS), np.int16),
                np.zeros((n, MAX_POTS), np.int8), np.zeros((n, N_INFO), np.int16))


def put(rows: Rows, i: int, deck, relics, potions, act: int, room: str, floor: int, hp: int, max_hp: int,
        burning: bool, encounter: int, plays: int = 1):
    """Row i of rows from plain values: deck [(card id, upgrades)], relic ids, potion ids (the empty slots left out)."""
    toks = [cid * (MAX_UP + 1) + min(int(up), MAX_UP) + 1 for cid, up in deck][:MAX_CARDS]
    rows.cards[i, :] = 0
    rows.cards[i, :len(toks)] = toks
    rel = [int(r) + 1 for r in relics][:MAX_RELICS]
    rows.relics[i, :] = 0
    rows.relics[i, :len(rel)] = rel
    pots = [int(p) for p in potions if int(p) not in _NO_POTION][:MAX_POTS]
    rows.pots[i, :] = 0
    rows.pots[i, :len(pots)] = pots
    rows.info[i] = (act, ROOMS.index(room), floor, hp, max_hp, int(bool(burning)), encounter, plays)


def spec_room(spec: dict) -> str:
    """A logged fight's room: kind weak and strong are hallways; no kind is a boss (the Heart's spec has none)."""
    k = spec.get("kind", "boss")
    return "hallway" if k in ("weak", "strong", "hallway", "monster") else k


def put_spec(rows: Rows, i: int, s: dict):
    """Row i from a fight of fights.jsonl (heart_builder's spec; no act: the Heart)."""
    put(rows, i, [(int(getattr(sts.CardId, n)), up) for n, up in s["deck"]],
        [int(getattr(sts.RelicId, n)) for n in s["relics"]],
        [int(getattr(sts.Potion, n)) for n in s.get("potions") or ()],
        s.get("act", 4), spec_room(s), s.get("floor", 55), s.get("hp", s["max_hp"]), s["max_hp"],
        bool(s.get("burning")), int(getattr(sts.MonsterEncounter, s.get("encounter", "THE_HEART"))), s.get("n", 1))


def _burning(gc, room: str) -> bool:
    """Whether the elite of this room is the map's burning one."""
    if room != "elite":
        return False
    d = gc.map.get_nn_rep().as_dict()
    return (int(gc.cur_map_node_x), int(gc.cur_map_node_y)) == (d["burningEliteX"], d["burningEliteY"])


def game_spec(gc, bc, room: str) -> dict:
    """A full game's fight at its start as a logged fight (heart_builder --log-fights' spec, which put_spec and
    scripts/fight_judge.py build read): the same fields game_row takes, by name (real_builder --log-fights, S2)."""
    return {"deck": [[c.id.name, int(c.upgrade_count)] for c in gc.deck], "relics": [r.id.name for r in gc.relics],
            "potions": [p.name for p in bc.potion_slots if int(p) not in _NO_POTION], "act": int(gc.act), "kind": room,
            "floor": int(gc.floor_num), "hp": int(bc.player.curHp), "max_hp": int(bc.player.maxHp),
            "burning": _burning(gc, room), "encounter": bc.encounter.name, "n": 1}


def game_row(gc, bc, room: str) -> Rows:
    """One row of a full game's fight at its start: gc the game, bc its battle (room: hallway, elite or boss)."""
    rows = empty(1)
    burning = _burning(gc, room)
    put(rows, 0, [(int(c.id), int(c.upgrade_count)) for c in gc.deck], [int(r.id) for r in gc.relics],
        [int(p) for p in bc.potion_slots], int(gc.act), room, int(gc.floor_num), int(bc.player.curHp),
        int(bc.player.maxHp), burning, int(bc.encounter))
    return rows


def kind_room(kind: str) -> str:
    """The judge's room of play.fight_kind's "<act>-<room>" (events taken as hallways)."""
    room = kind.split("-")[1]
    return room if room in ROOMS else "hallway"


def concat(parts: list) -> Rows:
    """Rows after one another (a game's fights, forecast in one call: real_builder --fight-judge)."""
    return Rows(*(np.concatenate([getattr(r, f) for r in parts]) for f in ("cards", "relics", "pots", "info")))


def split_group(run: str, s: dict) -> float:
    """In [0, 1): the held-out split by the run and the deck's first four picks after the starter (the fights of one
    small game, and the same seeds' games of other checkpoints, mostly fall on one side)."""
    key = f"{run}:" + ",".join(f"{n}{u}" for n, u in s["deck"][11:15])
    return zlib.crc32(key.encode()) / 2.0 ** 32


def scalars(info, pots, cards):
    """The scalar token's inputs (torch): act one-hot (1-4), room one-hot, floor, HP share, max HP, HP, deck size,
    burning, potions held, then a count per potion id."""
    import torch
    f = info.float()
    act = torch.nn.functional.one_hot((info[:, ACT].long() - 1).clamp(0, 3), 4).float()
    room = torch.nn.functional.one_hot(info[:, ROOM].long().clamp(0, len(ROOMS) - 1), len(ROOMS)).float()
    held = pots.long()
    n_held = (held != 0).sum(1, keepdim=True).float()
    counts = torch.zeros(len(info), N_POTIONS, device=info.device)
    counts.scatter_add_(1, held, torch.ones_like(held, dtype=torch.float))
    counts[:, 0] = 0.0  # id 0 pads
    share = f[:, HP:HP + 1] / f[:, MAX_HP:MAX_HP + 1].clamp(min=1)
    deck = (cards != 0).sum(1, keepdim=True).float()
    return torch.cat([act, room, f[:, FLOOR:FLOOR + 1] / 55, share, f[:, MAX_HP:MAX_HP + 1] / 100, f[:, HP:HP + 1] / 100,
                      deck / 40, f[:, BURNING:BURNING + 1], n_held / MAX_POTS, counts], 1)


def make_judge(d: int = 96, layers: int = 3, heads: int = 4, hp_bins: int = 0, pot_head: bool = False,
               gain_bins: int = 0, enc: str = "all"):
    """pot_head, gain_bins and enc "boss" make the fight outcome model (scripts/fight_outcome.py): a head of each potion
    id's chance to be used in the fight (read at the ids held), a head of the max HP gained (Feed, Fruit Juice) in
    gain_bins classes 0, 1, ..., and the encounter seen only in boss rooms (hallways and elites get INVALID, as in its
    data: our games' points have no encounter, the map shows the boss)."""
    import torch
    from torch import nn

    from stsbot.nn.strategic_net import Layer

    if enc not in ("all", "boss"):
        raise ValueError(f"enc {enc!r}: all or boss")

    class Judge(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = {"d": d, "layers": layers, "heads": heads, **({"hp_bins": hp_bins} if hp_bins else {}),
                        **({"pot_head": True} if pot_head else {}), **({"gain_bins": gain_bins} if gain_bins else {}),
                        **({"enc": enc} if enc != "all" else {})}
            self.card = nn.Embedding(N_CARDS * (MAX_UP + 1) + 1, d, padding_idx=0)
            self.relic = nn.Embedding(N_RELICS + 1, d, padding_idx=0)
            self.enc = nn.Embedding(N_ENC, d)
            self.kind = nn.Embedding(3, d)
            self.scal = nn.Linear(N_SCAL, d)
            # the strategic network's layers: on ROCm their attention is plain matrix products
            self.layers = nn.ModuleList([Layer(d, heads, 2 * d) for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 2))
            # the share of max HP kept after a win, in hp_bins equal bins (a later head on a frozen trunk)
            self.hp_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, hp_bins)) if hp_bins else None
            self.pot_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, N_POTIONS)) if pot_head else None
            self.gain_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, gain_bins)) if gain_bins else None
            self.boss_enc_only = enc == "boss"

        def forward(self, cards, relics, pots, info):
            """[n, 2] logits: winning the fight, the share of max HP kept (0 in a loss)."""
            return self.head(self.features(cards, relics, pots, info)).float()

        def hp_logits(self, feat):
            """[n, hp_bins] logits of the share of max HP kept after a win, from features()."""
            return self.hp_head(feat).float()

        def features(self, cards, relics, pots, info):
            """The trunk's output at the scalar token, which the heads read."""
            cards, relics = cards.long(), relics.long()
            dev = cards.device.type
            # under autocast (bfloat16 in training on the card, as the other trainers) the tokens go to its width at
            # once, as in the strategic network: embeddings stay float32 there
            dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else torch.float32
            e = info[:, ENC].long().clamp(0, N_ENC - 1)
            if self.boss_enc_only:
                e = torch.where(info[:, ROOM].long() == ROOMS.index("boss"), e, torch.zeros_like(e))
            s = self.scal(scalars(info, pots, cards)) + self.enc(e)
            x = torch.cat([s[:, None] + self.kind.weight[0], self.card(cards) + self.kind.weight[1],
                           self.relic(relics) + self.kind.weight[2]], 1).to(dt)
            keep = torch.cat([torch.ones_like(cards[:, :1], dtype=torch.bool), cards != 0, relics != 0], 1)
            for layer in self.layers:
                x = layer(x, keep)
            return self.norm(x[:, 0])

    return Judge()


def to_device(rows: Rows, device):
    import torch
    return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in (rows.cards, rows.relics, rows.pots, rows.info))


def trim(rows: Rows) -> Rows:
    """The padding past the longest deck and relic list cut off: the same result, a few times fewer tokens (on the
    card one shape stays instead, CLAUDE.md's traps)."""
    nc = max(1, int((rows.cards != 0).sum(1).max()))
    nr = max(1, int((rows.relics != 0).sum(1).max()))
    return Rows(rows.cards[:, :nc], rows.relics[:, :nr], rows.pots, rows.info)


def _net_device(net, device):
    """Where the rows go: the device of the judge's weights, whatever the caller passed. Callers pass "cpu" by
    default, and a judge moved to the card (scripts/act4_data.py --judge-device) then works with all of them."""
    w = next(net.parameters(), None)
    return w.device if w is not None else device


def predict(net, rows: Rows, device="cpu", chunk: int = 1024, raw: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(P(win), E[share of max HP kept]) per row (chunk rows at a time: the attention of a chunk of 8192 takes
    gigabytes); raw: their logits instead (stsbot.strategy.deck_net's judge input: chances far below 0.1%).
    The rows go to the judge's own device (_net_device)."""
    import torch
    if net.training:  # Module.eval() walks every submodule: only when needed
        net.eval()
    device = _net_device(net, device)
    out = []
    cuda = torch.device(device).type == "cuda"
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        for i in range(0, len(rows), chunk):
            part = rows.take(slice(i, i + chunk))
            if not cuda:
                part = trim(part)
            y = net(*to_device(part, device)).float()
            out.append((y if raw else torch.sigmoid(y)).cpu().numpy())
    p = np.concatenate(out) if out else np.zeros((0, 2), np.float32)
    return _calibrated(net, rows, p[:, 0], p[:, 1], raw)


def _calibrated(net, rows: Rows, p: np.ndarray, kept: np.ndarray, raw: bool = False):
    """A judge's per-encounter calibration (net.calib: encounter id -> [a, b], from its file; see calibrate_net):
    P(win) becomes sigmoid(a + b * logit(P)) on those encounters' rows, E[share kept] scales with it (the share kept
    after a win stays the judge's), and with raw the logit becomes a + b * logit."""
    cal = getattr(net, "calib", None)
    if not cal or not len(p):
        return p, kept
    p, kept = p.astype(np.float64), kept.astype(np.float64)
    enc = rows.info[:, ENC]
    for e, (a, b) in cal.items():
        m = enc == int(e)
        if not m.any():
            continue
        if raw:
            p[m] = a + b * p[m]
            continue
        q = np.clip(p[m], 1e-7, 1 - 1e-7)
        new = 1 / (1 + np.exp(-(a + b * np.log(q / (1 - q)))))
        kept[m] = kept[m] * new / q
        p[m] = new
    return p.astype(np.float32), kept.astype(np.float32)


def calibrate_net(net, calib: dict):
    """Give a judge a per-encounter calibration ({encounter id: [a, b]}); J.save keeps it in the file."""
    net.calib = {int(e): [float(a), float(b)] for e, (a, b) in calib.items()}
    return net


def predict_with_hp(net, rows: Rows, device="cpu", chunk: int = 1024):
    """(P(win), E[share of max HP kept], the distribution of the share kept after a win per row: [n, hp_bins], or
    None for a judge without that head): one pass of the trunk for all of them, as predict."""
    import torch
    if net.training:  # Module.eval() walks every submodule: only when needed
        net.eval()
    device = _net_device(net, device)
    out, dist = [], []
    has = getattr(net, "hp_head", None) is not None
    cuda = torch.device(device).type == "cuda"
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        for i in range(0, len(rows), chunk):
            part = rows.take(slice(i, i + chunk))
            if not cuda:
                part = trim(part)
            feat = net.features(*to_device(part, device))
            out.append(torch.sigmoid(net.head(feat).float()).cpu().numpy())
            if has:
                dist.append(torch.softmax(net.hp_logits(feat), 1).cpu().numpy())
    p = np.concatenate(out) if out else np.zeros((0, 2), np.float32)
    pw, kept = _calibrated(net, rows, p[:, 0], p[:, 1])
    return pw, kept, (np.concatenate(dist) if has and dist else None)


def predict_outcome(net, rows: Rows, device="cpu", chunk: int = 1024) -> dict:
    """The fight outcome model's forecast per row (one pass of the trunk): "p" P(win), "kept" E[share kept], "hp" the
    share kept after a win ([n, hp_bins] or None), "pots" each held potion's chance to be used ([n, MAX_POTS] in the row's
    potion order, 0 where the row holds none; None without the head) and "gain" the max HP gained ([n, gain_bins] or
    None). The per-encounter calibration of predict does not apply (the model has none)."""
    import torch
    if net.training:  # Module.eval() walks every submodule: only when needed
        net.eval()
    device = _net_device(net, device)
    cuda = torch.device(device).type == "cuda"
    has_hp, has_pot = getattr(net, "hp_head", None) is not None, getattr(net, "pot_head", None) is not None
    has_gain = getattr(net, "gain_head", None) is not None
    out = {"p": [], "kept": [], "hp": [], "pots": [], "gain": []}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        for i in range(0, len(rows), chunk):
            part = rows.take(slice(i, i + chunk))
            if not cuda:
                part = trim(part)
            t = to_device(part, device)
            feat = net.features(*t)
            y = torch.sigmoid(net.head(feat).float())
            out["p"].append(y[:, 0].cpu().numpy())
            out["kept"].append(y[:, 1].cpu().numpy())
            if has_hp:
                out["hp"].append(torch.softmax(net.hp_logits(feat), 1).cpu().numpy())
            if has_pot:
                held = t[2].long()
                q = torch.sigmoid(net.pot_head(feat).float()).gather(1, held) * (held != 0)
                out["pots"].append(q.cpu().numpy())
            if has_gain:
                out["gain"].append(torch.softmax(net.gain_head(feat).float(), 1).cpu().numpy())
    cat = {k: (np.concatenate(v) if v else None) for k, v in out.items()}
    if not len(rows):
        cat["p"], cat["kept"] = np.zeros(0, np.float32), np.zeros(0, np.float32)
    return cat


def draw_class(dist, rng) -> int:
    """A class drawn from one row's distribution over classes 0, 1, ... (the max HP gain head)."""
    u, acc = rng.random(), 0.0
    for k, q in enumerate(dist):
        acc += float(q)
        if u < acc:
            return k
    return len(dist) - 1


def hp_bin(share, bins: int):
    """The bin of a share of max HP kept after a win (in (0, 1]; the last bin holds 1)."""
    return np.minimum(bins - 1, (np.asarray(share, np.float64) * bins).astype(np.int64))


def share_cdf(dist, x: float) -> np.ndarray:
    """P(share kept < x) per row of [n, bins] distributions, uniform inside each bin."""
    dist = np.asarray(dist, np.float64)
    bins = dist.shape[1]
    k = min(bins, int(x * bins))
    part = dist[:, k] * (x * bins - k) if k < bins else 0.0
    return dist[:, :k].sum(1) + part


def share_moments(dist) -> tuple[np.ndarray, np.ndarray]:
    """(mean, variance) of the share kept per row of [n, bins] distributions, uniform inside each bin."""
    dist = np.asarray(dist, np.float64)
    bins = dist.shape[1]
    mid = (np.arange(bins) + 0.5) / bins
    mean = dist @ mid
    return mean, dist @ (mid ** 2 + 1 / (12 * bins ** 2)) - mean ** 2


def draw_share(dist, rng) -> float:
    """A share of max HP kept after a win drawn from one row's bin distribution: the bin, then uniform inside it."""
    u, acc, k = rng.random(), 0.0, len(dist) - 1
    for b, q in enumerate(dist):
        acc += float(q)
        if u < acc:
            k = b
            break
    return (k + rng.random()) / len(dist)


def save(net, path, extra: dict | None = None):
    import torch
    cal = {"calib": net.calib} if getattr(net, "calib", None) else {}
    torch.save({"cfg": net.cfg, "state": net.state_dict(), **cal, **(extra or {})}, path)


def load(path, device="cpu"):
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    net = make_judge(**ck["cfg"]).to(device)
    net.load_state_dict(ck["state"])
    net.eval()
    if ck.get("calib"):
        calibrate_net(net, ck["calib"])
    return net
