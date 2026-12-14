"""The judge route (PLAN.md 14.2, "Trzecia analiza", PPO; the user's decision of 2026-11-14 08:57): a path decision
made by the fight judge (stsbot.strategy.judge) instead of the deck network's heads, whose far heads give a road with
elites more than it is worth (scripts/route_diag.py).

Each child node of the map screen is worth its best room sequence to the act's boss (builder.map_paths, as
DeckPolicy._decide_path). A sequence's score is the log of the chance of winning its fights and the act's boss, with the
HP carried from fight to fight: the judge's P(win) of each fight at the HP the player has then, and after a win its
expected HP (E[share kept] / P(win), as Game._judge_fight); a campfire rests (30% of max HP) below REST_SHARE of max HP;
a "?" changes HP by heart1's mean (builder.EVENT_EFFECTS). RELIC_WEIGHT times an elite's relic gain (the mean, over the
relic pools by tier, of the judge's change in the log chance against this act's boss and the next act's bosses with that
relic added, at full HP) can be added per elite, but is 0 (see there). Card rewards, upgrades and gold are left out, so
this is the road most likely to get through the act, not the one with the most worth after it. Nothing hidden: the deck, relics, potions and HP are the player's, the boss what the map shows and the rest
pools (the encounters, the next act's bosses, act 3's second boss as the mean of the other two). One judge call per
decision: a table over an HP grid for every pool."""
from __future__ import annotations

import numpy as np
import slaythespire as sts

from stsbot.scenarios import ENCOUNTERS, RELICS_COMMON, RELICS_RARE, RELICS_UNCOMMON
from stsbot.strategy.builder import BOSSES, BURNING, EVENT_EFFECTS, MAP_FLOORS, ROOM_TOKEN, burning_elite, map_paths
from stsbot.strategy.hint import HINT_SEED

ME = sts.MonsterEncounter
GRID = 21  # HP shares 0.05, 0.10, ..., 1.0 for the tables
REST_SHARE = 0.5  # a campfire rests below this share of max HP, else upgrades
REST_HEAL = 0.3
BOSS_FLOOR = {1: 16, 2: 33, 3: 50}
WEAK_ROWS = {1: 3, 2: 2, 3: 2}  # an act's first hallways come from its weak pool (scenarios.FLOORS)
TIERS = ((0.50, RELICS_COMMON), (0.33, RELICS_UNCOMMON), (0.17, RELICS_RARE))  # an elite's relic
# The relic's gain is left out (0): with the deck of now the judge's chance against the bosses ahead is far below what it
# will be then (about 0.001 against act 1's boss at floor 0), so its log ratios blow up (0.25-0.63 a relic in a test game
# of 2026-11-14, more than the run's far heads give an elite). The route is then the chance of getting through the act.
RELIC_WEIGHT = 0.0
_JUDGES: dict = {}
_NO_POTION = (sts.Potion.INVALID, sts.Potion.EMPTY_POTION_SLOT)


def load(path: str):
    """The judge at path, once per process."""
    if path not in _JUDGES:
        from stsbot.strategy import judge as J
        _JUDGES[path] = J.load(path, "cpu")
    return _JUDGES[path]


def _state(gc):
    deck = [(int(c.id), int(c.upgrade_count)) for c in gc.deck]
    relics = [int(r.id) for r in gc.relics]
    pots = [int(p) for p in gc.potion_slots if p not in _NO_POTION]
    return deck, relics, pots


def tables(judge, gc) -> dict:
    """Per pool ("weak", "strong", "elite", "burning", "boss", "boss2"): (P(win), HP share after a win) on the HP grid, the
    pool's mean (the HP after a win weighted by each encounter's P(win)); and "relic": an elite relic's log gain."""
    from stsbot.strategy import judge as J
    act, floor, mh = int(gc.act), int(gc.floor_num), int(gc.max_hp)
    deck, relics, pots = _state(gc)
    shown = gc.boss if gc.boss in BOSSES[act] else None
    pools = {"weak": [getattr(ME, n) for n in ENCOUNTERS[act]["weak"]],
             "strong": [getattr(ME, n) for n in ENCOUNTERS[act]["strong"]],
             "elite": [getattr(ME, n) for n in ENCOUNTERS[act]["elite"]],
             "boss": [shown] if shown is not None else list(BOSSES[act])}
    pools["burning"] = pools["elite"]
    if act == 3 and gc.asc(20):  # the second boss: not shown, the mean of the other two
        pools["boss2"] = [b for b in BOSSES[3] if b != shown] if shown is not None else list(BOSSES[3])
    shares = np.arange(1, GRID + 1) / GRID
    hps = np.maximum(1, np.round(shares * mh)).astype(int)
    spec = []  # (pool, encounter index, grid index)
    for name, encs in pools.items():
        for e in range(len(encs)):
            for g in range(GRID):
                spec.append((name, e, g))
    # the relic gain: the next bosses (this act's, the next act's pool) at full HP, without and with each pool relic
    held = set(relics)
    nxt = list(BOSSES[act + 1]) if act + 1 in BOSSES else [ME.THE_HEART]
    gain_bosses = [(act, b, BOSS_FLOOR[act], 1.0 / len(pools["boss"])) for b in pools["boss"]] + \
                  [(min(act + 1, 4), b, BOSS_FLOOR.get(act + 1, 56), 1.0 / len(nxt)) for b in nxt]  # each pool's mean
    cand = []
    for w, names in TIERS:
        ids = [int(getattr(sts.RelicId, n)) for n in names if hasattr(sts.RelicId, n)]
        ids = [r for r in ids if r not in held]
        cand += [(w / max(1, len(ids)), r) for r in ids]
    n = len(spec) + len(gain_bosses) * (1 + len(cand))
    rows = J.empty(n)
    for i, (name, e, g) in enumerate(spec):
        room = "elite" if name in ("elite", "burning") else "boss" if name.startswith("boss") else "hallway"
        bfloor = BOSS_FLOOR[act] + (name == "boss2")
        J.put(rows, i, deck, relics, pots, act, room, bfloor if room == "boss" else floor + 1, int(hps[g]), mh,
              name == "burning", int(pools[name][e]))
    k = len(spec)
    for a, b, bf, _ in gain_bosses:
        J.put(rows, k, deck, relics, pots, a, "boss", bf, mh, mh, False, int(b))
        k += 1
        for _, r in cand:
            J.put(rows, k, deck, relics + [r], pots, a, "boss", bf, mh, mh, False, int(b))
            k += 1
    p, kept = J.predict(judge, rows)
    p = np.clip(p.astype(np.float64), 1e-6, 1.0)
    kept = kept.astype(np.float64)
    out = {}
    i = 0
    for name, encs in pools.items():
        pe = p[i:i + len(encs) * GRID].reshape(len(encs), GRID)
        ke = kept[i:i + len(encs) * GRID].reshape(len(encs), GRID)
        i += len(encs) * GRID
        pm = pe.mean(0)
        after = (ke.sum(0) / np.maximum(pe.sum(0), 1e-6))  # E[share kept] / P(win), pooled over the encounters
        out[name] = (pm, np.clip(after, 1.0 / mh, 1.0))
    gain = 0.0
    for *_, wb in gain_bosses:
        base = np.log(p[i])
        with_r = np.log(p[i + 1:i + 1 + len(cand)])
        gain += wb * float(sum(w * (x - base) for (w, _), x in zip(cand, with_r)))
        i += 1 + len(cand)
    out["relic"] = gain
    return out


def _at(table, share: float):
    """Linear interpolation of a grid table at an HP share."""
    return float(np.interp(share, np.arange(1, GRID + 1) / GRID, table))


def score(t: dict, gc, rooms, y0: int) -> float:
    """The log score of a room sequence starting at map row y0, then the act's boss (and act 3's second one)."""
    act, mh = int(gc.act), max(1, int(gc.max_hp))
    share = int(gc.cur_hp) / mh
    s = 0.0
    hp_event = EVENT_EFFECTS.get(act, {}).get("hp", 0.0) / mh
    for i, tok in enumerate(rooms):
        if tok in (ROOM_TOKEN["MONSTER"], ROOM_TOKEN["ELITE"], BURNING):
            name = ("burning" if tok == BURNING else "elite") if tok != ROOM_TOKEN["MONSTER"] else \
                ("weak" if y0 + i < WEAK_ROWS[act] else "strong")
            pm, after = t[name]
            s += np.log(_at(pm, share))
            share = _at(after, share)
            if name in ("elite", "burning"):
                s += RELIC_WEIGHT * t["relic"]
        elif tok == ROOM_TOKEN["REST"]:
            if share < REST_SHARE:
                share = min(1.0, share + REST_HEAL)
        elif tok == ROOM_TOKEN["EVENT"]:
            share = float(np.clip(share + hp_event, 1.0 / mh, 1.0))
    for name in ("boss", "boss2"):
        if name in t:
            pm, after = t[name]
            s += np.log(_at(pm, share))
            share = _at(after, share)
    return s


def fight_chances(t: dict, gc, rooms, y0: int) -> list:
    """Version 2's part (real_builder --judge-route-mode near): the judge's P(win) of each fight of a room sequence that
    starts at map row y0, in their order, with the HP carried along as score() carries it (bosses and relics left out)."""
    act, mh = int(gc.act), max(1, int(gc.max_hp))
    share = int(gc.cur_hp) / mh
    hp_event = EVENT_EFFECTS.get(act, {}).get("hp", 0.0) / mh
    out = []
    for i, tok in enumerate(rooms):
        if tok in (ROOM_TOKEN["MONSTER"], ROOM_TOKEN["ELITE"], BURNING):
            name = ("burning" if tok == BURNING else "elite") if tok != ROOM_TOKEN["MONSTER"] else \
                ("weak" if y0 + i < WEAK_ROWS[act] else "strong")
            pm, after = t[name]
            out.append(_at(pm, share))
            share = _at(after, share)
        elif tok == ROOM_TOKEN["REST"]:
            if share < REST_SHARE:
                share = min(1.0, share + REST_HEAL)
        elif tok == ROOM_TOKEN["EVENT"]:
            share = float(np.clip(share + hp_event, 1.0 / mh, 1.0))
    return out


def elite_veto(judge_path: str, gc, actions, p_min: float) -> list:
    """The map actions without the elite children whose chance by the judge (the act's elite pool mean at the HP of now,
    the fight comes right after the step) is below p_min, when another child is left (PLAN.md 14.2, 2026-11-14: our bot
    entered 0.29 elites a game below 0.7 and won 48% of them, in 24 of 58 with another room at that step). The burning
    elite stays while its emerald key is missing (without it no act 4). Acts 1-3 only."""
    act = int(gc.act)
    if act not in (1, 2, 3):
        return actions
    m = gc.map
    kids = []
    for a in actions:
        c = sts.bot.resampled_copy(gc, HINT_SEED)
        a.execute(c)
        if 0 <= c.cur_map_node_y < MAP_FLOORS and c.act == act:
            kids.append((a, (c.cur_map_node_x, c.cur_map_node_y)))
    if len(kids) < 2 or len(kids) != len(actions):
        return actions
    burning = burning_elite(m, 0) if not gc.green_key else None
    elite = [str(m.get_room_type(x, y)).split(".")[-1] == "ELITE" and (x, y) != burning for _, (x, y) in kids]
    if not any(elite) or all(elite):
        return actions
    from stsbot.strategy import judge as J
    deck, relics, pots = _state(gc)
    encs = [getattr(ME, n) for n in ENCOUNTERS[act]["elite"]]
    rows = J.empty(len(encs))
    for i, e in enumerate(encs):
        J.put(rows, i, deck, relics, pots, act, "elite", int(gc.floor_num) + 1, int(gc.cur_hp), int(gc.max_hp), False, int(e))
    p, _ = J.predict(load(judge_path), rows)
    if float(np.mean(p)) >= p_min:
        return actions
    return [a for (a, _), e in zip(kids, elite) if not e]


def decide_path(judge_path: str, gc, actions, policy=None):
    """The map action the judge route takes (None: not a decision it makes, as act 4's or the boss's). policy: the deck
    network's DeckPolicy, whose play context then holds the plan taken (its later inputs see it, as after its own path
    decision). In act 3 without the emerald key only nodes on the way to the burning elite, as DeckPolicy._decide_path."""
    act = int(gc.act)
    if act not in (1, 2, 3):
        return None
    m = gc.map
    nodes = []
    for a in actions:
        c = sts.bot.resampled_copy(gc, HINT_SEED)
        a.execute(c)
        if 0 <= c.cur_map_node_y < MAP_FLOORS and c.act == act:
            nodes.append((a, (c.cur_map_node_x, c.cur_map_node_y)))
    if len(nodes) < 2:
        return nodes[0][0] if nodes else None
    burning = burning_elite(m, 0) if not gc.green_key else None
    memo = {}
    seqs = [map_paths(m, x, y, memo, None, burning) for _, (x, y) in nodes]
    target = burning_elite(m, nodes[0][1][1]) if act == 3 and not gc.green_key else None
    if target:
        memo = {}
        on = [map_paths(m, x, y, memo, target, burning) for _, (x, y) in nodes]
        if any(on):
            nodes, seqs = [nd for nd, q in zip(nodes, on) if q], [q for q in on if q]
    t = tables(load(judge_path), gc)
    best = []
    for (_, (x, y)), paths in zip(nodes, seqs):
        sc = [score(t, gc, p, y) for p in paths]
        k = int(np.argmax(sc)) if sc else 0
        best.append((sc[k] if sc else -np.inf, paths[k] if paths else ()))
    j = int(np.argmax([b[0] for b in best]))
    if policy is not None:  # its play context holds the plan, with the burning elite's token only for a network with keys
        rooms = best[j][1] if getattr(policy, "keys", False) else [ROOM_TOKEN["ELITE"] if t == BURNING else t for t in best[j][1]]
        policy.use_plan((act, tuple(rooms)))
    return nodes[j][0]
