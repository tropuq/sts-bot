"""Learning from the end's computed step (PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11, step 3): the
value at the rest site before act 3's boss (B_3) and at act 4's start (W_4) computed from the fight judge
(stsbot.strategy.judge with its HP head) and fixed rules, with no network learnt on games:

- W_4 at a share h of max HP: act 4's campfire (rest: +30% of max HP; smith: the one upgrade the judge likes best
  against the elite), then the elite (Shield and Spear) and the Heart right after it, at each of the judge's ten bins
  of the HP the elite leaves: max over the two options of P(elite) x sum over bins of P(bin) x P(Heart | bin). The shop
  is left out (an underestimate for decks with gold); potions are kept for the elite and dropped for the Heart (the
  judge's share of potions used at act 4's elite is 0.64).
- B_3 of a state at that rest site: the campfire (rest, or smith the upgrade the judge likes best against the boss; only
  the ruby key's recall when that key is missing, and 0 without the emerald or the sapphire key: no act 4), the boss on
  the map, then one of the other two act 3 bosses (A20's second boss is not seen: the mean over both) at each bin of
  the HP the first one left, then act 4 entered with 75% of the missing HP healed (A5+) and W_4 there:
  max over the options of P(b1) x sum_bin1 P(bin1) x mean_b2 [P(b2 | bin1) x sum_bin2 P(bin2) x W_4(heal(bin2))],
  with W_4 interpolated on a grid of shares from 0.75 to 1 (the healing puts act 4's start there). Potions held at the
  rest site go into the first boss only. Card rewards after the bosses are left out.

values_b3(judge, states) and values_w4(judge, states) take the act judge's state dicts (stsbot.strategy.boundary.state)
and make all their rows in two passes of the judge (the upgrades first, then the fights); values_b3_coarse(judge,
states) is a cheap form for choosing between options (rests only, five HP bins, act 4 at full HP: 17 rows a state).
"""
from __future__ import annotations

import numpy as np
import slaythespire as sts

from stsbot.strategy import judge as J

ACT3_BOSSES = ("TIME_EATER", "DONU_AND_DECA", "AWAKENED_ONE")
FLOOR_B1, FLOOR_B2, FLOOR_ELITE, FLOOR_HEART = 50, 51, 55, 56
HEAL_ACT = 0.75  # A5+: the share of the missing HP healed between acts
REST = 0.3
GRID = np.linspace(0.75, 1.0, 6)  # act 4's start after the healing


def _upgradable(name: str, up: int) -> bool:
    card = sts.Card(getattr(sts.CardId, name), int(up))
    return bool(card.upgradable) and card.type not in (sts.CardType.CURSE, sts.CardType.STATUS)


def upgrades(deck: list) -> list:
    """The distinct cards ([name, upgrades]) of a deck that a campfire can upgrade."""
    seen, out = set(), []
    for name, up in deck:
        key = (name, int(up))
        if key not in seen and _upgradable(name, up):
            seen.add(key)
            out.append(key)
    return out


def upgraded(deck: list, card) -> list:
    """The deck with one copy of card upgraded."""
    out, done = [], False
    for name, up in deck:
        if not done and (name, int(up)) == tuple(card):
            out.append([name, int(up) + 1])
            done = True
        else:
            out.append([name, int(up)])
    return out


class _Rows:
    """Fight rows of the judge, collected and then predicted in one pass."""

    def __init__(self):
        self.specs = []

    def add(self, deck, relics, potions, act, room, floor, hp, max_hp, encounter) -> int:
        self.specs.append({"deck": deck, "relics": relics, "potions": potions, "act": act, "kind": room, "floor": floor,
                           "hp": max(1, int(round(hp))), "max_hp": int(max_hp), "burning": False, "encounter": encounter,
                           "n": 1})
        return len(self.specs) - 1

    def predict(self, judge, device):
        rows = J.empty(len(self.specs))
        for i, s in enumerate(self.specs):
            J.put_spec(rows, i, s)
        p, _, dist = J.predict_with_hp(judge, rows, device)
        if dist is None:
            raise ValueError("the computed step needs a fight judge with the HP head (j1h, j1e)")
        return p.astype(np.float64), dist.astype(np.float64)


def _best(cands: list, idx: list, p: np.ndarray):
    """The candidate with the largest P(win), or None."""
    return cands[int(np.argmax(p[idx]))] if cands else None


def values_b3(judge, states: list, device="cpu") -> np.ndarray:
    """B_3 of each state at the rest site before act 3's boss (the module's docstring)."""
    n_states = len(states)
    out = np.zeros(n_states)
    # pass 1: the upgrade each campfire would make (against the boss, and against act 4's elite)
    r1 = _Rows()
    plans = []
    for s in states:
        keys = s.get("keys") or {}
        if not keys.get("green") or not keys.get("blue"):
            plans.append(None)  # no act 4
            continue
        b1 = s.get("boss") if s.get("boss") in ACT3_BOSSES else None
        cands = upgrades(s["deck"]) if keys.get("red") else []
        i_b1 = [r1.add(upgraded(s["deck"], c), s["relics"], s.get("potions") or [], 3, "boss", FLOOR_B1, s["hp"],
                       s["max_hp"], b1 or "TIME_EATER") for c in cands]
        plans.append({"b1": b1, "cands": cands, "i_b1": i_b1})
    p1, _ = r1.predict(judge, device) if r1.specs else (np.zeros(0), None)
    # the campfire's options: (deck, hp)
    r2 = _Rows()
    act4_cands = {}
    for k, (s, plan) in enumerate(zip(states, plans)):
        if plan is None:
            continue
        hp, mx = s["hp"], s["max_hp"]
        if not (s.get("keys") or {}).get("red"):
            opts = [(s["deck"], hp)]  # the ruby key's recall: nothing else at this campfire
        else:
            opts = [(s["deck"], min(mx, hp + REST * mx))]
            u = _best(plan["cands"], plan["i_b1"], p1)
            if u is not None:
                opts.append((upgraded(s["deck"], u), hp))
        plan["opts"] = []
        for deck, h in opts:
            key = tuple(map(tuple, deck))
            if key not in act4_cands:
                act4_cands[key] = [(c, r2.add(upgraded(deck, c), s["relics"], [], 4, "elite", FLOOR_ELITE, mx, mx,
                                              "SHIELD_AND_SPEAR")) for c in upgrades(deck)]
            plan["opts"].append((deck, h))
    p2, _ = r2.predict(judge, device) if r2.specs else (np.zeros(0), None)
    # pass 2: the fights of every option
    r3 = _Rows()
    for s, plan in zip(states, plans):
        if plan is None:
            continue
        mx, rel = s["max_hp"], s["relics"]
        b1s = [plan["b1"]] if plan["b1"] else list(ACT3_BOSSES)
        plan["rows"] = []
        for deck, h in plan["opts"]:
            row = {"b1": [], "b2": {}, "rest": None, "smith": []}
            for b1 in b1s:
                row["b1"].append((b1, r3.add(deck, rel, s.get("potions") or [], 3, "boss", FLOOR_B1, h, mx, b1)))
                for b2 in (b for b in ACT3_BOSSES if b != b1):
                    row["b2"][(b1, b2)] = [r3.add(deck, rel, [], 3, "boss", FLOOR_B2, mx * (b + 0.5) / 10, mx, b2)
                                           for b in range(10)]
            cands = act4_cands[tuple(map(tuple, deck))]
            u2 = cands[int(np.argmax([p2[i] for _, i in cands]))][0] if cands else None
            row["rest"] = _w4_rows(r3, deck, rel, mx, [mx])  # act 4's rest at 75%+ of max HP: full HP
            if u2 is not None:
                row["smith"] = _w4_rows(r3, upgraded(deck, u2), rel, mx, [mx * g for g in GRID])
            plan["rows"].append(row)
    p3, d3 = r3.predict(judge, device) if r3.specs else (np.zeros(0), None)
    for k, (s, plan) in enumerate(zip(states, plans)):
        if plan is None:
            continue
        best = 0.0
        for row in plan["rows"]:
            w_rest = _w4_value(row["rest"], p3, d3)[0]
            w_grid = np.maximum(w_rest, _w4_value(row["smith"], p3, d3)) if row["smith"] else np.full(len(GRID), w_rest)
            vals = []
            for b1, i1 in row["b1"]:
                acc = 0.0
                others = [b for b in ACT3_BOSSES if b != b1]
                for b2 in others:
                    for bin1, i2 in enumerate(row["b2"][(b1, b2)]):
                        entry = (np.arange(10) + 0.5) / 10
                        entry = entry + HEAL_ACT * (1 - entry)
                        w4 = np.interp(entry, GRID, w_grid)
                        acc += d3[i1, bin1] * p3[i2] * float(d3[i2] @ w4) / len(others)
                vals.append(p3[i1] * acc)
            best = max(best, float(np.mean(vals)))
        out[k] = best
    return out


def values_b3_coarse(judge, states: list, device="cpu") -> np.ndarray:
    """B_3 in a coarse form, for choosing between options (a card reward's): both campfires rest (no upgrade), the HP
    after a fight in five bins (the judge's ten merged in pairs), act 4 at full HP (its campfire rests, and the healing
    between acts leaves at least 76%); 17 rows of the judge a state instead of about 230."""
    shares = (np.arange(5) * 2 + 1) / 10
    r = _Rows()
    plan = []
    for s in states:
        keys = s.get("keys") or {}
        if not keys.get("green") or not keys.get("blue"):
            plan.append(None)
            continue
        mx, rel, deck = s["max_hp"], s["relics"], s["deck"]
        h = min(mx, s["hp"] + REST * mx) if keys.get("red") else s["hp"]
        b1s = [s["boss"]] if s.get("boss") in ACT3_BOSSES else list(ACT3_BOSSES)
        fights = []
        for b1 in b1s:
            i1 = r.add(deck, rel, s.get("potions") or [], 3, "boss", FLOOR_B1, h, mx, b1)
            i2 = [[r.add(deck, rel, [], 3, "boss", FLOOR_B2, mx * x, mx, b2) for x in shares] for b2 in ACT3_BOSSES if b2 != b1]
            fights.append((i1, i2))
        e = r.add(deck, rel, [], 4, "elite", FLOOR_ELITE, mx, mx, "SHIELD_AND_SPEAR")
        hearts = [r.add(deck, rel, [], 4, "boss", FLOOR_HEART, mx * x, mx, "THE_HEART") for x in shares]
        plan.append((fights, e, hearts))
    out = np.zeros(len(states))
    if not r.specs:
        return out
    p, d = r.predict(judge, device)
    dm = d.reshape(len(d), 5, 2).sum(-1)
    for k, pl in enumerate(plan):
        if pl is None:
            continue
        fights, e, hearts = pl
        w4 = p[e] * float(dm[e] @ p[hearts])
        vals = [p[i1] * float(np.mean([dm[i1] @ p[idx] for idx in i2])) * w4 for i1, i2 in fights]
        out[k] = float(np.mean(vals))
    return out


def _w4_rows(rows: _Rows, deck, relics, max_hp, hps) -> list:
    """For each HP: the elite's row (with no potions: those of the rest site went to act 3's bosses) and the Heart's at
    each bin of the HP the elite leaves."""
    out = []
    for h in hps:
        e = rows.add(deck, relics, [], 4, "elite", FLOOR_ELITE, h, max_hp, "SHIELD_AND_SPEAR")
        hearts = [rows.add(deck, relics, [], 4, "boss", FLOOR_HEART, max_hp * (b + 0.5) / 10, max_hp, "THE_HEART")
                  for b in range(10)]
        out.append((e, hearts))
    return out


def _w4_value(rows: list, p, d) -> np.ndarray:
    return np.array([p[e] * float(d[e] @ p[hearts]) for e, hearts in rows])


def values_after_campfire(judge, states: list, device="cpu") -> np.ndarray:
    """W_4 of states right after act 4's campfire: the elite with the state's potions at its HP, then the Heart at each
    bin of the HP the elite leaves (no potions); the shop is left out, as in values_w4."""
    r = _Rows()
    rows = []
    for s in states:
        mx, rel = s["max_hp"], s["relics"]
        e = r.add(s["deck"], rel, s.get("potions") or [], 4, "elite", FLOOR_ELITE, s["hp"], mx, "SHIELD_AND_SPEAR")
        hearts = [r.add(s["deck"], rel, [], 4, "boss", FLOOR_HEART, mx * (b + 0.5) / 10, mx, "THE_HEART") for b in range(10)]
        rows.append((e, hearts))
    if not rows:
        return np.zeros(0)
    p, d = r.predict(judge, device)
    return np.array([p[e] * float(d[e] @ p[hearts]) for e, hearts in rows])


def values_w4(judge, states: list, device="cpu") -> np.ndarray:
    """W_4 of each state at act 4's start: its campfire (rest or the best upgrade), the elite with its potions, the Heart
    at each bin of the HP the elite leaves."""
    r1 = _Rows()
    cands = []
    for s in states:
        c = upgrades(s["deck"])
        cands.append([(u, r1.add(upgraded(s["deck"], u), s["relics"], s.get("potions") or [], 4, "elite", FLOOR_ELITE,
                                 s["max_hp"], s["max_hp"], "SHIELD_AND_SPEAR")) for u in c])
    p1, _ = r1.predict(judge, device) if r1.specs else (np.zeros(0), None)
    r2 = _Rows()
    plan = []
    for s, cs in zip(states, cands):
        mx, rel, pots = s["max_hp"], s["relics"], s.get("potions") or []
        opts = [(s["deck"], min(mx, s["hp"] + REST * mx))]
        if cs:
            u = cs[int(np.argmax([p1[i] for _, i in cs]))][0]
            opts.append((upgraded(s["deck"], u), s["hp"]))
        rows = []
        for deck, h in opts:
            e = r2.add(deck, rel, pots, 4, "elite", FLOOR_ELITE, h, mx, "SHIELD_AND_SPEAR")
            hearts = [r2.add(deck, rel, [], 4, "boss", FLOOR_HEART, mx * (b + 0.5) / 10, mx, "THE_HEART") for b in range(10)]
            rows.append((e, hearts))
        plan.append(rows)
    p2, d2 = r2.predict(judge, device)
    return np.array([max(p2[e] * float(d2[e] @ p2[hearts]) for e, hearts in rows) for rows in plan])
