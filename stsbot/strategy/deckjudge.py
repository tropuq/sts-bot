"""The deck builder, version 1: deck decisions by the battle network's judgement of the deck (PLAN.md 14.2,
"Osobny budowniczy talii").

At a decision of a judged kind (card rewards, the card to upgrade or remove, the boss relic) every
option is executed on an honest copy of the game, and the deck and relics after it are judged: the
battle network's P(win) at the start of every boss fight still ahead, at full HP and without potions
(stsbot.strategy.hint.boss_input), on one fixed seed. A boss not yet known (a later act's) counts as the
mean over the act's three bosses; at A20 act 3 has two. The test of 2026-11-02 (scripts/deck_judge.py)
showed that this forecast ranks decks as played fights do (decks before the act-3 boss: B1 < Z12 < B2).

The value of a deck is the expected number of the bosses ahead it beats in a row, with the Heart worth
`heart` bosses:

    v = p1 + p1 p2 + p1 p2 p3 + ... + heart * p1 ... pH

The strategic network's choice stays unless another option's value is higher by more than `margin`.
Options that leave the deck as it is (gold, a potion, skipping) all get the same value, so the network
decides between them. Version 1 is greedy: it judges the deck right after the option, not the deck it
may grow into; a builder that learns that (episodes of deck building in stsbot.strategy.projection's
world) comes after this test in full games.

Like the search (stsbot.strategy.search) it is a generator of ("forecast", rows) requests, so a game's
runner sends one battle-network call for the judged options of all games.
"""
from __future__ import annotations

import numpy as np
import slaythespire as sts

from stsbot.strategy.hint import HINT_SEED, HintModel, boss_input

ME = sts.MonsterEncounter
BOSSES = {1: [ME.HEXAGHOST, ME.SLIME_BOSS, ME.THE_GUARDIAN], 2: [ME.AUTOMATON, ME.COLLECTOR, ME.CHAMP],
          3: [ME.AWAKENED_ONE, ME.TIME_EATER, ME.DONU_AND_DECA]}

# kinds: decision kinds judged (stsbot.strategy.ziegler.KINDS; none: off); heart: the Heart's worth in
# bosses; margin: how much better than the network's choice an option must be.
JUDGE_DEFAULTS = {"kinds": (), "heart": 2.0, "margin": 0.01}


def judge_settings(v) -> dict | None:
    """The settings over the defaults (from a run config or --set), or None when no kind is judged."""
    if not v:
        return None
    s = dict(JUDGE_DEFAULTS)
    s.update(v)
    if isinstance(s["kinds"], str):
        s["kinds"] = [k for k in s["kinds"].split(",") if k]
    s["kinds"] = tuple(s["kinds"])
    s["heart"] = float(s["heart"])
    s["margin"] = float(s["margin"])
    return s if s["kinds"] else None


def checkpoints(c) -> list:
    """The boss fights ahead of c: (act, the encounters it may be, second act-3 boss, worth)."""
    out = []
    act = c.act
    a20 = c.asc(20)
    if act <= 3:
        out.append((act, [c.boss] if c.boss in BOSSES[act] else BOSSES[act], False, 1.0))
        if act == 3 and a20:
            out.append((3, [b for b in BOSSES[3] if b != c.boss] or BOSSES[3], True, 1.0))
    for a in range(act + 1, 4):
        out.append((a, BOSSES[a], False, 1.0))
        if a == 3 and a20:
            out.append((3, BOSSES[3], True, 1.0))
    return out


class DeckJudge:
    def __init__(self, settings: dict):
        self.s = settings
        self.cache: dict = {}  # (deck key, act, boss, second) -> P(win)
        self.stats = {"decisions": 0, "rows": 0, "cached": 0, "failed": 0}

    def values(self, gc, options):
        """Generator: the value of the deck after each option (nan where it cannot be executed)."""
        self.stats["decisions"] += 1
        decks = []
        for o in options:
            c = sts.bot.resampled_copy(gc, HINT_SEED)
            ok = True
            for a in o.actions:
                if c.outcome != sts.GameOutcome.UNDECIDED or not a.isValidAction(c):
                    ok = False
                    break
                a.execute(c)
            decks.append(c if ok else None)
        plans, todo, rows = [], {}, []
        for c in decks:
            if c is None:
                plans.append(None)
                self.stats["failed"] += 1
                continue
            key = HintModel.key(c, c.max_hp)
            plan = []
            for act, encs, second, worth in checkpoints(c) + [(4, [ME.THE_HEART], False, self.s["heart"])]:
                ks = []
                for enc in encs:
                    k = (key, act, int(enc), second)
                    if k not in self.cache and k not in todo:
                        todo[k] = len(rows)
                        rows.append(boss_input(sts.bot.resampled_copy(c, HINT_SEED), act, enc, second))
                    ks.append(k)
                plan.append((ks, worth))
            plans.append(plan)
        if rows:
            from stsbot.battle import concat_inputs
            bins, _ = yield ("forecast", concat_inputs(rows))
            p = 1.0 - bins[:, 0] / np.maximum(1e-9, bins.sum(1))
            for k, i in todo.items():
                self.cache[k] = float(p[i])
            self.stats["rows"] += len(rows)
            if len(self.cache) > 200_000:
                self.cache.clear()
        out = np.full(len(options), np.nan)
        for j, plan in enumerate(plans):
            if plan is None:
                continue
            v, alive = 0.0, 1.0
            for ks, worth in plan:
                alive *= float(np.mean([self.cache[k] for k in ks]))
                v += worth * alive
            out[j] = v
        return out


def pick(net: int, vals: np.ndarray, margin: float) -> int:
    """The network's choice net, unless another option's value beats it by more than margin."""
    if not np.isfinite(vals).any():
        return net
    j = int(np.nanargmax(vals))
    base = vals[net] if np.isfinite(vals[net]) else -np.inf
    return j if vals[j] - base > margin else net
