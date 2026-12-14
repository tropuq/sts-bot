"""Learning from the end's stage student (PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11, OD3): an act's
card rewards decided by an afterstate value network, the act judge's network (stsbot.strategy.act_judge) read at the
state each option leads to (the deck with the card, read on an honest copy as stsbot.strategy.gust does). Its two
outputs are the chance of winning the act's fights still ahead and the value at the act's end (B_k, the boundary judge
at the rest site before the boss), and an option is worth their product. The best option is taken, or, with a
temperature, one drawn from a softmax of the logarithms of their worth (the student's games explore).

GameConfig.student turns it on ({"tau": temperature, 0: greedy; "acts": the acts it decides; "salt": a number mixed
into the seed of its draws, so that games from one start explore differently; "mode": "net", or "computed": each
option worth the computed step's coarse B_3 of its state, as if the rest site before the boss were next, with the
keys taken, stsbot.strategy.boss_step.values_b3_coarse, no learning}); Game.student holds the network (the fight judge
in mode computed). Each
decision goes to GameResult.student as [floor, the taken option's state, every option's worth, the taken index, the
skip's index], the targets of scripts/act_student.py. Everything else (the map, campfires, shops, events) stays with the rules and the
engine's heuristic. No hidden information: an option is read on slaythespire.bot.resampled_copy, never gc.copy().
"""
from __future__ import annotations

import math
import random

from stsbot.strategy import act_judge as A
from stsbot.strategy.boundary import state as game_state
from stsbot.strategy.gust import _added
from stsbot.strategy.options import RAT, mix
from stsbot.strategy.ziegler import decision_kind

DEFAULTS = {"tau": 0.0, "acts": (3,), "salt": 0, "mode": "net"}


def draw(settings: dict | None, seed: int) -> dict:
    """A game's student settings (DEFAULTS where settings has none) with the rng of its draws."""
    s = {**DEFAULTS, **(settings or {})}
    s["acts"] = tuple(int(a) for a in s["acts"])
    s["rng"] = random.Random(mix(mix(seed, 0x57DE), int(s["salt"])))
    return s


def point(act: int, floor: int) -> str:
    """The act judge's point of a state inside an act: before the act's chest or after it."""
    return "act_start" if floor < A.CHEST_FLOOR.get(act, 10 ** 6) else "after_chest"


def after(gc, cards: list, relics: list) -> dict:
    """The act judge's state of the game with these cards ([name, upgrades]) and relics added."""
    s = game_state(gc, "")
    s["point"] = point(s["act"], s["floor"])
    s["deck"] = s["deck"] + [list(c) for c in cards]
    s["relics"] = s["relics"] + list(relics)
    return s


def worth_computed(judge, states: list) -> list:
    """Each state's worth in mode computed: the computed step's B_3 with the keys taken (the act's rest is ignored)."""
    from stsbot.strategy import boss_step
    keys = {"green": 1, "red": 1, "blue": 1}
    return [float(x) for x in boss_step.values_b3_coarse(judge, [{**s, "keys": keys} for s in states])]


def worth(net, states: list) -> list:
    """Each state's worth: the product of the network's two outputs."""
    rows = A.empty(len(states))
    for i, s in enumerate(states):
        A.put_state(rows, i, s)
    p = A.predict(net, rows)
    return [float(x) for x in p[:, 0] * p[:, 1]]


def pick(values: list, tau: float, rng: random.Random) -> int:
    """The index of the best value, or with tau > 0 one drawn from softmax(log value / tau)."""
    if tau <= 0:
        return max(range(len(values)), key=values.__getitem__)
    z = [math.log(max(v, 1e-12)) / tau for v in values]
    top = max(z)
    w = [math.exp(x - top) for x in z]
    r = rng.random() * sum(w)
    for i, x in enumerate(w):
        r -= x
        if r <= 0:
            return i
    return len(w) - 1


def action(gc, actions, st: dict, net, res):
    """The student's card on a card reward of its acts, or None (the rules and the heuristic decide)."""
    if len(actions) < 2 or int(gc.act) not in st["acts"] or decision_kind(gc, actions) != "cards":
        return None
    opts, skip = [], -1
    for a in actions:
        if a.rewards_action_type not in (RAT.CARD, RAT.SKIP):
            continue  # gold, relics, potions and keys: the rules took them before
        if a.rewards_action_type == RAT.SKIP:
            skip = len(opts)
        cards, relics = ([], []) if a.rewards_action_type == RAT.SKIP else _added(gc, a)
        opts.append((a, after(gc, cards, relics)))
    if len(opts) < 2:
        return None
    values = (worth_computed if st.get("mode") == "computed" else worth)(net, [s for _, s in opts])
    k = pick(values, float(st["tau"]), st["rng"])
    res.student.append([int(gc.floor_num), opts[k][1], [round(v, 7) for v in values], k, skip])
    return opts[k][0]
