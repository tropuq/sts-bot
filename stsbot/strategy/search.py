"""Search with a fight model outside battle (PLAN.md 14.2, AlphaZero for the strategic network, stage 2).

At a decision of a searched kind (card rewards, the map, ...) every option of the planner gets a few
rollouts. A rollout executes the option on an honest copy of the game (slaythespire.bot.resampled_copy)
and plays the copy on to a horizon, the end of the act (the boss relic screen, the next act, or the
end of the run), and the value of the state there is the strategic network's (or the reward of the
run's end). The option's value is the mean over its rollouts, and the option with the best one is
played.

Inside a rollout:
  - fights are not played. The battle network forecasts the fight from its start (the HP bins of
    stsbot.nn.battle_net: lost, or won with 0, 5, ..., 100% of max HP). With fights "expected" (the
    default) the rollout goes on as won, with an HP drawn from the won bins, and carries the chance of
    being alive: a fight lost with P(loss) adds that share times the reward of dying there, and the
    value at the horizon counts with the chance of having got there. With fights "drawn" one bin is
    drawn, a loss included, which is much noisier. Either way the copy leaves the fight with that HP
    (BattleContext.exitBattle, which also gives the rewards).
    Potions stay as they were, and other effects of a played fight (cards it adds, relic counters
    it moves, gold stolen) are left out;
  - decisions are the engine's C++ heuristic's (policy "heuristic", the default), after the rules of
    PLAN.md 5.9, or the planner's (policy "planner", stsbot.strategy.options), greedy, with fewer honest
    copies, a shallower expansion and fewer shop sets than in the real game. The planner asks the
    strategic network, and with it the battle network's hint, for every state it looks at, and the
    hint of a new deck (the projected deck above all) is what most of its time goes to: about 18 s
    per decision of 8 games at once with the planner, so the heuristic is the default.

With `heart` > 0 the value at the horizon also asks the battle network about the Heart (PLAN.md 14.2,
"Heart w ocenie searcha"). The strategic network rarely sees a Heart killed, so it hardly tells a deck
built for the Heart from one that is not; the battle network does (human decks before the Heart: P(win)
at the fight's start 55%, ours 10%). Of the network's chance to reach the Heart (an end on its floor or
later, or the Heart killed), the share it kills the Heart in is replaced, by that `heart` share, with
the battle network's P(win) for the deck and relics at the horizon (full HP, no potions, the Heart's
floor, as the hint's boss slots); the gain is the reward of killing it over that of dying there. In
acts 1 and 2 the chance to reach the Heart is small and the deck far from its last, so the term counts
mostly in act 3, where the horizon is the start of act 4. A rollout then gives its value with and
without the term (`Searcher.plain`), and a decision the term changed is labelled "search_heart".

Every option of a decision gets the same rollout seeds (common random numbers), from the hash of
the visible state, so nothing the player cannot see reaches the bot. The fight draws come from the
rollout's seed too, and with `common` (the default) so do the heuristic's random choices (the path,
the weighted card picks, the rest of a shop): each rollout gets an engine agent seeded from its seed,
so options A and B in rollout k walk the same path until their states part. Without it one agent per
searcher drew them in turn, and a card's difference mixed with that of two random paths (PLAN.md 14.2,
"Jak grają rollouty i czy grać losowo jak MCTS").

The network's own choice stays unless another option beats it clearly: by more than `z` standard
errors of the per-seed differences (paired over the common seeds). The first test, with fights drawn
and the best mean always taken, picked cards by noise and lost 23 act-3 clears of 41 on seeds 1-400
(PLAN.md 14.2).

A rollout is a generator of the same requests as a game (stsbot.strategy.play) plus

    ("forecast", rows)   -> (P of each HP bin [n, 22], P(each potion is still there) [n, 5])

and run_many() drives all rollouts of a decision in lockstep, one request per kind per round, so the
runner still sends one network call per kind for all games.
"""
from __future__ import annotations

import random

import numpy as np
import slaythespire as sts

from stsbot.strategy.encode import WIN_CLASS, concat, encode, state_hash
from stsbot.strategy.options import Planner, evaluate_states, filter_actions, mix, outcome_class, rule_action

SCREEN = sts.ScreenState
UNDECIDED = sts.GameOutcome.UNDECIDED

# kinds: decision kinds searched (stsbot.strategy.ziegler.decision_kind); rollouts: per option;
# policy: who decides in a rollout, "heuristic" or "planner"; fights: "expected" or "drawn" (see above);
# z: how many standard errors another option must beat the network's choice by (0: the best mean);
# heart: the share of the Heart's P(win) at the horizon taken from the battle network (0: off, see above);
# common: the heuristic's random choices from the rollout's seed (see above);
# samples, depth, shop_sets, shop_items: the rollout planner's (the game's own are 4, 2, 300, 3);
# max_decisions: a rollout that has not reached the horizon by then is valued where it is.
SEARCH_DEFAULTS = {"kinds": [], "rollouts": 8, "policy": "heuristic", "fights": "expected", "z": 2.0, "heart": 0.0, "common": True,
                   "samples": 1, "depth": 1,
                   "shop_sets": 30, "shop_items": 2, "max_decisions": 300}
KINDS = ("neow", "cards", "rewards", "path", "rest", "shop", "boss_relic", "event", "card_select", "other")
HEART_FLOOR = 55  # the Heart's floor (Reward.heart_floor); an end there or later has reached it
HEART_SEED = 0x4EA27  # one copy seed for every Heart fight: the same deck gets the same first draw


def search_settings(v) -> dict | None:
    """The search settings over the defaults; None when no kind is searched. ValueError for an
    unknown kind or setting."""
    v = dict(v or {})
    bad = sorted(set(v) - set(SEARCH_DEFAULTS))
    if bad:
        raise ValueError(f"search settings {bad}: known are {sorted(SEARCH_DEFAULTS)}")
    s = {**SEARCH_DEFAULTS, **v}
    kinds = s["kinds"]
    if isinstance(kinds, str):  # "cards,path" from --set
        kinds = [k.strip().strip("'\"") for k in kinds.strip().strip("[]").split(",")]
    s["kinds"] = tuple(k for k in kinds if k)
    if any(k not in KINDS for k in s["kinds"]):
        raise ValueError(f"search kinds {list(s['kinds'])}: kinds are {', '.join(KINDS)}")
    for k in ("rollouts", "samples", "depth", "shop_sets", "shop_items", "max_decisions"):
        s[k] = int(s[k])
    if s["fights"] not in ("expected", "drawn"):
        raise ValueError(f"search fights {s['fights']!r}: expected or drawn")
    s["z"] = float(s["z"])
    if isinstance(s["common"], str):  # from --set
        s["common"] = s["common"].strip().lower() in ("1", "true", "yes")
    s["common"] = bool(s["common"])
    s["heart"] = float(s["heart"])
    if not 0.0 <= s["heart"] <= 1.0:
        raise ValueError(f"search heart {s['heart']} is not in 0..1")
    if s["policy"] not in ("heuristic", "planner"):
        raise ValueError(f"search policy {s['policy']!r}: heuristic or planner")
    if s["rollouts"] < 1 or s["samples"] < 1:
        raise ValueError("search rollouts and samples must be at least 1")
    return s if s["kinds"] else None


def horizon(c, act: int) -> bool:
    """Whether a rollout that started in this act is at its horizon: the end of the act."""
    return c.act != act or c.screen_state == SCREEN.BOSS_RELIC_REWARDS


def draw_hp(bins: np.ndarray, max_hp: int, rng: random.Random, won: bool = False) -> int:
    """HP after a fight drawn from the forecast's bins (0: lost); won: from the won bins only."""
    p = np.asarray(bins, np.float64).copy()
    if won:
        p[0] = 0.0
        if p.sum() <= 0:
            p[1:] = 1.0
    j = int(np.searchsorted(np.cumsum(p / p.sum()), rng.random() * 0.999999))
    return 0 if j == 0 else max(1, round((j - 1) / (len(p) - 2) * max_hp))


def choose(net: int, vals: np.ndarray, z: float) -> int:
    """The option to play: the network's choice net, unless another option's mean beats it by more
    than z standard errors of the per-rollout differences (vals [options, rollouts], nan where a
    rollout could not execute its option)."""
    best, best_mean = net, 0.0
    for j in range(len(vals)):
        if j == net:
            continue
        d = vals[j] - vals[net]
        d = d[np.isfinite(d)]
        if len(d) < 2:
            continue
        m = float(d.mean())
        se = float(d.std(ddof=1)) / np.sqrt(len(d))
        if m > best_mean and m > z * se:
            best, best_mean = j, m
    return best


def leave_fight(c, bc, hp: int) -> None:
    """End the copy's fight with this HP (0: lost) without playing it."""
    if hp <= 0:
        bc.outcome = sts.BattleOutcome.PLAYER_LOSS
        bc.player.curHp = 0
    else:
        bc.outcome = sts.BattleOutcome.PLAYER_VICTORY
        bc.player.curHp = min(hp, bc.player.maxHp)
    c.sync_from_battle_context(bc)


def heart_input(c) -> dict:
    """The battle network's input for the Heart fought by the deck and relics of c: full HP, no potions,
    the Heart's floor (stsbot.strategy.hint.boss_input), on an honest copy."""
    from stsbot.strategy.hint import boss_input
    return boss_input(sts.bot.resampled_copy(c, HEART_SEED), 4, sts.MonsterEncounter.THE_HEART, second=False)


def greedy(values: np.ndarray) -> tuple[int, float]:
    return int(np.argmax(values)), 1.0


def run_many(gens: list):
    """Generator: drive request generators in lockstep, one request per kind per round (hint,
    strategic, forecast). Returns each generator's return value."""
    from stsbot.battle import concat_inputs
    out = [None] * len(gens)
    pending: dict = {}

    def step(i, send):
        try:
            pending[i] = gens[i].send(send)
        except StopIteration as e:
            pending.pop(i, None)
            out[i] = e.value

    for i in range(len(gens)):
        step(i, None)
    while pending:
        now = dict(pending)
        for kind in ("hint", "strategic", "forecast"):
            idx = [i for i, r in now.items() if r[0] == kind]
            if not idx:
                continue
            parts = [now[i][1] for i in idx]
            if kind == "hint":
                got = yield ("hint", [c for p in parts for c in p])
                sizes = [len(p) for p in parts]
            elif kind == "strategic":
                got = yield ("strategic", concat(parts))
                sizes = [len(p["cards"]) for p in parts]
            else:
                hp, pot = yield ("forecast", concat_inputs(parts))
                got = None
                sizes = [len(p["cards"]) for p in parts]
            off = 0
            for i, n in zip(idx, sizes):
                step(i, got[off:off + n] if got is not None else (hp[off:off + n], pot[off:off + n]))
                off += n
        bad = [r[0] for r in now.values() if r[0] not in ("hint", "strategic", "forecast")]
        if bad:
            raise RuntimeError(f"a rollout asked for {bad[0]}")
    return out


class Searcher:
    """Option values from rollouts with the fight model (one per game slot)."""

    def __init__(self, settings: dict, reward: np.ndarray, hint: bool):
        self.s = settings
        self.reward = reward
        self.hint = hint
        self.planner = Planner(reward, samples=settings["samples"], depth=settings["depth"],
                               max_shop_sets=settings["shop_sets"], shop_items=settings["shop_items"], hint=hint)
        self.cpp = sts.Agent()
        self.cpp.verbosity_level = 0
        self.heart_gain = float(reward[WIN_CLASS] - reward[HEART_FLOOR])
        # se_sum / se_n: the mean standard error of an option's difference from the first option's
        # (paired over the rollout seeds), the noise the z rule has to beat
        self.stats = {"decisions": 0, "rollouts": 0, "steps": 0, "fights": 0, "failed": 0, "hearts": 0,
                      "se_sum": 0.0, "se_n": 0}
        self.plain = None  # the last decision's values without the Heart term (heart > 0 only)

    def values(self, gc, options):
        """Generator: the value of every option's rollouts [options, rollouts] (nan where a rollout
        could not execute its option)."""
        base = state_hash(encode(gc))
        seeds = [mix(base, 1000 + k) for k in range(self.s["rollouts"])]
        gens = [self.rollout(gc, o.actions, s) for o in options for s in seeds]
        got = yield from run_many(gens)
        self.stats["decisions"] += 1
        self.stats["rollouts"] += len(gens)
        shape = (len(options), len(seeds))
        # With the Heart term a rollout gives (value without it, value with it); plain keeps the first.
        pair = [(np.nan, np.nan) if x is None else x if isinstance(x, tuple) else (x, x) for x in got]
        self.plain = np.array([x[0] for x in pair], np.float64).reshape(shape) if self.s["heart"] else None
        vals = np.array([x[1] for x in pair], np.float64).reshape(shape)
        self.stats["failed"] += int((~np.isfinite(vals)).all(1).sum())
        fin = np.isfinite(vals)
        for j in range(1, len(options)):
            both = fin[j] & fin[0]
            if both.sum() > 1:
                d = vals[j, both] - vals[0, both]
                self.stats["se_sum"] += float(d.std(ddof=1) / np.sqrt(both.sum()))
                self.stats["se_n"] += 1
        return vals

    def rollout(self, gc, actions, seed: int):
        """Generator: the value at the horizon of executing actions on an honest copy (None when
        they cannot be executed there)."""
        c = sts.bot.resampled_copy(gc, seed)
        for a in actions:
            if c.outcome != UNDECIDED or not a.isValidAction(c):
                return None
            a.execute(c)
        act = gc.act
        rng = random.Random(mix(seed, 7))
        cpp = self.cpp
        if self.s["common"]:
            cpp = sts.Agent()
            cpp.verbosity_level = 0
            cpp.seed(mix(seed, 11))
        alive, dead = 1.0, 0.0  # with fights "expected": the chance of being alive, the value of the deaths
        for _ in range(self.s["max_decisions"]):
            if c.outcome != UNDECIDED or horizon(c, act):
                break
            self.stats["steps"] += 1
            if c.screen_state == SCREEN.BATTLE:
                bc = c.create_battle_context()
                bins, _ = yield ("forecast", sts.bot.encode(bc, False))
                if self.s["fights"] == "expected":
                    lost = float(bins[0][0]) / max(1e-9, float(bins[0].sum()))
                    dead += alive * lost * float(self.reward[outcome_class(c)])
                    alive *= 1.0 - lost
                    leave_fight(c, bc, draw_hp(bins[0], bc.player.maxHp, rng, won=True))
                else:
                    leave_fight(c, bc, draw_hp(bins[0], bc.player.maxHp, rng))
                self.stats["fights"] += 1
                continue
            acts = sts.GameAction.getAllActionsInState(c)
            if not acts:
                break
            forced = rule_action(c, acts)
            if forced is not None:
                forced.execute(c)
                continue
            acts = filter_actions(c, acts)
            if len(acts) == 1 or self.s["policy"] == "heuristic":
                a = acts[0] if len(acts) == 1 else cpp.pick_gameaction(c)
                if not a.isValidAction(c):
                    break
                a.execute(c)
                continue
            d = yield from self.planner.decide(c, acts, greedy)
            for a in d.option.actions:
                if c.outcome != UNDECIDED or not a.isValidAction(c):
                    break
                a.execute(c)
        if c.outcome != UNDECIDED:
            return dead + alive * float(self.reward[outcome_class(c)])
        p = yield from evaluate_states([encode(c)], [(c, None)], self.hint)
        v = float(p[0] @ self.reward)
        if not self.s["heart"]:
            return dead + alive * v
        bins, _ = yield ("forecast", heart_input(c))
        q = 1.0 - float(bins[0][0]) / max(1e-9, float(bins[0].sum()))
        reach = float(p[0][HEART_FLOOR:].sum())  # WIN_CLASS is the last class
        vh = v + self.s["heart"] * (reach * q - float(p[0][WIN_CLASS])) * self.heart_gain
        self.stats["hearts"] += 1
        return dead + alive * v, dead + alive * vh
