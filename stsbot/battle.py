"""Plays battles with the turn planner and a value function (PLAN.md 5.1, 5.2).

Every decision: the C++ planner (slaythespire.bot.TurnPlanner) expands this turn's lines of play,
the evaluator values the leaves, the planner backs the values up, and we pick a root action:
the best one, or a softmax sample when exploring. Then the action is executed and the turn is
planned again from what actually happened. Leaf values are cached by the hash of the network input
(equal inputs give equal outputs), so replanning is cheap; the cache is dropped with the network.

A NetBattle is stepped from outside: prepare() plans and returns the leaves that need values,
act() takes the values and plays the chosen action. play() runs one fight this way; play_many()
runs one fight on each of several NetBattles and values all their leaves in one network call,
which is what keeps the GPU busy (a call costs about 3 ms however small it is). There the planners
write their leaves straight into one buffer (prepare_into), and the evaluator reads it without a
copy.

With record=True the battle also yields training samples: the network input of decision states
and of the end-of-turn state whenever the turn is ended, with targets filled in when the fight is
over (how it ended, HP left, potions kept, turns left, HP change over the next enemy turn).
samples_per_fight keeps only that many of them, picked at random; with samples_share a fight keeps
that part of its recorded states instead, from samples_per_fight to samples_max.

With td_lambda (below 1) the HP and potion targets are TD(lambda) targets instead (PLAN.md 5.2):
the fight's result mixed with the network's forecasts of the end-of-turn states that came after
the sample, lambda per turn. finish() leaves what that needs in the samples under "_td", and
fill_td() forecasts those states of many fights in one network call and writes the targets.

deep (off unless given) adds a deeper search (PLAN.md 5.1) to decisions where the network gives
the current state min_win..max_win chances: the planner plays the end of the turn, the enemy turn
and the next draw `draws` times for each of the `lines` best end-of-turn states, plans each next
turn, and values those lines by the mean of the best second-turn lines. act() values the second
turns' leaves itself, with the battle's own evaluator: a Heart decision can have 100 000 of them,
enough to fill the network calls on their own. The planner hands them over in chunks of the
evaluator's max_rows as it plans (deepen_valued), so only one chunk is in memory at a time.

Two speeds (PLAN.md 5.1, as in KataGo): with deep "turns" below 1 each turn of the fight is a deep
turn with that chance, drawn at its first decision; the other turns play with the plain planner.
A recorded fight then keeps samples only from its deep turns. With search_targets the state where
a deep turn ends gets a target from the deeper search as well: the network's forecast (HP bins and
potions kept) at the end states of the best second-turn line of each draw, or the fight's end when
the enemy turn finishes it, averaged over the draws like the line's value. The line comes from the
turn's deepened decisions or, when none of them valued it, is deepened alone once the turn ends
(after the choice, so play stays the same). A sample's HP and potion targets are then
search_targets of that forecast and the rest the fight's own result. With mid_turn_targets the
decision states recorded earlier in that turn get the same forecast (the path the turn really took,
then the search from where it ended), their HP bins in their own max HP and a potion counted only
while the turn's end still has it in that slot.

With deep "mcts" (a dict, MCTS_DEFAULTS for what it leaves out) the decisions that get the deeper
search get the turn-level MCTS instead (PLAN.md 5.1, MCTS for bosses): the root's best end-of-turn
states race in a sequential halving over a tree whose moves are whole turns, up to "depth" turns
past the current one, with the leaves of every turn it plans valued by the battle's evaluator as
they come (mcts_valued). The tree lives until the turn ends. It gives no targets from the search yet.

With deep "ziegler" (a dict, ZIEGLER_DEFAULTS for what it leaves out) those decisions get Ziegler's
battle MCTS with the network's vote instead (zm1, PLAN.md 14.2, MCTS for bosses): the search runs on
a copy of the battle with an rng drawn from what the player sees (reseeded_copy), never from the
battle's own, and among the root actions it visited at least "visits" times as often as its most
visited one, the pick is the best sum of the search's advantage (its mean evaluation minus the best
mean) and "beta" times the planner's (root value minus the best root value). Every decision gets it
unless min_win/max_win say otherwise, and a fight whose P(win) at its first decision is below
"start_win_min" or above "start_win_max" gets none. search_job() hands the search out as a function that holds no GIL, so
the full games (stsbot.strategy.runner) run many at once; act() alone runs it in place.

With deep "rollouts" (a dict, ROLLOUT_DEFAULTS for what it leaves out) the "k" best end-of-turn states of
every decision take their values from "n" rollouts of the agent of stsbot.deck_tuning, played on seeds common
to the turn's states and drawn from what the player sees (PLAN.md 14.2, "Rollouty strojonego agenta"). The
agent's table of card priorities is tuned for this deck on simulated fights at the fight's first such decision
("tune"; a fight of its own for each NetBattle, so fights played in turn in one thread do not share it). A state
where the fight is over keeps its value, moved by the median gap between the rollouts and the planner's values.
"mix" of the value is the network's and the rest the rollouts'. Every decision gets it unless min_win/max_win
say otherwise. It gives no targets from the search.
"""
from __future__ import annotations

import hashlib
import random
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import slaythespire as sts

from stsbot.deck_tuning import deck_cards, table_of, tune
from stsbot.game import potion_id
from stsbot.scenarios import ENCOUNTERS

BOT = sts.bot
LAYOUT = BOT.layout()
INPUT_KEYS = ("cards", "monster_ids", "monster_floats", "relics", "potions", "context", "player_floats")
END_TURN = sts.ActionType.END_TURN
HP_BINS = 21  # stsbot.nn.battle_net.HP_BINS: won with 0, 0.05, ..., 1.0 of max HP


def planner_config(**kw) -> "BOT.PlannerConfig":
    cfg = BOT.PlannerConfig()
    for k, v in kw.items():
        if not hasattr(cfg, k):
            raise ValueError(f"unknown planner setting {k!r}")
        setattr(cfg, k, v)
    return cfg


# Deeper search: end-of-turn states deepened, sampled enemy turns and draws for each, and the
# network's P(win) of the current state between which a decision gets it. Without a network (the
# heuristic gives no P(win)) every decision gets it. turns: the chance that a turn is a deep turn,
# where its decisions may get it (1: every turn; below 1: two speeds).
DEEP_DEFAULTS = {"lines": 4, "draws": 4, "min_win": 0.05, "max_win": 0.80, "turns": 1.0}

# Turn-level MCTS (deep "mcts"; BOT.MctsConfig): simulations per decision for the root's race,
# root end-of-turn states in it, turns past the current one, end-of-turn states a decision node goes
# on from, samples per chance node, how fast a chance node takes new samples, the UCB constant and a
# wall-time limit (0: none). far_planner: the settings, over the second-turn planner's, of the
# plans from the second turn past the current one on. rollouts: plays of each child of a decision
# node to the end of the fight by Ziegler's simple policy, mixed into its value with rollout_weight.
MCTS_DEFAULTS = {"sims": 32, "candidates": 8, "depth": 2, "children": 4, "draws": 8, "widen": 0.5,
                 "explore": 1.0, "max_seconds": 0.0, "rollouts": 0, "rollout_weight": 0.5,
                 "far_planner": {"max_nodes": 500, "max_total_nodes": 2000}}


# Ziegler's battle MCTS with the network's vote (deep "ziegler", zm1): Ziegler's simulations (its
# own rule triples them in boss fights), the vote's weight, the share of the most visited root
# action's visits an action needs to be in the vote, and the window of the P(win) at a fight's first
# decision outside which the fight plays without it (None: no bound), and whether each rollout gets an
# rng of its own (rollout_reseed; PLAN.md 14.2, "Ziegler's MCTS: review and tuning": +2.4 points over
# zm1 at the bosses; needs an engine from 2026-11-01). Without min_win/max_win in the deep settings
# every decision gets it.
# "tune": the search's rollouts play by the table tuned for this deck (ROLLOUT_DEFAULTS' tuning, once a fight);
# "early_stop": the search ends once the best action cannot change. With "beta" 0 the search's own pick stands.
ZIEGLER_DEFAULTS = {"sims": 10000, "beta": 1.0, "visits": 0.1, "start_win_min": None, "start_win_max": None,
                    "rollout_reseed": False, "tune": False, "early_stop": False, "searcher": None, "weights": None,
                    "heart_weights": None, "heart_searcher": None, "elite_gens": None}
# "searcher": attributes of the BattleSearcher set after the agent's knobs, e.g. root_halving (needs an engine with
# them; PLAN.md 14.2, "Dlaczego większy budżet MCTS prawie nie pomaga"). "weights": fields of the search's end-state
# weights (sts.EvalWeights) over Ziegler's, e.g. the Smoke Bomb escape penalties escape_penalty, escape_elite_penalty
# and escape_key_penalty (PLAN.md 14.2, "Ucieczka przez Smoke Bomb w `tm`"). They need an engine whose escape never
# scores below a loss (sts.ESCAPE_FLOOR, from 2026-11-11): on an older one the search plays without them, with a
# warning, as tm did before; any other unknown weight is an error. "heart_weights": more such fields, only in a fight
# with the Heart (after it the run ends, so a potion kept there is worth less; PLAN.md 14.2, "Wyniki Hearta, część 3").
# "heart_searcher": BattleSearcher attributes over "searcher", only in a fight with the Heart (tz2nh keeps tm's stop there).
# "elite_gens": with "tune", the tuning's generations in an elite fight (ELITE_ENCOUNTERS) instead of ROLLOUT_DEFAULTS'
# (None: those); tm_ufast's 10 (2026-11-23).


# Rollouts of the agent tuned for the deck over the planner's best states (deep "rollouts"): how many states,
# how many rollouts each, whether the agent is tuned (else its fixed table), the network's share of the value,
# and the tuning's population, elite, generations, rollouts per candidate and first spread of the priorities.
ROLLOUT_DEFAULTS = {"k": 8, "n": 256, "tune": True, "mix": 0.0, "pop": 32, "elite": 8, "gens": 20, "tune_k": 32,
                    "sigma": 60.0}


# tm's prices of a Smoke Bomb escape, in the search's HP units (PLAN.md 14.2, "Ucieczka przez Smoke Bomb w `tm`"):
# at camp-v1's elites 60 cuts the escapes from 95% to 43% with no more deaths, at the hallways 9 from 90% to 68%
# for 1 HP; the key's 53 is the win bonus, since without the key there is no act 4.
TM_ESCAPE_WEIGHTS = {"escape_penalty": 9.0, "escape_elite_penalty": 60.0, "escape_key_penalty": 53.0}
_ESCAPE_WEIGHTS = frozenset(TM_ESCAPE_WEIGHTS)
_escape_warned = False
# Search weights newer than some engines (2026-11-16): on an engine without one, tm plays without it, with a warning,
# as it did before; the rollouts' potion mode also needs policy_playouts' potion_mode (the same build).
_NEW_WEIGHTS = frozenset({"awakened_pool", "rollout_potion_mode", "hp_discount"})
_new_warned: set = set()
HAS_ROLLOUT_POTION_MODE = hasattr(sts.EvalWeights(), "rollout_potion_mode")


# F2 and Hlrp (user decision 2026-11-16 19:34; PLAN.md 14.2, "F2: kod i test" and "Wyniki Hearta, część 3"): a lost
# rollout counts Awakened One as one HP pool of both phases (f2: +5.1 +- 2.9 points on its first 528 of 1492 fights),
# and at the Heart the rollouts, the tuning's playouts included, drink potions at an opportune moment (Hlrp: +3.4
# +- 1.8 points on 1415 of 3120 Heart fights, with Hlost0's price).
TM_F2_WEIGHTS = {"awakened_pool": True}
TM_HEART_WEIGHTS = {"lost_potion_share": 0.0, "rollout_potion_mode": 3}
# tm's strict early end of the root's halving (2026-11-23, user decision 14:02; PLAN.md 14.2, "Ostrzejszy wcześniejszy
# koniec searcha i krótsze strojenie"): the decision ends once the leader is better than every other move still in by
# 5 standard errors (eps 0), tested only after half the budget. T3 (tz5) at 900 boss fights: +0.1 +- 0.2 points,
# HP -0.1, 86% of the fights move for move the same, 17% fewer simulations, 9% less time. halving_stop_min_share needs
# an engine from 2026-11-23: on an older one tm plays without the stop (z and eps alone end far earlier), with a warning.
TM_HALVING_STOP = {"halving_stop_z": 5.0, "halving_stop_eps": 0.0, "halving_stop_min_share": 0.5}
_STOP_KNOBS = frozenset(TM_HALVING_STOP)
# tz2 (2026-12-09, user decision 20:35 to test, 22:22 to use it, PLAN.md 2.1): tm with the strict stop tested from 20% of
# the budget instead of 50%. Paired with tm: 900 boss fights of acts 2-3 +0.11 +- 0.11 points, HP -0.01, 0.904
# of the simulations; 992 elites -0.10 +- 0.10, HP -0.10 +- 0.06, 0.919 (research/2026-12-09-szybkosc-tm/stop_02.md).
# tz2nh: the same but at the Heart, which keeps tm's 50% (in case the Heart test does not pass).
TZ2_STOP_MIN_SHARE = 0.2
_stop_warned = False
_win_table_warned = False


# The elite encounters of every act (stsbot.scenarios), for ZIEGLER_DEFAULTS' "elite_gens".
ELITE_ENCOUNTERS = frozenset(getattr(sts.MonsterEncounter, n) for act in ENCOUNTERS.values() for n in act.get("elite", ()))
# tm_ufast's tuning at elites (2026-11-23, user decision 14:31; PLAN.md 14.2, "Ostrzejszy wcześniejszy koniec searcha i
# krótsze strojenie"): 10 generations instead of 20. T4 at 8000 elites of elite-v1: -0.3 +- 0.6 points, HP +0.2, a
# fight 25% shorter; at the bosses (T2) half the tuning cost 1.7 HP for 6% of the time, so they keep 20.
TM_UFAST_ELITE_GENS = 10


def _tm(heart: bool, f2hl: bool = True, stop: bool = True) -> dict:
    """tm's Ziegler settings (fresh dicts each call). tm (2026-11-08): Sequential Halving at the root and the polynomial
    bonus 0.25 below, 10000 simulations (shpw10: +3.7 points and +4.5 HP over the old tm at 10000 on 1260 boss fights).
    Smoke Bomb escapes give up the fight's rewards (2026-11-11): a hallway's 9, an elite's 60, the burning elite's
    60 + 53 for the Emerald Key; never below a loss. heart (2026-11-14 21:40): at the Heart a potion held at the end
    of a lost rollout is worth 0 instead of half its price (Hlost0: +2.1 +- 1.2 points on 3120 Heart fights; PLAN.md
    14.2, "Wyniki Hearta, część 3"). f2hl (2026-11-16 19:40): F2 everywhere and, with heart, Hlrp at the Heart.
    stop (2026-11-23): TM_HALVING_STOP."""
    z = {"sims": 10000, "beta": 0.0, "rollout_reseed": True, "tune": True, "early_stop": True,
         "searcher": {"root_halving": True, "exploration_power": 0.25, "exploration_pivot": 1000.0,
                      **(TM_HALVING_STOP if stop else {})},
         "weights": {**TM_ESCAPE_WEIGHTS, **(TM_F2_WEIGHTS if f2hl else {})}}
    if heart:
        z["heart_weights"] = dict(TM_HEART_WEIGHTS) if f2hl else {"lost_potion_share": 0.0}
    return {"ziegler": z}


def _tz2(heart: bool) -> dict:
    """tz2 (heart: also at the Heart) and tz2nh (not at the Heart): tm with the strict halving stop from
    TZ2_STOP_MIN_SHARE of the budget (see TZ2_STOP_MIN_SHARE)."""
    d = _tm(True)
    z = d["ziegler"]
    z["searcher"]["halving_stop_min_share"] = TZ2_STOP_MIN_SHARE
    if not heart:
        z["heart_searcher"] = {"halving_stop_min_share": TM_HALVING_STOP["halving_stop_min_share"]}
    return d


def _tm_fast(f2hl: bool = True, sims: int = 3000, elite_gens: int | None = None) -> dict:
    """tm_fast (2026-11-16, user request 11:43): the old tm (tm3: 3000 simulations, bosses x3, tuned rollouts, early
    stop; about 5 times faster than tm) with the later findings that cost no time: tm's Smoke Bomb escape prices and,
    at the Heart, a potion held at the end of a lost rollout worth 0 (both measured at tm's 10000 simulations).
    Halving and the polynomial bonus stay out: at 3000 they gave +0.6 +- 2.5 points and +3.4 HP for 1.6 times the
    time (shpw3; PLAN.md 14.2, "Dlaczego większy budżet MCTS prawie nie pomaga"). f2hl (2026-11-16 19:40): tm's F2 and
    Hlrp too (measured at tm's 10000). sims: tm_ufast (2026-11-16, the user's request of 23:29) is tm_fast at 1000
    simulations, the budget of the strategic network's MCTS 1000 data, so that cheap data come from the same search as
    tm_fast and tm (the engine multiplies a boss's budget alike). elite_gens: the tuning's generations at elites
    (tm_ufast since 2026-11-23: TM_UFAST_ELITE_GENS)."""
    return {"ziegler": {"sims": sims, "beta": 0.0, "rollout_reseed": True, "tune": True, "early_stop": True,
                        "weights": {**TM_ESCAPE_WEIGHTS, **(TM_F2_WEIGHTS if f2hl else {})},
                        "heart_weights": dict(TM_HEART_WEIGHTS) if f2hl else {"lost_potion_share": 0.0},
                        "elite_gens": elite_gens}}


# Named strategies for a kind of fight (games.deep_by_kind; a name works through --set where JSON
# braces do not): the plain planner, the deeper search's defaults, Ziegler's search with the vote,
# rollouts of the agent tuned for the deck, and Ziegler's search alone: tm (with the Heart's potion setting since
# 2026-11-14 21:40; tmh is the same), tmold (tm as it was before that) and tm3 (the tm before 2026-11-08).
# tm_fast: tm3 with tm's later free findings (escape prices, the Heart's potion setting, F2 and Hlrp); tm_ufast: tm_fast
# at 1000 simulations, with half the tuning at elites since 2026-11-23 (tm_ufast_g20: before that). tm_prev and
# tm_fast_prev: tm and tm_fast as they were before F2 and Hlrp (2026-11-16 19:40); tm_nostop: tm before its strict
# halving stop (2026-11-23). tz2 and tz2nh: tm with the halving stop from 20% of the budget, everywhere or but at the
# Heart (2026-12-09, _tz2).
DEEP_NAMES = {"plain": None, "deep": {}, "zm1": {"ziegler": {}}, "roll": {"rollouts": {}},
              "tm": _tm(True), "tmh": _tm(True), "tmold": _tm(False, False, False),
              "tm_prev": _tm(True, False, False), "tm_nostop": _tm(True, stop=False),
              "tz2": _tz2(True), "tz2nh": _tz2(False),
              "tm_fast_prev": _tm_fast(False),
              "tm3": {"ziegler": {"sims": 3000, "beta": 0.0, "rollout_reseed": True, "tune": True, "early_stop": True}},
              "tm_fast": _tm_fast(), "tm_ufast": _tm_fast(sims=1000, elite_gens=TM_UFAST_ELITE_GENS),
              "tm_ufast_g20": _tm_fast(sims=1000)}


def deep_settings(deep: dict | str | None) -> dict | None:
    """None: no deeper search. A dict, even an empty one: on, with DEEP_DEFAULTS for what it leaves
    out; its "planner" holds the second-turn planner's settings that differ from the first's, its
    "mcts", when there, the turn-level MCTS's (MCTS_DEFAULTS for what it leaves out), its
    "ziegler", when there, Ziegler's search with the network's vote (ZIEGLER_DEFAULTS), and its
    "rollouts", when there, the tuned agent's rollouts (ROLLOUT_DEFAULTS)."""
    if isinstance(deep, str):
        if deep not in DEEP_NAMES:
            raise ValueError(f"deep search {deep!r}: a dict of settings or one of {sorted(DEEP_NAMES)}")
        deep = DEEP_NAMES[deep]
    if deep is None:
        return None
    unknown = set(deep) - {*DEEP_DEFAULTS, "planner", "mcts", "ziegler", "rollouts"}
    if unknown:
        raise ValueError(f"unknown deep search setting(s) {sorted(unknown)}")
    out = {**DEEP_DEFAULTS, "planner": {}, **deep}
    if out.get("ziegler") is not None:
        if out.get("mcts") is not None:
            raise ValueError("the deeper search is either the turn-level MCTS or Ziegler's, not both")
        unknown = set(out["ziegler"]) - set(ZIEGLER_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown Ziegler search setting(s) {sorted(unknown)}")
        out["ziegler"] = {**ZIEGLER_DEFAULTS, **out["ziegler"]}
        out["min_win"] = deep.get("min_win", 0.0)
        out["max_win"] = deep.get("max_win", 1.0)
    if out.get("rollouts") is not None:
        if out.get("mcts") is not None or out.get("ziegler") is not None:
            raise ValueError("the deeper search is the rollouts or a tree search, not both")
        unknown = set(out["rollouts"]) - set(ROLLOUT_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown rollout setting(s) {sorted(unknown)}")
        out["rollouts"] = {**ROLLOUT_DEFAULTS, **out["rollouts"]}
        out["min_win"] = deep.get("min_win", 0.0)
        out["max_win"] = deep.get("max_win", 1.0)
    if not 0.0 < out["turns"] <= 1.0:
        raise ValueError(f"deep search turns {out['turns']}: a share above 0 and up to 1")
    if out.get("mcts") is not None:
        unknown = set(out["mcts"]) - set(MCTS_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown MCTS setting(s) {sorted(unknown)}")
        out["mcts"] = {**MCTS_DEFAULTS, **out["mcts"]}
    return out


def mcts_config(mcts: dict) -> "BOT.MctsConfig":
    cfg = BOT.MctsConfig()
    for k, v in mcts.items():
        if k != "far_planner":
            setattr(cfg, k, v)
    return cfg


def visible_seed(bc, end: bool = False) -> int:
    """A seed drawn from what the player sees (a hash of the network input), never from the battle's
    own rng: what a search may know."""
    x = BOT.encode(bc, end)
    h = hashlib.blake2b(digest_size=8)
    for k in sorted(x):
        h.update(np.ascontiguousarray(x[k]).tobytes())
    return int.from_bytes(h.digest(), "little") >> 1


def reseeded_copy(bc):
    """A copy of the battle with an rng from visible_seed."""
    b = bc.copy()
    BOT.set_rng_seed(b, visible_seed(bc))
    return b


def action_key(a) -> tuple:
    return (int(a.get_action_type()), a.get_source_idx(), a.get_target_idx(), a.get_select_idx(),
            tuple(a.get_selected_idxs()))


_ziegler_agents = {}        # (sims, rollout_reseed, early_stop, weights) -> sts.Agent, which sets the searcher's knobs
_fight_agents = {}          # the same with one fight's own weights too (CR1): only the newest FIGHT_AGENTS of them
FIGHT_AGENTS = 64


@dataclass
class ZieglerResult:
    searcher: object        # sts.BattleSearcher after its search (its root edges hold the actions)
    battle: object          # the reseeded copy it searched
    seconds: float
    policy: tuple | None = None  # the fight's tuned table and block offset when this job tuned it
    cpu: float = 0.0        # processor time of the thread that searched (seconds is wall time)
    override_action: object | None = None  # optional root override (e.g. surgical anti-panic ap_root)


@dataclass
class RollResult:
    values: dict            # visible_seed of a state -> (the planner's value, the rollouts' mean or None: fight over)
    policy: tuple | None    # the fight's tuned table and block offset when this job tuned it
    played: int
    seconds: float
    cpu: float = 0.0


def _ziegler_warn_escape() -> bool:
    """Whether the missing escape penalties were already reported in this process."""
    global _escape_warned
    warned, _escape_warned = _escape_warned, True
    return warned


def single_move(b, configure=None):
    """The searcher after one simulation when a search from b has under two root moves, else None.

    A search picks its root's only move after any number of simulations, and no searcher outlives its decision
    in Python (a new one per move, no tree reuse), so a caller that only takes the move skips the search there:
    the same move, without the whole budget (research/2026-11-12-walka-mcts-szybkosc-az.md, P2; PLAN.md 14.2,
    "Szybkość bota walki"). The one simulation lists the root's moves; configure(searcher) gives this searcher
    the knobs that shape that list (unique_copies, root_end_turn_only) as the real search has them. Not for a
    caller that reads the search's values, nor for root_only_action (one move by design: its value is the point)."""
    probe = sts.BattleSearcher(b)
    if configure is not None:
        configure(probe)
    if getattr(probe, "root_only_action", None) is not None or probe.root_end_turn_only:
        return None
    if hasattr(probe, "root_move_count"):
        if probe.root_move_count() >= 2:
            return None
        probe.step()
        return probe
    probe.step()
    return probe if len(probe.get_root_edges()) < 2 else None


def ziegler_search(bc, sims: int, rollout_reseed: bool = False, early_stop: bool = False, settings: dict | None = None,
                   weights: dict | None = None, heart_weights: dict | None = None, fight_weights: dict | None = None,
                   heart_settings: dict | None = None):
    """Ziegler's search from the reseeded copy of bc, as a function that runs it (with no GIL held,
    in any thread) and returns a ZieglerResult. rollout_reseed: each rollout gets an rng of its own;
    early_stop: the search ends once the best action cannot change. settings: BattleSearcher attributes set after
    the agent's knobs. weights: sts.EvalWeights fields over Ziegler's (the value the search backs up); heart_weights:
    more of them, only in a fight with the Heart; fight_weights: this fight's own over all of them (CR1, PLAN.md 14.2,
    end of part 10: stsbot.strategy.fight_prices.tm_weights, fields and "potion_factors" {potion name: factor}). A
    root with under two moves gets one simulation instead of the search (single_move): the same move. heart_settings:
    BattleSearcher attributes over settings, only in a fight with the Heart."""
    if heart_weights and bc.encounter == sts.MonsterEncounter.THE_HEART:
        weights = {**(weights or {}), **heart_weights}
    if heart_settings and bc.encounter == sts.MonsterEncounter.THE_HEART:
        settings = {**(settings or {}), **heart_settings}
    b = reseeded_copy(bc)
    own = tuple(sorted((k, tuple(sorted(v.items())) if isinstance(v, dict) else v)
                       for k, v in (fight_weights or {}).items() if k != "anti_panic"))
    key = (sims, rollout_reseed, early_stop, tuple(sorted((weights or {}).items())), own)
    agents = _fight_agents if own else _ziegler_agents
    agent = agents.get(key)
    if agent is None:
        if own and len(agents) >= FIGHT_AGENTS:  # a fight's agent is not needed after it (a search holds its own)
            agents.pop(next(iter(agents)))
        agent = agents[key] = sts.Agent()
        agent.simulation_count_base = sims
        agent.verbosity_level = 0
        if rollout_reseed:  # set only when on: older engines have no such knob
            agent.rollout_reseed = True
        if early_stop:
            agent.early_stop = True
        for name, value in (weights or {}).items():
            if name in _ESCAPE_WEIGHTS and not getattr(sts, "ESCAPE_FLOOR", False):
                # an engine without the escape's floor (a penalty there can make a doomed fight prefer death), or
                # without the penalties at all: the search as it was
                if not _ziegler_warn_escape():
                    print("warning: this engine has no floor under the Smoke Bomb escape's value; the search "
                          "plays without the escape penalties", file=sys.stderr, flush=True)
                continue
            if name in _NEW_WEIGHTS and not hasattr(agent.eval_weights, name):
                if name not in _new_warned:
                    _new_warned.add(name)
                    print(f"warning: this engine has no search weight {name!r}; the search plays without it",
                          file=sys.stderr, flush=True)
                continue
            if not hasattr(agent.eval_weights, name):
                raise ValueError(f"unknown search weight {name!r} (an older engine?)")
            setattr(agent.eval_weights, name, type(getattr(agent.eval_weights, name))(value))
        ew = agent.eval_weights
        for name, value in (fight_weights or {}).items():
            if name == "anti_panic":
                continue
            if name == "potion_factors":  # each kind's price over potion_weight
                for potion, factor in value.items():
                    ew.set_potion_kind_weight(getattr(sts.Potion, potion), float(factor))
                ew.potion_kinds = True
            elif name == "relic_counters":  # {relic name: bonus by counter}, fight_prices.relic_counter_bonus
                for relic, vals in value.items():
                    ew.set_relic_counter_bonus(getattr(sts.RelicId, relic), [float(x) for x in vals])
            elif name == "win_table":  # CRt: (rows' HP, potion names, values), stsbot.strategy.fight_prices.win_table
                if not hasattr(ew, "set_win_table"):
                    global _win_table_warned
                    if not _win_table_warned:
                        _win_table_warned = True
                        print("warning: this engine has no win table (CRt); the search plays with the fixed "
                              "weights", file=sys.stderr, flush=True)
                    continue
                hps, pots, vals = value
                ew.set_win_table([float(h) for h in hps], [getattr(sts.Potion, n) for n in pots],
                                 [float(x) for x in vals])
            else:
                setattr(ew, name, type(getattr(ew, name))(value))
    def configure(searcher) -> int:
        global _stop_warned
        n = agent.configure_searcher(searcher, b)
        for name, value in (settings or {}).items():
            if name in _STOP_KNOBS and not hasattr(searcher, "halving_stop_min_share"):
                if not _stop_warned:
                    _stop_warned = True
                    print("warning: this engine has no halving_stop_min_share; the search plays without tm's "
                          "strict halving stop", file=sys.stderr, flush=True)
                continue
            setattr(searcher, name, type(getattr(searcher, name))(value))
        return n

    def run() -> ZieglerResult:
        t0, c0 = time.perf_counter(), time.thread_time()
        searcher = sts.BattleSearcher(b)
        n = configure(searcher)
        if (getattr(searcher, "root_only_action", None) is None and not searcher.root_end_turn_only
                and hasattr(searcher, "root_move_count") and searcher.root_move_count() < 2):
            searcher.step()
        elif not hasattr(searcher, "root_move_count"):
            one = single_move(b, configure)
            if one is not None:
                return ZieglerResult(one, b, time.perf_counter() - t0, cpu=time.thread_time() - c0)
            searcher.search(n)
        else:
            searcher.search(n)
        return ZieglerResult(searcher, b, time.perf_counter() - t0, cpu=time.thread_time() - c0)

    return run


_NO_ROWS = None


def _no_rows(bc) -> dict:
    """The network's inputs with no rows (a decision with nothing to value), shared: nothing writes to it."""
    global _NO_ROWS
    if _NO_ROWS is None:
        _NO_ROWS = {k: v[:0] for k, v in BOT.encode(bc, False).items()}
    return _NO_ROWS


def concat_inputs(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in INPUT_KEYS}


class NetEvaluator:
    """Leaf values from a BattleNet, mixed with the hand-made heuristic while beta > 0."""

    def __init__(self, net, device: str = "cpu", beta: float = 0.0, utility=None, amp: bool = True,
                 max_rows: int = 1024):
        import torch
        from stsbot.nn.battle_net import FeatureIndex, Utility

        self.torch = torch
        self.net = net
        self.device = torch.device(device)
        self.beta = beta
        self.util = utility or Utility()
        self.fi = FeatureIndex(LAYOUT)
        self.amp = amp and self.device.type == "cuda"
        self.max_rows = max_rows
        self.calls = 0
        self.rows = 0

    def evaluate(self, x: dict) -> tuple[np.ndarray, np.ndarray | None]:
        """-> (utility of every row, P(win) of every row or None without a network).

        Rows go to the GPU in chunks of at most max_rows: one big batch of many fights' leaves
        could otherwise take gigabytes, and with nine workers the card runs out of memory and
        Windows starts moving it to RAM, which stalls everything."""
        n = len(x["cards"])
        if n == 0:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        if n > self.max_rows:
            parts = [self.evaluate({k: v[i:i + self.max_rows] for k, v in x.items()})
                     for i in range(0, n, self.max_rows)]
            values = np.concatenate([u for u, _ in parts])
            return values, None if parts[0][1] is None else np.concatenate([w for _, w in parts])
        from stsbot.nn.battle_net import heuristic_utility, to_torch, utility
        torch = self.torch
        self.calls += 1
        self.rows += n
        with torch.no_grad():
            t = to_torch(x, self.device)
            if self.beta >= 1.0 or self.net is None:
                return heuristic_utility(t, self.fi, self.util).float().cpu().numpy(), None
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                out = self.net(t)
            u = utility(out, t, self.fi, self.util)
            if self.beta > 0:
                u = (1.0 - self.beta) * u + self.beta * heuristic_utility(t, self.fi, self.util)
            p_win = 1.0 - torch.softmax(out["hp"].float(), -1)[:, 0]
            both = torch.stack([u.float(), p_win]).cpu().numpy()  # one transfer
            return both[0], both[1]

    def __call__(self, x: dict) -> np.ndarray:
        return self.evaluate(x)[0]

    @property
    def has_forecast(self) -> bool:
        return self.net is not None and self.beta <= 0

    def forecast(self, x: dict) -> tuple[np.ndarray, np.ndarray] | None:
        """stsbot.nn.battle_net.forecast of every row: (P of each HP bin, P(each potion is still there
        at the end)), for TD(lambda) targets and targets from the deeper search; None without a
        network or while the heuristic plays a part."""
        if not self.has_forecast:
            return None
        from stsbot.nn.battle_net import forecast
        self.calls += 1
        self.rows += len(x["cards"])
        return forecast(self.net, x, self.device, self.amp, self.max_rows)


class HeuristicEvaluator(NetEvaluator):
    """The heuristic alone (no network): a baseline and the first day's teacher."""

    def __init__(self, utility=None):
        super().__init__(None, "cpu", beta=1.0, utility=utility, amp=False)


@dataclass
class BattleRecord:
    won: bool = False
    hp_start: int = 0
    hp_end: int = 0
    max_hp: int = 0
    turns: int = 0
    n_actions: int = 0
    potions_used: list = field(default_factory=list)
    plans: int = 0
    nodes: int = 0
    leaves: int = 0
    max_nodes: int = 0
    cut_by_budget: int = 0
    value_start: float | None = None
    p_win_start: float | None = None
    duration_s: float = 0.0         # compute spent on this fight: its planning, its share of network calls
    states: int = 0                 # states recorded, before samples_per_fight picks the samples
    samples: dict | None = None     # inputs + targets, when recorded
    stalled: bool = False           # stopped at a limit (MAX_ACTIONS, endless(), MAX_FIGHT_SECONDS) and counted as lost
    deep_decisions: int = 0         # decisions that got the deeper search
    deep_plans: int = 0             # second turns planned for them
    deep_nodes: int = 0             # states of those plans
    deep_rows: int = 0              # second-turn leaves sent to the network
    deep_turns: int = 0             # turns with a decision that got it
    ziegler_overrides: int = 0      # Ziegler search decisions where the network's vote changed its pick
    search_targets: int = 0         # samples with targets from it


def softmax_pick(values: np.ndarray, temperature: float, rng: random.Random) -> int:
    if temperature <= 0 or len(values) == 1:
        return int(np.argmax(values))
    z = (values - values.max()) / temperature
    p = np.exp(z)
    return int(np.searchsorted(np.cumsum(p), rng.random() * p.sum() * 0.999999))


# A fight still going after MAX_TURNS turns, or with MAX_TURN_ACTIONS actions in one turn (an endless turn, the bot
# never ends it), is a loss: no end in sight (the user's decision of 2026-11-28 10:08: 100 turns; of 4849 fights tm won on
# a top player's decks none took over 36 turns, and one, Awakened One with a looping combo, took 103 actions in one turn,
# so 200 there, not 100). 60 turns since 2026-12-02 (the user's decision of 22:56 and 22:58, also where a fight would have
# been won later): of B33's 23 454 fights won none took over 49 turns, the 11 over 50 turns were all lost and took 3% of
# the fight time (the longest half an hour); of 8.85 million won fights in the panel's batches 498 took over 60
MAX_TURNS = 60
MAX_TURN_ACTIONS = 200
# ... and a fight whose searches (tuning included) took this much processor time, in seconds (not wall time: that goes
# on while the process is stopped, `resources.py hold`): the turn limit alone let a Donu
# and Deca fight run over an hour (2.5 minutes a turn, HP never moving: rollouts play on to turn 100). AFK decision of
# 2026-12-03 00:30 (30 minutes), 10 minutes since 00:36 (the user's). Of B33's 24 371 fights no won one took over 250 s; of 4218 games of g3o30 all 9 over 20 minutes were
# lost. 0: no limit
MAX_FIGHT_SECONDS = 600.0


def endless(bc, n: int, mark: list) -> bool:
    """True once a fight has no end in sight: past MAX_TURNS turns, or MAX_TURN_ACTIONS actions within one turn (an
    endless turn, which the 4000 actions of a whole fight would stop only after hours of search). mark: the caller's
    [turn, actions at its start] for this fight, [None, 0] at its start, updated here; n: the fight's actions so far."""
    if bc.turn != mark[0]:
        mark[0], mark[1] = bc.turn, n
    return bc.turn > MAX_TURNS or n - mark[1] >= MAX_TURN_ACTIONS


class NetBattle:
    """One fight at a time; keep one per concurrent fight (the planner keeps its buffers)."""

    # A fight still going after this many actions cannot end (in camp2: endless block from
    # Shrug It Off and Burning Pact with Sundial, every attack exhausted), so it counts as lost,
    # like the MCTS baseline counts it, and its samples teach the network so (PLAN.md 14.2).
    MAX_ACTIONS = 4000
    # ... or after MAX_TURNS turns or MAX_TURN_ACTIONS actions in one turn (endless(); the user's requests of 2026-11-28
    # 09:47, 10:06 and 10:08: a fight with no end in sight ran 9 hours)

    def __init__(self, evaluator, planner: dict | None = None, temperature: float = 0.0,
                 seed: int = 0, record: bool = False, decision_rate: float = 1.0,
                 samples_per_fight: int | None = None, samples_share: float | None = None,
                 samples_max: int | None = None, deep: dict | None = None, search_targets: float = 0.0,
                 mid_turn_targets: bool = True, td_lambda: float | None = None, plan_under_search: bool = False):
        self.evaluator = evaluator
        # With a search that picks every move by itself (tm), the planner and the network sit out (search_alone);
        # plan_under_search plans and values every decision anyway, as before 2026-11-12 (the same moves).
        self.plan_under_search = plan_under_search
        self._planned = False       # whether the planner planned this decision
        self._planner = planner or {}
        self.planner = BOT.TurnPlanner(planner_config(**self._planner))
        self.deep = None
        self._mcts = None
        self._ziegler = None
        self._rollouts = None
        self._roll_policy = None    # this fight's tuned table and block offset
        self._roll_turn = None      # the turn of _roll_seed and _roll_values
        self._roll_seed = 0
        self._roll_values = {}      # this turn's states valued by rollouts: visible_seed -> value, None: fight over
        self._valued = None         # (P(win) now) once search_job() took this decision's values
        self.temperature = temperature
        self.rng = random.Random(seed)
        self.record = record
        # Share of mid-turn decision states kept as samples. All of a fight's samples share its
        # outcome, so a few per turn carry nearly all the information; end-of-turn states (what
        # the planner mostly asks about) and the first state of the fight are always kept.
        self.decision_rate = decision_rate
        # At most this many of a fight's samples, picked at random (None: all). They all share one
        # result, so with a dozen per fight the network learned to recognise fights instead of
        # judging states (PLAN.md 14.2).
        self.samples_per_fight = samples_per_fight
        # With samples_share a fight keeps that part of its recorded states instead (rounded at
        # random, so that is the mean), at least samples_per_fight and at most samples_max: a long
        # fight gives more samples, and none gives many (PLAN.md 14.2, camp3b).
        self.samples_share = samples_share
        self.samples_max = samples_max
        # TD(lambda) targets (fill_td); None or 1: the fight's result alone.
        self.td_lambda = td_lambda if td_lambda is not None and td_lambda < 1 else None
        # Weight of the deeper search's forecast in the HP and potion targets of the end-of-turn
        # states it valued (0: none). Above 0 every sample carries hp_target, potions_target and
        # has_target, so the fights of one shard have the same arrays.
        self.search_targets = search_targets
        if self.td_lambda is not None and search_targets:
            # Both write hp_target and potions_target; how they combine is in PLAN.md 14.2.
            raise ValueError("TD(lambda) targets and targets from the deeper search cannot be on at once yet")
        self.set_deep(deep)
        # The decision states recorded before the end of a turn get its target too.
        self.mid_turn_targets = mid_turn_targets
        # CR1: this fight's own tm weights (ziegler_search's fight_weights), set by the game before start(); finish()
        # drops them
        self.fight_weights = None
        self._bc = None
        self._turn = None
        self._deep_turn = True      # outside two-speed fights every turn is one
        self._targets = {}          # this turn's lines valued by the deeper search: key -> forecast
        self._deepened_turn = None
        self._turn_states = []      # this turn's recorded decision states (indices into _meta)

    def set_deep(self, deep: dict | None):
        """Deeper search on (settings as for deep=) or off from the next fight on. Off after on
        takes a new planner: the old one keeps its second-turn planner, which holds as many states
        as the first, so a worker that plays only some fights with it does not keep 16 of them."""
        settings = deep_settings(deep)
        if settings is None and self.deep is not None:
            self.planner = BOT.TurnPlanner(planner_config(**self._planner))
        mcts = settings and settings.get("mcts")
        if mcts and self.search_targets:
            raise ValueError("the turn-level MCTS gives no targets from the search yet")
        ziegler = settings and settings.get("ziegler")
        if ziegler and self.search_targets:
            raise ValueError("Ziegler's search gives no targets")
        rollouts = settings and settings.get("rollouts")
        if rollouts and self.search_targets:
            raise ValueError("the rollouts give no targets")
        self.deep = settings
        self._mcts = mcts_config(mcts) if mcts else None
        self._ziegler = ziegler or None
        self._rollouts = rollouts or None
        # tm (beta 0, no P(win) window, every turn deep): the search's own pick stands at every decision, so the planner
        # and the network sit out but for the fight's first forecast (value_start) and a move the search lacks
        # (research/2026-11-12-walka-mcts-szybkosc-az.md, P1; PLAN.md 14.2, "Szybkość bota walki")
        z = self._ziegler
        self.search_alone = bool(z is not None and not self.plan_under_search and z["beta"] == 0
                                 and settings["min_win"] <= 0.0 and settings["max_win"] >= 1.0
                                 and z["start_win_min"] is None and z["start_win_max"] is None
                                 and settings["turns"] >= 1.0)
        if settings:
            self.planner.inner_config = planner_config(**{**self._planner, **settings["planner"]})
        if mcts:
            self.planner.far_config = planner_config(**{**self._planner, **settings["planner"],
                                                        **mcts["far_planner"]})

    def set_evaluator(self, evaluator):
        """Switch networks. Cached leaf values belong to the old one, so they go."""
        self.evaluator = evaluator
        self.planner.clear_cache()

    # -- driver interface: one decision -----------------------------------------------------------
    def decide(self, bc):
        """Plan from bc and return (action, root values, index of the chosen action)."""
        self._new_turn(bc)
        n = self.planner.plan(bc)
        if self.deep is None or not self._deep_turn:
            values = self.evaluator(self.planner.pending()) if n else np.zeros(0, np.float32)
            self.planner.set_values(values)
            return self._pick()
        x = concat_inputs([self.planner.pending(), BOT.encode(bc, False)])
        values, p_win = self.evaluator.evaluate(x)
        self.planner.set_values(np.ascontiguousarray(values[:-1], np.float32))
        p_now = None if p_win is None else float(p_win[-1])
        if self._ziegler is not None:  # here without the start window: decide() knows no fight's start
            job = self._ziegler_job(bc, p_now, None)
            if job is not None:
                action, _ = self._ziegler_pick(job())
                if action is not None:
                    keys = [action_key(a) for a in self.planner.root_actions()]
                    k = action_key(action)
                    return action, self.planner.root_values(), keys.index(k) if k in keys else -1
            return self._pick()
        self._deepen(p_now, bc)
        return self._pick()

    def _new_turn(self, bc):
        """At a turn's first decision: is it a deep turn (two speeds), and the last turn's lines go."""
        if bc.turn == self._turn:
            return
        if self._turn is not None and bc.turn < self._turn:  # decide() knows no fight's start
            self._roll_policy = None
        self._turn = bc.turn
        self._ap_turn = -1
        self._ap_mult = 1.0
        self._ap_add = 0.0
        self._targets.clear()
        self._turn_states.clear()
        d = self.deep
        self._deep_turn = d is None or d["turns"] >= 1.0 or self.rng.random() < d["turns"]

    def _ziegler_job(self, bc, p_now: float | None, p_start: float | None):
        """Ziegler's search for this decision (a function, ziegler_search), or None when it gets
        none: outside its P(win) window or in a fight whose P(win) at its first decision (p_start)
        is outside start_win_min..start_win_max."""
        d, z = self.deep, self._ziegler
        if z is None or not self._deep_turn:
            return None
        if p_now is not None and not d["min_win"] <= p_now <= d["max_win"]:
            return None
        if p_start is not None and (z["start_win_min"] is not None and p_start < z["start_win_min"]
                                    or z["start_win_max"] is not None and p_start > z["start_win_max"]):
            return None
        ap = (self.fight_weights or {}).get("anti_panic")
        has_nf_pot = False
        if ap:
            for p in bc.potion_slots:
                if p not in (sts.Potion.INVALID, sts.Potion.EMPTY_POTION_SLOT, sts.Potion.FAIRY_POTION):
                    has_nf_pot = True
                    break
        use_ap = bool(ap and has_nf_pot and z["tune"])
        use_root_ap = bool(use_ap and ap.get("mode") == "root")
        use_price_ap = bool(use_ap and not use_root_ap)
        ap_bc = reseeded_copy(bc) if use_ap else None
        job = None if use_price_ap else ziegler_search(bc, z["sims"], z["rollout_reseed"], z["early_stop"], z["searcher"],
                                                       z.get("weights"), z.get("heart_weights"), self.fight_weights,
                                                       z.get("heart_searcher"))
        if not z["tune"]:
            return job
        policy, r = self._roll_policy, ROLLOUT_DEFAULTS
        tune_from = bc.copy() if policy is None else None
        gens = z["elite_gens"] if z.get("elite_gens") and bc.encounter in ELITE_ENCOUNTERS else r["gens"]

        # Match the search's weight precedence, including a mode set by this fight's price experiment.
        potion_mode = None
        if HAS_ROLLOUT_POTION_MODE:
            potion_mode = (z.get("weights") or {}).get("rollout_potion_mode")
            if bc.encounter == sts.MonsterEncounter.THE_HEART:
                potion_mode = (z.get("heart_weights") or {}).get("rollout_potion_mode", potion_mode)
            potion_mode = (self.fight_weights or {}).get("rollout_potion_mode", potion_mode)

        def run() -> ZieglerResult:
            t0, c0 = time.perf_counter(), time.thread_time()
            pol = policy
            if tune_from is not None:
                ids, base = deck_cards(tune_from, BOT), BOT.play_priorities()
                rng = np.random.default_rng(visible_seed(tune_from))
                x, _ = tune(sts, tune_from, ids, base, rng, r["pop"], r["elite"], gens, r["tune_k"], r["sigma"],
                            potion_mode=potion_mode)
                pol = table_of(x[:-1], ids, base), int(round(x[-1]))
            try:
                BOT.set_play_policy(*pol)
                run_job = job
                if use_price_ap:
                    t_num = int(ap_bc.turn)
                    if getattr(self, "_ap_turn", -1) != t_num:
                        n_r = int(ap.get("rollouts", 32))
                        vseed = visible_seed(ap_bc)
                        seeds = [((vseed * 10007 + t_num * 997 + i * 7919) & ((1 << 62) - 1)) or 1 for i in range(n_r)]
                        scores, won_arr, hp_arr = BOT.policy_playouts(ap_bc, seeds, potion_mode=0)
                        p_r = float(won_arr.mean())
                        hp_r = float(hp_arr.mean())
                        sc_r = float(scores.mean())
                        mult = 1.0
                        add_f = 0.0
                        mode = ap.get("mode", "net")
                        if mode == "net":
                            from stsbot.nn.panic_net import load_panic_net, predict_turn
                            net = load_panic_net(ap["net_path"], "cpu")
                            enc = BOT.encode(ap_bc, False)
                            mx_hp = max(1, int(ap_bc.player.maxHp))
                            mhp = sum(int(m.curHp) for m in ap_bc.monsters if int(m.curHp) > 0)
                            rf = np.array([
                                p_r, hp_r / mx_hp, sc_r / 100.0,
                                min(t_num, 30) / 10.0, int(ap_bc.player.curHp) / mx_hp, min(mhp, 1000) / 500.0,
                            ], dtype=np.float32)
                            p_tm, hp_tm = predict_turn(net, enc, rf, fairy_potion_id=int(sts.Potion.FAIRY_POTION))
                            if p_tm >= float(ap.get("min_p_tm", 0.70)) and hp_tm >= float(ap.get("min_hp_tm", 0.0)):
                                gap = max(0.0, p_tm - p_r)
                                if ap.get("additive"):
                                    add_f = float(ap.get("k", 2.0)) * gap
                                else:
                                    mult = min(float(ap.get("max_mult", 3.0)), 1.0 + float(ap.get("k", 2.0)) * gap)
                        elif mode == "roll":
                            if 0.50 <= p_r < 0.90:
                                mult = min(float(ap.get("max_mult", 3.0)), 1.0 + float(ap.get("k", 2.5)) * (0.90 - p_r))
                        self._ap_turn = t_num
                        self._ap_mult = round(mult * 10.0) / 10.0
                        self._ap_add = round(add_f * 10.0) / 10.0
                    fw = self.fight_weights
                    ap_add = getattr(self, "_ap_add", 0.0)
                    if ap_add > 0.05:
                        max_f = float(ap.get("max_factor", 3.0))
                        fw = dict(self.fight_weights)
                        base_pf = fw.get("potion_factors")
                        if base_pf:
                            fw["potion_factors"] = {k: round(min(max_f, float(v) + ap_add), 3) for k, v in base_pf.items()}
                        else:
                            fw["potion_factors"] = {
                                p.name: round(min(max_f, 1.0 + ap_add), 3) for p in ap_bc.potion_slots
                                if p not in (sts.Potion.INVALID, sts.Potion.EMPTY_POTION_SLOT, sts.Potion.FAIRY_POTION)
                            }
                    elif self._ap_mult > 1.05:
                        fw = dict(self.fight_weights)
                        base_pf = fw.get("potion_factors")
                        if base_pf:
                            fw["potion_factors"] = {k: round(float(v) * self._ap_mult, 3) for k, v in base_pf.items()}
                        else:
                            fw["potion_factors"] = {
                                p.name: self._ap_mult for p in ap_bc.potion_slots
                                if p not in (sts.Potion.INVALID, sts.Potion.EMPTY_POTION_SLOT, sts.Potion.FAIRY_POTION)
                            }
                    run_job = ziegler_search(ap_bc, z["sims"], z["rollout_reseed"], z["early_stop"], z["searcher"],
                                             z.get("weights"), z.get("heart_weights"), fw, z.get("heart_searcher"))
                res = run_job()
                if use_root_ap:
                    edges = [e for e in res.searcher.get_root_edges() if e.node is not None and e.node.simulation_count > 0]
                    if edges:
                        best = res.searcher.get_best_action()
                        if best.get_action_type() == sts.ActionType.POTION:
                            slot = int(best.get_source_idx())
                            slots = ap_bc.potion_slots
                            pname = slots[slot].name if 0 <= slot < len(slots) else ""
                            if pname not in ("", "INVALID", "EMPTY_POTION_SLOT", "FAIRY_POTION", "FRUIT_JUICE"):
                                bk = action_key(best)
                                best_e = next((e for e in edges if action_key(e.action) == bk), None)
                                non_pots = [e for e in edges if e.action.get_action_type() != sts.ActionType.POTION
                                            and e.node.simulation_count >= 20]
                                if best_e is not None and non_pots:
                                    alt_e = max(non_pots, key=lambda e: e.node.evaluation_sum / e.node.simulation_count)
                                    q_best = best_e.node.evaluation_sum / best_e.node.simulation_count
                                    q_alt = alt_e.node.evaluation_sum / alt_e.node.simulation_count
                                    delta_q = q_best - q_alt
                                    if delta_q > 0.0:
                                        b_alt = reseeded_copy(ap_bc)
                                        alt_e.action.execute(b_alt)
                                        b_best = reseeded_copy(ap_bc)
                                        best_e.action.execute(b_best)
                                        n_r = int(ap.get("rollouts", 64))
                                        vseed = visible_seed(ap_bc)
                                        t_num = int(ap_bc.turn)
                                        seeds = [((vseed * 10007 + t_num * 997 + i * 7919) & ((1 << 62) - 1)) or 1
                                                 for i in range(n_r)]
                                        if b_alt.outcome == sts.BattleOutcome.UNDECIDED:
                                            sc_a, w_a, hp_a = BOT.policy_playouts(b_alt, seeds, potion_mode=0)
                                            p_ra, hp_ra, sc_ra = float(w_a.mean()), float(hp_a.mean()), float(sc_a.mean())
                                        else:
                                            p_ra = 1.0 if b_alt.outcome == sts.BattleOutcome.PLAYER_VICTORY else 0.0
                                            hp_ra = float(b_alt.player.curHp) if p_ra > 0.5 else 0.0
                                            sc_ra = 53.0 + hp_ra if p_ra > 0.5 else 0.0
                                        if b_best.outcome == sts.BattleOutcome.UNDECIDED:
                                            _, w_b, _ = BOT.policy_playouts(b_best, seeds, potion_mode=0)
                                            p_rb = float(w_b.mean())
                                        else:
                                            p_rb = 1.0 if b_best.outcome == sts.BattleOutcome.PLAYER_VICTORY else 0.0
                                        dp_roll = max(0.0, p_rb - p_ra)
                                        if dp_roll >= 0.03 and p_ra < 0.97:
                                            from stsbot.nn.panic_net import load_panic_net, predict_turn
                                            net = load_panic_net(ap["net_path"], "cpu")
                                            enc = BOT.encode(ap_bc, False)
                                            mx_hp = max(1, int(ap_bc.player.maxHp))
                                            mhp = sum(int(m.curHp) for m in ap_bc.monsters if int(m.curHp) > 0)
                                            rf = np.array([
                                                p_ra, hp_ra / mx_hp, sc_ra / 100.0,
                                                min(t_num, 30) / 10.0, int(ap_bc.player.curHp) / mx_hp,
                                                min(mhp, 1000) / 500.0,
                                            ], dtype=np.float32)
                                            p_tm, hp_tm = predict_turn(net, enc, rf,
                                                                       fairy_potion_id=int(sts.Potion.FAIRY_POTION))
                                            if (p_tm >= float(ap.get("min_p_tm", 0.85))
                                                    and hp_tm >= float(ap.get("min_hp_tm", 0.0))
                                                    and p_tm > p_ra):
                                                ratio = (1.0 - p_tm) / max(0.05, 1.0 - p_ra)
                                                dp_real = dp_roll * min(1.0, ratio)
                                                false_bonus = float(ap.get("scale", 1.0)) * 53.0 * max(0.0, dp_roll - dp_real)
                                                if delta_q - false_bonus < 0.0:
                                                    res.override_action = alt_e.action
            finally:
                BOT.set_play_policy(None)
            res.policy = pol if tune_from is not None else None
            res.seconds, res.cpu = time.perf_counter() - t0, time.thread_time() - c0
            return res

        return run

    def _ziegler_pick(self, res: ZieglerResult):
        """(action, whether the network's vote changed Ziegler's pick) from a finished search; the
        action is None when the search has no root edges (the planner picks then). With one root
        action of the planner (equal states merge there) the search's own pick stands."""
        if res.override_action is not None:
            return res.override_action, True
        z, searcher = self._ziegler, res.searcher
        edges = [e for e in searcher.get_root_edges() if e.node is not None]
        if not edges:
            return None, False
        best = searcher.get_best_action()
        if z["beta"] == 0 or len(self.planner.root_actions()) < 2:
            return best, False
        net = {action_key(a): float(v) for a, v in zip(self.planner.root_actions(), self.planner.root_values())}
        most = max(e.node.simulation_count for e in edges)
        kept = [e for e in edges if e.node.simulation_count / most >= z["visits"]]
        q = {id(e): e.node.evaluation_sum / e.node.simulation_count for e in kept}
        top_q, top_n, low_n = max(q.values()), max(net.values()), min(net.values())
        pick = max(kept, key=lambda e: q[id(e)] - top_q
                   + z["beta"] * (net.get(action_key(e.action), low_n) - top_n)).action
        return pick, action_key(pick) != action_key(best)

    def _rollout_values(self, bc) -> int | None:
        """The tuned agent's rollouts value this decision's best end-of-turn states. -> rollouts played,
        None under two such states. The table goes on just for these rollouts: it belongs to this fight,
        and a thread plays many fights in turn, and Ziegler's rollouts read it too."""
        r = self._rollouts
        ends = self.planner.end_states(r["k"])
        if len(ends) < 2:
            return None
        played = 0
        try:
            if r["tune"]:
                if self._roll_policy is None:
                    ids = deck_cards(bc, BOT)
                    base = BOT.play_priorities()
                    rng = np.random.default_rng(visible_seed(bc))
                    x, played = tune(sts, bc, ids, base, rng, r["pop"], r["elite"], r["gens"], r["tune_k"], r["sigma"])
                    self._roll_policy = table_of(x[:-1], ids, base), int(round(x[-1]))
                BOT.set_play_policy(*self._roll_policy)
            if self._roll_turn != bc.turn:
                self._roll_turn, self._roll_seed, self._roll_values = bc.turn, visible_seed(bc), {}
            seeds = [(self._roll_seed + i * 0x9E3779B1) % (1 << 62) for i in range(r["n"])]
            qs = []
            for v, state in ends:
                key = visible_seed(state, True)
                if key not in self._roll_values:
                    q = None
                    if state.outcome == sts.BattleOutcome.UNDECIDED:
                        q = r["mix"] * v + (1 - r["mix"]) * float(BOT.policy_playouts(state, seeds, True, True)[0].mean())
                        played += len(seeds)
                    self._roll_values[key] = q
                qs.append(self._roll_values[key])
        finally:
            BOT.set_play_policy(None)
        known = [q - v for q, (v, _) in zip(qs, ends) if q is not None]
        if known:
            gap = float(np.median(known))
            self.planner.set_end_values(np.asarray([v + gap if q is None else q for q, (v, _) in zip(qs, ends)], np.float32))
        return played

    def _rollout_job(self, bc, p_now: float | None):
        """With deep "rollouts": this decision's tuning and rollouts as a function for another thread (the
        engine holds no GIL in the rollouts) -> RollResult for act(search=...), or None when the decision gets
        none or needs no rollouts. act() then values the states as _rollout_values() does, from the result."""
        d, r = self.deep, self._rollouts
        if r is None or not self._deep_turn or (p_now is not None and not d["min_win"] <= p_now <= d["max_win"]):
            return None
        if len(self.planner.root_actions()) < 2:
            return None
        ends = self.planner.end_states(r["k"])
        if len(ends) < 2:
            return None
        if self._roll_turn != bc.turn:
            self._roll_turn, self._roll_seed, self._roll_values = bc.turn, visible_seed(bc), {}
        seeds = [(self._roll_seed + i * 0x9E3779B1) % (1 << 62) for i in range(r["n"])]
        todo = {}
        for v, state in ends:
            key = visible_seed(state, True)
            if key not in self._roll_values and key not in todo:
                todo[key] = (v, state)
        policy = self._roll_policy
        tune_from = bc.copy() if r["tune"] and policy is None else None
        if not todo and tune_from is None:
            return None

        def run() -> RollResult:
            t0, c0 = time.perf_counter(), time.thread_time()
            played, pol, values = 0, policy, {}
            try:
                if tune_from is not None:
                    ids, base = deck_cards(tune_from, BOT), BOT.play_priorities()
                    rng = np.random.default_rng(visible_seed(tune_from))
                    x, played = tune(sts, tune_from, ids, base, rng, r["pop"], r["elite"], r["gens"], r["tune_k"], r["sigma"])
                    pol = table_of(x[:-1], ids, base), int(round(x[-1]))
                if pol is not None:
                    BOT.set_play_policy(*pol)
                for key, (v, state) in todo.items():
                    q = None
                    if state.outcome == sts.BattleOutcome.UNDECIDED:
                        q = float(BOT.policy_playouts(state, seeds, True, True)[0].mean())
                        played += len(seeds)
                    values[key] = (v, q)
            finally:
                BOT.set_play_policy(None)
            return RollResult(values, pol if tune_from is not None else None, played, time.perf_counter() - t0,
                              time.thread_time() - c0)

        return run

    def _take_rollouts(self, res: RollResult):
        """A rollout job's result into this fight's table and this turn's values."""
        if res.policy is not None:
            self._roll_policy = res.policy
        w = self._rollouts["mix"]
        for key, (v, q) in res.values.items():
            self._roll_values[key] = None if q is None else w * v + (1 - w) * q

    def _deepen(self, p_win: float | None, bc=None) -> int | None:
        """The deeper search, if this decision gets it, with its second-turn leaves valued by the
        battle's evaluator. None: it does not get it. Otherwise the number of leaves valued (with
        the rollouts: rollouts played; they need the battle, bc)."""
        d = self.deep
        if self._ziegler is not None:
            return None
        if d is None or not self._deep_turn or (p_win is not None and not d["min_win"] <= p_win <= d["max_win"]):
            return None
        if len(self.planner.root_actions()) < 2:
            return None
        if self._rollouts is not None:
            return self._rollout_values(bc)
        if self._mcts is not None:
            n = self.planner.mcts_valued(self._mcts, getattr(self.evaluator, "max_rows", 1024), self.evaluator)
            return n if self.planner.deep_stats()["lines"] else None
        targets = bool(self.record and self.search_targets and getattr(self.evaluator, "has_forecast", False))
        n = self.planner.deepen_valued(d["lines"], d["draws"], getattr(self.evaluator, "max_rows", 1024),
                                       self.evaluator, targets)
        if self.planner.deep_stats()["lines"] == 0:  # under two end-of-turn states: nothing to compare
            return None
        if targets:
            self._line_targets()
        return n

    def _end_target(self, rec: BattleRecord):
        """The deeper search's forecast for ending the turn here, the action just chosen: from a line
        this turn's decisions deepened, or else by deepening this one line now."""
        key = self.planner.root_end_key()
        if key is None or not getattr(self.evaluator, "has_forecast", False):
            return None
        if key not in self._targets:
            d = self.deep
            n = self.planner.deepen_valued(1, d["draws"], getattr(self.evaluator, "max_rows", 1024),
                                           self.evaluator, True, True)
            ds = self.planner.deep_stats()
            rec.deep_plans += ds["plans"]
            rec.deep_nodes += ds["nodes"]
            rec.deep_rows += n
            self._line_targets()
        return self._targets.get(key)

    def _line_targets(self):
        """Forecasts of the lines this decision deepened anew, for their end-of-turn states' samples:
        the mean over draws of the forecast at the best second-turn line's end (bins rescaled when
        the max HP differs) or of the fight's end when the enemy turn finishes it. A potion counts
        as kept where the state there still has it in the same slot."""
        t = self.planner.deep_targets()
        if not len(t["kind"]):
            return
        x = t["rows"]
        fc = self.evaluator.forecast(x)
        if fc is None:
            return
        hp_p, pot_p = fc
        pf, pots = x["player_floats"], x["potions"]
        i_hp, i_max = LAYOUT["player_float_names"].index("hp"), LAYOUT["player_float_names"].index("max_hp")
        lines, kinds, rows, weights = t["line"], t["kind"], t["row"], t["weight"]
        for li in np.unique(lines):
            sel = np.flatnonzero(lines == li)
            if abs(float(weights[sel].sum()) - 1.0) > 1e-3:  # a plan without leaves: no target
                continue
            own = rows[sel[kinds[sel] == 0][0]]
            e_max, e_pot = max(1.0, float(pf[own, i_max])), pots[own]
            occupied = e_pot > 1
            hp = np.zeros(1 + HP_BINS, np.float64)
            pot = np.zeros(len(e_pot), np.float64)
            for j in sel:
                kind, r, w = int(kinds[j]), int(rows[j]), float(weights[j])
                if kind == 0:
                    continue
                same = (pots[r] == e_pot) & occupied
                if kind == 3:      # lost
                    hp[0] += w
                    pot += w * same
                elif kind == 2:    # won
                    hp += w * _won_bins(float(pf[r, i_hp]) / e_max)
                    pot += w * same
                else:
                    hp += w * _rescale_bins(hp_p[r], float(pf[r, i_max]) / e_max)
                    pot += w * same * pot_p[r]
            self._targets[t["keys"][li]] = (hp.astype(np.float32), pot.astype(np.float32))

    def _plan_now(self, bc):
        """The planner for a decision it sat out (search_alone) where the search gave no move: its leaves valued
        here, by the battle's evaluator."""
        n = self.planner.plan(bc)
        values = self.evaluator(self.planner.pending()) if n else np.zeros(0, np.float32)
        self.planner.set_values(np.ascontiguousarray(values, np.float32))
        self._planned = True

    def _pick(self):
        actions = self.planner.root_actions()
        if not actions:
            return None, None, -1
        root = self.planner.root_values()
        i = softmax_pick(root, self.temperature, self.rng)
        return actions[i], root, i

    def battle_action(self, bc):
        """Agent interface: one action for the driver (no recording)."""
        action, _, _ = self.decide(bc)
        return action

    # -- a fight stepped from outside -------------------------------------------------------------
    def start(self, bc, step_hook=None):
        # Leaf values of another fight never come back and only take memory: with the cache kept
        # across fights each of the 16 planners of a worker held up to 400 000 of them.
        self.planner.clear_cache()
        self._bc = bc
        self._hook = step_hook
        self._rec = BattleRecord(hp_start=bc.player.curHp, max_hp=bc.player.maxHp)
        self._turn_mark = [None, 0]  # endless(): this turn and the fight's actions at its start
        self._rows, self._meta, self._pending_next = [], [], []
        self._first = True
        self._extra = 0
        self._cpu = 0.0   # processor time of this fight's searches (MAX_FIGHT_SECONDS)
        self._busy = 0.0  # play_many interleaves fights, so wall time would count the others too
        self._turn = None
        self._deep_turn = True
        self._targets.clear()
        self._deepened_turn = None
        self._turn_states.clear()
        self._valued = None
        self._roll_policy = None
        self._roll_turn = None
        self._planned = False

    def prepare(self) -> dict | None:
        """Plan the next decision; returns the inputs to value: the planner's pending leaves, plus
        the current state as a last row at the fight's first decision (the network's forecast)
        and, with the deeper search on, at every decision (its P(win) decides on the search).
        With search_alone only that first row, and no rows after it (the planner sits out).
        None once the fight is over."""
        if self._over():
            return None
        t0 = time.perf_counter()
        x = self._decision(True)
        if self.search_alone:
            self._planned = False
            out = x if self._extra else _no_rows(self._bc)
        else:
            self.planner.plan(self._bc)
            self._planned = True
            pending = self.planner.pending()
            out = concat_inputs([pending, x]) if self._extra else pending
        self._busy += time.perf_counter() - t0
        return out

    def prepare_into(self, rows) -> int | None:
        """prepare(), with the inputs appended to rows (a BOT.EncodedRows that the fights of one
        play_many step share) instead of returned; -> how many rows it added, None once the fight
        is over."""
        if self._over():
            return None
        t0 = time.perf_counter()
        self._decision(False)
        n = 0
        self._planned = not self.search_alone
        if self._planned:
            n = self.planner.plan_into(self._bc, rows)
        if self._extra:
            BOT.encode_into(rows, self._bc, False)
        self._busy += time.perf_counter() - t0
        return n + self._extra

    def _over(self) -> bool:
        bc, rec = self._bc, self._rec
        if bc.outcome != sts.BattleOutcome.UNDECIDED:
            return True
        if (rec.n_actions >= self.MAX_ACTIONS or endless(bc, rec.n_actions, self._turn_mark)
                or 0 < MAX_FIGHT_SECONDS < self._cpu):
            rec.stalled = True
            return True
        return False

    def _decision(self, extra_input: bool):
        """The bookkeeping of a new decision: the HP after the last enemy turn, the state recorded
        as a sample (or not) and whether it goes to the evaluator as a last row (self._extra).
        -> the state's network input when it is recorded or, with extra_input, goes to the
        evaluator; else None."""
        bc = self._bc
        for j in self._pending_next:
            self._meta[j]["hp_next"] = bc.player.curHp
        self._pending_next.clear()
        self._new_turn(bc)
        first = self._first
        extra = first or (self.deep is not None and self._deep_turn and not self.search_alone)
        # A two-speed fight's samples come from its deep turns only.
        keep = self.record and self._deep_turn and (
            first or self.decision_rate >= 1.0 or self.rng.random() < self.decision_rate)
        x = BOT.encode(bc, False) if keep or (extra and extra_input) else None
        if keep:
            self._rows.append(x)
            self._meta.append(self._state_meta(bc))
            self._turn_states.append(len(self._meta) - 1)
        self._extra = 1 if extra else 0
        return x

    def _take_values(self, values: np.ndarray, p_win: np.ndarray | None) -> float | None:
        """The values (and P(win)) for the rows prepare() returned go to the planner; -> the
        current state's P(win) when it was among the rows."""
        rec = self._rec
        p_now = None
        if self._extra:
            if self._first:
                rec.value_start = float(values[-1])
                rec.p_win_start = None if p_win is None else float(p_win[-1])
                self._first = False
            p_now = None if p_win is None else float(p_win[-1])
            values = values[:-1]
        if self._planned:
            self.planner.set_values(np.ascontiguousarray(values, np.float32))
        return p_now

    def search_job(self, values: np.ndarray, p_win: np.ndarray | None):
        """With deep "ziegler" or "rollouts": the values (and P(win)) for prepare()'s rows, before act(). ->
        the function that runs this decision's Ziegler search or tuning and rollouts (in any thread; the
        engine holds no GIL there), whose result goes to act(search=...), or None when the decision gets
        none. act() then takes the same values again and ignores them."""
        t0 = time.perf_counter()
        p_now = self._take_values(values, p_win)
        self._valued = (p_now,)
        if self._rollouts is not None:
            job = self._rollout_job(self._bc, p_now)
        else:
            job = self._ziegler_job(self._bc, p_now, self._rec.p_win_start)
        self._busy += time.perf_counter() - t0
        return job

    def act(self, values: np.ndarray, p_win: np.ndarray | None, search: ZieglerResult | None = None):
        """Values (and P(win)) for the rows prepare() returned; plays the chosen action. A decision
        that gets the deeper search values its second-turn leaves here first, or runs Ziegler's
        search here unless search_job() gave it out (search: its result)."""
        t0 = time.perf_counter()
        bc, rec = self._bc, self._rec
        if search is not None:  # searched elsewhere, in another thread: its time counts here
            self._busy += search.seconds
            self._cpu += search.cpu
        rolled = 0
        if isinstance(search, RollResult):  # the rollouts, played elsewhere: _deepen() finds their values
            self._take_rollouts(search)
            rolled, search = search.played, None
        if self._valued is not None:
            (p_now,), self._valued = self._valued, None
        else:
            p_now = self._take_values(values, p_win)
            if self._ziegler is not None:
                job = self._ziegler_job(bc, p_now, rec.p_win_start)
                search = job() if job is not None else None
                if search is not None:
                    self._cpu += search.cpu
        action = None
        if search is not None:
            if search.policy is not None:
                self._roll_policy = search.policy
            action, changed = self._ziegler_pick(search)
            if action is not None:
                if self._deepened_turn != bc.turn:
                    self._deepened_turn = bc.turn
                    rec.deep_turns += 1
                rec.deep_decisions += 1
                rec.ziegler_overrides += changed
        n = self._deepen(p_now, bc)
        if n is not None:
            ds = self.planner.deep_stats()
            if self._deepened_turn != bc.turn:
                self._deepened_turn = bc.turn
                rec.deep_turns += 1
            rec.deep_decisions += 1
            rec.deep_plans += ds["plans"]
            rec.deep_nodes += ds["nodes"]
            rec.deep_rows += n + rolled
        if action is None:
            if not self._planned:  # the search gave no move: the planner picks after all, its leaves valued now
                self._plan_now(bc)
            action, _, _ = self._pick()
        if action is None:
            raise RuntimeError("no legal battle action")
        rec.plans += 1  # a decision (the planner's statistics only where it planned)
        if self._planned:
            st = self.planner.stats()
            rec.nodes += st["nodes"]
            rec.leaves += st["leaves"]
            rec.max_nodes = max(rec.max_nodes, st["nodes"])
            rec.cut_by_budget += st["cut_by_budget"]
        kind = action.get_action_type()
        if kind == END_TURN and self.record and self._deep_turn:
            self._rows.append(BOT.encode(bc, True))
            meta = self._state_meta(bc, end=True)
            if self.search_targets and self.deep is not None:
                meta["search"] = self._end_target(rec)
                if self.mid_turn_targets and meta["search"] is not None:
                    for j in self._turn_states:
                        self._meta[j]["search"] = _carry_target(meta["search"], meta, self._meta[j])
            # A state after this one in the same turn (the card of Nilry's Codex) has no target.
            self._turn_states.clear()
            self._meta.append(meta)
            self._pending_next.append(len(self._meta) - 1)
        if kind == sts.ActionType.POTION:
            rec.potions_used.append(potion_id(bc.potion_slots[action.get_source_idx()]))
        if self._hook is not None:
            self._hook(bc, action)
        action.execute(bc)
        rec.n_actions += 1
        self._busy += time.perf_counter() - t0

    def finish(self) -> BattleRecord:
        bc, rec = self._bc, self._rec
        rec.won = bc.outcome == sts.BattleOutcome.PLAYER_VICTORY
        rec.hp_end = bc.player.curHp if rec.won else 0
        rec.turns = bc.turn
        for j in self._pending_next:
            self._meta[j]["hp_next"] = rec.hp_end
        if self.record and self._rows:
            rows, meta = self._rows, self._meta
            rec.states = len(rows)
            keep = range(len(rows))
            k = self._samples_to_keep(len(rows))
            if k and len(rows) > k:
                if self.search_targets and any(m.get("search") is not None for m in meta):
                    # States with targets from the deeper search first, the ends of turns before the
                    # states that took a target from them: they are what its turns cost.
                    order = self.rng.sample(range(len(rows)), len(rows))
                    order.sort(key=lambda i: 2 if meta[i].get("search") is None else 0 if meta[i]["end"] else 1)
                    keep = sorted(order[:k])
                else:
                    keep = sorted(self.rng.sample(range(len(rows)), k))
                rows, meta = [rows[i] for i in keep], [meta[i] for i in keep]
            rec.samples = self._samples(rows, meta, bc, rec, self.search_targets)
            rec.search_targets = sum(m.get("search") is not None for m in meta) if self.search_targets else 0
            if self.td_lambda is not None:
                rec.samples["_td"] = self._td_inputs(keep, meta)
        rec.duration_s = self._busy
        self._bc = None
        self.fight_weights = None
        return rec

    def play(self, bc, step_hook=None) -> BattleRecord:
        self.start(bc, step_hook)
        while True:
            x = self.prepare()
            if x is None:
                return self.finish()
            t0 = time.perf_counter()
            values = self.evaluator.evaluate(x)
            self._busy += time.perf_counter() - t0
            self.act(*values)

    def _samples_to_keep(self, n: int) -> int | None:
        """How many of a fight's n recorded states become samples (None: all of them)."""
        k = self.samples_per_fight
        if not k or not self.samples_share:
            return k
        x = max(k, min(self.samples_share * n, self.samples_max or n))
        return int(x) + (self.rng.random() < x - int(x))

    def _td_inputs(self, keep, meta) -> dict:
        """What fill_td needs besides the samples: the inputs and potions of the fight's end-of-turn
        states (all recorded, in order), and for each sample the first of them after it."""
        ends = [j for j, m in enumerate(self._meta) if m["end"]]
        return {"x": concat_inputs([self._rows[j] for j in ends]) if ends else None,
                "slots": potion_slots([self._meta[j]["potions"] for j in ends]),
                "own": potion_slots([m["potions"] for m in meta]),
                "next": np.searchsorted(np.array(ends, np.int64), np.asarray(keep, np.int64), side="right"),
                "lam": self.td_lambda}

    @staticmethod
    def _state_meta(bc, end: bool = False) -> dict:
        return {"hp": bc.player.curHp, "max_hp": bc.player.maxHp, "turn": bc.turn,
                "potions": list(bc.potion_slots), "hp_next": None, "end": end}

    @staticmethod
    def _samples(rows, meta, bc, rec: BattleRecord, search_weight: float = 0.0) -> dict:
        n = len(rows)
        out = concat_inputs(rows)
        final = list(bc.potion_slots)
        empty = sts.Potion.EMPTY_POTION_SLOT
        kept = np.full((n, LAYOUT["max_potions"]), -1, np.int8)
        for i, m in enumerate(meta):
            for s, p in enumerate(m["potions"][:LAYOUT["max_potions"]]):
                if p not in (empty, sts.Potion.INVALID):
                    kept[i, s] = 1 if s < len(final) and final[s] == p else 0
        out["dead"] = np.full(n, not rec.won)
        out["hp_frac"] = np.array([rec.hp_end / max(1, m["max_hp"]) for m in meta], np.float32)
        out["potions_kept"] = kept
        out["turns_left"] = np.array([max(0, rec.turns - m["turn"]) for m in meta], np.float32)
        out["next_hp"] = np.array([np.nan if m["hp_next"] is None else m["hp_next"] - m["hp"] for m in meta],
                                  np.float32)
        out["encoder_version"] = np.full(n, LAYOUT["version"], np.int8)  # the trainer reads older shards apart
        if search_weight:
            from stsbot.nn.battle_net import two_hot
            hp_t = two_hot(out["dead"], out["hp_frac"])
            pot_t = np.clip(kept, 0, 1).astype(np.float32)
            has = np.zeros(n, np.bool_)
            for i, m in enumerate(meta):
                if m.get("search") is not None:
                    hp_s, pot_s = m["search"]
                    hp_t[i] = (1.0 - search_weight) * hp_t[i] + search_weight * hp_s
                    pot_t[i] = (1.0 - search_weight) * pot_t[i] + search_weight * pot_s
                    has[i] = True
            out["hp_target"], out["potions_target"], out["has_target"] = hp_t, pot_t, has
        return out


def _won_bins(frac: float) -> np.ndarray:
    """Two-hot HP bins of a fight won with this fraction of max HP."""
    t = np.zeros(1 + HP_BINS)
    pos = min(1.0, max(0.0, frac)) * (HP_BINS - 1)
    lo = int(pos)
    hi = min(lo + 1, HP_BINS - 1)
    t[1 + lo] += 1.0 - (pos - lo)
    t[1 + hi] += pos - lo
    return t


def _carry_target(target: tuple, end: dict, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """The search's forecast for where a turn ended (end: that state's meta) as the target of a state
    recorded earlier in the turn (meta): HP bins in the state's own max HP, and a potion slot kept
    only while the turn's end still has the state's potion in it."""
    hp, pot = target
    gone = (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID)
    same = np.zeros(len(pot), np.float32)
    for s, p in enumerate(meta["potions"][:len(pot)]):
        same[s] = p not in gone and s < len(end["potions"]) and end["potions"][s] == p
    return (_rescale_bins(hp, end["max_hp"] / max(1, meta["max_hp"])).astype(np.float32),
            (pot * same).astype(np.float32))


def _rescale_bins(p: np.ndarray, ratio: float) -> np.ndarray:
    """HP bins of a state with another max HP (ratio: its max HP / ours), as our bins."""
    if abs(ratio - 1.0) < 1e-6:
        return p.astype(np.float64)
    out = np.zeros(1 + HP_BINS)
    out[0] = p[0]
    for j in range(HP_BINS):
        out += p[1 + j] * _won_bins(j / (HP_BINS - 1) * ratio)
    return out


def play_many(battles: list[NetBattle], evaluator, next_fight, on_done, on_error, stop=None) -> None:
    """Play fights on every NetBattle at once until next_fight() runs dry (or stop() is true).

    next_fight() -> (key, bc, keepalive) or None. keepalive is held while the fight runs (the
    GameContext the BattleContext points to). A fourth item, the deeper search's settings or None,
    turns it on or off for that fight (NetBattle.set_deep). on_done(key, record), on_error(key, exception).
    """
    active: list = [None] * len(battles)
    rows = BOT.EncodedRows()  # every fight's leaves of one step, for one network call
    dry = False
    while True:
        if stop is not None and stop():
            dry = True
        for i, b in enumerate(battles):
            if active[i] is None and not dry:
                nf = next_fight()
                if nf is None:
                    dry = True
                    continue
                key, bc, keep, *deep = nf
                if deep:
                    b.set_deep(deep[0])
                b.start(bc)
                active[i] = (key, keep)
        rows.clear()
        owners, counts = [], []
        for i, b in enumerate(battles):
            if active[i] is None:
                continue
            start = rows.n
            try:
                n = b.prepare_into(rows)
                if n is None:
                    on_done(active[i][0], b.finish())
                    active[i] = None
                    continue
            except Exception as e:  # one broken fight must not stop the others
                rows.truncate(start)
                on_error(active[i][0], e)
                active[i] = None
                continue
            owners.append(i)
            counts.append(n)
        if not owners:
            if dry and all(a is None for a in active):
                return
            continue
        t0 = time.perf_counter()
        values, p_win = evaluator.evaluate(rows.arrays())
        dt = time.perf_counter() - t0
        total = max(1, len(values))
        off = 0
        for i, n in zip(owners, counts):
            battles[i]._busy += dt * n / total
            try:
                battles[i].act(values[off:off + n], None if p_win is None else p_win[off:off + n])
            except Exception as e:
                on_error(active[i][0], e)
                active[i] = None
            off += n


def stack_samples(parts: list[dict]) -> dict:
    if any("_td" in p for p in parts):
        raise ValueError("samples without their TD(lambda) targets: fill_td first")
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


# ------------------------------------------------------------------------------- TD(lambda) targets
def potion_slots(slots: list) -> np.ndarray:
    """Potions of each state's slots as ints [n, max_potions]; -1 for an empty slot."""
    out = np.full((len(slots), LAYOUT["max_potions"]), -1, np.int32)
    empty = (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID)
    for i, s in enumerate(slots):
        for j, p in enumerate(s[:LAYOUT["max_potions"]]):
            if p not in empty:
                out[i, j] = int(p)
    return out


def td_targets(hp_end: np.ndarray, pot_end: np.ndarray, slots_end: np.ndarray, nxt: np.ndarray,
               own: np.ndarray, dead: np.ndarray, hp_frac: np.ndarray, kept: np.ndarray,
               lam: float) -> tuple[np.ndarray, np.ndarray]:
    """TD(lambda) targets of one fight's samples, lambda per turn (PLAN.md 5.2).

    The fight's end-of-turn states E_0..E_{m-1} come with the network's forecasts: hp_end [m, 22]
    and pot_end [m, 5], and their potions slots_end [m, 5]. A sample whose next end-of-turn state is
    E_j (nxt [n]; m: none) gets G = sum_k (1 - lam) lam^(k-j) f(E_k) + lam^(m-j) R, the forecasts
    after it plus the real result R (dead, hp_frac, kept, as without TD). That is the recursion
    G_j = (1 - lam) f(E_j) + lam G_{j+1}, with G_m = R. For a potion the forecast of E_k counts only
    while E_k has the sample's potion (own [n, 5]) in that slot; else it is gone: 0.
    -> (hp_target [n, 22], potions_target [n, 5]), float32."""
    from stsbot.nn.battle_net import two_hot
    m, n = len(hp_end), len(nxt)
    k = np.arange(m)
    gap = k[None, :] - nxt[:, None]                                   # [n, m]
    w = np.where(gap >= 0, (1.0 - lam) * lam ** np.maximum(gap, 0), 0.0).astype(np.float32)
    tail = (lam ** (m - nxt)).astype(np.float32)                      # weight of the real result
    hp = w @ hp_end.astype(np.float32) + tail[:, None] * two_hot(dead, hp_frac)
    same = (slots_end[None, :, :] == own[:, None, :]) & (own[:, None, :] >= 0)   # [n, m, 5]
    pot = np.einsum("nm,nms->ns", w, np.where(same, pot_end[None].astype(np.float32), 0.0))
    pot = pot + tail[:, None] * np.clip(kept, 0, 1).astype(np.float32)
    return hp.astype(np.float32), pot.astype(np.float32)


def fill_td(parts: list[dict | None], evaluator) -> None:
    """Swap each part's "_td" (NetBattle with td_lambda) for its TD(lambda) targets, hp_target and
    potions_target, with the end-of-turn states of all parts forecast in one network call. Without
    a forecast (the heuristic plays a part) the targets are the fights' own results."""
    from stsbot.nn.battle_net import HP_BINS
    slots_n = LAYOUT["max_potions"]
    todo = [p for p in parts if p is not None and "_td" in p]
    if not todo:
        return
    tds = [p.pop("_td") for p in todo]
    xs = [t["x"] for t in tds if t["x"] is not None]
    fc = None
    if xs and hasattr(evaluator, "forecast"):
        fc = evaluator.forecast(concat_inputs(xs) if len(xs) > 1 else xs[0])
    off = 0
    for p, t in zip(todo, tds):
        m = len(t["slots"])
        if fc is None:  # the result alone: as if no end-of-turn state came after any sample
            hp_end, pot_end = np.zeros((0, 1 + HP_BINS), np.float32), np.zeros((0, slots_n), np.float32)
            nxt, slots = np.zeros(len(p["dead"]), np.int64), t["slots"][:0]
        else:
            hp_end, pot_end, nxt, slots = fc[0][off:off + m], fc[1][off:off + m], t["next"], t["slots"]
        off += m
        hp, pot = td_targets(hp_end, pot_end, slots, nxt, t["own"], p["dead"], p["hp_frac"],
                             p["potions_kept"], t["lam"])
        p["hp_target"] = hp.astype(np.float16)
        p["potions_target"] = pot.astype(np.float16)

