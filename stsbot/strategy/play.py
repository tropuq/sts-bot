"""Full games played with both networks (PLAN.md 14.2), as generators.

play_game() yields requests for the networks and gets their answers back, so a worker can play
many games at once and value the states of all of them in one network call per kind:

    ("strategic", batch)         -> outcome distributions [n, classes] (stsbot.nn.strategic_net)
    ("hint", [(game, HP), ...])  -> the battle network's hint of those states (stsbot.strategy.hint)
    ("battle", rows, utility)    -> (values, P(win)) for the turn planner's rows, under that utility
    ("cpu", fn)                  -> fn() (a search that holds no GIL: Ziegler's, deep "ziegler"), run
                                    in another thread while the other games go on

Outside battle the planners of stsbot.strategy.options make the decisions; with heuristic_share
the engine's C++ heuristic makes that share of them instead (the fading teacher of PLAN.md 14.2), and
with ziegler Ziegler's heart1 network makes all of them (stsbot.strategy.ziegler, a reference).
With search, decisions of the searched kinds take the option with the best value from rollouts with a
fight model instead (stsbot.strategy.search, evaluation only). With builder, decisions of its kinds
(card rewards, say) take the option whose deck the battle network judges best, when it beats the
network's choice clearly (stsbot.strategy.deckjudge, evaluation only). With deck_net the learned deck builder's
network makes the decisions of deck_net_kinds (stsbot.strategy.deck_net, evaluation only), beside Ziegler's network
or, without ziegler, ours.
With fights "model" fights are not played: each one's end is drawn from the battle network's
forecast at its start (stsbot.strategy.search's fight model: the HP bins, a loss included, and each
potion kept with its P(still there)), so a game costs a fraction of a played one (PLAN.md 14.2,
"Luka w aktach 1–2", step C). With mcts every fight is played by Ziegler's search alone, without a network, on
fair copies of the fight (mcts simulations per action; the reference of PLAN.md 14.2, "Pełne gry z siecią
budowniczego"). Otherwise in battle a NetBattle plays with the battle network. Its currency is either the fixed one (53 for
a win, 1 per HP, 11 per potion) or, with currency "strategic", a locally linear one from the
strategic network (PLAN.md 5.4): the value of the state after the fight at a few HP levels and
without each potion, turned into a price of winning and of a potion in HP.

The game records states for the strategic network's training: the state after each decision, and
the states at the start and at the end of each won fight, each with the distribution the network
gave it while playing. At the end td_targets() turns them into TD(lambda) targets. Fights also give
the battle network's samples (NetBattle with record=True), and a RunRecorder keeps the rows for the
dashboard.

A game of the state bank (stsbot.strategy.bank, PLAN.md 6.2) starts from a given state instead of
Neow, an honest copy of a snapshot, and is otherwise the same: its targets only look ahead, so a
start in the middle of a run changes nothing in them. on_phase(phase, gc) hears of every later
phase point the game passes (the bank keeps snapshots of them).

A training game may play with weaker enemies (alpha below 1, PLAN.md 6.3). Both networks see alpha
on their input: the run state's "alpha" scalar and the battle encoder's alpha.

A branch game (stsbot.strategy.branch) starts from its side's honest copy, right after its option,
and plays on to the end like any game, but it never branches and keeps no snapshots (on_branch and
on_phase are ignored), and its exploration draws come from the branch's policy seed. An ordinary
game tells on_branch(gc, decision) of each decision before playing it (the worker branches some).
"""
from __future__ import annotations

import random
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import slaythespire as sts

from stsbot.battle import endless, ziegler_search
from stsbot.game import potion_id
from stsbot.nn.battle_net import Utility
from stsbot.recorder import RunRecorder
from stsbot.strategy.bank import phase_point
from stsbot.strategy.boundary import boundary as boundary_of
from stsbot.strategy.builder import BOSS_FLOOR as _BOSS_FLOOR
from stsbot.strategy.deck_net import policy as deck_policy
from stsbot.strategy.deckjudge import DeckJudge
from stsbot.strategy.deckjudge import pick as judge_pick
from stsbot.strategy.encode import N_CLASSES, encode, stack
from stsbot.strategy.options import (Planner, elite_nodes, evaluate_states, key_rule, map_entering, mix,
                                     outcome_class, rule_action, shop_potion, early_ruby, bandits_rule, portal_rule,
                                     mushrooms_rule, sphere_rule, bloom_rule)
from stsbot.strategy.search import Searcher, choose, draw_hp, leave_fight
from stsbot.strategy.ziegler import decision_kind, free_reward
from stsbot.strategy.ziegler import policy as ziegler_policy

SCREEN = sts.ScreenState
CSS = sts.CardSelectScreenType


@dataclass
class _Option:
    actions: list


def rest_rule(gc, actions, s: dict):
    """The campfire rule of games without Ziegler's network (PLAN.md 14.2, "Ścieżka w małej grze: wdrożenie"): rest
    when HP is below s["hp"] of max HP (s["boss_hp"] at the last campfire row before a boss, and in act 4), otherwise
    smith; None when that option is not on the screen, so the usual decision makes it."""
    if gc.screen_state != SCREEN.REST_ROOM:
        return None
    from stsbot.strategy.options import REST, SMITH
    before_boss = gc.act >= 4 or gc.cur_map_node_y == 14
    want = REST if gc.cur_hp < (s["boss_hp"] if before_boss else s["hp"]) * gc.max_hp else SMITH
    return next((a for a in actions if a.idx1 == want), None)


def judged_edit(gc, actions, kinds) -> bool:
    """Beside Ziegler's network: is this a choice of the card to upgrade (kinds with "upgrade" or "card_select")
    or to remove (with "card_select") that the deck judge decides?"""
    if decision_kind(gc, actions) != "card_select":
        return False
    t = gc.screen_state_info.select_screen_type
    return (t == CSS.UPGRADE and ("upgrade" in kinds or "card_select" in kinds)) or (t == CSS.REMOVE and "card_select" in kinds)
RAT = sts.RewardsActionType
UNDECIDED = sts.GameOutcome.UNDECIDED
STABLE = {SCREEN.MAP_SCREEN, SCREEN.BATTLE, SCREEN.BOSS_RELIC_REWARDS, SCREEN.SHOP_ROOM, SCREEN.REST_ROOM,
          SCREEN.TREASURE_ROOM}
MAX_DECISIONS = 5000
MAX_ACTIONS = 4000  # in one fight played by the search: no end in sight is a loss, as in the battle camp
KIND_DECISION, KIND_PRE_FIGHT, KIND_POST_FIGHT = 0, 1, 2
DISCARD_POTION = 0xC0000000  # GameAction bits of discarding the potion in slot (bits & 7)
# fights="judge": the share of the potions held that MCTS 1000 used in the fights it won, per act and room, of real full
# games (2026-11-12: mix-heart1-mcts1000 and mix-rp1-55296-all-mcts1000 pooled; heart1's and our deck network's
# games differ by a few points only, so the search's own habit, not the deck)
JUDGE_POTION_USE = {(1, "hallway"): 0.18, (1, "elite"): 0.56, (1, "boss"): 0.75, (2, "hallway"): 0.22, (2, "elite"): 0.46,
                    (2, "boss"): 0.68, (3, "hallway"): 0.23, (3, "elite"): 0.41, (3, "boss"): 0.58, (4, "elite"): 0.64,
                    (4, "boss"): 0.62}


@dataclass
class GameConfig:
    ascension: int = 20
    ascension_flags: int | None = None  # the modifiers, bit k-1 for level k's (None: 1..ascension)
    temperature: float = 0.0        # exploration over option values, in reward units (0: the best one)
    card_temperature: float | None = None  # the same on a reward screen with cards (None: temperature)
    path_temperature: float | None = None  # the same on the map (None: temperature)
    heuristic_share: float = 0.0    # share of decisions the engine's heuristic makes (beta)
    td_lambda: float = 0.9
    samples: int = 4                # honest copies of a random option
    depth: int = 2                  # choices inside an option expanded
    shop_sets: int = 300
    shop_items: int = 3
    currency: str = "fixed"         # "fixed" (v1) or "strategic" (PLAN.md 5.4, version 1)
    act3_no_heal: bool = False      # opt into first-boss HP correction on older engines
    potions_if_won: bool = False    # potions kept count only as far as the fight is won (battle_net.Utility)
    deep_kinds: tuple = ()          # kinds of fights ("4-boss", "3-elite", ...) with the deeper search
    deep: dict | None = None        # its settings (stsbot.battle.DEEP_DEFAULTS changed)
    deep_share: float = 1.0         # share of those fights that get it, picked by deep_pick (no RNG draws)
    deep_by_kind: dict = field(default_factory=dict)  # kind -> its own settings (None: plain), over the two above
    cost_fights: dict | None = None  # a fight with a thief or Writhing Mass (COST_MONSTERS), unless deep_by_kind names its
                                     # kind: these settings (tm; the user's decision of 2026-11-25 21:20), so the gold a
                                     # fled thief takes and the Parasite count at its search's strength (None: as its kind)
    danger_fights: dict | None = None  # a hallway fight that starts below danger_hp's share of max HP for its act, unless
                                       # deep_by_kind names its kind: these settings (tm), where a hallway can end the run
                                       # (Q2, PLAN.md 14.2 part 10; the HP is in sight, so it stays fair; None: as its kind)
    danger_hp: dict = field(default_factory=dict)  # act -> the HP share under which a hallway is a danger fight
    hint: bool = False              # the battle network's hint on the strategic network's input
    ziegler: str | None = None      # Ziegler's heart1 checkpoint makes the decisions outside battle (strategy.ziegler)
    ziegler_device: str = "cpu"
    ziegler_decisions: tuple = ()   # with ziegler: only these kinds of decisions (strategy.ziegler.KINDS; empty: all)
    ziegler_acts: tuple = ()        # with ziegler_decisions: only in these acts (empty: all)
    search: dict | None = None      # rollouts with a fight model in some kinds of decisions (strategy.search)
    fights: str = "played"          # "model": fights drawn from the battle network's forecast, not played; "judge": from
                                    # Game.fight_judge's (stsbot.strategy.judge), N2 step e's gate (Game._judge_fight);
                                    # "judge_win": the same with every fight won (S3 arm D)
    judge_hp: str = "dist"          # with fights "judge"/"judge_win": "dist" draws the HP after a won fight from the
                                    # judge's HP head (stsbot.strategy.judge hp_bins) when it has one, "mean" always
                                    # ends at its E[share kept] / P(win) (a judge without the head always plays that)
    judge_play: tuple = ()          # with fights "judge": these kinds of fight (fight_kind's "4-elite") are played by
                                    # the fight bot instead of drawn (the small game has no act 4 elite, so the judge
                                    # gives it 0.99 where our networks win 84%); "judge_win" draws every fight still
    win_play: tuple = ()            # with fights "judge_win": these kinds of fight are played by the fight bot, and a
                                    # lost one ends the game (real playouts of chosen fights in games that reach them
                                    # all: the boundary judges' calibration, scripts/boundary_states.py --play)
    builder: dict | None = None     # deck decisions by the battle network's judgement of the deck (strategy.deckjudge)
    mcts: int = 0                   # simulations per action of Ziegler's search playing every fight (0: the battle network)
    mcts_weights: dict = field(default_factory=dict)  # that search's end-state weights over Ziegler's (sts.EvalWeights
                                                      # fields, e.g. the Smoke Bomb escape penalties)
    deck_net: str | None = None     # the deck builder's network decides deck_net_kinds (strategy.deck_net), beside Ziegler's or our network
    deck_net_kinds: tuple = ("cards",)
    deck_net_acts: tuple = ()       # with deck_net: only in these acts, Ziegler's network in the others (empty: all)
    deck_net_no_skip: tuple = ()    # with deck_net: in these acts it takes a card of every card reward
    deck_net_shop_first: tuple = () # with deck_net at shops: what Ziegler's network buys first, of "potion", "relic"
    deck_net_horizon: tuple = ()    # with deck_net: (act, last act) pairs: in that act it weighs the fights up to that act's boss
    deck_net_horizon_kinds: tuple = ()  # with deck_net_horizon: only these kinds of decision, "path" among them (empty: the deck's kinds, not the path)
    deck_net_fair_rest: float | None = None  # with deck_net at campfires: DeckPolicy.fair_rest with this share (None: as the network says)
    deck_net_relic_skip: bool = True  # with deck_net: whether it may skip a boss relic
    deck_net_replan: bool = False   # with deck_net: the path picked anew at every node, though its world binds it to the act's plan
    deck_net_judge_route: str = ""  # with deck_net: path decisions by the fight judge at this path (stsbot.strategy.judge_route)
    deck_net_elite_veto: str = ""   # with deck_net: a fight judge whose P(win) drops an elite child below deck_net_elite_veto_p
    deck_net_elite_veto_p: float = 0.7
    deck_net_judge_route_mode: str = "full"  # full: the judge alone (version 1); near: this act's fights from it inside the network's value
    deck_net_node_samples: bool = False  # with deck_net, learning games: a sample of the plan's rest at every node (DeckPolicy.decide_path)
    deck_net_random_paths: float = 0.0   # with deck_net, learning games: that share of the acts' plans drawn uniformly
    last_keys: bool = False         # with ziegler: the keys at their sure or last chance by rule (options.key_rule), as in learning
    deck_net_device: str = "cpu"
    deck_net_eps: float = 0.0       # with deck_net: uniform options that often (stsbot.train.real_builder)
    deck_net_explore: float = 0.0   # with deck_net: that share of campfires, boss relics and shops explores by kind (deck_net.explore_kind)
    deck_net_temperature: float = 0.0  # with deck_net, learning games: options drawn by softmax(log value / this) instead of eps (deck_net.soft_pick)
    deck_net_record: int = 0        # with deck_net: this many decisions a game keep all their options (deck_net.note_options, res.deck_options)
    deck_net_ppo: int = 0           # with deck_net's policy head: this many decisions a game keep PPO's record (DeckPolicy.ppo_note, res.ppo_options)
    game_rng: bool = False          # reseed the bot's own generators (Game.rng, the engine heuristic's, NetBattle's) from each game's
                                    # seed at its start, so a game plays the same whichever slot plays it and whatever that slot
                                    # played before (off: they run on from the slot's earlier games; PLAN.md 14.2, "Gry
                                    # zależne od wcześniejszych gier workera")
    rest_rule: dict | None = None   # at campfires: rest below hp (boss_hp at the last row before a boss, and in act 4), else smith
    gust: dict | None = None        # a game's taste without networks (stsbot.strategy.gust; ranges of its settings): learning from the
                                    # end's wide generator; it decides card rewards, boss relics, the map and campfires before the heuristic
    student: dict | None = None     # learning from the end's stage student (stsbot.strategy.student: tau, acts, salt) decides
                                    # the card rewards of its acts with Game.student's network, before the taste and the heuristic
    tables: tuple = ("runs", "rooms", "battles", "decisions", "offers", "steps")
    detail: bool = False            # every in-battle action into the steps table
    detail_every: int = 0           # the same for the games whose seed divides by this (the dashboard replays their fights)


@dataclass
class GameResult:
    seed: int
    start: str = ""                                     # the bank's phase point it started from ("": Neow)
    start_floor: int = 0
    branch: int = -1                                    # a branch game's side (-1: an ordinary game)
    outcome: str = ""
    final_class: int = 0
    floor: int = 0
    act: int = 0
    won: bool = False
    error: str | None = None
    rows: dict = field(default_factory=dict)            # recorder tables
    samples: dict | None = None                         # strategic samples with targets
    battle_samples: list = field(default_factory=list)  # NetBattle samples (camp format)
    fights: list = field(default_factory=list)          # (kind, won, hp lost, compute seconds, deep decisions, floor,
                                                        #  bot, P(win) and value at the start, HP and max HP at the start)
    decisions: dict = field(default_factory=dict)       # count per policy
    map_fights: dict = field(default_factory=dict)      # fights below each act's boss so far {act: n} (real_builder's targets)
    judge_fights: list = field(default_factory=list)    # [act, floor, judge.Rows] at each fight's start with Game.fight_judge (real_builder --fight-judge)
    fight_log: list = field(default_factory=list)       # with Game.log_fights each fight's start as a judge's spec, "_n": its place in fights (real_builder --log-fights)
    deck_inputs: list = field(default_factory=list)     # the deck builder's network's input per decision of its
    deck_options: list = field(default_factory=list)    # with deck_net_record: those decisions' options (deck_net.note_options)
    ppo_options: list = field(default_factory=list)     # with deck_net_ppo: those decisions' PPO records (DeckPolicy.ppo_note)
    seconds: float = 0.0
    stopped: str = ""                                   # the boundary Game.play's stop_at ended the game at (stsbot.strategy.boundary)
    stop_gc: object = None                              # that game, live: take honest copies of it, never gc.copy()
    student: list = field(default_factory=list)         # GameConfig.student's decisions: [floor, state, worths, taken]
    points: dict = field(default_factory=dict)          # with Game.value_policy: act 4's states on entering the shop, the
                                                        #  elite and the Heart (stsbot.strategy.value_policy); with the
                                                        #  act 3 policy also "act3": a state per act 3 node entered
                                                        #  (stsbot.strategy.act3_policy)


class FightEvaluator:
    """The battle network under one fight's utility, for the deeper search's second-turn leaves
    (NetBattle calls its evaluator itself for those)."""

    def __init__(self, shared):
        self.shared = shared   # .evaluate_battle(x, utility) -> (values, p_win)
        self.utility = Utility()

    def evaluate(self, x):
        return self.shared.evaluate_battle(x, self.utility)

    def forecast(self, x):
        return self.shared.forecast(x)

    def __call__(self, x):
        return self.evaluate(x)[0]


def _value_covers(policy, gc) -> bool:
    """Whether a value policy decides on this screen's act: its covers(gc) (stsbot.strategy.act3_policy), else act 4
    (stsbot.strategy.value_policy.ValuePolicy)."""
    cov = getattr(policy, "covers", None)
    return cov(gc) if cov is not None else int(gc.act) == 4


# Monsters whose fights cost more than HP and potions: a thief that flees keeps the gold it took, and Writhing Mass's
# implant adds a Parasite to the deck (Ziegler's search prices both, sts.EvalWeights gold_weight, parasite_penalty).
COST_MONSTERS = frozenset((sts.MonsterId.LOOTER, sts.MonsterId.MUGGER, sts.MonsterId.WRITHING_MASS))


def cost_fight(bc) -> bool:
    """Whether the fight has a monster of COST_MONSTERS (GameConfig.cost_fights)."""
    return any(bc.monsters[i].id in COST_MONSTERS for i in range(len(bc.monsters)))


def danger_fight(cfg, gc, kind: str) -> bool:
    """Whether a hallway fight starts below its act's HP threshold (GameConfig.danger_fights)."""
    return (cfg.danger_fights is not None and kind.endswith("-hallway")
            and gc.cur_hp < cfg.danger_hp.get(int(gc.act), 0.0) * gc.max_hp)


def parse_danger(spec: str) -> tuple[str, dict]:
    """A danger_fights spec, "tm@0.5" (every act) or "tm@2=0.5,3=0.6" (per act), as (strategy name, {act: share})."""
    name, _, hp = spec.partition("@")
    if not name or not hp:
        raise ValueError(f"danger fights {spec!r}: want strategy@share or strategy@act=share,...")
    if "=" not in hp:
        return name, {a: float(hp) for a in (1, 2, 3, 4)}
    return name, {int(a): float(v) for a, v in (x.split("=") for x in hp.split(","))}


def fight_kind(gc) -> str:
    room = gc.cur_room
    kind = {sts.Room.BOSS: "boss", sts.Room.ELITE: "elite", sts.Room.MONSTER: "hallway"}.get(room, "event")
    return f"{gc.act}-{kind}"


def potion_factor(price, act: int, kind: str):
    """The factor of tm's potion price in a fight of this act and kind (fight_kind), or None: price is
    real_builder.parse_potion_price's (factor, acts) or ((factor, acts or kinds), ...), the first naming the fight wins."""
    if price is None:
        return None
    specs = [price] if isinstance(price[0], (int, float)) else price
    return next((f for f, keys in specs if act in keys or kind in keys), None)


def deep_pick(seed: int, floor: int, share: float) -> bool:
    """Whether the fight on this floor of a game with this seed gets the deeper search, for a share
    of such fights: a hash of the two, so the game's own random draws stay as they were."""
    if share >= 1.0:
        return True
    return zlib.crc32(f"{seed}:{floor}".encode()) / 2.0 ** 32 < share


def td_targets(dists: np.ndarray, final_class: int, lam: float) -> np.ndarray:
    """TD(lambda) targets of a game's recorded states: G_t = (1 - lam) p_{t+1} + lam G_{t+1}, and the
    real end after the last one (p: the network's distribution of each state while playing)."""
    n = len(dists)
    end = np.zeros(N_CLASSES, np.float32)
    end[final_class] = 1.0
    out = np.zeros((n, N_CLASSES), np.float32)
    g, p_next = end, end
    for t in range(n - 1, -1, -1):
        g = (1.0 - lam) * p_next + lam * g
        out[t] = g
        p_next = dists[t]
    return out


def card_reward(gc, actions) -> bool:
    """A reward screen where a card can be taken (the cards and skipping them are among the options)."""
    return gc.screen_state == SCREEN.REWARDS and any(
        a.rewards_action_type == sts.RewardsActionType.CARD for a in actions)


def softmax_pick(values: np.ndarray, temperature: float, rng: random.Random) -> tuple[int, float]:
    if temperature <= 0 or len(values) == 1:
        i = int(np.argmax(values))
        return i, 1.0
    z = (values - values.max()) / temperature
    p = np.exp(z)
    p /= p.sum()
    i = int(np.searchsorted(np.cumsum(p), rng.random() * 0.999999))
    return i, float(p[i])


# ------------------------------------------------------------------------------------- the currency
def first_act3_boss(gc) -> bool:
    """First A20 act-3 boss, where the network's generic boss-heal valuation needs to be undone."""
    return (gc.act == 3 and gc.asc(20) and gc.cur_room == sts.Room.BOSS and gc.encounter == gc.boss
            and not any(r.id == sts.RelicId.MARK_OF_THE_BLOOM for r in gc.relics))


def no_heal_prices(u: Utility, max_hp: int) -> Utility:
    """Prices under which the healed utility of a boss fight gives u's plain one: with an HP price 4h
    and a win price w - 3 h max_hp, (w - 3 h M) P(win) + 4h (0.25 E[HP] + 0.75 M P(win)) = w P(win) +
    h E[HP]. Exact while the max HP stays M; the planner's rounded heal adds up to 2 units."""
    return Utility(win_value=u.win_value - 3.0 * u.hp_value * max_hp, hp_value=4.0 * u.hp_value,
                   potion_value=u.potion_value, potions_if_won=u.potions_if_won)


def currency_states(gc, heal: bool = True) -> tuple[list, dict]:
    """States after the coming fight for the locally linear currency (PLAN.md 5.4): a few HP levels
    (healed after an act boss, as the planner counts it; heal=False: not healed) with every potion
    kept, and the current HP without each potion."""
    m = max(1, gc.max_hp)
    boss_heal = (heal and gc.cur_room == sts.Room.BOSS and gc.asc(5)
                 and not any(r.id == sts.RelicId.MARK_OF_THE_BLOOM for r in gc.relics))

    def healed(h):
        return min(m, h + round(0.75 * (m - h))) if boss_heal else h

    raw = sorted({1, round(0.25 * m), round(0.5 * m), round(0.75 * m), m})
    hps = [healed(h) for h in raw]
    states = [encode(gc, post_fight=True, hp=h) for h in hps]
    slots = list(gc.potion_slots)
    occupied = [i for i, p in enumerate(slots) if p not in (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID)]
    now = healed(gc.cur_hp)
    states.append(encode(gc, post_fight=True, hp=now))
    for i in occupied:
        less = list(slots)
        less[i] = sts.Potion.EMPTY_POTION_SLOT
        states.append(encode(gc, post_fight=True, hp=now, potions=less))
    return states, {"hps": hps, "potions": len(occupied), "dead": outcome_class_now(gc)}


def outcome_class_now(gc) -> int:
    from stsbot.strategy.encode import N_FLOORS
    return min(gc.floor_num, N_FLOORS - 1)


def fit_currency(values: np.ndarray, meta: dict, dead_value: float) -> Utility:
    """values: the reward of currency_states()'s states. -> the fight's utility in HP units."""
    k = len(meta["hps"])
    hps = np.array(meta["hps"], np.float64)
    v = values[:k].astype(np.float64)
    if np.ptp(hps) > 0:
        b, a = np.polyfit(hps, v, 1)
    else:
        b, a = 0.0, float(v.mean())
    b = max(float(b), 1e-5)
    win = float(np.clip((a - dead_value) / b, 0.0, 2000.0))
    potion = 0.0
    if meta["potions"]:
        full = values[k]
        drops = np.maximum(0.0, full - values[k + 1:k + 1 + meta["potions"]])
        potion = float(np.clip(drops.mean() / b, 0.0, 200.0))
    return Utility(win_value=win, hp_value=1.0, potion_value=potion)


# ------------------------------------------------------------------------------------- one game
class Game:
    """One concurrent game slot of a worker: its NetBattle (planner buffers) and planner stay."""

    fight_judge = None  # a fight judge (stsbot.strategy.judge): each fight's start goes to res.judge_fights for it
    student = None  # the stage student's network (stsbot.strategy.student, with GameConfig.student)
    log_fights = False  # each fight's start goes to res.fight_log as a judge's spec (real_builder --log-fights, S2)
    fight_prices = False  # with log_fights: each fight's post-fight values by the value policy's networks (CR0, stsbot.strategy.fight_prices)
    price_weights = ()  # CR1: these parts of the networks' prices set each fight's tm weights (fight_prices.tm_weights; real_builder --price-weights)
    potion_price = None  # tm's potion_weight times a factor in some fights (real_builder --potion-price, parse_potion_price)

    def __init__(self, cfg: GameConfig, battle, fight_eval: FightEvaluator, reward: np.ndarray, seed: int = 0):
        self.cfg = cfg
        self.battle = battle            # NetBattle with fight_eval as its evaluator
        self.fight_eval = fight_eval
        self.reward = reward
        self.planner = Planner(reward, samples=cfg.samples, depth=cfg.depth, max_shop_sets=cfg.shop_sets,
                               shop_items=cfg.shop_items, hint=cfg.hint)
        self.searcher = Searcher(cfg.search, reward, cfg.hint) if cfg.search else None
        self.judge = DeckJudge(cfg.builder) if cfg.builder else None
        self.deck_net = deck_policy(cfg.deck_net, cfg.deck_net_device) if cfg.deck_net else None
        self.path_net = None  # a second network of deck_net's world for the path decisions (real_builder --path-weights)
        self.shop_first = tuple(getattr(RAT, k.upper()) for k in cfg.deck_net_shop_first)
        self.rng = random.Random(seed)
        self.cpp = sts.Agent()
        self.cpp.verbosity_level = 0
        self.value_policy = None  # decisions by learnt values, before any rule: act 4's (stsbot.strategy.value_policy),
        # act 3's (stsbot.strategy.act3_policy) or both (act3_policy.Chain)
        self.human = None  # a person's decisions read from his run file, before anything else
        # (stsbot.strategy.human_replay.HumanReplay; real_builder --human); a screen his file does not fit goes on below

    def play(self, seed: int, run_id: str, info: dict, start=None, on_phase=None, alpha: float = 1.0,
             branch=None, on_branch=None, tables=None, elite_bonus: float = 0.0, on_boundary=None, stop_at=None):
        """Generator: one game to the end of the run (see the module docstring), from Neow or, for a
        game of the state bank, from start (an honest copy of a snapshot); for a branch game (branch:
        a stsbot.strategy.branch.Branch) start is its side's honest copy. alpha: the enemy strength
        of its fights (PLAN.md 6.3), also on a start from a snapshot or a branch. tables: the recorder
        tables this game fills and returns (default: the config's). elite_bonus: added to the value of
        map options that enter an elite node when the network picks (games.elite_bonus, training only).
        on_boundary(name, gc): called at each boundary of stsbot.strategy.boundary the game passes (learning from
        the end); stop_at: a set of such names, and the game ends at the first of them it reaches past its start
        (GameResult.stopped and stop_gc; no samples from a stopped game). Returns a GameResult."""
        t0 = time.perf_counter()
        cfg = self.cfg
        if self.value_policy is not None and hasattr(self.value_policy, "reset"):
            self.value_policy.reset()
        gc = start if start is not None else sts.GameContext(sts.CharacterClass.IRONCLAD, seed, cfg.ascension,
                                                             ascension_flags=cfg.ascension_flags)
        gc.enemy_strength = alpha
        tables = cfg.tables if tables is None else tables
        rec = RunRecorder(run_id, info, detail=cfg.detail or bool(cfg.detail_every and seed % cfg.detail_every == 0),
                          tables=tables)
        res = GameResult(seed, start_floor=gc.floor_num)
        seen = set()
        if start is not None:
            res.start = phase_point(gc) or "other"
            seen.add(res.start)
        xs, ps, kinds = [], [], []
        # "act<A>-floor<F>" in stop_at (A in 1..3): the map screen of act A after floor F's room, before the next node
        # is chosen; "act4-elite" / "act4-heart": act 4 map screen right after shop (y=1) or after elite (y=2)
        _act_base = {1: 1, 2: 18, 3: 35}
        mid_stop = {}
        for _s in (stop_at or ()):
            _s = str(_s)
            for _a in (1, 2, 3):
                _pfx = f"act{_a}-floor"
                if _s.startswith(_pfx):
                    mid_stop[(_a, int(_s[len(_pfx):]))] = _s
        act4_stop = {s for s in (stop_at or ()) if s in ("act4-elite", "act4-heart")}
        seen_b = set()  # the boundaries passed (stsbot.strategy.boundary), the start's among them
        if start is not None and boundary_of(gc) is not None:
            seen_b.add(boundary_of(gc))
        gust = None
        if cfg.gust is not None:  # the wide generator's taste of this game, from its seed alone
            from stsbot.strategy import gust as gust_mod
            gust = gust_mod.draw(cfg.gust, seed)
        stud = None
        if cfg.student is not None and self.student is not None:  # learning from the end's stage student
            from stsbot.strategy import student as student_mod
            stud = student_mod.draw(cfg.student, seed)

        def keep(x, p, kind):
            xs.append(x)
            ps.append(np.asarray(p, np.float32))
            kinds.append(kind)

        if branch is not None:  # branches never branch nor keep snapshots; one policy seed for all sides
            on_phase = on_branch = None
            res.start, res.branch = "branch", branch.side
            self.rng.seed(branch.policy_seed)
            self.battle.rng.seed(mix(branch.policy_seed, 1))
            if branch.first is not None:
                keep(branch.first[0], branch.first[1], KIND_DECISION)
        elif cfg.game_rng:  # the bot's own random choices (the heuristic's at events, eps, ...) from this game's seed alone
            self.rng.seed(mix(seed, 0x6A3E))
            self.cpp.seed(mix(seed, 0x6A3F) & 0x7FFFFFFF)
            if getattr(self.battle, "rng", None) is not None:
                self.battle.rng.seed(mix(seed, 0x6A40))

        def run(actions, meta):
            for a in actions:
                if gc.outcome != UNDECIDED:
                    return
                rec.decision(gc, sts.GameAction.getAllActionsInState(gc), a, meta)
                a.execute(gc)
                rec.decision_done(gc)
                meta = {"policy": meta.get("policy")}

        decisions = 0
        map_ctx = {"fights": {}, "plan": None}  # a map-world deck network's context (DeckPolicy.use)
        res.map_fights = map_ctx["fights"]
        if cfg.deck_net_record:  # its own random numbers: the game is the same with or without the record
            map_ctx["record"] = {"k": cfg.deck_net_record, "n": 0, "items": res.deck_options,
                                 "rng": random.Random(mix(seed, 0x0D0E))}
        if cfg.deck_net_ppo:  # likewise PPO's record (S8)
            map_ctx["ppo"] = {"k": cfg.deck_net_ppo, "n": 0, "items": res.ppo_options, "rng": random.Random(mix(seed, 0x0D0F))}
        ziegler_last = False  # the last decision was Ziegler's network's (ziegler_decisions)
        try:
            while gc.outcome == UNDECIDED:
                rec.observe(gc)
                if self.value_policy is not None and hasattr(self.value_policy, "observe"):
                    self.value_policy.observe(gc, res)  # act 3's points (stsbot.strategy.act3_policy)
                if on_phase is not None:
                    phase = phase_point(gc)
                    if phase is not None and phase not in seen:
                        seen.add(phase)
                        on_phase(phase, gc)
                if on_boundary is not None or stop_at is not None:
                    b = boundary_of(gc)
                    if b is not None and b not in seen_b:
                        seen_b.add(b)
                        if on_boundary is not None:
                            on_boundary(b, gc)
                        if stop_at is not None and b in stop_at:
                            res.stopped, res.stop_gc = b, gc
                            break
                if (stop_at is not None and "act3-boss2" in stop_at
                        and gc.screen_state == SCREEN.BATTLE and int(gc.act) == 3
                        and gc.cur_room == sts.Room.BOSS and int(gc.floor_num) >= 51):
                    res.stopped, res.stop_gc = "act3-boss2", gc
                    break
                if (mid_stop and gc.screen_state == SCREEN.MAP_SCREEN
                        and (int(gc.act), int(gc.floor_num)) in mid_stop
                        and int(gc.cur_map_node_y) == int(gc.floor_num) - _act_base[int(gc.act)]
                        and int(gc.floor_num) > res.start_floor - (start is None)):
                    res.stopped, res.stop_gc = mid_stop[(int(gc.act), int(gc.floor_num))], gc
                    break
                if (act4_stop and gc.screen_state == SCREEN.MAP_SCREEN and int(gc.act) == 4
                        and int(gc.floor_num) > res.start_floor - (start is None)):
                    if "act4-elite" in act4_stop and int(gc.cur_map_node_y) == 1:
                        res.stopped, res.stop_gc = "act4-elite", gc
                        break
                    if "act4-heart" in act4_stop and int(gc.cur_map_node_y) == 2:
                        res.stopped, res.stop_gc = "act4-heart", gc
                        break
                if gc.screen_state == SCREEN.BATTLE:
                    if gc.floor_num < _BOSS_FLOOR.get(gc.act, 99):
                        map_ctx["fights"][gc.act] = map_ctx["fights"].get(gc.act, 0) + 1
                    if self.human is not None:
                        self.human.before_fight(gc)  # a fight before --human-start: at full HP
                    yield from self._fight(gc, rec, res, keep)
                    if self.human is not None:
                        self.human.after_fight(gc)  # ... and then his HP, gold and potions after that floor
                    continue
                decisions += 1
                if decisions > MAX_DECISIONS:
                    raise RuntimeError("decision limit")
                actions = sts.GameAction.getAllActionsInState(gc)
                if not actions:
                    raise RuntimeError(f"no actions on {gc.screen_state}")
                if self.human is not None:
                    a = self.human.decide(gc, actions)
                    if a is not None:
                        run([a], {"policy": "human"})
                        res.decisions["human"] = res.decisions.get("human", 0) + 1
                        continue
                if self.value_policy is not None and _value_covers(self.value_policy, gc):  # no rule or heuristic before
                    a = self.value_policy.decide(gc, actions, self.rng, res)  # the learnt values (acts 3 and 4)
                    if a is not None:
                        run([a], {"policy": "value"})
                        res.decisions["value"] = res.decisions.get("value", 0) + 1
                        continue
                    if len(actions) > 1:
                        res.decisions["value_miss"] = res.decisions.get("value_miss", 0) + 1
                if cfg.ziegler and not cfg.ziegler_decisions:
                    a = free_reward(gc, actions)
                    if a is None and cfg.last_keys:
                        a = key_rule(gc, actions)
                    meta = {"policy": "rule"}
                    if a is None:
                        zp = ziegler_policy(cfg.ziegler, cfg.ziegler_device)
                        if (self.deck_net is not None and (not cfg.deck_net_acts or gc.act in cfg.deck_net_acts)
                                and self.deck_net.use(map_ctx) is None and self.deck_net.weighs(gc, actions, cfg.deck_net_kinds)):
                            a, meta = yield from self._deck_decision(gc, actions, zp, res)
                        elif self.judge is not None and judged_edit(gc, actions, cfg.builder["kinds"]):
                            theirs, zmeta = yield ("cpu", lambda: zp.decide(gc, actions, self.cpp))
                            a, meta = yield from self._judged_edit(gc, actions, theirs, zmeta, res)
                        else:
                            a, meta = yield ("cpu", lambda: zp.decide(gc, actions, self.cpp))
                            if (self.deck_net is not None and self.deck_net.map and "path" not in cfg.deck_net_kinds
                                    and self.deck_net.use(map_ctx) is None):
                                self.deck_net.follow_path(gc, a)  # its deck decisions see the path Ziegler's network walks
                    run([a], meta)
                    res.decisions[meta["policy"]] = res.decisions.get(meta["policy"], 0) + 1
                    continue
                forced = rule_action(gc, actions)
                if forced is None and "early_ruby" in cfg.deck_net_kinds:
                    forced = early_ruby(gc, actions)  # N5 version 3: the ruby key early, the last campfire free to rest
                if forced is None and "early_ruby_hp" in cfg.deck_net_kinds:
                    forced = early_ruby(gc, actions, 0.85)
                if forced is None and "bandits" in cfg.deck_net_kinds:
                    forced = bandits_rule(gc, actions)  # N5 version 3: fight the Masked Bandits rather than pay them
                if forced is None and "mushrooms" in cfg.deck_net_kinds:
                    forced = mushrooms_rule(gc, actions)
                if forced is None and "sphere" in cfg.deck_net_kinds:
                    forced = sphere_rule(gc, actions)
                if forced is None and "portal" in cfg.deck_net_kinds:
                    forced = portal_rule(gc, actions)  # no Secret Portal without all three keys
                if forced is None and "bloom" in cfg.deck_net_kinds:
                    forced = bloom_rule(gc, actions)  # Mind Bloom: an act 1 boss, not Mark of the Bloom
                if cfg.ziegler and forced is None and (
                        (decision_kind(gc, actions) in cfg.ziegler_decisions
                         and (not cfg.ziegler_acts or gc.act in cfg.ziegler_acts))
                        or (ziegler_last and gc.screen_state == SCREEN.CARD_SELECT)):
                    zp = ziegler_policy(cfg.ziegler, cfg.ziegler_device)
                    kind = decision_kind(gc, actions)
                    a, meta = yield ("cpu", lambda: zp.decide(gc, actions, self.cpp))
                    meta = {**meta, "policy": "ziegler_" + meta["policy"]}
                    planner = self.path_net if self.path_net is not None else self.deck_net
                    if (kind == "path" and planner is not None and planner.map
                            and self.deck_net.use(map_ctx) is None):
                        planner.follow_path(gc, a)  # our other decisions see the path Ziegler's network walks
                    run([a], meta)
                    res.decisions[meta["policy"]] = res.decisions.get(meta["policy"], 0) + 1
                    ziegler_last = True
                    continue
                ziegler_last = False
                if forced is not None:
                    run([forced], {"policy": "rule"})
                    res.decisions["rule"] = res.decisions.get("rule", 0) + 1
                    continue
                if not cfg.ziegler:
                    a = rest_rule(gc, actions, cfg.rest_rule) if cfg.rest_rule else None
                    if a is not None:
                        run([a], {"policy": "rest_rule"})
                        res.decisions["rest_rule"] = res.decisions.get("rest_rule", 0) + 1
                        continue
                    if self.judge is not None and judged_edit(gc, actions, cfg.builder["kinds"]):
                        base = self.cpp.pick_gameaction(gc)
                        a, meta = yield from self._judged_edit(gc, actions, base, {"policy": "heuristic"}, res)
                        run([a], meta)
                        res.decisions[meta["policy"]] = res.decisions.get(meta["policy"], 0) + 1
                        continue
                if (self.deck_net is not None and (not cfg.ziegler or cfg.ziegler_decisions)
                        and (not cfg.deck_net_acts or gc.act in cfg.deck_net_acts)
                        and self.deck_net.use(map_ctx) is None and self.deck_net.weighs(gc, actions, cfg.deck_net_kinds)):
                    # the deck builder's network beside our strategic network: it decides its kinds, and when
                    # it takes no card of a card reward our network decides among the rest
                    if cfg.deck_net_elite_veto and decision_kind(gc, actions) == "path":
                        from stsbot.strategy.judge_route import elite_veto
                        kept = elite_veto(cfg.deck_net_elite_veto, gc, actions, cfg.deck_net_elite_veto_p)
                        if len(kept) < len(actions):
                            res.decisions["elite_veto"] = res.decisions.get("elite_veto", 0) + 1
                            actions = kept
                    near = cfg.deck_net_judge_route if cfg.deck_net_judge_route_mode == "near" else ""
                    for pol in (self.deck_net, self.path_net):
                        if pol is not None:
                            pol.near_judge = near
                    if cfg.deck_net_judge_route and cfg.deck_net_judge_route_mode != "near" and decision_kind(gc, actions) == "path":
                        from stsbot.strategy.judge_route import decide_path as judge_path
                        a = judge_path(cfg.deck_net_judge_route, gc, actions, self.deck_net)
                        if a is not None:  # else (act 4, the boss) the network as before
                            run([a], {"policy": "judge_route", "value": 0.0})
                            res.decisions["judge_route"] = res.decisions.get("judge_route", 0) + 1
                            continue
                    net = self.path_net if self.path_net is not None and decision_kind(gc, actions) == "path" else self.deck_net
                    ours, value, rest = net.decide(gc, actions, cfg.deck_net_eps, self.rng, res.deck_inputs,
                                                   gc.act in cfg.deck_net_no_skip,
                                                   dict(cfg.deck_net_horizon).get(gc.act),
                                                   cfg.deck_net_fair_rest, cfg.deck_net_relic_skip,
                                                   cfg.deck_net_explore, cfg.deck_net_replan,
                                                   cfg.deck_net_node_samples, cfg.deck_net_random_paths,
                                                   temperature=cfg.deck_net_temperature,
                                                   horizon_kinds=cfg.deck_net_horizon_kinds)
                    if ours is None:  # no card of a card reward (or the shop's rest); an event N5 leaves to the heuristic
                        key = "deck_net_to_heuristic" if decision_kind(gc, actions) in ("neow", "event") else "deck_net_no_card"
                        res.decisions[key] = res.decisions.get(key, 0) + 1
                    if ours is not None or len(rest) <= 1:
                        if ours is None and not rest:
                            raise RuntimeError("a card reward with no way to leave it")
                        run([ours if ours is not None else rest[0]], {"policy": "deck_net", "value": value})
                        res.decisions["deck_net"] = res.decisions.get("deck_net", 0) + 1
                        continue
                    actions = rest
                    late = gc.act >= 4 and "act4_potions" in cfg.deck_net_kinds
                    if (late or (gc.act <= 3 and "shop_rest" in cfg.deck_net_kinds)) and gc.screen_state == SCREEN.SHOP_ROOM:
                        from stsbot.strategy.builder import POTION_SHARES  # N5 version 3: the potions, not the heuristic
                        a = shop_potion(gc, actions, POTION_SHARES, 0 if late else 50)
                        if a is not None:
                            key = "act4_potions" if late else "shop_rest"
                            run([a], {"policy": key})
                            res.decisions[key] = res.decisions.get(key, 0) + 1
                            continue
                screen = gc.screen_state
                if stud is not None:  # learning from the end's stage student: the card rewards of its acts
                    a = student_mod.action(gc, actions, stud, self.student, res)
                    if a is not None:
                        run([a], {"policy": "student"})
                        res.decisions["student"] = res.decisions.get("student", 0) + 1
                        continue
                if gust is not None:  # learning from the end's wide generator: the game's taste, then the heuristic
                    a = gust_mod.action(gc, actions, gust, self.cpp, self.fight_judge)
                    if a is not None:
                        run([a], {"policy": "gust"})
                        res.decisions["gust"] = res.decisions.get("gust", 0) + 1
                        continue
                if len(actions) > 1 and cfg.heuristic_share > 0 and self.rng.random() < cfg.heuristic_share:
                    a = self.cpp.pick_gameaction(gc)
                    x = encode(gc, entering=map_entering(gc, a)) if screen == SCREEN.MAP_SCREEN else None
                    run([a], {"policy": "heuristic"})
                    res.decisions["heuristic"] = res.decisions.get("heuristic", 0) + 1
                    if x is None and gc.outcome == UNDECIDED and (gc.screen_state in STABLE or gc.screen_state == screen):
                        x = encode(gc)
                    if x is not None:
                        p = yield from evaluate_states([x], [(gc, None)], cfg.hint)
                        keep(x, p[0], KIND_DECISION)
                    continue
                temp = cfg.temperature
                cards = card_reward(gc, actions)
                if cards and cfg.card_temperature is not None:
                    temp = cfg.card_temperature
                path = screen == SCREEN.MAP_SCREEN
                if path and cfg.path_temperature is not None:
                    temp = cfg.path_temperature
                d = yield from self.planner.decide(gc, actions, lambda v: softmax_pick(v, temp, self.rng),
                                                   elite_bonus=elite_bonus if path else 0.0)
                if (self.searcher is not None and d.values is not None and len(d.options) > 1
                        and decision_kind(gc, actions) in cfg.search["kinds"]):
                    sv = yield from self.searcher.values(gc, d.options)
                    j = choose(d.chosen, sv, cfg.search["z"])
                    if j != d.chosen:
                        res.decisions["search_changed"] = res.decisions.get("search_changed", 0) + 1
                    # search_heart: the Heart term changed the choice (search without it picks another option)
                    heart = self.searcher.plain is not None and choose(d.chosen, self.searcher.plain, cfg.search["z"]) != j
                    d.chosen, d.policy = j, "search_heart" if heart else "search"
                if (self.judge is not None and d.values is not None and len(d.options) > 1
                        and decision_kind(gc, actions) in cfg.builder["kinds"]):
                    jv = yield from self.judge.values(gc, d.options)
                    j = judge_pick(d.chosen, jv, cfg.builder["margin"])
                    res.decisions["builder_judged"] = res.decisions.get("builder_judged", 0) + 1
                    if j != d.chosen:
                        d.chosen, d.policy = j, "builder"
                meta = {"policy": d.policy}
                if d.values is not None:
                    meta.update(value=float(d.values[d.chosen]), prob=d.prob)
                    # Exploring: an option worse than the best one (equal ones, like two Defends, are not),
                    # by the temperature or the elite bonus.
                    if (temp > 0 or (path and elite_bonus)) and d.values[d.chosen] < d.values.max() - 1e-6:
                        meta["policy"] = "explore"
                res.decisions[meta["policy"]] = res.decisions.get(meta["policy"], 0) + 1
                if (cards or path) and meta["policy"] in ("net", "explore", "search", "search_heart", "builder"):  # card picks and paths, apart
                    k = ("card_" if cards else "path_") + meta["policy"]
                    res.decisions[k] = res.decisions.get(k, 0) + 1
                    elites = elite_nodes(gc, d.options) if path else None
                    nodes = np.array([o.label.startswith("x") for o in d.options]) if path else None
                    if elites is not None and elites.any() and (nodes & ~elites).any():  # elite or not
                        res.decisions["path_elite_offered"] = res.decisions.get("path_elite_offered", 0) + 1
                        if elites[d.chosen]:
                            res.decisions["path_elite"] = res.decisions.get("path_elite", 0) + 1
                sample = d.chosen_sample()
                if on_branch is not None and d.values is not None:
                    on_branch(gc, d)
                run(d.option.actions, meta)
                if d.values is None or gc.outcome != UNDECIDED:
                    continue
                if sample is not None:
                    keep(sample[0], sample[1], KIND_DECISION)
                elif gc.screen_state in STABLE or gc.screen_state == screen:
                    x = encode(gc)
                    p = yield from evaluate_states([x], [(gc, None)], cfg.hint)
                    keep(x, p[0], KIND_DECISION)
        except Exception as e:  # keep the worker alive; the game is stored with outcome 'error'
            res.error = f"{type(e).__name__}: {e}"
        rec.finish(gc, res.error)
        r = rec.rows["runs"][0]
        res.outcome, res.floor, res.act = r["outcome"], r["floor"], r["act"]
        res.won = r["outcome"] == "heart"
        res.final_class = outcome_class(gc)
        res.rows = {t: rows for t, rows in rec.rows.items() if t in tables}
        if xs and res.error is None and not res.stopped:
            dists = np.stack(ps)
            res.samples = stack(xs)
            res.samples["target"] = td_targets(dists, res.final_class, cfg.td_lambda).astype(np.float16)
            res.samples["kind"] = np.array(kinds, np.int8)
            res.samples["won"] = np.full(len(xs), res.won)
            res.samples["final_class"] = np.full(len(xs), res.final_class, np.int16)
        res.seconds = time.perf_counter() - t0
        return res

    def _judged_edit(self, gc, actions, theirs, zmeta, res):
        """Generator: (action, meta) of the card to upgrade (or remove): the choice theirs (Ziegler's network's, or
        the engine's heuristic's in games without it) stays unless the deck judge (stsbot.strategy.deckjudge) values
        the deck after another option higher by more than its margin."""
        vals = yield from self.judge.values(gc, [_Option([a]) for a in actions])
        net = next((i for i, a in enumerate(actions) if a == theirs), None)
        res.decisions["builder_judged"] = res.decisions.get("builder_judged", 0) + 1
        if net is None:
            return theirs, zmeta
        j = judge_pick(net, vals, self.cfg.builder["margin"])
        if j == net:
            return theirs, zmeta
        res.decisions["builder"] = res.decisions.get("builder", 0) + 1
        return actions[j], {"policy": "builder", "value": float(vals[j])}

    def _deck_decision(self, gc, actions, zp, res):
        """Generator: (action, meta) of a decision of the deck builder's network. Ziegler's network chooses too,
        to count where they differ; it decides among the rest of a card reward the builder takes no card from."""
        count = res.decisions
        net = self.path_net if self.path_net is not None and decision_kind(gc, actions) == "path" else self.deck_net
        ours, value, rest = net.decide(gc, actions, self.cfg.deck_net_eps, self.rng, res.deck_inputs,
                                       gc.act in self.cfg.deck_net_no_skip,
                                       dict(self.cfg.deck_net_horizon).get(gc.act),
                                       self.cfg.deck_net_fair_rest, self.cfg.deck_net_relic_skip,
                                       self.cfg.deck_net_explore, self.cfg.deck_net_replan,
                                       self.cfg.deck_net_node_samples, self.cfg.deck_net_random_paths,
                                       temperature=self.cfg.deck_net_temperature,
                                       horizon_kinds=self.cfg.deck_net_horizon_kinds)
        theirs, zmeta = yield ("cpu", lambda: zp.decide(gc, actions, self.cpp))
        if self.shop_first and decision_kind(gc, actions) == "shop" and theirs.rewards_action_type in self.shop_first:
            count["deck_net_shop_first"] = count.get("deck_net_shop_first", 0) + 1
            return theirs, zmeta
        taken = ours if ours is not None else next((a for a in rest if a.rewards_action_type == RAT.SKIP), None)
        if len(rest) <= 1:  # with another reward on the screen its network may just be taking that first
            count["deck_net_compared"] = count.get("deck_net_compared", 0) + 1
            count["deck_net_differs"] = count.get("deck_net_differs", 0) + (theirs != taken)
        meta = {"policy": "deck_net", "value": value}
        if ours is not None:
            return ours, meta
        count["deck_net_no_card"] = count.get("deck_net_no_card", 0) + 1
        if len(rest) > 1:
            a, _ = yield ("cpu", lambda: zp.decide(gc, rest, self.cpp))
            if a in rest:
                return a, meta
        if taken is None:
            raise RuntimeError("a card reward with no way to leave it")
        return taken, meta

    def _drawn(self, kind: str) -> bool:
        """Whether the fight judge draws a fight of this kind (fights "judge" or "judge_win") instead of a bot playing
        it: GameConfig.judge_play's kinds are played under "judge", win_play's under "judge_win" (where the fights the
        judge draws are all won, and only a played one can be lost)."""
        cfg = self.cfg
        if cfg.fights == "judge":
            return kind not in cfg.judge_play
        return cfg.fights == "judge_win" and kind not in cfg.win_play

    def _fight(self, gc, rec, res, keep):
        cfg = self.cfg
        bc = gc.create_battle_context()
        rec.battle_begin(gc, bc)
        kind = fight_kind(gc)
        if self.value_policy is not None and int(gc.act) == 4:  # the elite's and the Heart's points for the next values
            from stsbot.strategy import boundary as B
            res.points["heart" if kind.endswith("boss") else "elite"] = B.state(gc, "act4")
        if self.fight_judge is not None:  # N2 step b: the fight's start for the judge, forecast after the game in one
            # call (real_builder's game_work); nothing here changes the game
            from stsbot.strategy.judge import game_row, kind_room
            res.judge_fights.append([int(gc.act), int(gc.floor_num), game_row(gc, bc, kind_room(kind))])
        own_weights, pr = None, None
        if self.price_weights and self.value_policy is not None:  # CR1: reads the state, calls the networks only
            from stsbot.strategy.fight_prices import fight_weights
            own_weights, pr = fight_weights(self.value_policy, gc, kind, self.price_weights)
        factor = potion_factor(self.potion_price, int(gc.act), kind)
        if factor is not None:  # a pricier potion (PLAN 14.2, end of part 10)
            from stsbot.strategy.fight_prices import TM_PRICES
            own_weights = {**(own_weights or {}), "potion_weight": round(TM_PRICES["potion"] * factor, 4)}
        if self.log_fights:  # S2: the fight's start for the judge's data; its result is res.fights[_n] (real_builder's game_work)
            from stsbot.strategy.judge import game_spec, kind_room
            entry = {**game_spec(gc, bc, kind_room(kind)), "_n": len(res.fights)}
            if self.fight_prices and self.value_policy is not None:  # CR0: reads the state, calls the networks only
                from stsbot.strategy.fight_prices import probe
                if pr is None:
                    pr = probe(self.value_policy, gc, kind)
                if pr is not None:
                    entry["cr0"] = pr
            if own_weights:
                entry["cr1"] = own_weights
            res.fight_log.append(entry)
        states = [encode(gc)]
        ctx = [(gc, None)]
        meta = None
        first_boss = first_act3_boss(gc)
        native_no_heal = first_boss and hasattr(bc, "has_post_battle_heal")
        no_heal = first_boss and (native_no_heal or cfg.act3_no_heal)
        if cfg.currency == "strategic":
            more, meta = currency_states(gc, heal=not no_heal)
            states += more
            ctx += [(gc, int(round(s["scalars"][0] * 100))) for s in more]
        p = yield from evaluate_states(states, ctx, cfg.hint)
        keep(states[0], p[0], KIND_PRE_FIGHT)
        if cfg.fights == "model":
            yield from self._model_fight(gc, bc, rec, res, keep, kind)
            return
        if self._drawn(kind):
            yield from self._judge_fight(gc, bc, rec, res, keep, kind, always_win=cfg.fights == "judge_win")
            return
        costly = cfg.cost_fights is not None and kind not in cfg.deep_by_kind and cost_fight(bc)
        danger = not costly and kind not in cfg.deep_by_kind and danger_fight(cfg, gc, kind)
        if cfg.mcts and kind not in cfg.deep_by_kind and not costly and not danger:  # real_builder --tm: those kinds take the battle path's strategy
            yield from self._mcts_fight(gc, bc, rec, res, keep, kind)
            return
        util = Utility()
        if meta is not None:
            vals = p[1:] @ self.reward
            util = fit_currency(vals, meta, float(self.reward[meta["dead"]]))
        util.potions_if_won = cfg.potions_if_won
        if native_no_heal:
            util.heal_after_boss = False
        elif no_heal:
            util = no_heal_prices(util, gc.max_hp)
        nb = self.battle
        deep = cfg.deep_by_kind[kind] if kind in cfg.deep_by_kind else cfg.deep if kind in cfg.deep_kinds else None
        if costly or danger:
            nb.set_deep(cfg.cost_fights if costly else cfg.danger_fights)
        else:
            nb.set_deep(deep if deep is not None and deep_pick(res.seed, gc.floor_num, cfg.deep_share) else None)
        for c in [nb.planner.config] + ([nb.planner.inner_config, nb.planner.far_config] if nb.deep else []):
            c.win_value, c.hp_value, c.potion_value = util.win_value, util.hp_value, util.potion_value
        self.fight_eval.utility = util
        cards = [0]

        def hook(b, action):
            if action.get_action_type() == sts.ActionType.CARD:
                cards[0] += 1
            if rec.detail:
                rec.battle_step(b, action)

        nb.fight_weights = own_weights  # CR1 (None: tm's own weights); finish() drops them
        nb.start(bc, hook)
        while True:
            x = nb.prepare()
            if x is None:
                break
            if nb.search_alone and not len(x["cards"]):  # tm: nothing for the network at this decision
                values, p_win = np.zeros(0, np.float32), None
            else:
                values, p_win = yield ("battle", x, util)
            job = nb.search_job(values, p_win) if nb.deep and (nb.deep.get("ziegler") or nb.deep.get("rollouts")) else None
            nb.act(values, p_win, (yield ("cpu", job)) if job is not None else None)
        brec = nb.finish()
        z = nb.deep.get("ziegler") if nb.deep else None
        bot = "plain" if not nb.deep else ("tm" if z["tune"] else "zm1") if z else "roll" if nb.deep.get("rollouts") else "deep"
        if brec.stalled:  # no end in sight: a loss, as in the battle camp
            res.fights.append((kind, False, brec.hp_start, brec.duration_s, brec.deep_decisions, gc.floor_num, bot,
                               brec.p_win_start, brec.value_start, brec.hp_start, brec.max_hp))
            rec.battle_end(gc, hp_end=0, turns=brec.turns, won=False, n_actions=brec.n_actions,
                           cards_played=cards[0], potions_used=brec.potions_used)
            gc.outcome = sts.GameOutcome.PLAYER_LOSS
            return
        gc.sync_from_battle_context(bc)
        rec.battle_end(gc, hp_end=brec.hp_end, turns=brec.turns, won=brec.won, n_actions=brec.n_actions,
                       cards_played=cards[0], potions_used=brec.potions_used)
        if brec.samples is not None:
            res.battle_samples.append(brec.samples)
        res.fights.append((kind, brec.won, brec.hp_start - brec.hp_end, brec.duration_s, brec.deep_decisions,
                           gc.floor_num, bot, brec.p_win_start, brec.value_start, brec.hp_start, brec.max_hp))
        if brec.won and gc.outcome == UNDECIDED:
            x = encode(gc, post_fight=True)
            p = yield from evaluate_states([x], [(gc, None)], cfg.hint)
            keep(x, p[0], KIND_POST_FIGHT)

    def _mcts_fight(self, gc, bc, rec, res, keep, kind):
        """The fight played by Ziegler's search alone: at every action a search from a reseeded copy, each
        rollout with an rng of its own, as the deck builder's judge plays (stsbot.train.heart_builder.mcts_deck)."""
        cfg = self.cfg
        hp_start, max_hp = bc.player.curHp, bc.player.maxHp
        used, n, cards, seconds, mark = [], 0, 0, 0.0, [None, 0]
        while bc.outcome == sts.BattleOutcome.UNDECIDED and n < MAX_ACTIONS and not endless(bc, n, mark):
            r = yield ("cpu", ziegler_search(bc, cfg.mcts, rollout_reseed=True, early_stop=True,
                                             weights=cfg.mcts_weights or None))
            seconds += r.seconds
            if not r.searcher.get_root_edges():
                break
            action = r.searcher.get_best_action()
            if rec.detail:
                rec.battle_step(bc, action)
            kind_of = action.get_action_type()
            cards += kind_of == sts.ActionType.CARD
            if kind_of == sts.ActionType.POTION:
                used.append(potion_id(bc.potion_slots[action.get_source_idx()]))
            action.execute(bc)
            n += 1
            r = None  # its tree goes before the next search, which then reuses the nodes
        if bc.outcome == sts.BattleOutcome.UNDECIDED:  # no end in sight: a loss, as in the battle camp
            rec.battle_end(gc, hp_end=0, turns=bc.turn, won=False, n_actions=n, cards_played=cards, potions_used=used)
            gc.outcome = sts.GameOutcome.PLAYER_LOSS
            return
        won = bc.outcome == sts.BattleOutcome.PLAYER_VICTORY
        hp_end = bc.player.curHp if won else 0
        turns = bc.turn
        gc.sync_from_battle_context(bc)
        rec.battle_end(gc, hp_end=hp_end, turns=turns, won=won, n_actions=n, cards_played=cards, potions_used=used)
        res.fights.append((kind, won, hp_start - hp_end, seconds, 0, gc.floor_num, "mcts", None, None, hp_start, max_hp))
        if won and gc.outcome == UNDECIDED:
            x = encode(gc, post_fight=True)
            p = yield from evaluate_states([x], [(gc, None)], cfg.hint)
            keep(x, p[0], KIND_POST_FIGHT)

    def _model_fight(self, gc, bc, rec, res, keep, kind):
        """The fight drawn from the battle network's forecast at its start instead of played: the end HP
        from its bins (a loss included; exitBattle then heals as after a played fight, Burning Blood
        too), and after a win each potion kept with its P(still there). The draws come from the game's
        seed and the floor. Other effects of a played fight (cards it adds, max HP from Feed, gold
        stolen, relic counters) are left out, as in the search's rollouts."""
        cfg = self.cfg
        bins, pots = yield ("forecast", sts.bot.encode(bc, False))
        rng = random.Random(mix(mix(res.seed, gc.floor_num), 17))
        hp_start, max_hp = bc.player.curHp, bc.player.maxHp
        p_win = 1.0 - float(bins[0][0]) / max(1e-9, float(bins[0].sum()))
        hp = draw_hp(bins[0], max_hp, rng)
        slots = list(gc.potion_slots)
        leave_fight(gc, bc, hp)
        used = []
        if hp > 0 and gc.outcome == UNDECIDED:  # not after the last fight of a run
            for i in reversed(range(min(len(slots), pots.shape[1]))):
                if slots[i] != sts.Potion.EMPTY_POTION_SLOT and rng.random() > float(pots[0][i]):
                    sts.GameAction(DISCARD_POTION | i).execute(gc)
                    used.append(potion_id(slots[i]))
        rec.battle_end(gc, hp_end=hp, turns=0, won=hp > 0, n_actions=0, cards_played=0, potions_used=used)
        res.fights.append((kind, hp > 0, hp_start - hp, 0.0, 0, gc.floor_num, "model", p_win, 0.0, hp_start, max_hp))
        if hp > 0 and gc.outcome == UNDECIDED:
            x = encode(gc, post_fight=True)
            p = yield from evaluate_states([x], [(gc, None)], cfg.hint)
            keep(x, p[0], KIND_POST_FIGHT)

    def _judge_fight(self, gc, bc, rec, res, keep, kind, always_win: bool = False):
        """GameConfig.fights == "judge" (N2 step e's gate, PLAN.md 14.2): the fight drawn from the fight judge's forecast
        at its start (Game.fight_judge, stsbot.strategy.judge: how often MCTS 1000 wins it and the HP it keeps) instead
        of played. Won with the judge's P(win), and then ending at the HP it expects after a win, E[share kept] / P(win)
        of max HP (one value, not a draw; exitBattle then heals as after a played fight). After a win each potion held is
        used with JUDGE_POTION_USE's share for the act and room. The draws come from the game's seed and the floor.
        Other effects of a played fight (cards it adds, max HP from Feed, gold stolen, relic counters) are left out, as
        in _model_fight. res.fights holds the judge's P(win) and E[share kept] in the forecast's two places.
        always_win (fights="judge_win", S3 arm D of checklists/siec-strategiczna.md): every fight ends won, at the HP the
        judge expects after a win, so that the game reaches every fight and each one's target is its P(win).
        A judge with the HP head (GameConfig.judge_hp "dist", the default; scripts/fight_judge.py hp-head) draws the
        share of max HP kept after a win from its distribution instead of the one mean value (S2 of the checklist: the
        mean leaves out the wins that end at a few HP), with its own rng, so that the win and the potions' draws stay
        those of judge_hp "mean"; its P(win) and E[share kept] are the frozen judge's, bit for bit."""
        from stsbot.strategy.judge import draw_share, game_row, kind_room, predict, predict_with_hp
        if self.fight_judge is None:
            raise RuntimeError("fights=judge needs Game.fight_judge (a fight judge's weights)")
        if getattr(self.fight_judge, "pot_head", None) is not None:
            yield from self._outcome_fight(gc, bc, rec, res, keep, kind)
            return
        cfg = self.cfg
        room, act = kind_room(kind), int(gc.act)
        dist = None
        if cfg.judge_hp == "dist" and getattr(self.fight_judge, "hp_head", None) is not None:
            p, kept, dist = predict_with_hp(self.fight_judge, game_row(gc, bc, room))
        elif cfg.judge_hp in ("dist", "mean"):
            p, kept = predict(self.fight_judge, game_row(gc, bc, room))
        else:
            raise ValueError(f"judge_hp {cfg.judge_hp!r}: dist or mean")
        p_win, share = float(p[0]), float(kept[0])
        rng = random.Random(mix(mix(res.seed, gc.floor_num), 19))
        hp_start, max_hp = bc.player.curHp, bc.player.maxHp
        won = rng.random() < p_win or always_win  # the draw stays, so the potions' draws are judge's in both
        if won and dist is not None:
            hp = max(1, min(max_hp, int(round(max_hp * draw_share(dist[0], random.Random(mix(mix(res.seed, gc.floor_num), 23)))))))
        else:  # as before the head, to the bit
            hp = max(1, min(max_hp, int(round(max_hp * share / max(p_win, 1e-6))))) if won else 0
        slots = list(gc.potion_slots)
        leave_fight(gc, bc, hp)
        used = []
        if hp > 0 and gc.outcome == UNDECIDED:  # not after the last fight of a run
            use = JUDGE_POTION_USE.get((min(act, 4), room), 0.0)
            for i in reversed(range(len(slots))):
                if slots[i] not in (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID) and rng.random() < use:
                    sts.GameAction(DISCARD_POTION | i).execute(gc)
                    used.append(potion_id(slots[i]))
        rec.battle_end(gc, hp_end=hp, turns=0, won=hp > 0, n_actions=0, cards_played=0, potions_used=used)
        res.fights.append((kind, hp > 0, hp_start - hp, 0.0, 0, gc.floor_num, "judge", p_win, share, hp_start, max_hp))
        if hp > 0 and gc.outcome == UNDECIDED:
            x = encode(gc, post_fight=True)
            q = yield from evaluate_states([x], [(gc, None)], cfg.hint)
            keep(x, q[0], KIND_POST_FIGHT)

    def _outcome_fight(self, gc, bc, rec, res, keep, kind):
        """_judge_fight with the fight outcome model (scripts/fight_outcome.py: a judge with the potion and max HP gain
        heads, learnt on the present fight bot's fights in our own games), which sets up the next act's starts in a
        simulated act (PLAN.md 2.2, 2026-12-04 09:45; docs/todo.md 40). The fight is won with the model's P(win) (under
        fights "judge_win" always); after a win the HP at the fight's end is drawn from its HP head (before the healing
        relics of the battle's exit, which leave_fight then applies as after a played fight), the max HP gained from its
        gain head (the HP grows with it, as Feed's), and each held potion is used with its own chance. The draws come from
        the game's seed and the floor. The encounter counts only in boss rooms (the model's enc "boss"). Left out as in
        _judge_fight: cards a fight adds (Writhing Mass's Parasite), gold stolen, relic counters."""
        from stsbot.strategy.judge import ENC, draw_class, draw_share, game_row, kind_room, predict_outcome
        cfg = self.cfg
        room = kind_room(kind)
        row = game_row(gc, bc, room)
        if room == "boss" and int(gc.act) == 3 and int(bc.encounter) != int(gc.boss):
            row.info[0, ENC] = 0  # act 3's second boss: unknown, as in the model's data (the state's boss is the first)
        f = predict_outcome(self.fight_judge, row)
        p_win, share = float(f["p"][0]), float(f["kept"][0])
        rng = random.Random(mix(mix(res.seed, gc.floor_num), 31))
        hp_start, max_hp = bc.player.curHp, bc.player.maxHp
        won = rng.random() < p_win or cfg.fights == "judge_win"
        hp, gain = 0, 0
        if won:
            kept = draw_share(f["hp"][0], rng) if f["hp"] is not None else share / max(p_win, 1e-6)
            if f["gain"] is not None:
                gain = draw_class(f["gain"][0], rng)
            hp = max(1, min(max_hp, int(round(max_hp * kept)))) + gain
            bc.player.maxHp = max_hp + gain
        slots = list(gc.potion_slots)
        held = [i for i, s in enumerate(slots) if s not in (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID)]
        leave_fight(gc, bc, hp)
        used = []
        if hp > 0 and gc.outcome == UNDECIDED:  # not after the last fight of a run
            chances = f["pots"][0] if f["pots"] is not None else []
            for j in reversed(range(min(len(held), len(chances)))):
                if rng.random() < float(chances[j]):
                    sts.GameAction(DISCARD_POTION | held[j]).execute(gc)
                    used.append(potion_id(slots[held[j]]))
        rec.battle_end(gc, hp_end=hp, turns=0, won=hp > 0, n_actions=0, cards_played=0, potions_used=used)
        res.fights.append((kind, hp > 0, hp_start - hp, 0.0, 0, gc.floor_num, "outcome", p_win, share, hp_start, max_hp))
        if hp > 0 and gc.outcome == UNDECIDED:
            x = encode(gc, post_fight=True)
            q = yield from evaluate_states([x], [(gc, None)], cfg.hint)
            keep(x, q[0], KIND_POST_FIGHT)
