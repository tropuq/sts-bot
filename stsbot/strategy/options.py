"""Planners outside battle (PLAN.md 5.3, 5.9, 14.2): every screen's options as trees of states after
the decision, valued by the strategic network.

An option is what the bot does on a screen: one action, or a few in a row (buy a set of things in a
shop and leave; drop a potion and take another). Its value comes from the states it leads to:

  leaf   a state after the decision: the network values it, or its end is known (the run is over)
  max    a choice that follows within the same option (the card to upgrade after Smith, the card
         to take from Neow's three): the best of its options
  mean   a random outcome: the option is played on several honest copies of the game

The states come from honest copies (slaythespire.bot.resampled_copy): the option is executed on a
copy whose hidden state is drawn anew, so its effects are the engine's own, a random one is a fair
sample, and nothing the player cannot see reaches the bot. Seeds come from the hash of the visible
state, and every option of a decision gets the same ones (common random numbers). A path option is
not executed: a "?" room would show what it is. Its state is "about to enter that node". On the
map a potion that works outside battle (Fruit Juice, Blood Potion, Entropic Brew) can also be drunk.

A state after a decision ends where the next decision is of another kind: the map, a fight, a boss
relic, a shop, a rest site or a chest, or the same screen again (a reward screen with things left).
A choice inside an option (Smith, Neow's cards, an event's next phase) is expanded up to `depth`
levels; deeper, its state is a leaf.

The rules of PLAN.md 5.9 come first: always good actions are taken (gold, relics, a potion into a
free slot, the emerald key, opening a chest), resting at full HP is dropped, and the keys of act 3
are forced at their last sure chance (Recall on the last rest row, the row-9 chest and its sapphire
key, even with Cursed Key, a path that still reaches the burning elite).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import slaythespire as sts

from stsbot.strategy.encode import N_CLASSES, N_FLOORS, WIN_CLASS, encode, map_graph, stack, state_hash

SCREEN = sts.ScreenState
RAT = sts.RewardsActionType
UNDECIDED = sts.GameOutcome.UNDECIDED

# Where a state after a decision ends: the next decision is of another kind.
STOP_SCREENS = {SCREEN.MAP_SCREEN, SCREEN.BATTLE, SCREEN.BOSS_RELIC_REWARDS, SCREEN.SHOP_ROOM,
                SCREEN.REST_ROOM, SCREEN.TREASURE_ROOM}
REST, SMITH, RECALL, LIFT, TOKE, DIG, REST_SKIP = range(7)
DRINKABLE = {sts.Potion.FRUIT_JUICE: False, sts.Potion.BLOOD_POTION: False, sts.Potion.ENTROPIC_BREW: True}  # random?
RANDOM_SELECT = {sts.CardSelectScreenType.TRANSFORM, sts.CardSelectScreenType.TRANSFORM_UPGRADE}
SEL_COPIES = 3  # a random card select's copies per card in the lookahead (the card's draws)
FRESH_COPIES = 16  # with transform=split: new copies of the picked card, which value the option (fresh_select)


def mix(seed: int, k: int) -> int:
    """splitmix64 of seed + k, 63 bits."""
    z = (seed + 0x9E3779B97F4A7C15 * (k + 1)) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) >> 1


def outcome_class(gc) -> int:
    """The class of a finished run: the Heart killed, or the floor it ended on."""
    if gc.outcome == sts.GameOutcome.PLAYER_VICTORY and gc.act >= 4:
        return WIN_CLASS
    return min(gc.floor_num, N_FLOORS - 1)


def potion_free_slot(gc) -> bool:
    return gc.potion_count < gc.potion_capacity and not gc_has(gc, "SOZU")


def event_fight(gc, actions, event, fight: int, min_hp: float):
    """The option fight of this event's screen unless HP is below min_hp of max HP; None elsewhere. N5 leaves an event
    with a fight to the engine's heuristic, since a copy meets the fight."""
    if gc.screen_state != SCREEN.EVENT_SCREEN or gc.cur_event != event or gc.cur_hp < min_hp * gc.max_hp:
        return None
    return next((a for a in actions if a.idx1 == fight), None)


def bandits_rule(gc, actions, min_hp: float = 0.25):
    """N5 version 3 (deck_net kind bandits): fight the Masked Bandits (25-35 gold, Red Mask and a card reward) rather
    than pay them all the gold (the heuristic always pays), unless HP is below min_hp of max HP."""
    return event_fight(gc, actions, sts.Event.MASKED_BANDITS, 1, min_hp)


def bloom_rule(gc, actions, min_hp: float = 0.25):
    """deck_net kind bloom (PLAN.md 14.2, 2026-11-14): at Mind Bloom fight an act 1 boss ("I am War": a rare relic, gold,
    a potion and a card reward) unless HP is below min_hp of max HP. N5 leaves this event to the engine's heuristic (it
    has a fight), which took "I am Awake" (every card upgraded, and Mark of the Bloom: no healing for the rest of the
    run) in about 11% of our decks at act 3's first boss (g16-base); "I am Rich" gives two Normality curses."""
    return event_fight(gc, actions, sts.Event.MINDBLOOM, 0, min_hp)


def mushrooms_rule(gc, actions, min_hp: float = 0.25):
    """N5 version 3 (deck_net kind mushrooms): stomp the Hypnotizing Colored Mushrooms (20-30 gold, Odd Mushroom, a
    potion and a card reward) rather than eat them (a quarter of max HP and the Parasite curse), unless HP is low."""
    return event_fight(gc, actions, sts.Event.HYPNOTIZING_COLORED_MUSHROOMS, 0, min_hp)


def portal_rule(gc, actions):
    """deck_net kind portal (PLAN.md 14.2, 2026-11-14): leave the Secret Portal without all three keys. It leads straight
    to the act's boss, so the ruby key's campfire, the burning elite and the chests left would be skipped and the game
    would end after act 3; filter_actions forbids it to the planner, but N5 leaves this event to the engine's heuristic,
    which took it in 1 of 3 visits (n5v3pr-8192-tm-s201f, seed 399)."""
    if gc.screen_state != SCREEN.EVENT_SCREEN or gc.cur_event != sts.Event.SECRET_PORTAL \
            or (gc.red_key and gc.green_key and gc.blue_key):
        return None
    return next((a for a in actions if a.idx1 != 0), None)


def sphere_rule(gc, actions, min_hp: float = 0.5):
    """N5 version 3 (deck_net kind sphere): open the Mysterious Sphere (two Orb Walkers; a rare relic and 45-55 gold)
    when HP is at least min_hp of max HP."""
    return event_fight(gc, actions, sts.Event.MYSTERIOUS_SPHERE, 0, min_hp)


def early_ruby(gc, actions, min_hp: float = 0.0):
    """N5 version 3 (deck_net kinds early_ruby, early_ruby_hp with min_hp 0.85): Recall at an act 3 campfire before its
    last row without the ruby key, with at least min_hp of max HP, so that the last row's campfire (where rule_action
    would recall) can rest before the boss. None elsewhere."""
    if gc.screen_state != SCREEN.REST_ROOM or gc.act != 3 or gc.red_key or gc.cur_map_node_y >= 14:
        return None
    if gc.cur_hp < min_hp * gc.max_hp:
        return None
    return next((a for a in actions if a.idx1 == RECALL), None)


def shop_potion(gc, actions, values: dict, reserve: int = 0):
    """N5 version 3 (deck_net kinds act4_potions, shop_rest with reserve 50): at a shop whose cards, relics and removal
    the deck builder left, the potion worth the most (values: by its sts.Potion name) that the gold buys with reserve
    gold left while a slot is free, else the action that leaves the shop; None when neither is among actions."""
    leave = next((a for a in actions if a.rewards_action_type != RAT.POTION), None)
    if not potion_free_slot(gc):
        return leave
    best, worth = None, -1.0
    for a in actions:
        if a.rewards_action_type != RAT.POTION:
            continue
        c = sts.bot.resampled_copy(gc, 0x5407)
        if not a.isValidAction(c):
            continue
        before = list(c.potion_slots)
        a.execute(c)
        if c.gold < reserve:
            continue
        new = [p for old, p in zip(before, c.potion_slots) if old != p]
        v = float(values.get(new[0].name, 0.0)) if new else -1.0
        if v > worth:
            best, worth = a, v
    return best if best is not None else leave


def gc_has(gc, relic: str) -> bool:
    rid = getattr(sts.RelicId, relic)
    return any(r.id == rid for r in gc.relics)


# ------------------------------------------------------------------------------------------- rules
def rule_action(gc, actions):
    """An action that is right in every state (PLAN.md 5.9 A), or a key at its last sure chance
    (5.9 B); None when the screen is a decision."""
    screen = gc.screen_state
    if screen == SCREEN.REWARDS:
        r = gc.screen_state_info.rewards_container
        for a in actions:
            if a.rewards_action_type == RAT.GOLD:
                return a
        if r.emerald_key:
            for a in actions:
                if a.rewards_action_type == RAT.KEY:
                    return a
        if not r.sapphire_key:
            for a in actions:
                if a.rewards_action_type == RAT.RELIC:
                    return a
        elif gc.act == 3 and gc.cur_map_node_y == 8 and not gc.blue_key:
            for a in actions:  # the row-9 chest of act 3 is the last sure sapphire key
                if a.rewards_action_type == RAT.KEY:
                    return a
        if potion_free_slot(gc):
            for a in actions:
                if a.rewards_action_type == RAT.POTION:
                    return a
    elif screen == SCREEN.TREASURE_ROOM:
        # With Cursed Key a chest gives a curse, but the row-9 chest of act 3 holds the last sure
        # sapphire key, so it is opened anyway.
        last_sapphire = gc.act == 3 and gc.cur_map_node_y == 8 and not gc.blue_key
        if not gc_has(gc, "CURSED_KEY") or last_sapphire:
            for a in actions:
                if a.idx1 == 0:
                    return a
    elif screen == SCREEN.REST_ROOM:
        if gc.act == 3 and gc.cur_map_node_y == 14 and not gc.red_key:
            for a in actions:  # the last rest row of act 3 is the last sure ruby key
                if a.idx1 == RECALL:
                    return a
    return None



def key_rule(gc, actions):
    """The keys of rule_action alone (PLAN.md 5.9 B), for a game whose other rewards another bot takes (game_eval
    --last-keys, with Ziegler's network): the emerald key whenever offered, the sapphire key at act 3's row-9 chest
    (the last sure one; that chest opened even with Cursed Key) and Recall at act 3's last rest row without the ruby
    key. None elsewhere. Without the three keys a game ends after act 3, so at the last chance a key is right whatever
    else is on the screen."""
    screen = gc.screen_state
    last_sapphire = gc.act == 3 and gc.cur_map_node_y == 8 and not gc.blue_key
    if screen == SCREEN.REWARDS:
        r = gc.screen_state_info.rewards_container
        if r.emerald_key or (r.sapphire_key and last_sapphire):
            for a in actions:
                if a.rewards_action_type == RAT.KEY:
                    return a
    elif screen == SCREEN.TREASURE_ROOM and last_sapphire:
        for a in actions:
            if a.idx1 == 0:
                return a
    elif screen == SCREEN.REST_ROOM and gc.act == 3 and gc.cur_map_node_y == 14 and not gc.red_key:
        for a in actions:
            if a.idx1 == RECALL:
                return a
    return None

def filter_actions(gc, actions) -> list:
    """Drop options the rules forbid: resting at full HP (5.9 A), and in act 3 without the emerald key
    a path that can no longer reach the burning elite (5.9 B); the Secret Portal leads straight to the
    boss, so without all three keys it is not entered (5.9 B)."""
    screen = gc.screen_state
    if screen == SCREEN.REST_ROOM and gc.cur_hp >= gc.max_hp and not gc_has(gc, "DREAM_CATCHER"):
        kept = [a for a in actions if a.idx1 != REST]
        return kept or actions
    if screen == SCREEN.EVENT_SCREEN and gc.cur_event == sts.Event.SECRET_PORTAL \
            and not (gc.red_key and gc.green_key and gc.blue_key):
        kept = [a for a in actions if a.idx1 != 0]
        return kept or actions
    if screen == SCREEN.MAP_SCREEN and gc.act == 3 and not gc.green_key:
        g = map_graph(gc.map)
        if g.burning is not None:
            ok = [a for a in actions if g.burning in _reachable(g, map_entering(gc, a))]
            return ok or actions
    return actions


def _reachable(g, start) -> set:
    seen, todo = {start}, [start]
    while todo:
        for c in g.children.get(todo.pop(), ()):
            if c not in seen:
                seen.add(c)
                todo.append(c)
    return seen


def map_entering(gc, a) -> tuple:
    """The node a map action enters: the boss above the last row of acts 1-3, else (x, next row)."""
    y = gc.cur_map_node_y
    if gc.act < 4 and y == 14:
        return (3, 15)
    return (a.idx1, y + 1)


def is_random(gc, a) -> bool:
    """Whether an option's outcome is random, so it needs several honest copies."""
    screen = gc.screen_state
    if screen == SCREEN.EVENT_SCREEN:
        return True
    if screen == SCREEN.BOSS_RELIC_REWARDS:
        return True  # relic effects, and the next act's map
    if screen == SCREEN.REST_ROOM:
        return a.idx1 == DIG
    if screen == SCREEN.TREASURE_ROOM:
        return a.idx1 == 0
    if screen == SCREEN.CARD_SELECT:
        return gc.screen_state_info.select_screen_type in RANDOM_SELECT
    if screen == SCREEN.REWARDS:
        return a.rewards_action_type == RAT.RELIC
    return False


def copy_seed(gc, tag: int, k: int = 0) -> int:
    """An honest, deterministic resample seed derived only from visible state (never gc.seed or RNG state)."""
    s = mix(tag, int(gc.act) * 64 + int(gc.floor_num))
    s = mix(s, (int(gc.cur_hp) << 16) ^ (int(gc.max_hp) << 8) ^ int(gc.gold))
    s = mix(s, (len(gc.deck) << 12) ^ (len(gc.relics) << 4) ^ int(gc.screen_state))
    return mix(s, k)


def settle_event_battle(c, sims: int = 120) -> None:
    """Play out a battle opened by an event option (Masked Bandits, Mind Bloom, Mysterious Sphere, Colosseum, ...)
    on a lookahead copy so the policy sees its real HP/potion cost, death risk and post-fight rewards instead of
    valuing the fight as free."""
    if c.outcome != UNDECIDED or c.screen_state != SCREEN.BATTLE:
        return
    from stsbot.battle import TM_ESCAPE_WEIGHTS, endless, ziegler_search
    bc = c.create_battle_context()
    n, mark = 0, [None, 0]
    while bc.outcome == sts.BattleOutcome.UNDECIDED and n < 500 and bc.turn < 100 and not endless(bc, n, mark):
        r = ziegler_search(bc, sims, rollout_reseed=True, early_stop=True, weights=TM_ESCAPE_WEIGHTS)()
        if not r.searcher.get_root_edges():
            break
        r.searcher.get_best_action().execute(bc)
        n += 1
        r = None  # its tree goes before the next search, which then reuses the nodes (as play._mcts_fight)
    if bc.outcome == sts.BattleOutcome.UNDECIDED:
        c.outcome = sts.GameOutcome.PLAYER_LOSS
        return
    c.sync_from_battle_context(bc)


def settle_free_rewards(c) -> None:
    """Claim unconditional gold/relic/potion/key rewards on a lookahead copy when an action (chest, Calling Bell,
    Tiny House, event battle) opened REWARDS. Never takes a Sapphire Key when a chest relic is also offered."""
    for _ in range(12):
        if c.outcome != UNDECIDED or c.screen_state != SCREEN.REWARDS:
            return
        acts = sts.GameAction.getAllActionsInState(c)
        has_relic = any(a.rewards_action_type == RAT.RELIC for a in acts)
        nxt = next((a for a in acts if a.isValidAction(c) and (
            a.rewards_action_type in (RAT.GOLD, RAT.RELIC)
            or (a.rewards_action_type == RAT.POTION and potion_free_slot(c))
            or (a.rewards_action_type == RAT.KEY and not has_relic))), None)
        if nxt is None:
            return
        nxt.execute(c)


def fresh_select(c, groups: list, vals: list, base_seed: int, per: int = SEL_COPIES, fresh: int = FRESH_COPIES) -> list:
    """transform=split (the Gemini audit of 2026-12-02): on the card select c a random card select's option opened
    (Astrolabe, Augmenter's or Transmorgrifier's transform), the lookahead plays every card on `per` copies of its own
    (seeds copy_seed(c, base_seed + index + 1, 0..per-1)). The best card's mean over them is the best of many noisy
    means, too high next to an option without draws (the winner's curse), and the policy's estimators keep it. Here
    those copies only pick the card: groups holds (index, action) of each card, in the order its `per` values come in
    vals, and the card with the best mean is played again on `fresh` new copies (the same seeds from `per` on), settled
    as the lookahead settles. Their mean values the option. Returns those copies (none when the card fails on all)."""
    g = max(1, int(per))
    means = [float(np.mean(vals[i * g:(i + 1) * g])) for i in range(len(groups))]
    bi, b = groups[int(np.argmax(means))]
    out = []
    for sk in range(g, g + int(fresh)):
        d = sts.bot.resampled_copy(c, copy_seed(c, base_seed + bi + 1, sk))
        if b.isValidAction(d):
            b.execute(d)
            settle_card_select(d)
            out.append(d)
    return out


def settle_card_select(c) -> None:
    """Finish remaining picks of a multi-card CARD_SELECT (Empty Cage, Astrolabe) on a lookahead copy so the deck
    actually reflects the selection instead of staying unchanged."""
    for _ in range(4):
        if c.outcome != UNDECIDED or c.screen_state != SCREEN.CARD_SELECT:
            return
        acts = sts.GameAction.getAllActionsInState(c)
        if not acts or not acts[0].isValidAction(c):
            return
        acts[0].execute(c)


# ------------------------------------------------------------------------------------------- trees
def evaluate_states(states: list, ctx: list, hint: bool):
    """Generator: outcome distributions [n, classes] of encoded states. With hint, it first asks for
    the battle network's hint of each state (ctx: its game and HP, stsbot.strategy.hint) and stores
    it in the state, so samples carry it too."""
    if not states:
        return np.zeros((0, N_CLASSES), np.float32)
    if hint:
        h = yield ("hint", ctx)
        for s, v in zip(states, h):
            s["hint"] = v
    return (yield ("strategic", stack(states)))


class Leaves:
    """The states of one decision: encoded ones the network values, and finished runs."""

    def __init__(self):
        self.items: list = []   # an encoded state, or the outcome class of a finished run
        self.ctx: list = []     # (game, HP) of each item, for the battle network's hint

    def add(self, gc, **kw) -> tuple:
        if gc.outcome != UNDECIDED:
            self.items.append(outcome_class(gc))
            self.ctx.append(None)
        else:
            self.items.append(encode(gc, **kw))
            self.ctx.append((gc, kw.get("hp")))
        return ("leaf", len(self.items) - 1)

    def rows(self) -> list:
        return [i for i, s in enumerate(self.items) if isinstance(s, dict)]

    def evaluate(self, hint: bool):
        """Generator: the outcome distribution of every leaf."""
        rows = self.rows()
        probs = yield from evaluate_states([self.items[i] for i in rows], [self.ctx[i] for i in rows], hint)
        return self.distributions(probs, rows)

    def distributions(self, probs: np.ndarray, rows: list) -> np.ndarray:
        """Outcome distribution of every leaf: the network's, or one-hot for a finished run."""
        out = np.zeros((len(self.items), N_CLASSES), np.float32)
        if rows:
            out[rows] = probs
        for i, s in enumerate(self.items):
            if not isinstance(s, dict):
                out[i, s] = 1.0
        return out


def backup(node, values: np.ndarray) -> float:
    kind, arg = node
    if kind == "leaf":
        return float(values[arg])
    got = [backup(c, values) for c in arg]
    return max(got) if kind == "max" else sum(got) / len(got)


def elite_nodes(gc, options) -> np.ndarray:
    """Which of a map screen's options enter an elite node (the burning elite too)."""
    out = np.zeros(len(options), bool)
    for j, o in enumerate(options):
        if o.label.startswith("x"):
            x, y = map_entering(gc, o.actions[0])
            out[j] = y < 15 and gc.map.get_room_type(x, y) == sts.Room.ELITE
    return out


def single_leaf(node) -> int | None:
    """The leaf of an option that is one state (no random outcome, no choice inside), else None."""
    return node[1] if node[0] == "leaf" else None


@dataclass
class Option:
    actions: list           # executed in order in the real game
    label: str
    node: tuple
    random: bool = False


@dataclass
class Decision:
    options: list = field(default_factory=list)
    leaves: Leaves | None = None
    dists: np.ndarray | None = None       # outcome distribution of every leaf
    values: np.ndarray | None = None      # value of every option
    chosen: int = 0
    prob: float = 1.0                     # probability of the chosen option under the exploration
    policy: str = "net"

    @property
    def option(self) -> Option:
        return self.options[self.chosen]

    def chosen_sample(self):
        """(encoded state, outcome distribution) of the chosen option when it is one state, else None."""
        if self.leaves is None:
            return None
        i = single_leaf(self.option.node)
        if i is None or not isinstance(self.leaves.items[i], dict):
            return None
        return self.leaves.items[i], self.dists[i]


class Planner:
    """Builds and values the options of one screen (one per game; it keeps no state between calls)."""

    def __init__(self, reward: np.ndarray, samples: int = 4, depth: int = 2, max_shop_sets: int = 300,
                 shop_items: int = 3, hint: bool = False):
        self.reward = reward
        self.hint = hint
        self.samples = samples
        self.depth = depth
        self.max_shop_sets = max_shop_sets
        self.shop_items = shop_items

    # -- one decision (a generator: yields ("strategic", batch), gets the outcome distributions) ---
    def decide(self, gc, actions, pick, elite_bonus: float = 0.0):
        """pick(values) -> (index, probability). Returns a Decision. elite_bonus: added to the values of
        the map options that enter an elite node before pick (directed exploration in training games;
        the Decision keeps the network's values)."""
        actions = filter_actions(gc, actions)
        if len(actions) == 1:
            return Decision([Option([actions[0]], "only", ("leaf", -1))], policy="only")
        leaves = Leaves()
        base = state_hash(encode(gc))
        seeds = [mix(base, j) for j in range(self.samples)]
        screen = gc.screen_state
        if screen == SCREEN.MAP_SCREEN:
            options = [Option([a], f"x{a.idx1}", leaves.add(gc, entering=map_entering(gc, a))) for a in actions]
            options += self._drinks(gc, leaves, seeds)
        elif screen == SCREEN.SHOP_ROOM:
            options = yield from self._shop(gc, actions, leaves, seeds)
        else:
            options = self._generic(gc, actions, leaves, seeds)
        if not options:
            return Decision([Option([actions[0]], "fallback", ("leaf", -1))], policy="fallback")
        dists = yield from leaves.evaluate(self.hint)
        leaf_values = dists @ self.reward
        values = np.array([backup(o.node, leaf_values) for o in options], np.float32)
        if elite_bonus and screen == SCREEN.MAP_SCREEN:
            i, p = pick(values + np.float32(elite_bonus) * elite_nodes(gc, options))
        else:
            i, p = pick(values)
        return Decision(options, leaves, dists, values, i, p)

    def _drinks(self, gc, leaves, seeds) -> list:
        """Potions that work outside battle, drunk on the map (the state after: the map again)."""
        out = []
        for j, p in enumerate(gc.potion_slots):
            if p in DRINKABLE:
                a = sts.GameAction(0x80000000 | j)
                if a.isValidAction(gc):
                    node = self.expand(gc, [a], seeds if DRINKABLE[p] else seeds[:1], 0, SCREEN.MAP_SCREEN, leaves)
                    if node is not None:
                        out.append(Option([a], _desc(gc, a), node, DRINKABLE[p]))
        return out

    def _generic(self, gc, actions, leaves, seeds) -> list:
        screen = gc.screen_state
        options = []
        for a in self._with_potion_swaps(gc, actions):
            macro = a if isinstance(a, list) else [a]
            rnd = is_random(gc, macro[-1])
            node = self.expand(gc, macro, seeds if rnd else seeds[:1], 0, screen, leaves)
            if node is not None:
                options.append(Option(macro, " + ".join(_desc(gc, m) for m in macro), node, rnd))
        return options

    def _with_potion_swaps(self, gc, actions) -> list:
        """On a reward screen with every potion slot taken, a potion is an option per slot: drop the
        potion there, take the new one (5.9: a potion is dropped only to make room)."""
        if gc.screen_state != SCREEN.REWARDS or potion_free_slot(gc) or gc_has(gc, "SOZU"):
            return list(actions)
        out = []
        slots = gc.potion_slots
        for a in actions:
            if a.rewards_action_type != RAT.POTION:
                out.append(a)
                continue
            for j, p in enumerate(slots):
                if p not in (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID):
                    drop = sts.GameAction(0xC0000000 | j)
                    if drop.isValidAction(gc):
                        out.append([drop, a])
        return out

    # -- execution on honest copies ------------------------------------------------------------
    def expand(self, gc, macro, seeds, depth, stop, leaves):
        """The tree of what executing macro from gc leads to, on one honest copy per seed."""
        kids = []
        for s in seeds:
            c = sts.bot.resampled_copy(gc, s)
            ok = True
            for a in macro:
                if c.outcome != UNDECIDED or not a.isValidAction(c):
                    ok = False
                    break
                a.execute(c)
            if ok:
                kids.append(self.settle(c, depth, stop, s, leaves))
        if not kids:
            return None
        return kids[0] if len(kids) == 1 else ("mean", kids)

    def settle(self, c, depth, stop, seed, leaves):
        """Play the copy on to the state after the decision: rules and lone actions are taken, a
        choice inside the option is expanded (max over its options) while depth allows."""
        for _ in range(40):
            if c.outcome != UNDECIDED:
                return leaves.add(c)
            screen = c.screen_state
            if screen in STOP_SCREENS or screen == stop and screen != SCREEN.EVENT_SCREEN:
                return leaves.add(c)
            if screen == SCREEN.EVENT_SCREEN and c.cur_event == sts.Event.MATCH_AND_KEEP and screen == stop:
                return leaves.add(c)
            acts = sts.GameAction.getAllActionsInState(c)
            if not acts:
                return leaves.add(c)
            forced = rule_action(c, acts)
            if forced is not None:
                forced.execute(c)
                continue
            acts = filter_actions(c, acts)
            if len(acts) == 1:
                acts[0].execute(c)
                continue
            if depth >= self.depth:
                return leaves.add(c)
            s2 = mix(seed, 101 + depth)
            kids = [self.expand(c, [a], [s2], depth + 1, screen, leaves) for a in acts]
            kids = [k for k in kids if k is not None]
            return ("max", kids) if kids else leaves.add(c)
        return leaves.add(c)

    # -- the shop: sets of purchases, then leave ------------------------------------------------
    def _shop(self, gc, actions, leaves, seeds):
        shop = gc.screen_state_info.shop
        prices = list(shop.prices)
        leave = next((a for a in actions if a.rewards_action_type == RAT.SKIP), None)
        if leave is None:
            return self._generic(gc, actions, leaves, seeds)
        items, single = [], []
        removal = None
        for a in actions:
            t = a.rewards_action_type
            if t == RAT.CARD:
                items.append((1, [a], prices[a.idx1], False))
            elif t == RAT.POTION:
                if potion_free_slot(gc):
                    items.append((3, [a], prices[10 + a.idx1], False))
            elif t == RAT.RELIC:
                c = sts.bot.resampled_copy(gc, seeds[0])
                a.execute(c)
                if c.screen_state == SCREEN.SHOP_ROOM:
                    items.append((2, [a], prices[7 + a.idx1], True))
                else:
                    single.append(a)  # opens a screen of its own (a bottle, Orrery): bought alone
            elif t == RAT.CARD_REMOVE:
                removal = a
        if removal is not None:
            # First which card to remove: each one, then leave; the best goes into the sets.
            c = sts.bot.resampled_copy(gc, seeds[0])
            removal.execute(c)
            picks = sts.GameAction.getAllActionsInState(c) if c.screen_state == SCREEN.CARD_SELECT else []
            if picks:
                pre = Leaves()
                nodes = [self.expand(gc, [removal, p, leave], seeds[:1], 0, None, pre) for p in picks]
                vals = (yield from pre.evaluate(self.hint)) @ self.reward
                best = max(range(len(picks)), key=lambda i: -1e9 if nodes[i] is None else backup(nodes[i], vals))
                items.insert(0, (0, [removal, picks[best]], shop.remove_cost or 0, False))
        items.sort(key=lambda it: it[0])  # removal first (the card index stays right), relics, cards, potions
        sets = [()]
        for k in range(1, self.shop_items + 1):
            for combo in itertools.combinations(range(len(items)), k):
                if sum(items[i][2] for i in combo) <= gc.gold:
                    sets.append(combo)
                if len(sets) >= self.max_shop_sets:
                    break
            if len(sets) >= self.max_shop_sets:
                break
        options = []
        for combo in sets:
            macro = [a for i in combo for a in items[i][1]] + [leave]
            rnd = any(items[i][3] for i in combo)
            node = self.expand(gc, macro, seeds if rnd else seeds[:1], 0, None, leaves)
            if node is not None:
                label = "leave" if not combo else " + ".join(_desc(gc, items[i][1][0]) for i in combo)
                options.append(Option(macro, label, node, rnd))
        for a in single:
            node = self.expand(gc, [a], seeds, 0, None, leaves)
            if node is not None:
                options.append(Option([a], _desc(gc, a), node, True))
        return options


def _desc(gc, a) -> str:
    try:
        return a.getDesc(gc)
    except Exception:
        return str(a.bits)
