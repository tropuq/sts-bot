"""The learned deck builder (PLAN.md 14.2, "Osobny budowniczy talii", "Budowniczy uczony").

A small game of deck building only, without the map: per act the events of stsbot.strategy.projection's
world (card rewards of hallway fights and the shop, an elite's, upgrades, removals, relics, in a random
order, the offers drawn from the engine's pools by the episode's own generator), and at the act's end
the boss's three rares and, after acts 1 and 2, one of three boss relics. The builder decides which card
to take (or none), which card to upgrade or remove (or none) and which boss relic to take.

The judge is the battle network, at full HP and without potions, on one fixed seed (the test of
2026-11-02, scripts/deck_judge.py: its forecast ranks decks as played fights do):

  - at the end of every act the act's boss (the mean over the act's three), at A20 both act-3 bosses,
    and after act 3 the Heart, worth `heart` bosses: the episode's score adds, for every boss, the chance
    of beating it and all bosses before it (the expected number of bosses beaten in a row);
  - halfway through every act the deck of that moment against the act's three elites and one strong
    hallway fight: the mean HP lost (a loss counts as all of it, as a fraction of max HP) is taken off the
    score with weight `kappa`. The greedy builder (stsbot.strategy.deckjudge) reached the act-3 boss with
    9 HP less; the cost of the way is only a penalty, not carried HP, since a chain of forecasts adds
    their errors up (the games with a fight model, PLAN.md 14.2).

It learns like TD-Gammon: a value network V(the deck and relics after a choice, the act, what is left of
it) predicts the score still to come from there (the bosses ahead counted from now, as if alive), the
builder takes the option with the highest V (in training now and then a random one), and V learns from
the episodes' scores (Monte Carlo returns). Every option can be valued, so no policy network or MCTS is
needed; a search on top (the mean V over a few draws of the next offer) can come later.

Episodes are generators of requests, so many run in lockstep and every round sends one call per kind:

    ("value", [features, ...])  -> V of each afterstate
    ("judge", [rows, ...])      -> (P(win), expected HP fraction after the fight) of each battle row, and with the world's
                                   forecast_state P(each potion slot still full at the end) [n, 5]

Fair play: nothing here reads a real game's hidden state; the episode's own generator draws the offers.
"""
from __future__ import annotations

import random

import numpy as np
import slaythespire as sts

from stsbot.scenarios import ENCOUNTERS, ROOM
from stsbot.strategy.hint import FIGHTS, HINT_SEED
from stsbot.strategy.projection import _RELIC_POOLS, _UNREMOVABLE, DEFAULTS as PROJ, card_reward, pool, relic_offer

BOT = sts.bot
ME = sts.MonsterEncounter
RID = sts.RelicId
TYPE = sts.CardType
RAR = sts.CardRarity
BOSSES = {1: [ME.HEXAGHOST, ME.SLIME_BOSS, ME.THE_GUARDIAN], 2: [ME.AUTOMATON, ME.COLLECTOR, ME.CHAMP],
          3: [ME.AWAKENED_ONE, ME.TIME_EATER, ME.DONU_AND_DECA]}
BOSS_FLOOR = {1: 16, 2: 33, 3: 50, 4: 55}
MID_FLOOR = {1: 8, 2: 25, 3: 42}
# the act's three elites and its first strong hallway fight (stsbot.strategy.hint.FIGHTS)
WAY = {a: [(getattr(ME, n), sts.Room.ELITE if i < 3 else sts.Room.MONSTER) for i, n in enumerate(FIGHTS[a][:4])]
       for a in (1, 2, 3)}
N_SCALARS = 11
BOSS = N_SCALARS + 1  # one more entry of a feature's scalars, for the network's own embedding: the boss a player sees on the map (boss_index), 0: none
GOLD = N_SCALARS + 2  # one more entry: with gold_carry the purse / GOLD_SCALE, the input of the network's own layer (make_net gold=1)
HP = N_SCALARS + 3  # one more entry: with hp_input the share of max HP the player has now, the input of the network's own layer (make_net hp=1)
KEYS = N_SCALARS + 4  # three more: with keys the ruby, emerald and sapphire keys held (0/1), the input of the network's own layer (make_net keys=1)
POTS = N_SCALARS + 7  # one per potion id: with potions how many of it the player holds, the input of the network's own layer (make_net potions=1)
N_POTIONS = len(sts.Potion.__members__)
N_FEAT_SCALARS = N_SCALARS + 4  # the length of a feature's scalars; with keys or potions they are longer (wide_scalars)
WIDE_SCALARS = POTS + N_POTIONS


def wide_scalars(f: dict) -> np.ndarray:
    """f's scalars with room for the keys and the potions (KEYS, POTS); batch pads shorter ones with zeros."""
    s = f["scalars"]
    if len(s) < WIDE_SCALARS:
        s = f["scalars"] = np.concatenate([s, np.zeros(WIDE_SCALARS - len(s), np.float32)])
    return s


# N4 (PLAN.md 14.2, "Decyzja użytkownika (2026-11-11 09:56)"): the ascension modifiers a real game may turn off, the
# user's choice; a network with asc (make_net asc=1) sees, after the potions, one entry per level: 1 when its modifier is
# off in this game. Full A20 is all zeros, so the samples of older runs (shorter scalars, padded with zeros) are A20's.
ASC_LEVELS = (2, 3, 4, 6, 7, 8, 9, 10, 13, 14, 16, 20)
ASC = WIDE_SCALARS
ASC_SCALARS = ASC + len(ASC_LEVELS)


def asc_scalars(f: dict, off) -> np.ndarray:
    """f's scalars with room for the modifiers (wide_scalars too), and off (one bool per ASC_LEVELS) written there."""
    s = wide_scalars(f)
    if len(s) < ASC_SCALARS:
        s = f["scalars"] = np.concatenate([s, np.zeros(ASC_SCALARS - len(s), np.float32)])
    s[ASC:ASC_SCALARS] = np.asarray(off, np.float32)
    return s


# N2 step c (1) (PLAN.md 14.2, "Decyzja sesji (09:20)"): the fight judge's forecasts of the fights ahead for the deck after
# an option (stsbot.strategy.deck_net.DeckPolicy.judge_forecasts). A network with judge_in (make_net judge_in=1) sees, after
# the modifiers, a flag (1: the forecasts are there) and the logits / 4 of winning against the boss ahead, the elites of its
# act (their mean) and the Heart at full HP (within -4..4). Older samples (shorter scalars, padded with zeros) have neither: the layer has no
# bias, so they add nothing to the token and teach the layer nothing.
JUDGE = ASC_SCALARS
JUDGE_SCALARS = JUDGE + 4


def judge_scalars(f: dict, vals) -> np.ndarray:
    """f's scalars with room for the judge's forecasts (asc_scalars' room too, zeros there: full A20), the flag and vals written."""
    s = wide_scalars(f)
    if len(s) < JUDGE_SCALARS:
        s = f["scalars"] = np.concatenate([s, np.zeros(JUDGE_SCALARS - len(s), np.float32)])
    s[JUDGE] = 1.0
    s[JUDGE + 1:JUDGE_SCALARS] = np.asarray(vals, np.float32)
    return s


# The user's decision (PLAN.md 14.2, "Trzecia analiza", 2026-11-12 23:01 and 23:32): the map stays a single path per
# node, and with it come the elites, shops and campfires of the part of the act's map still reachable ahead (from a path's
# first room at a path decision, after the room the player is in at the others). A network with tree_in (make_net
# tree_in=1) sees, after the judge's forecasts, a flag (1: the counts are there) and the counts / 10. Older samples
# (shorter scalars, zeros) have neither: the layer has no bias, so they add nothing and teach it nothing.
TREE = JUDGE_SCALARS
TREE_SCALARS = TREE + 4
TREE_ROOMS = ("ELITE", "SHOP", "REST")


def tree_scalars(f: dict, counts) -> np.ndarray:
    """f's scalars with room for the counts ahead (the judge's room too, zeros there), the flag and counts / 10 written."""
    s = wide_scalars(f)
    if len(s) < TREE_SCALARS:
        s = f["scalars"] = np.concatenate([s, np.zeros(TREE_SCALARS - len(s), np.float32)])
    s[TREE] = 1.0
    s[TREE + 1:TREE_SCALARS] = np.asarray(counts, np.float32) / 10.0
    return s


def map_reach(m, x: int, y: int, memo: dict) -> frozenset:
    """The act's map nodes reachable from (x, y) up to its last floor, (x, y) among them."""
    if (x, y) not in memo:
        out = {(x, y)}
        if y < MAP_FLOORS - 1:
            for nx in m.edges(x, y):
                out |= map_reach(m, nx, y + 1, memo)
        memo[(x, y)] = frozenset(out)
    return memo[(x, y)]


def map_ahead(m, x: int, y: int, memo: dict) -> frozenset:
    """The nodes still ahead of a player on (x, y), (x, y) not among them; before the act's first floor (y < 0) every
    node of the map; on the last floor or past it none."""
    if y < 0:
        firsts = [nx for nx in range(7) if str(m.get_room_type(nx, 0)).split(".")[-1] != "NONE"]
        return frozenset().union(*(map_reach(m, nx, 0, memo) for nx in firsts))
    if y >= MAP_FLOORS - 1:
        return frozenset()
    return frozenset().union(*(map_reach(m, nx, y + 1, memo) for nx in m.edges(x, y)))


def tree_counts(m, nodes) -> tuple:
    """(elites, shops, campfires) among these map nodes; the burning elite is an elite room."""
    kinds = [str(m.get_room_type(x, y)).split(".")[-1] for x, y in nodes]
    return tuple(sum(k == r for k in kinds) for r in TREE_ROOMS)
PRE = N_SCALARS  # one more entry of a feature's scalars, not a network input: 1 before the episode's checkpoint fight,
# or with boss_acts the number of fights behind
MAX_UP = 2  # upgrade levels told apart (Searing Blow's higher ones count as 2)

# rewards, elites, upgrades, removals, relics: per act, as the projection's (what our games average);
# heart: the Heart's worth in bosses; kappa: the weight of the HP lost on the way.
BUILDER_DEFAULTS = {"rewards": PROJ["rewards"], "elites": PROJ["elites"], "upgrades": PROJ["upgrades"],
                    "removals": PROJ["removals"], "relics": PROJ["relics"], "heart": 2.0, "kappa": 0.5}


def _counts(x: float, rng: random.Random) -> int:
    n = int(x)
    return n + (rng.random() < x - n)


def fight_row(c, act: int, enc, room, floor: int, hp: float | None = None, potions: bool = False) -> dict:
    """The battle network's input for a fight of c's deck and relics: full HP (hp: that share of max HP), no potions
    (potions: the ones c holds), this act, room and floor, Neow's Lament spent. Changes c's HP, room, act and floor."""
    from stsbot.battle import LAYOUT
    if any(r.id == RID.NEOWS_LAMENT for r in c.relics):
        c.set_relic_value(RID.NEOWS_LAMENT, 0)
    c.cur_hp = c.max_hp if hp is None else max(1, min(c.max_hp, round(c.max_hp * hp)))
    c.cur_room = room
    c.act = act
    c.floor_num = floor
    x = BOT.encode(BOT.battle_for_encounter(c, enc), False)
    if not potions:
        pots = x["potions"]
        pots[pots > 0] = int(sts.Potion.EMPTY_POTION_SLOT)
        x["player_floats"][:, LAYOUT["player_float_names"].index("potion_count")] = 0.0
    return x


KEY_NAMES = ("ruby", "emerald", "sapphire")  # scalars[KEYS:KEYS + 3], in this order


def fair_smith(values: np.ndarray, groups: list, share: float) -> np.ndarray:
    """A campfire's values with smith worth mean ** (1 - share) * best ** share of its upgrades' values (geometric between the
    mean upgrade and the best one): the best of a dozen noisy values is mostly noise. The best upgrade stands for smith, the
    others a hair below it, as they are one action; the card itself is chosen with them."""
    out = np.array(values, dtype=np.float64)
    ups = [i for i, g in enumerate(groups) if g == "smith"]
    if not ups:
        return out
    v = np.maximum(out[ups], 1e-12)
    smith = float(np.mean(v)) ** (1.0 - share) * float(np.max(v)) ** share
    out[ups] = smith * (1 - 1e-9)
    out[ups[int(np.argmax(v))]] = smith
    return out


def potion_counts(names) -> np.ndarray:
    """scalars[POTS:] for potions held: how many of each potion id."""
    out = np.zeros(N_POTIONS, np.float32)
    for n in names:
        out[int(getattr(sts.Potion, n))] += 1.0
    return out


def deck_list(c) -> list:
    return [(int(x.id), min(x.upgrade_count, MAX_UP)) for x in c.deck]


def features(deck: list, relics: list, act: int, left: dict, total: int, max_hp: int, gold: float = 0.0) -> dict:
    """The value network's input for an afterstate: the deck [(card id, upgrades)], the relics' ids, the
    act and what is left of it (left: rewards, elites, upgrades, removals, relics still to come); gold: the purse,
    with gold_carry only (else 0)."""
    s = np.zeros(N_FEAT_SCALARS, np.float32)
    s[GOLD] = gold / GOLD_SCALE
    s[act - 1] = 1.0
    done = total - sum(left.values())
    s[3] = done / max(1, total)
    s[4] = left["r"] / 10
    s[5] = left["e"] / 2
    s[6] = left["u"] / 4
    s[7] = left["x"] / 2
    s[8] = left["l"] / 3
    s[9] = len(deck) / 40
    s[10] = max_hp / 100
    return {"cards": [cid * (MAX_UP + 1) + up for cid, up in deck], "relics": list(relics), "scalars": s}


# boss relics whose cost the small game does not have: no gold, no potions, no campfires, upgrades come anyway
_FREE_BOSS_RELICS = {RID.ECTOPLASM, RID.SOZU, RID.COFFEE_DRIPPER, RID.FUSION_HAMMER}
# with relic_costs (PLAN.md 14.2, "Koszty reliktów w małej grze"): their cost needs HP or potions in this world
_NO_COST_YET = {RID.SOZU, RID.COFFEE_DRIPPER}
# with relic_costs: the share of an act's events left with such a relic, from the 200 games of heart1 alone
# (games-baseline-mix-heart1-mcts1000, acts 2 and 3): 55% of upgrades at campfires; at shops 54% of removals,
# 13% of card rewards and 13% of relics
EVENTS_KEPT = {RID.FUSION_HAMMER: {"u": 0.45}, RID.ECTOPLASM: {"r": 0.87, "x": 0.46, "l": 0.87}}
CURSES = [getattr(sts.CardId, n) for n in "REGRET INJURY SHAME PARASITE NORMALITY DOUBT WRITHE PAIN DECAY CLUMSY".split()]
CHEST_DRAWS = 4


def events_kept(held) -> dict:
    """With relic_costs: the share left of each kind of an act's events (r, u, x, l), given the relics held."""
    return {k: v for r, kept in EVENTS_KEPT.items() if r in held for k, v in kept.items()}


ACT_FIRST_FLOOR = {1: 1, 2: 18, 3: 35}
# the shop (HeartEpisode, cfg["shops"]): the mean gold at its door in heart1's games, the engine's prices without colorless cards
# and shop relics, A16's 10% on cards (PLAN.md 14.2, "Sklep w małej grze")
SHOP_GOLD = {1: 201, 2: 261, 3: 325, 4: 244}
# with gold_carry (PLAN.md 14.2, "Złoto w małej grze"): one purse from shop to shop instead of a budget per visit, so that gold not
# spent is worth what later shops sell. A20's start and what heart1's games earn per act reached (fights, events, chests), spread over
# the act: a card reward or a relic event one share, an elite two, the boss five; Maw Bank 12 more per event until a shop takes gold.
# Prices as the engine's shop: Membership Card halves them, The Courier takes 20% off, Smiling Mask's removal costs 50.
START_GOLD = 99
ACT_GOLD = {1: 311, 2: 242, 3: 188}
GOLD_SHARES = {"r": 1, "e": 2, "l": 1}
BOSS_GOLD_SHARES = 5
GOLD_SCALE = 300.0
SHOP_CARDS = (TYPE.ATTACK, TYPE.ATTACK, TYPE.SKILL, TYPE.SKILL, TYPE.POWER)
CARD_PRICE = {RAR.COMMON: 50, RAR.UNCOMMON: 75, RAR.RARE: 150}
RELIC_PRICE = {"common": 150, "uncommon": 250, "rare": 300, "shop": 150}
# with world_relics, the relics no deck of the small game had (PLAN.md 14.2, "Brakujące relikty w małej grze"). From heart1's 200 games,
# per game reaching the act: what events and their fights give, and for a world without shops what shops sell (act 4's under act 3)
EVENT_RELICS = {1: ((RID.ODD_MUSHROOM, 0.07),), 2: ((RID.MUTAGENIC_STRENGTH, 0.14), (RID.RED_MASK, 0.11), (RID.NECRONOMICON, 0.06)),
                3: ((RID.RED_MASK, 0.09),)}
BOUGHT_RELICS = {1: ((RID.CLOCKWORK_SOUVENIR, 0.02), (RID.TOOLBOX, 0.02), (RID.BRIMSTONE, 0.02), (RID.LEES_WAFFLE, 0.01),
                     (RID.SLING_OF_COURAGE, 0.01), (RID.ORRERY, 0.005)),
                 2: ((RID.LEES_WAFFLE, 0.036), (RID.ORRERY, 0.036), (RID.TOOLBOX, 0.024), (RID.BRIMSTONE, 0.018),
                     (RID.CLOCKWORK_SOUVENIR, 0.018), (RID.ORANGE_PELLETS, 0.018)),
                 3: ((RID.CLOCKWORK_SOUVENIR, 0.117), (RID.TOOLBOX, 0.108), (RID.ORANGE_PELLETS, 0.082), (RID.MEDICAL_KIT, 0.045),
                     (RID.ORRERY, 0.045), (RID.LEES_WAFFLE, 0.027))}
# the shop's third relic, as in a game, without those that do nothing here: potions, card rewards' colours; Dolly's Mirror with
# dollys_mirror (its copy of a card is a decision of the network, HeartEpisode.mirror)
SHOP_RELICS = tuple(getattr(RID, n) for n in "SLING_OF_COURAGE HAND_DRILL TOOLBOX CHEMICAL_X LEES_WAFFLE ORRERY ORANGE_PELLETS "
                    "CLOCKWORK_SOUVENIR FROZEN_EYE THE_ABACUS MEDICAL_KIT STRANGE_SPOON MEMBERSHIP_CARD BRIMSTONE".split())


def known_relics(cfg: dict) -> frozenset:
    """The relics a network of this world can have met in its small game. Any other relic's embedding never learned, so
    its value is noise: Prismatic Shard, Cauldron, Dolly's Mirror without dollys_mirror (stsbot.strategy.deck_net does not buy them)."""
    world = cfg.get("world_relics")
    out = {r for k in ("common", "rare", "uncommon_all" if world else "uncommon", "boss_all") for r in _RELIC_POOLS[k]}
    if world:
        out |= set(SHOP_RELICS) | {r for rows in (*EVENT_RELICS.values(), *BOUGHT_RELICS.values()) for r, _ in rows}
    if world and cfg.get("dollys_mirror"):
        out.add(RID.DOLLYS_MIRROR)
    return frozenset(out)


BOTTLES = {RID.BOTTLED_FLAME: TYPE.ATTACK, RID.BOTTLED_LIGHTNING: TYPE.SKILL, RID.BOTTLED_TORNADO: TYPE.POWER}


class Episode:
    """One episode of deck building from a start (a GameContext; honest copies only)."""

    def __init__(self, start, seed: int, cfg: dict, mode: str = "learn", eps: float = 0.1):
        self.c = BOT.resampled_copy(start, seed)
        self.rng = random.Random(seed)
        self.cfg = cfg
        self.mode = mode  # learn (eps-greedy), greedy, random
        self.eps = eps
        self.trace = []   # ("d", features) | ("boss", p, worth) | ("way", loss)
        self.stats = {"decisions": 0, "skips": 0, "bosses": [], "heart": 0.0, "way": [], "shop": {"cards": 0, "relics": 0, "removals": 0, "potions": 0}}
        self.pre = False  # what scalars[PRE] says (HeartEpisode)
        self.look = None  # HeartEpisode.looked_values: {"rollouts": n, "depth": (low, high)}
        self.factor = 0   # the card rarity offset, for looked_values
        self.random_start = 0  # the first so many decisions are random (`--random-start`); stats["start"] says where that left the deck
        self.boss_seen = 0  # scalars[BOSS] of this act's decisions (HeartEpisode, see_boss)
        self.force_card = None  # this card (a CardId) instead of the first card reward's choice (`--force-card`); stats["start"] as above
        self.card_picker = None  # who chooses at card rewards instead of the network (HeartEpisode, `--heart1-cards`, evaluation only)
        self.plan = None  # {"sigma", "rng", "bias": {}}: this episode's own plan (`--plan-noise`, learning only), see plan_bonus
        self.hp_seen = self.c.cur_hp / max(1, self.c.max_hp)  # scalars[HP] with hp_input: the share of max HP now (HeartEpisode)
        self.keys = dict.fromkeys(KEY_NAMES, False)  # with keys: which keys are held (HeartEpisode)
        self.potions = []  # with potions: the names of the potions held (HeartEpisode)

    # ------------------------------------------------------------------ choices
    def choose(self, options: list, feats: list, values=None, groups: list | None = None):
        """Generator: the index of the option taken (options are callables that apply it to self.c); values: the options'
        values if they are known already, else the network's. groups: the kind of each option (a campfire's rest or smith, a
        boss relic, a shop's cards, relics, potions, removal or leaving); with the world's explore_kinds, in learning that share
        of such decisions takes the network's best option of a group drawn uniformly, so that every kind is tried in every deck."""
        self.stats["decisions"] += 1
        for f in feats:  # what the purse holds after the option: a shop's options say what they cost
            self.stamp(f, f.pop("spent", 0))
        share = float(self.cfg.get("explore_kinds", 0.0))
        explore = self.mode == "learn" and groups is not None and share > 0 and len(set(groups)) > 1 and self.rng.random() < share
        if self.mode == "random" or (self.mode == "learn" and self.rng.random() < self.eps) or self.stats["decisions"] <= self.random_start:
            j = self.rng.randrange(len(options))
        elif explore:
            v = np.asarray(values if values is not None else (yield ("value", feats)), np.float64)
            g = self.rng.choice(sorted(set(groups), key=str))
            j = int(np.argmax(np.where(np.array([x == g for x in groups]), v, -np.inf)))
            self.stats["explored"] = self.stats.get("explored", 0) + 1
        else:
            v = values if values is not None else (yield ("value", feats))
            j = int(np.argmax(v))
            if self.plan is not None:
                plain = j
                j = int(np.argmax(np.log(np.maximum(np.asarray(v, np.float64), 1e-4)) + [self.plan_bonus(f) for f in feats]))
                self.stats["plan_changed"] = self.stats.get("plan_changed", 0) + (j != plain)
        options[j]()
        self.trace.append(("d", feats[j]))
        if self.stats["decisions"] == self.random_start:
            self.stats["start"] = {"input": feats[j], "deck": [x.id.name for x in self.c.deck]}
        return j

    def stamp(self, f: dict, spent: float = 0) -> dict:
        """f, with what an input of this moment says besides the deck and the act: the stage (PRE), the boss on the map (BOSS),
        with gold_carry the purse after spent (GOLD), with hp_input the share of max HP the player has (HP)."""
        s = f["scalars"]
        s[PRE] = float(self.pre)
        s[BOSS] = self.boss_seen
        if self.cfg.get("gold_carry"):
            s[GOLD] = (self.c.gold - spent) / GOLD_SCALE
        if self.cfg.get("hp_input"):
            s[HP] = f.pop("hp_after", self.hp_seen)
        if self.cfg.get("keys") or self.cfg.get("potions"):
            s = wide_scalars(f)
        if self.cfg.get("keys"):
            s[KEYS:KEYS + 3] = f.pop("keys_after", [float(self.keys[k]) for k in KEY_NAMES])
        if self.cfg.get("potions"):
            s[POTS:POTS + N_POTIONS] = potion_counts(f.pop("potions_after", self.potions))
        if self.cfg.get("map"):
            f.setdefault("path", self.path_tokens())
            f.setdefault("head", -1)
        return f

    def plan_bonus(self, f: dict) -> float:
        """What this episode's plan adds to an option's log value: a bias for each card and relic, drawn once for the whole episode.
        Every choice leans the same way, so a deck follows one other plan, where exploring at random leaves scattered choices that
        add up to none (PLAN.md 14.2, "Szum na całą talię"). An option that adds a card gains its bias, one that removes it loses it."""
        p, total = self.plan, 0.0
        for k in [c // (MAX_UP + 1) for c in f["cards"]] + [-1 - r for r in f["relics"]]:
            if k not in p["bias"]:
                p["bias"][k] = p["rng"].gauss(0.0, p["sigma"])
            total += p["bias"][k]
        return total

    def _relics(self) -> list:
        return [int(r.id) for r in self.c.relics]

    def card_choice(self, cards: list, act: int, left: dict, total: int):
        deck, relics, mh = deck_list(self.c), self._relics(), self.c.max_hp
        forced = self.force_card is not None
        if forced:
            cards, self.force_card = [sts.Card(self.force_card, 0)], None
            self.random_start = self.stats["decisions"] + 1
        opts, feats = [], []
        for card in cards:
            opts.append(lambda card=card: self.c.obtain_card(card))
            feats.append(features(deck + [(int(card.id), min(card.upgrade_count, MAX_UP))], relics, act, left, total, mh))
        if not forced:
            opts.append(lambda: None)
            feats.append(features(deck, relics, act, left, total, mh))
        values = None
        if self.card_picker and not forced:
            values = np.zeros(len(opts))
            values[self.card_picker(self.c, cards, ACT_FIRST_FLOOR[act] + round(15 * (1 - sum(left.values()) / max(1, total))),
                                    BOSSES[act][self.seed_base // 3 ** act % len(BOSSES[act])])] = 1.0
        if self.look and not forced:
            decks = [deck + [(int(x.id), min(x.upgrade_count, MAX_UP))] for x in cards] + [deck]
            values = yield from self.looked_values(decks, feats, act, left, total, relics, mh)
        j = yield from self.choose(opts, feats, values)
        self.stats["skips"] += j == len(cards)

    def deck_edit(self, kind: str, act: int, left: dict, total: int, must: bool = False):
        """Upgrade ("u"), remove ("x") or transform and upgrade ("t": what it becomes is not known yet, so valued
        as a removal) one card of the player's choice, or none unless the player must."""
        cards = list(self.c.deck)
        deck, relics, mh = deck_list(self.c), self._relics(), self.c.max_hp
        seen, opts, feats = set(), [], []
        for i, card in enumerate(cards):
            key = (int(card.id), card.upgrade_count)
            if key in seen:
                continue
            if kind == "u" and (not card.upgradable or card.type in (TYPE.CURSE, TYPE.STATUS)):
                continue
            if kind in "xt" and card.id in _UNREMOVABLE:
                continue
            seen.add(key)
            after = list(deck)
            if kind == "u":
                after[i] = (after[i][0], min(card.upgrade_count + 1, MAX_UP))

                def apply(i=i, card=card):
                    self.c.remove_card(i)
                    self.c.obtain_card(sts.Card(card.id, card.upgrade_count + 1))
            elif kind == "t":
                del after[i]

                def apply(i=i, card=card):
                    self.c.remove_card(i)
                    self.c.obtain_card(self.transformed(card))
            else:
                del after[i]

                def apply(i=i):
                    self.c.remove_card(i)
            opts.append(apply)
            feats.append(features(after, relics, act, left, total, mh))
        if not opts:
            return
        if not must:
            opts.append(lambda: None)
            feats.append(features(deck, relics, act, left, total, mh))
        yield from self.choose(opts, feats)

    def transformed(self, card):
        """What a card becomes, as GameContext::getTransformedCard with Astrolabe's upgrade."""
        if card.type == TYPE.CURSE:
            return sts.Card(self.rng.choice([c for c in CURSES if c != card.id]), 0)
        return sts.Card(self.rng.choice([c for r in (RAR.COMMON, RAR.UNCOMMON, RAR.RARE) for c in pool(r) if c != card.id]), 1)

    def boss_offer(self, n: int) -> list:
        held = {r.id for r in self.c.relics}
        if self.cfg.get("relic_costs"):
            free = _NO_COST_YET - {RID.SOZU} if self.cfg.get("fight_potions") else _NO_COST_YET
            if self.cfg.get("world_relics"):
                free = free - {RID.COFFEE_DRIPPER}
            return relic_offer(held | free, "boss_all", n, self.rng)
        return relic_offer(held | (_FREE_BOSS_RELICS if self.cfg.get("no_free_relics") else set()), "boss", n, self.rng)

    def boss_relic(self, act: int, left: dict, total: int):
        offer = self.boss_offer(3)
        if not offer:
            return
        deck, relics, mh = deck_list(self.c), self._relics(), self.c.max_hp
        opts = [lambda r=r: self.c.obtain_relic(r) for r in offer]
        feats = [features(deck, relics + [int(r)], act, left, total, mh) for r in offer]
        if self.cfg.get("relic_skip"):  # the engine's screen has a skip too
            opts.append(lambda: None)
            feats.append(features(deck, relics, act, left, total, mh))
        j = yield from self.choose(opts, feats, groups=list(range(len(opts))))
        if j == len(offer):
            self.stats["relic_skips"] = self.stats.get("relic_skips", 0) + 1
            return
        if self.cfg.get("relic_costs"):
            yield from self.relic_screen(offer[j], act, left, total)

    def relic_screen(self, relic, act: int, left: dict, total: int):
        """What the engine leaves to a screen when a boss relic is taken: the cards to remove or to transform, the
        relics or the card of its rewards. Its potion and gold are not in this world."""
        c = self.c
        if relic == RID.EMPTY_CAGE:
            for _ in range(2):
                yield from self.deck_edit("x", act, left, total, must=True)
        elif relic == RID.ASTROLABE:
            for _ in range(3):
                yield from self.deck_edit("t", act, left, total, must=True)
        elif relic == RID.CALLING_BELL:
            for tier in ("common", "uncommon", "rare"):
                offer = relic_offer({r.id for r in c.relics}, tier, 1, self.rng)
                if offer:
                    c.obtain_relic(offer[0])
        elif relic == RID.TINY_HOUSE:
            cards, _ = card_reward({r.id for r in c.relics}, c.asc(12), sts.Room.BOSS, act, 0, self.rng)
            yield from self.card_choice(cards, act, left, total)
        elif relic == RID.ORRERY:
            for _ in range(5):
                cards, _ = card_reward({r.id for r in c.relics}, c.asc(12), sts.Room.MONSTER, act, 0, self.rng)
                yield from self.card_choice(cards, act, left, total)
        elif relic == RID.DOLLYS_MIRROR:
            yield from self.mirror(act, left, total)

    def mirror(self, act: int, left: dict, total: int):
        """Generator: Dolly's Mirror's copy of a card of the deck, with its upgrades; the network chooses which."""
        c = self.c
        deck, held, mh = deck_list(c), self._relics(), c.max_hp
        seen, opts, feats = set(), [], []
        for card in c.deck:
            key = (int(card.id), card.upgrade_count)
            if key in seen:
                continue
            seen.add(key)

            def get(card=card):
                c.obtain_card(sts.Card(card.id, card.upgrade_count))
            opts.append(get)
            feats.append(features(deck + [(int(card.id), min(card.upgrade_count, MAX_UP))], held, act, left, total, mh))
        if opts:
            yield from self.choose(opts, feats)

    # ------------------------------------------------------------------ the judge
    def judge(self, fights: list, state: bool = False):
        """Generator: (P(win), expected HP fraction after, 0 when lost) of each (act, encounter, room, floor). With state (world
        forecast_state) each fight starts at the walk's HP with its potions, and a third array says the chance of each potion
        slot being still full at the end."""
        c = BOT.resampled_copy(self.c, HINT_SEED)
        if state:
            for name in self.potions:
                c.obtain_potion(getattr(sts.Potion, name))
        rows = [fight_row(c, a, e, r, f, self.hp_seen if state else None, state and bool(self.potions)) for a, e, r, f in fights]
        res = yield ("judge", rows)
        return tuple(res) if state else tuple(res[:2])

    def forecast_after(self, won: float, frac: float, keep) -> None:
        """With forecast_state, the walk after a forecast fight, as if won: the HP the battle network expects after a win, and each
        potion kept at the network's chance of its slot being still full (drawn from the episode's rng)."""
        self.hp_seen = max(0.05, min(1.0, frac / won)) if won > 1e-6 else 0.05
        self.potions = [name for name, k in zip(self.potions, keep) if self.rng.random() < float(k)]

    def way(self, act: int):
        p, frac = yield from self.judge([(act, e, r, MID_FLOOR[act]) for e, r in WAY[act]])
        loss = float(np.mean(1.0 - frac))
        self.trace.append(("way", loss))
        self.stats["way"].append(loss)

    def boss(self, act: int, second: bool = False, worth: float = 1.0):
        encs = [ME.THE_HEART] if act == 4 else BOSSES[act]
        p, _ = yield from self.judge([(act, e, sts.Room.BOSS, BOSS_FLOOR[act] + second) for e in encs])
        q = float(np.mean(p))
        self.trace.append(("boss", q, worth))
        if act == 4:
            self.stats["heart"] = q
        else:
            self.stats["bosses"].append(q)

    # ------------------------------------------------------------------ the episode
    def play(self):
        """Generator: the whole episode; returns (afterstate features, targets) and the stats."""
        cfg, c = self.cfg, self.c
        factor = c.card_rarity_factor
        asc12 = c.asc(12)
        for act in (1, 2, 3):
            n = {"r": _counts(cfg["rewards"], self.rng), "e": _counts(cfg["elites"], self.rng),
                 "u": _counts(cfg["upgrades"], self.rng), "x": _counts(cfg["removals"], self.rng),
                 "l": _counts(cfg["relics"], self.rng)}
            events = [k for k, m in n.items() for _ in range(m)]
            self.rng.shuffle(events)
            total = len(events)
            left = dict(n)
            for i, ev in enumerate(events):
                if i == total // 2:
                    yield from self.way(act)
                left[ev] -= 1
                held = {r.id for r in c.relics}
                if ev in "re":
                    room = sts.Room.ELITE if ev == "e" else sts.Room.MONSTER
                    cards, factor = card_reward(held, asc12, room, act, factor, self.rng)
                    yield from self.card_choice(cards, act, left, total)
                elif ev in "ux":
                    yield from self.deck_edit(ev, act, left, total)
                else:
                    roll = self.rng.randrange(100)
                    offer = relic_offer(held, "common" if roll < 50 else "rare" if roll > 82 else "uncommon", 1, self.rng)
                    if offer:
                        c.obtain_relic(offer[0])
            if total < 2:
                yield from self.way(act)
            if act == 3:  # the deck that meets the act-3 bosses, for tests with played fights
                self.stats["act3"] = {"deck": [[x.id.name, x.upgrade_count] for x in c.deck],
                                      "relics": [r.id.name for r in c.relics], "max_hp": c.max_hp}
            yield from self.boss(act)
            if act == 3 and c.asc(20):
                yield from self.boss(3, second=True)
            cards, factor = card_reward({r.id for r in c.relics}, asc12, sts.Room.BOSS, act, factor, self.rng)
            yield from self.card_choice(cards, act, left, total)
            if act < 3:
                yield from self.boss_relic(act, left, total)
        yield from self.boss(4, worth=self.cfg["heart"])
        self.stats["deck_size"] = len(c.deck)
        self.stats["powers"] = sum(x.type == TYPE.POWER for x in c.deck)
        out, self.stats["score"] = self.targets()
        return out, self.stats

    def targets(self):
        """Each decision's return: the score of what comes after it, counted from there (as if alive);
        and the whole episode's score."""
        g = 0.0
        out = []
        for item in reversed(self.trace):
            if item[0] == "boss":
                g = item[1] * (item[2] + g)
            elif item[0] == "way":
                g -= self.cfg["kappa"] * item[1]
            else:
                out.append((item[1], g))
        out.reverse()
        return out, g


# ---------------------------------------------------------------------- the Heart alone
# per act: card rewards of hallway fights and the elite's, upgrades, removals (as the projection's, what
# our games average); relics and boss_relics: drawn at the start, as at the entry to act 4, or with
# relics_timed as in a game: the relics spread over the three acts among the other events, and after the
# bosses of the first boss_relics acts a choice of one boss relic out of three; dealt: a lost fight's reward
# per share of the Heart's HP taken (a win is worth 1); checkpoint: the act (or 0) whose boss the deck meets
# before that act's rares (HeartEpisode); no_free_relics: boss relics without a cost here are not offered;
# hp_bonus: a won fight's extra reward per share of max
# HP kept; fights: Heart fights per deck; boss_acts: one digit per act whose boss the deck meets before that act's
# rares, each fight with a network output of its own (12: acts 1 and 2; HeartEpisode); relic_costs: with relics_timed,
# what boss relics cost outside fights and the ones that open a screen are in the world (HeartEpisode); feed_hp: max HP
# per hallway or elite fight with Feed in the deck, as a game carries it from fight to fight (heart1's games: about 1.1);
# entry_hp: with boss_acts the fights start at the share of max HP of ENTRY_HP, not at full HP; act1_elite: with boss_acts
# the first elite of act 1 is played too, before its rewards, with the first of the network's outputs; elite_rewards:
# card rewards before act 1's first elite; hp_carry: how much of that fight's HP reaches act 1's boss; fight_potions: the
# played fights start with potions, as many and of the kinds of heart1's games (HeartEpisode); hallways: the first so many card
# rewards of act 1 come after a played hallway fight; act_elites: the first elite of acts 2 and 3 is played too; act3_second: act
# 3's second boss too; hp_chain: every played fight enters with what the one before it left, as in heart1's games (HP_CHAIN);
# late_hallways: the first so many card rewards of acts 2 and 3 come after a played hallway fight; act1_elites: 2 plays a second elite in act 1;
# see_boss: the network sees the act's boss, as a player does on the map, until that boss is beaten; hp_input: the network sees the
# share of max HP the player has: after the last played fight (LOST_END at most after a lost one), healed at each act's start;
# dollys_mirror: with world_relics a shop's third relic may be Dolly's Mirror, whose copy of a card the network chooses;
# map: the acts are walks over the engine's maps, the network picks the path (HeartEpisode.map_act), rewards, elites,
# upgrades, removals, relics and shops come from its rooms (needs boss_acts 123, relics_timed, hp_chain, hp_input, gold_carry, shops).
# With map (PLAN.md 14.2, "Dwie propozycje użytkownika"): segments: a decision learns each fight ahead weighted by the product of the
# wins between them (heart_builder), so a fight after a loss teaches only the decisions after that loss; promise: the path picked at
# an act's start binds until the act's end or a lost fight; keys: the three keys are the network's choices (the chest's relic or the
# sapphire, recall at campfires, the burning elite with its buff on the path), act 3's last chances by rule, no Heart without all
# three; potions: potions carried as in a game (dropped after won fights, bought in shops, drunk by the fight bot), not fight_potions.
# For a map world (PLAN.md 14.2, "Pytanie użytkownika: poprawić małą grę"): forecast_state: the warm-up's forecasts start at the walk's
# HP with its potions, and the HP after a fight and the potions kept come from the battle network's heads (without it the forecast
# sees full HP and no potions, so HP has no price); relic_skip: a boss relic screen can be skipped, as in the engine; explore_kinds:
# in learning that share of campfires, boss relic screens and shop decisions takes the network's best option of a kind drawn uniformly
# (Episode.choose); fair_smith: a campfire's smith is worth the mean upgrade's value times (best / mean) to that power, not the best
# upgrade's (the best of a dozen noisy values is mostly noise; fair_smith).
HEART_DEFAULTS = {"rewards": PROJ["rewards"], "elites": PROJ["elites"], "upgrades": PROJ["upgrades"],
                  "removals": PROJ["removals"], "relics": 3 * PROJ["relics"], "boss_relics": 2,
                  "relics_timed": 0, "dealt": 0.5, "hp_bonus": 0.0, "fights": 1, "checkpoint": 0, "no_free_relics": 0,
                  "boss_acts": 0, "relic_costs": 0, "feed_hp": 0.0, "entry_hp": 0, "act1_elite": 0, "elite_rewards": 0, "hp_carry": 0.0, "fight_potions": 0,
                  "hallways": 0, "act_elites": 0, "act3_second": 0, "hp_chain": 0, "late_hallways": 0, "act1_elites": 1, "see_boss": 0, "shops": 0, "world_relics": 0, "shop_colorless": 0,
                  "gold_carry": 0, "hp_input": 0, "dollys_mirror": 0, "map": 0, "segments": 0, "promise": 0, "keys": 0, "potions": 0,
                  "forecast_state": 0, "relic_skip": 0, "explore_kinds": 0.0, "fair_smith": 0.0}


_CHECK_SEED = 0x5bd1e995  # the boss's fights do not share the Heart's seeds
ELITE = 0  # act 1's elite in stats["acts_won"], where the bosses are under their acts
FIRST_ELITES = ("GREMLIN_NOB", "LAGAVULIN", "THREE_SENTRIES")
ELITE_FLOOR = 7  # of the first elite in heart1's games (mean, floors 6 to 9)
ENTRY_HP = {ELITE: 0.85, 1: 0.71, 2: 0.85, 4: 0.82}  # the share of max HP entering these fights in heart1's games
LOST_END = 0.6  # with hp_input, the share of max HP after a lost fight at most: about what a won one leaves (HP_CHAIN's means)
ELITE_KEPT = 0.58  # of max HP after the first elite in heart1's games: entering with 86%, losing 28%
# the played fights other than act 1's elite and the bosses under their acts, by these keys in stats["acts_won"]
ACT_ELITE = {2: 12, 3: 13}
SECOND = 30  # act 3's second boss
HALL = 100  # HALL + k: act 1's k-th hallway fight
HALL_FLOORS = (1, 3, 4, 6, 10, 12)  # heart1's games have 5.95 of them, the first three weak, 3.76 before the first elite
LATE_FLOORS = {2: (18, 20, 23, 26, 28), 3: (35, 37, 40, 43, 45)}  # heart1's games have 5.3 and 5.2 of them, about 3 before the first elite
LATE_WEAK = 2  # the first hallways of acts 2 and 3 from the weak pool, as in a game
LATE_ELITE_AFTER = 3
ELITE2 = 11  # act 1's second elite, right after the hallway at the floor heart1 meets it
ELITE2_AFTER = 5


def boss_index(act: int, boss) -> int:
    """What scalars[BOSS] says of this act's boss: 1 to 9."""
    return 1 + 3 * (act - 1) + BOSSES[act].index(boss)


def late_hall(act: int, k: int) -> int:
    """The key of act 2's or 3's k-th hallway fight."""
    return HALL + 10 * act + k


FIGHT_FLOOR = {ELITE: ELITE_FLOOR, 1: BOSS_FLOOR[1], 2: BOSS_FLOOR[2], 3: BOSS_FLOOR[3], ACT_ELITE[2]: 25, ACT_ELITE[3]: 41,
               SECOND: BOSS_FLOOR[3] + 1, ELITE2: 11, **{HALL + k + 1: f for k, f in enumerate(HALL_FLOORS)},
               **{late_hall(a, k + 1): f for a, floors in LATE_FLOORS.items() for k, f in enumerate(floors)}}
# with hp_chain, from heart1's games: the share of max HP entering a fight, as a + b * (the share after the fight before it), from
# all such pairs of fights in a row, with (a, b, the mean share after it, for when that fight was lost)...
_WAY = (0.24, 0.78, 0.70)
HP_CHAIN = {ELITE: _WAY, **{HALL + k: _WAY for k in range(2, len(HALL_FLOORS) + 1)}, 1: (0.39, 0.565, 0.58), 2: (0.56, 0.48, 0.58),
            3: (0.43, 0.58, 0.69), SECOND: (0.10, 0.92, 0.60), ELITE2: (0.24, 0.73, 0.71),
            **{late_hall(2, k): (0.16, 0.81, 0.72) for k in range(2, 6)}, **{late_hall(3, k): (0.14, 0.85, 0.80) for k in range(2, 6)}}
# with world_relics, Coffee Dripper's cost: what less of max HP these fights start with in heart1's games with it
COFFEE_HP = {2: 0.14, 3: 0.04, ACT_ELITE[2]: 0.05}
# ... and where a fight does not follow one: an act's start, the Heart behind act 4's elite
HP_FLAT = {HALL + 1: 0.89, ACT_ELITE[2]: 0.80, ACT_ELITE[3]: 0.85, 4: ENTRY_HP[4], late_hall(2, 1): 0.86, late_hall(3, 1): 0.89}
# with late_hallways the elites of acts 2 and 3 follow a fight too
LATE_ELITE_CHAIN = {ACT_ELITE[2]: (0.34, 0.63, 0.71), ACT_ELITE[3]: (0.23, 0.75, 0.80)}
# with fight_potions, from heart1's games: the share of these fights started with 0, 1 and 2 potions, and the kinds held at
# elites and bosses (per mille)
POTIONS_HELD = {ELITE: (0.17, 0.495, 0.335), 1: (0.09, 0.46, 0.45), 2: (0.155, 0.27, 0.575), 4: (0.255, 0.53, 0.215),
                3: (0.205, 0.32, 0.475), SECOND: (0.58, 0.285, 0.135), ACT_ELITE[2]: (0.16, 0.42, 0.42), ACT_ELITE[3]: (0.215, 0.36, 0.425),
                HALL + 1: (1.0, 0.0, 0.0), HALL + 2: (0.64, 0.345, 0.015), HALL + 3: (0.375, 0.515, 0.11), HALL + 4: (0.26, 0.51, 0.23),
                HALL + 5: (0.3, 0.465, 0.235), HALL + 6: (0.225, 0.445, 0.33), ELITE2: (0.17, 0.495, 0.335),
                late_hall(2, 1): (0.31, 0.495, 0.195), late_hall(2, 2): (0.25, 0.46, 0.29), late_hall(2, 3): (0.175, 0.41, 0.415),
                late_hall(2, 4): (0.23, 0.365, 0.405), late_hall(2, 5): (0.245, 0.355, 0.40),
                late_hall(3, 1): (0.395, 0.31, 0.295), late_hall(3, 2): (0.345, 0.235, 0.42), late_hall(3, 3): (0.27, 0.285, 0.445),
                late_hall(3, 4): (0.20, 0.40, 0.40), late_hall(3, 5): (0.225, 0.395, 0.38)}
POTION_SHARES = {"WEAK_POTION": 63, "FEAR_POTION": 60, "FAIRY_POTION": 54, "COLORLESS_POTION": 52, "SKILL_POTION": 48,
                 "BLESSING_OF_THE_FORGE": 47, "DEXTERITY_POTION": 47, "STRENGTH_POTION": 46, "ANCIENT_POTION": 44, "ENERGY_POTION": 43,
                 "EXPLOSIVE_POTION": 41, "LIQUID_BRONZE": 40, "FLEX_POTION": 39, "BLOCK_POTION": 32, "SWIFT_POTION": 32, "POWER_POTION": 28,
                 "ESSENCE_OF_STEEL": 28, "GAMBLERS_BREW": 25, "BLOOD_POTION": 23, "ATTACK_POTION": 22, "REGEN_POTION": 22, "SPEED_POTION": 20,
                 "DUPLICATION_POTION": 20, "FIRE_POTION": 20, "LIQUID_MEMORIES": 19, "CULTIST_POTION": 19, "SNECKO_OIL": 17,
                 "DISTILLED_CHAOS": 14, "ELIXIR_POTION": 11, "ENTROPIC_BREW": 7, "HEART_OF_IRON": 6, "FRUIT_JUICE": 3, "SMOKE_BOMB": 1}
_POTION_SEED = 0x2f6e2b1
_LOOK_SEED = 0x51ed27


def elites_later(events: list, rewards: int) -> list:
    """The events in their order, but no elite before the rewards-th card reward (with fewer: after them all)."""
    out, held, seen = [], [], 0
    for ev in events:
        if ev == "e" and seen < rewards:
            held.append(ev)
            continue
        out.append(ev)
        seen += ev == "r"
        if seen == rewards:
            out += held
            held = []
    return out + held


def elite_right_after(events: list, rewards: int) -> list:
    """As elites_later, with one elite right after the rewards-th card reward: played fights keep one order."""
    out = elites_later(events, rewards)
    out.insert([i for i, ev in enumerate(out) if ev == "r"][rewards - 1] + 1, out.pop(out.index("e")))
    return out


def second_elite_after(events: list, rewards: int) -> list:
    """The events with the elite behind the first one right after the rewards-th card reward, and no other elite between them."""
    out = list(events)
    del out[out.index("e", out.index("e") + 1)]
    at = [i for i, ev in enumerate(out) if ev == "r"][rewards - 1] + 1
    early = [i for i in range(out.index("e") + 1, at) if out[i] == "e"]
    for i in reversed(early):
        del out[i]
    at -= len(early)
    out[at:at] = ["e"] * (1 + len(early))
    return out


# ---------------------------------------------------------------------- map mode (cfg["map"], PLAN.md 14.2, "Ścieżka w małej grze")
# The episode walks the engine's map of each act (sts.SpireMap from its seed): the network picks the path and the rooms on it are what the
# act has. Every monster and elite on it is a played fight with an output of its own (MAP_SLOTS per act, in their order), "?" rooms
# are rolled when entered as the engine rolls them, an event's effect drawn from heart1's games' means (EVENT_EFFECTS).
ROOM_TOKEN = {"MONSTER": 1, "ELITE": 2, "REST": 3, "SHOP": 4, "TREASURE": 5, "EVENT": 6, "BOSS": 7}
BURNING = 8  # with keys: the burning elite (the emerald key) while that key is not held; a network with keys has its token
MAP = 200
MAP_SLOTS = 13  # an act's rooms below the campfire before the boss: floors 1 to 14 but the treasure on floor 9
MAP_FLOORS = 15


def map_key(act: int, k: int) -> int:
    """The key of an act's k-th fight on the map (1 is the first)."""
    return MAP + 20 * act + k


# per "?" room that is an event, from the 800 games of heart1 (mix-heart1-mcts1000, -s201, -ctl, -ctl-s201): the chance of a relic, an
# upgrade, a removal and a card, and the mean change of HP, max HP and gold
EVENT_EFFECTS = {1: {"relic": 0.124, "upgrade": 0.13, "removal": 0.016, "card": 0.013, "hp": -1.5, "max_hp": 0.35, "gold": 4.6},
                 2: {"relic": 0.205, "upgrade": 0.451, "removal": 0.005, "card": 0.174, "hp": -2.5, "max_hp": -0.97, "gold": -4.1},
                 3: {"relic": 0.063, "upgrade": 0.029, "removal": 0.135, "card": 0.052, "hp": -0.13, "max_hp": -0.57, "gold": 2.1}}
# the share of max HP a won fight costs in heart1's games, for the warm-up's forecasts (no HP comes back from them)
FORECAST_COST = {1: {"monster": 0.08, "elite": 0.28}, 2: {"monster": 0.11, "elite": 0.20}, 3: {"monster": 0.07, "elite": 0.12}}
REST_HEAL = 0.3


def map_paths(m, x: int, y: int, memo: dict, target=None, burning=None) -> list:
    """The distinct room sequences (ROOM_TOKEN) from (x, y) to the act's last floor; with target (x, y) only those
    through it (memo is then for that target only); burning: (x, y) of the burning elite, whose token is then BURNING
    (memo is for that burning elite only)."""
    if (x, y) not in memo:
        t = ROOM_TOKEN.get(str(m.get_room_type(x, y)).split(".")[-1], ROOM_TOKEN["EVENT"])
        if burning is not None and (x, y) == tuple(burning):
            t = BURNING
        if target is not None and (y > target[1] or (y == target[1] and x != target[0])):
            out = []
        else:
            on = target is not None and (x, y) == tuple(target)
            if y == MAP_FLOORS - 1:
                out = [(t,)]
            elif on:
                out = sorted({(t,) + rest for nx in m.edges(x, y) for rest in map_paths(m, nx, y + 1, {}, None, burning)})
            else:
                out = sorted({(t,) + rest for nx in m.edges(x, y) for rest in map_paths(m, nx, y + 1, memo, target, burning)})
        memo[(x, y)] = out
    return memo[(x, y)]


def follow_plan(m, nodes: list, plan: tuple, memo: dict, burning=None) -> list:
    """The nodes from which the rest of a binding plan (its rooms from the next floor on) can still be walked."""
    return [(x, y) for x, y in nodes if tuple(plan) in map_paths(m, x, y, memo, None, burning)]


def burning_elite(m, y: int):
    """(x, y) of the map's burning elite (the emerald key) if it is still ahead of floor y, else None."""
    d = m.get_nn_rep().as_dict()
    bx, by = d["burningEliteX"], d["burningEliteY"]
    return (bx, by) if 0 <= bx and y <= by < MAP_FLOORS else None


def map_left(plan) -> tuple:
    """(left, total) of features() in a map world, from the rooms of a plan: rewards, elites, upgrades (campfires), removals, relics."""
    n = {k: sum(t == ROOM_TOKEN[r] for t in plan) for k, r in (("M", "MONSTER"), ("E", "ELITE"), ("R", "REST"), ("T", "TREASURE"), ("Q", "EVENT"))}
    n["E"] += sum(t == BURNING for t in plan)
    return {"r": n["M"] + 0.25 * n["Q"], "e": n["E"], "u": n["R"], "x": 0, "l": n["T"] + 0.15 * n["Q"]}, MAP_FLOORS


def boss_acts(cfg: dict) -> list:
    """The acts of cfg["boss_acts"], one digit each (12: acts 1 and 2)."""
    return [int(x) for x in str(int(cfg.get("boss_acts", 0))) if x != "0"]


def fight_order(cfg: dict) -> list:
    """The keys of an episode's played fights before the Heart, in their order: each has an output of the network."""
    if cfg.get("map"):
        return [k for a in (1, 2, 3) for k in [map_key(a, j) for j in range(1, MAP_SLOTS + 1)] + [a] +
                [SECOND] * bool(cfg.get("act3_second") and a == 3)]
    halls = [HALL + k for k in range(1, int(cfg.get("hallways", 0)) + 1)]
    first = int(cfg.get("elite_rewards", 0))
    out = halls[:first] + [ELITE] * bool(cfg.get("act1_elite"))
    if cfg.get("act1_elites", 1) >= 2:
        out += halls[first:ELITE2_AFTER] + [ELITE2] + halls[ELITE2_AFTER:]
    else:
        out += halls[first:]
    late = int(cfg.get("late_hallways", 0))
    bosses = boss_acts(cfg)
    for a in (1, 2, 3):  # an act without its boss may still have its elite
        if a not in bosses and not (bosses and cfg.get("act_elites") and a in ACT_ELITE):
            continue
        ways = [late_hall(a, k) for k in range(1, late + 1)] if a in ACT_ELITE else []
        out += ways[:LATE_ELITE_AFTER]
        if cfg.get("act_elites") and a in ACT_ELITE:
            out.append(ACT_ELITE[a])
        out += ways[LATE_ELITE_AFTER:] + [a] * (a in bosses) + [SECOND] * bool(cfg.get("act3_second") and a == 3 and a in bosses)
    return out


def fight_name(key: int) -> str:
    if MAP < key < MAP + 100:
        return f"act {(key - MAP) // 20} map fight {(key - MAP) % 20}"
    if key > HALL + 10:
        return f"act {(key - HALL) // 10} hallway {key % 10}"
    if key > HALL:
        return f"hallway {key - HALL}"
    return {ELITE: "act 1 elite", ELITE2: "act 1 second elite", ACT_ELITE[2]: "act 2 elite", ACT_ELITE[3]: "act 3 elite", SECOND: "act 3 second boss"}.get(key, f"act {key} boss")


class HeartEpisode(Episode):
    """Deck building for the Heart alone (PLAN.md 14.2, "Budowniczy talii pod samego Hearta"): random
    relics at the start (as at the entry to act 4: the common, uncommon and rare ones of three acts and
    two boss relics), then per act its card rewards, upgrades and removals in a random order and the
    boss's rares, and at the end one Heart fight at full HP without potions.

    The fight's judge: the battle network's forecast ("forecast", the warm-up), or the fight played by
    the battle network ("played": a request ("fight", spec) answered with (won, share of the Heart's HP
    taken, share of max HP kept in a won fight), all means over cfg["fights"] fights). Every decision's
    target is the episode's reward: 1 for a win, else `dealt` times the share of the Heart's HP taken,
    plus `hp_bonus` times the share of max HP kept (the forecast: P(win)). The
    forecast is asked in both modes, to see how far the builder fools it.

    With cfg["checkpoint"] the deck also fights that act's boss, one of the three by the seed, before the act's
    rares (PLAN.md 14.2, "Walka z bossem aktu 2 w połowie odcinka"). A decision before that fight has the target
    (boss won) * (the Heart's reward), a decision after it the Heart's reward alone: it cannot change a fight
    that is over. No partial reward for a lost boss fight. Learning stops at a lost fight, whose target is 0
    anyway; other modes play both fights, to see both chances.

    With cfg["boss_acts"] the deck meets the boss of each such act, at the same place in the act, and always plays
    all its fights (PLAN.md 14.2, "Budowniczy od zera z bossami aktów 1 i 2 oraz Heartem"). A decision's target is
    every fight's result, the forecast's in the warm-up, one for each network output; the outputs of fights behind it
    are not learned from it (scalars[PRE]: how many). The reward is still the product: all fights won.

    With cfg["act1_elite"] the first elite of act 1 is played as well, one of three by the seed, before that elite's
    rewards, and act 1 always has one. With cfg["entry_hp"] the played fights start at the share of max HP a game enters
    them with (PLAN.md 14.2, "Elita aktu 1 i mniejsze HP w małej grze"); the warm-up's forecasts stay at full HP.
    With cfg["elite_rewards"] act 1 has no elite before that many card rewards, as a map has none before floor 6, and
    with cfg["hp_carry"] the HP an elite's fight costs more or less than in heart1's games moves act 1's boss's entry HP
    by that share: the only way the cost of a fight reaches the reward, since an elite is seldom lost. With
    cfg["fight_potions"] those fights start with potions, drawn from the fight's seed, so that they are as hard as in a game.

    With cfg["hallways"] the first card rewards of act 1 come after a played hallway fight, act 1's first elite right after the
    elite_rewards-th of them; with cfg["act_elites"] the first elite of acts 2 and 3 is played as well, and with cfg["act3_second"] act
    3's second boss (PLAN.md 14.2, "Od zera w świecie z korytarzami aktu 1"). With cfg["hp_chain"] each of these fights enters with what
    the one before it left, by HP_CHAIN, and what a fight does to max HP stays: Feed's kill is +3 max HP and +3 HP as in a game.
    With cfg["late_hallways"] the first card rewards of acts 2 and 3 come after a played hallway fight too, the act's elite right after the
    third, and with cfg["act1_elites"] 2 act 1 has a second played elite (PLAN.md 14.2, "Korytarze aktów 2–3 i druga elita aktu 1").

    With cfg["see_boss"] the decisions of an act have its boss in scalars[BOSS], as a player sees it on the map, and the rewards behind
    the boss do not: the next act's is not known yet, nor is act 3's second one (PLAN.md 14.2, "Który boss czeka").

    A greedy episode with self.look (scripts' tests, `--look-rollouts`) values the options of a card reward by looked_values.

    With cfg["relic_costs"] boss relics cost here what they cost in a game (PLAN.md 14.2, "Koszty reliktów w małej
    grze"): with Cursed Key one relic of each later act is a chest, its relic and a random curse or nothing; with Fusion
    Hammer later acts have the upgrades that do not come from campfires; with Ectoplasm what does not come from shops.
    Black Star adds a relic to an elite's rewards. Empty Cage, Astrolabe, Calling Bell, Tiny House and Pandora's Box are
    offered, with what they do (relic_screen). Only Sozu and Coffee Dripper stay out: they need potions or HP.

    With cfg["world_relics"] the world has the relics its decks lacked (PLAN.md 14.2, "Brakujące relikty w małej grze"): events' relics
    and, without shops, what shops sell, as extra relics of an act (EVENT_RELICS, BOUGHT_RELICS); a shop's third relic from the shop
    relics; the bottles, with the card the network would most like one more of; Coffee Dripper, at the HP it costs (COFFEE_HP)."""

    def __init__(self, start, seed: int, cfg: dict, mode: str = "learn", eps: float = 0.1, judge: str = "played"):
        super().__init__(start, seed, cfg, mode, eps)
        self.judge_kind = judge
        self.bottled = {}  # relic name -> the name of the card in it (world_relics)
        self.bought = None  # the relic the last shop option bought
        self.fight_k0 = 0  # the first fight index of its specs' seeds: other fights, the same offers (scripts/plan_oracle.py)
        self.map_specs, self.map_potions, self.map_plan = {}, {}, None  # map mode: the fights' specs, their potion tables, the planned path
        self.map_burning = None  # map mode with keys: (x, y) of this act's burning elite while the emerald key is not held
        self.potion_chance = 40  # with potions: the engine's potion drop chance, in percent

    def fight_spec(self) -> dict:
        c = self.c
        spec = {"deck": [[x.id.name, x.upgrade_count] for x in c.deck], "relics": [r.id.name for r in c.relics],
                "max_hp": c.max_hp, "seed": self.seed_base, "n": int(self.cfg["fights"]),
                **({"k0": self.fight_k0} if self.fight_k0 else {})}
        names = {x.id.name for x in c.deck}
        kept = {k: v for k, v in self.bottled.items() if v in names}  # the deck may have lost it since
        return {**spec, "bottled": kept} if kept else spec

    def checkpoint_spec(self, act: int) -> dict:
        own = bool(self.cfg.get("boss_acts"))  # then each act has its own digit of the seed, and fight seeds of its own
        boss = BOSSES[act][(self.seed_base // 3 ** act if own else self.seed_base) % len(BOSSES[act])]
        return {**self.fight_spec(), "seed": self.seed_base ^ (_CHECK_SEED + act * own), "act": act, "floor": BOSS_FLOOR[act],
                "encounter": boss.name}

    def with_potions(self, spec: dict, fight: int) -> dict:
        """With fight_potions: the potions this fight starts with, from its seed, so the same for every deck. Sozu holds none."""
        if not self.cfg.get("fight_potions") or "SOZU" in spec["relics"]:
            return spec
        rng = random.Random(spec["seed"] ^ _POTION_SEED)
        n = rng.choices((0, 1, 2), POTIONS_HELD[getattr(self, "map_potions", {}).get(fight, fight)])[0]
        return {**spec, "potions": rng.choices(list(POTION_SHARES), list(POTION_SHARES.values()), k=n)}

    def looked_values(self, decks: list, feats: list, act: int, left: dict, total: int, relics: list, mh: int):
        """Generator: per option of a card reward, the network's mean value after the next card rewards of this act, which it
        takes too. `rollouts` draws of them, the same for all options so that the luck of the draws does not decide, each as long
        as a depth drawn from look["depth"], with seeds of its own: the episode's future stays unread. A deck's other events
        stay ahead, in the input's counts, and so do fights on the way. decks: the deck after each option; feats: their inputs."""
        for f in feats:
            self.stamp(f)
        last = np.repeat(np.asarray((yield ("value", feats)), np.float64)[:, None], self.look["rollouts"], 1)
        ahead = left["r"] + left["e"]
        if not ahead:
            return last[:, 0]
        held = {r.id for r in self.c.relics}
        base = (self.seed_base ^ _LOOK_SEED) + self.stats["decisions"] * 1000
        plans = []
        for r in range(self.look["rollouts"]):
            rng = random.Random(base + r)
            events = ["r"] * left["r"] + ["e"] * left["e"]
            rng.shuffle(events)
            now, factor, plan = dict(left), self.factor, []
            for ev in events[:min(ahead, rng.randint(*self.look["depth"]))]:
                room = sts.Room.ELITE if ev == "e" else sts.Room.MONSTER
                cards, factor = card_reward(held, self.c.asc(12), room, act, factor, rng)
                now = {**now, ev: now[ev] - 1}
                plan.append(([(int(x.id), min(x.upgrade_count, MAX_UP)) for x in cards], now))
            plans.append(plan)
        state = [[d for _ in plans] for d in decks]
        for t in range(max(len(p) for p in plans)):
            rows, where = [], []
            for r, plan in enumerate(plans):
                if t >= len(plan):
                    continue
                offer, now = plan[t]
                for i in range(len(decks)):
                    a = len(rows)
                    for after in [state[i][r] + [x] for x in offer] + [state[i][r]]:
                        rows.append((self.stamp(features(after, relics, act, now, total, mh)), after))
                    where.append((i, r, a, len(rows)))
            if not rows:
                break
            v = yield ("value", [f for f, _ in rows])
            for i, r, a, b in where:
                j = a + int(np.argmax(v[a:b]))
                last[i, r], state[i][r] = v[j], rows[j][1]
        return last.mean(1)

    def with_entry_hp(self, spec: dict, fight: int) -> dict:
        if self.cfg.get("map"):  # the HP the walk has left
            return {**spec, "hp": max(1, round(spec["max_hp"] * self.hp_seen))}
        if self.cfg.get("hp_chain"):
            return {**spec, "hp": max(1, round(spec["max_hp"] * self.chained_hp(fight)))}
        return {**spec, "hp": max(1, round(spec["max_hp"] * ENTRY_HP[fight]))} if self.cfg.get("entry_hp") else spec

    def chained_hp(self, fight: int) -> float:
        """With hp_chain: the share of max HP this fight starts with."""
        share = self.chain_share(fight)
        if self.cfg.get("world_relics") and any(r.id == RID.COFFEE_DRIPPER for r in self.c.relics):
            return max(0.2, share - COFFEE_HP.get(fight, 0.0))
        return share

    def chain_share(self, fight: int) -> float:
        late = self.cfg.get("late_hallways") and fight in LATE_ELITE_CHAIN
        if fight in HP_FLAT and not late:
            return HP_FLAT[fight]
        a, b, mean_end = LATE_ELITE_CHAIN[fight] if late else HP_CHAIN[fight]
        return min(1.0, max(0.2, a + b * (mean_end if self.last_end is None else self.last_end)))

    def elite_spec(self) -> dict:
        return {**self.fight_spec(), "seed": self.seed_base ^ _CHECK_SEED, "act": 1, "floor": ELITE_FLOOR, "kind": "elite",
                "encounter": FIRST_ELITES[self.seed_base // 3 ** 5 % len(FIRST_ELITES)]}

    def second_elite_spec(self) -> dict:
        first = self.seed_base // 3 ** 5 % len(FIRST_ELITES)
        other = (first + 1 + self.seed_base // 3 ** 9 % 2) % len(FIRST_ELITES)  # not the first one again
        return {**self.fight_spec(), "seed": self.seed_base ^ (_CHECK_SEED + ELITE2), "act": 1, "floor": FIGHT_FLOOR[ELITE2], "kind": "elite",
                "encounter": FIRST_ELITES[other]}

    def act_elite_spec(self, act: int) -> dict:
        return {**self.fight_spec(), "seed": self.seed_base ^ (_CHECK_SEED + ACT_ELITE[act]), "act": act, "floor": FIGHT_FLOOR[ACT_ELITE[act]],
                "kind": "elite", "encounter": ENCOUNTERS[act]["elite"][self.seed_base // 3 ** (5 + act) % 3]}

    def second_boss_spec(self) -> dict:
        other = (self.seed_base // 3 ** 3 + 1 + self.seed_base // 3 ** 4 % 2) % len(BOSSES[3])  # not the first one, as in a game
        return {**self.fight_spec(), "seed": self.seed_base ^ (_CHECK_SEED + SECOND), "act": 3, "floor": FIGHT_FLOOR[SECOND],
                "encounter": BOSSES[3][other].name}

    def hallway_spec(self, key: int) -> dict:
        """The encounter from the fight's seed alone, so the same for every deck; the first ones from the weak pool, as in a game."""
        seed = self.seed_base ^ (_CHECK_SEED + key)
        act = max(1, (key - HALL) // 10)
        weak = key - HALL <= 3 if act == 1 else key % 10 <= LATE_WEAK
        kind = "weak" if weak else "strong"
        return {**self.fight_spec(), "seed": seed, "act": act, "floor": FIGHT_FLOOR[key], "kind": kind,
                "encounter": random.Random(seed).choice(ENCOUNTERS[act][kind])}

    def own_spec(self, key: int) -> dict:
        if MAP < key < MAP + 100:
            return self.map_specs[key]
        if key > HALL:
            return self.hallway_spec(key)
        if key == ELITE:
            return self.elite_spec()
        if key == ELITE2:
            return self.second_elite_spec()
        if key == SECOND:
            return self.second_boss_spec()
        return self.act_elite_spec(key - 10) if key in ACT_ELITE.values() else self.checkpoint_spec(key)

    def own_fight(self, act: int):
        """Generator: the fight of this key, an act's boss or first elite or a hallway, with a network output of its own: played, or its
        forecast in the warm-up."""
        spec = self.with_potions(self.with_entry_hp(self.own_spec(act), act), act)
        if self.cfg.get("potions"):  # the potions the walk has: the fight may drink them
            spec = {**spec, "potions": list(self.potions)}
        if act == 1 and self.elite_kept is not None and self.cfg.get("hp_carry"):
            share = ENTRY_HP[1] + self.cfg["hp_carry"] * (self.elite_kept - ELITE_KEPT)
            spec["hp"] = max(1, round(spec["max_hp"] * min(1.0, max(0.2, share))))
        if self.judge_kind == "forecast":
            room = getattr(sts.Room, ROOM[spec.get("kind", "boss")])
            state = bool(self.cfg.get("forecast_state"))
            res = yield from self.judge([(spec["act"], getattr(ME, spec["encounter"]), room, spec["floor"])], state)
            won = float(res[0][0])
            if state:
                self.forecast_after(won, float(res[1][0]), res[2][0])
        else:
            result = yield ("fight", spec)
            won, _, kept = result[:3]
            if act == ELITE and won > 0:
                self.elite_kept = kept / won  # the mean over its won fights
            self.last_end = kept / won if won > 0 else None
            self.hp_seen = self.last_end if self.last_end is not None else min(self.hp_seen, LOST_END)
            if self.cfg.get("hp_chain") and len(result) > 3:  # a failed piece has no such number
                self.c.max_hp += round(result[3])
            if self.cfg.get("potions") and len(result) > 4:  # what the fight left of them
                self.potions = list(result[4])
        self.pre += 1
        self.stats.setdefault("acts_won", {})[act] = won
        self.stats.setdefault("act_boss", {})[act] = spec["encounter"]

    def shop_stock(self) -> tuple:
        """([(card, price)], [(relic, price)]) of a visit, as the engine's shop draws them: two attacks, two skills and a power, one
        of them at half price, and three relics; with shop_colorless also two colorless cards."""
        rng, cc = self.rng, sts.CharacterClass.IRONCLAD
        cards = []
        for t in SHOP_CARDS:
            roll = rng.randrange(100)
            rarity = RAR.RARE if roll < 9 else RAR.UNCOMMON if roll < 46 else RAR.COMMON
            ids = [x for x in sts.get_card_pool(cc, t, rarity) if x not in {c.id for c, _ in cards}] or sts.get_card_pool(cc, t, RAR.UNCOMMON)
            cards.append((sts.Card(rng.choice(ids), 0), round(CARD_PRICE[rarity] * rng.uniform(0.9, 1.1) * 1.1)))
        sale = rng.randrange(len(cards))
        cards[sale] = (cards[sale][0], cards[sale][1] // 2)
        if self.cfg.get("shop_colorless"):  # an uncommon and a rare, 20% dearer, never on sale
            pool = sts.get_colorless_card_pool()
            for rarity in (RAR.UNCOMMON, RAR.RARE):
                ids = [x for x in pool if sts.Card(x, 0).rarity == rarity]
                cards.append((sts.Card(rng.choice(ids), 0), round(CARD_PRICE[rarity] * rng.uniform(0.9, 1.1) * 1.1 * 1.2)))
        relics, held = [], {r.id for r in self.c.relics}
        world = self.cfg.get("world_relics")
        if self.cfg.get("potions"):  # three potions: common, uncommon and rare at 50, 75 and 100 gold (65/25/10%), kinds by POTION_SHARES
            self.shop_potions = []
            for _ in range(3):
                price = rng.choices((50, 75, 100), (65, 25, 10))[0]
                self.shop_potions.append((rng.choices(list(POTION_SHARES), list(POTION_SHARES.values()))[0], round(price * rng.uniform(0.95, 1.05))))
        for k in range(3):
            roll = rng.randrange(100)
            tier = "common" if roll < 50 else "rare" if roll > 82 else "uncommon"
            if world and k == 2:
                pool = [r for r in SHOP_RELICS + ((RID.DOLLYS_MIRROR,) if self.cfg.get("dollys_mirror") else ()) if r not in held]
                tier, offer = "shop", rng.sample(pool, min(1, len(pool)))
            else:
                offer = relic_offer(held, "uncommon_all" if world and tier == "uncommon" else tier, 1, rng)
            for r in offer:
                held.add(r)
                relics.append((r, round(RELIC_PRICE[tier] * rng.uniform(0.95, 1.05))))
        return cards, relics

    def shop(self, act: int, left: dict, total: int, gold_act: int = 0):
        """A shop visit with its own budget, what is not spent is lost (with gold_carry: the purse, what is not spent stays
        in it). The player buys one thing at a time as long as something beats leaving: a card, a relic, or once the removal
        of a card, each valued by the deck after it. gold_act: the act of the budget, if not act (the inputs have no act 4)."""
        c, rng = self.c, self.rng
        carry = self.cfg.get("gold_carry")
        gold = 0 if carry else round(SHOP_GOLD[gold_act or act] * rng.uniform(0.75, 1.25))
        world = self.cfg.get("world_relics")
        if world and not carry and any(r.id == RID.MEMBERSHIP_CARD for r in c.relics):
            gold *= 2  # half the prices
        cards, relics = self.shop_stock()
        removal = 75 + 25 * self.stats["shop"]["removals"]
        while True:
            deck, held, mh = deck_list(c), self._relics(), c.max_hp
            opts, feats, groups = [], [], []
            purse = c.gold if carry else gold
            off = 1.0
            if carry:
                have = {r.id for r in c.relics}
                off = (0.5 if RID.MEMBERSHIP_CARD in have else 1.0) * (0.8 if RID.THE_COURIER in have else 1.0)

            def cost(price):
                return round(price * off) if carry else price

            def buy(kind, price, apply):
                def do():
                    nonlocal gold
                    if carry:
                        c.gold -= price
                        self.bank_broken = True
                        self.stats["shop"]["gold"] = self.stats["shop"].get("gold", 0) + price
                    else:
                        gold -= price
                    self.stats["shop"][kind] += 1
                    apply()
                return do

            def costs(f, price):
                if carry:
                    f["spent"] = price
                return f

            for card, price in cards:
                if cost(price) <= purse:
                    def get(card=card, price=price):
                        cards.remove((card, price))
                        c.obtain_card(card)
                    opts.append(buy("cards", cost(price), get))
                    feats.append(costs(features(deck + [(int(card.id), min(card.upgrade_count, MAX_UP))], held, act, left, total, mh), cost(price)))
                    groups.append("cards")
            for relic, price in relics:
                if cost(price) <= purse:
                    def get(relic=relic, price=price):
                        relics.remove((relic, price))
                        c.obtain_relic(relic)
                        self.bought = relic
                    opts.append(buy("relics", cost(price), get))
                    feats.append(costs(features(deck, held + [int(relic)], act, left, total, mh), cost(price)))
                    groups.append("relics")
            if self.cfg.get("potions") and RID.SOZU not in {r.id for r in c.relics} and len(self.potions) < c.potion_capacity:
                for name, price in list(self.shop_potions):
                    if cost(price) <= purse:
                        def get(name=name, price=price):
                            self.shop_potions.remove((name, price))
                            self.potions.append(name)
                        opts.append(buy("potions", cost(price), get))
                        feats.append(costs({**features(deck, held, act, left, total, mh), "potions_after": self.potions + [name]}, cost(price)))
                        groups.append("potions")
            fee = None if removal is None else 50 if carry and RID.SMILING_MASK in have else cost(removal)
            if fee is not None and fee <= purse:
                seen = set()
                for i, card in enumerate(c.deck):
                    key = (int(card.id), card.upgrade_count)
                    if key in seen or card.id in _UNREMOVABLE:
                        continue
                    seen.add(key)

                    def get(i=i):
                        nonlocal removal
                        removal = None
                        c.remove_card(i)
                    opts.append(buy("removals", fee, get))
                    feats.append(costs(features(deck[:i] + deck[i + 1:], held, act, left, total, mh), fee))
                    groups.append("removals")
            if not opts:
                return
            opts.append(lambda: None)
            feats.append(features(deck, held, act, left, total, mh))
            groups.append("leave")
            assert len(groups) == len(opts), "every shop option has its kind (explore_kinds)"
            j = yield from self.choose(opts, feats, groups=groups)
            if j == len(opts) - 1:
                return
            if world and self.bought is not None:
                relic, self.bought = self.bought, None
                gold *= 2 if relic == RID.MEMBERSHIP_CARD and not carry else 1
                yield from self.after_relic(relic, act, left, total)

    def earn(self, gold: float):
        """With gold_carry: gold into the purse, as the engine's obtainGold (none with Ectoplasm); Maw Bank adds 12 until a
        shop has taken gold."""
        held = {r.id for r in self.c.relics}
        if RID.ECTOPLASM not in held:
            self.c.gold += round(gold) + (12 if RID.MAW_BANK in held and not self.bank_broken else 0)

    def draw_relic(self, c) -> list:
        roll = self.rng.randrange(100)
        tier = "common" if roll < 50 else "rare" if roll > 82 else "uncommon"
        return relic_offer({r.id for r in c.relics}, "uncommon_all" if self.cfg.get("world_relics") and tier == "uncommon" else tier, 1, self.rng)

    def random_relic(self, c=None):
        c = c or self.c
        offer = self.draw_relic(c)
        if offer:
            c.obtain_relic(offer[0])
            if offer[0] in BOTTLES and c is self.c:  # nobody chooses here: an elite's Black Star, not a decision of its own
                cards = [x for x in c.deck if x.type == BOTTLES[offer[0]]]
                if cards:
                    self.bottled[offer[0].name] = self.rng.choice(cards).id.name

    def relic_event(self, special, act: int, left: dict, total: int):
        """Generator: an event's relic, special if it is not held yet, else a random one."""
        c = self.c
        offer = [special] if special is not None and special not in {r.id for r in c.relics} else self.draw_relic(c)
        if offer:
            c.obtain_relic(offer[0])
            if self.cfg.get("world_relics"):
                yield from self.after_relic(offer[0], act, left, total)

    def after_relic(self, relic, act: int, left: dict, total: int):
        """Generator: what a relic of world_relics asks when it is taken: a bottle's card or Orrery's card rewards."""
        if relic not in BOTTLES:
            yield from self.relic_screen(relic, act, left, total)
            return
        c = self.c
        cards = list({(x.id, x.upgrade_count): x for x in c.deck if x.type == BOTTLES[relic]}.values())
        if not cards:
            return
        if self.mode == "random":
            j = self.rng.randrange(len(cards))
        else:  # the input has no bottle: the card the deck would most like one more of
            deck, held, mh = deck_list(c), self._relics(), c.max_hp
            feats = [self.stamp(features(deck + [(int(x.id), min(x.upgrade_count, MAX_UP))], held, act, left, total, mh)) for x in cards]
            j = int(np.argmax((yield ("value", feats))))
        self.bottled[relic.name] = cards[j].id.name

    def world_extras(self, act: int) -> list:
        """With world_relics: the relics this act gives besides the random ones."""
        rows = EVENT_RELICS[act] + (() if self.cfg.get("shops") else BOUGHT_RELICS[act])
        return [r for r, share in rows if self.rng.random() < share]

    def open_chest(self, c):
        self.random_relic(c)
        c.obtain_card(sts.Card(self.rng.choice(CURSES), 0))

    def chest(self, act: int, left: dict, total: int):
        """Cursed Key: open a chest for its relic and a random curse, or leave it closed. Neither is seen before
        opening it, so opening is worth the mean value over CHEST_DRAWS draws on honest copies."""
        def after(c):
            return self.stamp(features(deck_list(c), [int(r.id) for r in c.relics], act, left, total, c.max_hp))
        closed, draws = after(self.c), []
        for _ in range(CHEST_DRAWS):
            k = BOT.resampled_copy(self.c, self.rng.getrandbits(48))
            self.open_chest(k)
            draws.append(after(k))
        self.stats["decisions"] += 1
        if self.mode == "random" or (self.mode == "learn" and self.rng.random() < self.eps):
            opened = self.rng.random() < 0.5
        else:
            v = yield ("value", [*draws, closed])
            opened = float(np.mean(v[:-1])) > float(v[-1])
        if opened:
            self.open_chest(self.c)
        self.trace.append(("d", after(self.c) if opened else closed))

    # ------------------------------------------------------------------ map mode
    def path_tokens(self) -> list:
        """The rooms still ahead on the planned path of this act, then its boss (two in act 3 with act3_second)."""
        plan = list(self.map_plan[1:]) if getattr(self, "map_plan", None) else []
        return plan + [ROOM_TOKEN["BOSS"]] * (1 + bool(self.act_now == 3 and self.cfg.get("act3_second")))

    def map_choose(self, act: int, m, nodes: list):
        """Generator: the next room, one of nodes. Each node's paths are valued with the plan they make: one head picks
        each node's best path, the other values that pick, so that a node with many paths does not win by the many
        chances to be overvalued (Double Q-learning, van Hasselt 2010). The plan is the picked path of the node taken."""
        burning = self.map_burning
        seqs = [map_paths(m, x, y, self.map_memo, None, burning) for x, y in nodes]
        need = act == 3 and not (self.cfg.get("keys") and self.keys["emerald"])
        target = burning_elite(m, nodes[0][1]) if need else None
        if target:  # act 3 is the emerald key's last chance (full games without it take the burning elite there)
            memo = {}
            on = [map_paths(m, x, y, memo, target, burning) for x, y in nodes]
            if any(on):
                nodes, seqs = [n for n, p in zip(nodes, on) if p], [p for p in on if p]
        if self.mode == "random" or (self.mode == "learn" and self.rng.random() < self.eps):
            j = self.rng.randrange(len(nodes))
            self.map_plan = self.rng.choice(seqs[j])
            self.stats["map_random"] = self.stats.get("map_random", 0) + 1
        else:
            feats, owner = [], []
            for j, paths in enumerate(seqs):
                for p in paths:
                    left, total = map_left(p)
                    f = features(deck_list(self.c), self._relics(), act, left, total, self.c.max_hp)
                    f["path"] = list(p) + [ROOM_TOKEN["BOSS"]] * (1 + bool(act == 3 and self.cfg.get("act3_second")))
                    feats.append(self.stamp(f))
                    owner.append(j)
            two = [{**f, "head": h} for h in (0, 1) for f in feats]
            v = np.asarray((yield ("value", two)), np.float64).reshape(2, len(feats))
            owner = np.asarray(owner)
            best, score = [], []
            for j in range(len(nodes)):
                idx = np.flatnonzero(owner == j)
                k = int(idx[np.argmax(v[0, idx])])
                best.append(k)
                score.append(v[1, k])
            j = int(np.argmax(score))
            self.map_plan = tuple(feats[best[j]]["path"][:MAP_FLOORS - nodes[j][1]])
            if len(nodes) > 1:
                self.stats["map_decisions"] = self.stats.get("map_decisions", 0) + 1
                self.trace.append(("d", feats[best[j]]))
        return nodes[j]

    def map_fight(self, act: int, key: int, kind: str, floor: int, node=None):
        """Generator: a monster's or an elite's fight on the map, with what a won fight heals after it. With keys the burning
        elite (node == map_burning) fights with its buff, as the engine has it, and winning it gives the emerald key; with
        potions a won fight may give a potion."""
        seed = self.seed_base ^ (_CHECK_SEED + key)
        if kind == "elite":
            pool = list(FIRST_ELITES) if act == 1 else ENCOUNTERS[act]["elite"]
        else:
            pool = ENCOUNTERS[act][kind]
        self.map_specs[key] = {**self.fight_spec(), "seed": seed, "act": act, "floor": floor, "kind": kind,
                               "encounter": random.Random(seed).choice(pool)}
        burning = kind == "elite" and node is not None and self.map_burning is not None and tuple(node) == tuple(self.map_burning)
        if burning:  # the engine buffs the elite of the map's burning node (BattleContext::init)
            self.map_specs[key]["burning"] = [self.seed_base & 0xFFFFFFFF, act, node[0], node[1]]
            self.stats["burning_fights"] = self.stats.get("burning_fights", 0) + 1
        k = key - map_key(act, 0)  # the potions of the like fight of the other worlds (POTIONS_HELD)
        self.map_potions[key] = ((ELITE if act == 1 else ACT_ELITE[act]) if kind == "elite" else
                                 HALL + min(k, len(HALL_FLOORS)) if act == 1 else late_hall(act, min(k, len(LATE_FLOORS[act]))))
        yield from self.own_fight(key)
        won = self.stats["acts_won"][key]
        if self.judge_kind == "forecast" and not self.cfg.get("forecast_state"):  # no HP comes back: its mean cost in heart1's games
            self.hp_seen = max(0.05, self.hp_seen - FORECAST_COST[act]["elite" if kind == "elite" else "monster"])
        if won > 0:
            held = {r.id for r in self.c.relics}
            heal = 12 if RID.BLACK_BLOOD in held else 6 if RID.BURNING_BLOOD in held else 0
            if RID.MEAT_ON_THE_BONE in held and self.hp_seen <= 0.5:
                heal += 12
            self.hp_seen = min(1.0, self.hp_seen + heal / max(1, self.c.max_hp))
            if burning:
                self.keys["emerald"] = True
                self.stats["emerald_act"] = act
            if self.cfg.get("potions"):
                yield from self.potion_reward(act)

    def campfire(self, act: int, left: dict, total: int, last: bool = False):
        """Generator: rest (REST_HEAL of max HP) or upgrade one card, by the network's values (its input has the HP); with keys
        also recall, the ruby key, and at act 3's last campfire row (last) that key if it is not held yet."""
        c = self.c
        held = {r.id for r in c.relics}
        deck, relics, mh = deck_list(c), self._relics(), c.max_hp
        opts, feats = [], []
        if self.cfg.get("keys") and not self.keys["ruby"]:
            def recall():
                self.keys["ruby"] = True
                self.stats["ruby_act"] = act
            if last:
                recall()
                return
            opts.append(recall)
            feats.append({**features(deck, relics, act, left, total, mh), "keys_after": [1.0, float(self.keys["emerald"]), float(self.keys["sapphire"])]})
        if RID.COFFEE_DRIPPER not in held:
            heal = REST_HEAL + (15 / max(1, mh) if RID.REGAL_PILLOW in held else 0.0)

            def rest(heal=heal):
                self.hp_seen = min(1.0, self.hp_seen + heal)
                self.stats["rests"] = self.stats.get("rests", 0) + 1
            opts.append(rest)
            feats.append({**features(deck, relics, act, left, total, mh), "hp_after": min(1.0, self.hp_seen + heal)})
        if RID.FUSION_HAMMER not in held:
            seen = set()
            for i, card in enumerate(c.deck):
                key = (int(card.id), card.upgrade_count)
                if key in seen or not card.upgradable or card.type in (TYPE.CURSE, TYPE.STATUS):
                    continue
                seen.add(key)
                after = list(deck)
                after[i] = (after[i][0], min(card.upgrade_count + 1, MAX_UP))

                def up(i=i, card=card):
                    c.remove_card(i)
                    c.obtain_card(sts.Card(card.id, card.upgrade_count + 1))
                    self.stats["campfire_upgrades"] = self.stats.get("campfire_upgrades", 0) + 1
                opts.append(up)
                feats.append(features(after, relics, act, left, total, mh))
        if not opts:
            return
        if len(opts) == 1:
            opts[0]()
            return
        groups = (["recall"] if self.cfg.get("keys") and not self.keys["ruby"] else []) + \
            (["rest"] if RID.COFFEE_DRIPPER not in held else [])
        groups += ["smith"] * (len(opts) - len(groups))
        values = None
        share = self.cfg.get("fair_smith", 0.0)
        if share and "rest" in groups and "smith" in groups and self.mode != "random":
            values = np.asarray((yield ("value", [self.stamp(dict(f)) for f in feats])), np.float64)
            values = fair_smith(values, groups, share)
        yield from self.choose(opts, feats, values, groups)

    def potion_reward(self, act: int):
        """Generator: with potions, a won fight's potion: dropped at the engine's chance (40%, 10 points less after a drop and
        more after none; White Beast Statue always, Sozu never), its kind by POTION_SHARES; with no free slot the network
        keeps what it holds or swaps one of them for it."""
        held = {r.id for r in self.c.relics}
        if RID.SOZU in held:
            return
        if RID.WHITE_BEAST_STATUE in held:
            drop = True
        else:
            drop = self.rng.randrange(100) < self.potion_chance
            self.potion_chance += -10 if drop else 10
        if not drop:
            return
        new = self.rng.choices(list(POTION_SHARES), list(POTION_SHARES.values()))[0]
        self.stats["potions_found"] = self.stats.get("potions_found", 0) + 1
        if len(self.potions) < self.c.potion_capacity:
            self.potions.append(new)
            return
        deck, relics, mh = deck_list(self.c), self._relics(), self.c.max_hp
        left, total = map_left(self.map_plan[1:] if self.map_plan else ())
        afters = [list(self.potions)] + [self.potions[:i] + [new] + self.potions[i + 1:] for i in range(len(self.potions))]
        opts = [lambda a=a: setattr(self, "potions", a) for a in afters]
        feats = [{**features(deck, relics, act, left, total, mh), "potions_after": a} for a in afters]
        yield from self.choose(opts, feats)

    def sapphire_chest(self, act: int, left: dict, total: int, last: bool = False):
        """Generator: with keys and no sapphire key yet, a chest's relic or that key, by the network's values; at act 3's row-9
        chest (last) the key. With Cursed Key opening it gives a curse either way, and it may stay closed."""
        c = self.c
        cursed = self.cfg.get("relic_costs") and any(r.id == RID.CURSED_KEY for r in c.relics)
        offer = self.draw_relic(c)
        deck, relics, mh = deck_list(c), self._relics(), c.max_hp
        curse = sts.Card(self.rng.choice(CURSES), 0) if cursed else None
        opened = deck + [(int(curse.id), 0)] if curse is not None else deck
        keys_now = [float(self.keys[k]) for k in KEY_NAMES]

        def key():
            self.keys["sapphire"] = True
            self.stats["sapphire_act"] = act
            if curse is not None:
                c.obtain_card(curse)
        if last:
            key()
            return
        opts = [key]
        feats = [{**features(opened, relics, act, left, total, mh), "keys_after": keys_now[:2] + [1.0]}]
        if offer:
            def relic(r=offer[0]):
                c.obtain_relic(r)
                if curse is not None:
                    c.obtain_card(curse)
                self.bought = r
            opts.append(relic)
            feats.append(features(opened, relics + [int(offer[0])], act, left, total, mh))
        if cursed:
            opts.append(lambda: None)
            feats.append(features(deck, relics, act, left, total, mh))
        self.bought = None
        yield from self.choose(opts, feats)
        if self.bought is not None and self.cfg.get("world_relics"):
            r, self.bought = self.bought, None
            yield from self.after_relic(r, act, left, total)
        self.bought = None

    def unknown_room(self) -> str:
        """What a "?" room is, rolled as the engine's GameContext rolls it (no elites, Juzu Bracelet turns a monster into an event)."""
        u, roll = self.unknown, self.rng.random()
        mon = int(u["monster"] * 100)
        shop = (0 if u["last_shop"] else int(u["shop"] * 100)) + mon
        chest = int(u["treasure"] * 100) + shop
        idx = int(roll * 100)
        kind = "MONSTER" if idx < mon else "SHOP" if idx < shop else "TREASURE" if idx < chest else "EVENT"
        if kind == "MONSTER" and any(r.id == RID.JUZU_BRACELET for r in self.c.relics):
            kind = "EVENT"
        u["monster"] = 0.1 if kind == "MONSTER" else u["monster"] + 0.1
        u["shop"] = 0.03 if kind == "SHOP" else u["shop"] + 0.03
        u["treasure"] = 0.02 if kind == "TREASURE" else u["treasure"] + 0.02
        return kind

    def map_event(self, act: int, left: dict, total: int):
        """Generator: an event's effect, each part drawn from EVENT_EFFECTS; the upgrade, the removal and the card are the player's choice."""
        e, rng, c = EVENT_EFFECTS[act], self.rng, self.c
        if rng.random() < e["relic"]:
            yield from self.relic_event(None, act, left, total)
        if rng.random() < e["upgrade"]:
            yield from self.deck_edit("u", act, left, total)
        if rng.random() < e["removal"]:
            yield from self.deck_edit("x", act, left, total)
        if rng.random() < e["card"]:
            cards, self.factor = card_reward({r.id for r in c.relics}, c.asc(12), sts.Room.EVENT, act, self.factor, rng)
            yield from self.card_choice(cards, act, left, total)
        d = e["max_hp"]
        n = int(abs(d) + rng.random())  # the mean change, in whole points
        c.max_hp = max(1, c.max_hp + (n if d > 0 else -n))
        self.hp_seen = min(1.0, max(0.05, self.hp_seen + e["hp"] / max(1, c.max_hp)))
        if self.cfg.get("gold_carry"):
            if e["gold"] >= 0:
                self.earn(e["gold"])
            else:
                c.gold = max(0, c.gold + round(e["gold"]))

    def map_act(self, act: int, unit: float):
        """Generator: an act's rooms below its boss, walking the engine's map of the act."""
        c, rng = self.c, self.rng
        m = sts.SpireMap(self.seed_base & 0xFFFFFFFF, 20, act, True)
        self.map_memo, self.map_plan = {}, None
        keys, promise = self.cfg.get("keys"), self.cfg.get("promise")
        self.map_burning = burning_elite(m, 0) if keys and not self.keys["emerald"] else None
        self.unknown = {"monster": 0.1, "shop": 0.03, "treasure": 0.02, "last_shop": False}
        slot, monsters, node = 0, 0, None
        replan = True  # with promise: the plan binds until the act's end, or until a lost fight starts a new stretch
        st = self.stats
        for y in range(MAP_FLOORS):
            nodes = [(x, 0) for x in range(7) if m.edges(x, 0)] if y == 0 else [(nx, y) for nx in m.edges(node[0], y - 1)]
            ahead = tuple(self.map_plan[1:]) if self.map_plan and len(self.map_plan) > 1 else None
            ok = follow_plan(m, nodes, ahead, self.map_memo, self.map_burning) if promise and not replan and ahead else []
            if ok:
                node = ok[0] if len(ok) == 1 else self.rng.choice(ok)  # the same rooms: the same to the network
                self.map_plan = ahead
                st["map_followed"] = st.get("map_followed", 0) + 1
            else:
                if promise and not replan and ahead:
                    st["map_broken"] = st.get("map_broken", 0) + 1
                node = yield from self.map_choose(act, m, nodes)
                if ahead and len(nodes) > 1:  # how often a free walk leaves its own plan (PLAN.md 14.2, "Ścieżka jako obietnica")
                    kept = self.map_plan is not None and tuple(self.map_plan) == ahead
                    st["map_kept" if kept else "map_changed"] = st.get("map_kept" if kept else "map_changed", 0) + 1
            replan = False
            room = str(m.get_room_type(*node)).split(".")[-1]
            self.map_plan = tuple(self.map_plan) if self.map_plan else (ROOM_TOKEN.get(room, 6),)
            left, total = map_left(self.map_plan[1:])
            if room == "EVENT":
                room = self.unknown_room()
                self.stats.setdefault("unknown", {}).setdefault(room, 0)
                self.stats["unknown"][room] += 1
            self.unknown["last_shop"] = room == "SHOP"
            floor = ACT_FIRST_FLOOR[act] + y
            if room in ("MONSTER", "ELITE"):
                slot += 1
                elite = room == "ELITE"
                weak = not elite and monsters < (3 if act == 1 else 2)
                monsters += not elite
                if slot <= MAP_SLOTS:
                    yield from self.map_fight(act, map_key(act, slot), "elite" if elite else "weak" if weak else "strong", floor, node)
                    if promise and self.stats["acts_won"][map_key(act, slot)] == 0:
                        replan = True  # a lost fight: a new stretch, with a new plan from here
                if self.cfg.get("gold_carry"):
                    self.earn(unit * GOLD_SHARES["e" if elite else "r"])
                cards, self.factor = card_reward({r.id for r in c.relics}, c.asc(12), sts.Room.ELITE if elite else sts.Room.MONSTER,
                                                 act, self.factor, rng)
                yield from self.card_choice(cards, act, left, total)
                if elite:
                    yield from self.relic_event(None, act, left, total)
                    if any(r.id == RID.BLACK_STAR for r in c.relics):
                        self.random_relic()
                    self.stats["map_elites"] = self.stats.get("map_elites", 0) + 1
            elif room == "REST":
                yield from self.campfire(act, left, total, last=act == 3 and y == MAP_FLOORS - 1)
            elif room == "SHOP":
                if not any(r.id == RID.ECTOPLASM for r in c.relics):
                    yield from self.shop(act, left, total)
            elif room == "TREASURE":
                if keys and not self.keys["sapphire"]:
                    yield from self.sapphire_chest(act, left, total, last=act == 3 and y == 8)
                elif self.cfg.get("relic_costs") and any(r.id == RID.CURSED_KEY for r in c.relics):
                    yield from self.chest(act, left, total)
                else:
                    yield from self.relic_event(None, act, left, total)
            else:
                yield from self.map_event(act, left, total)
        for k in range(slot + 1, MAP_SLOTS + 1):  # fights the path did not have: won, behind the decisions from here on
            self.pre += 1
            self.stats.setdefault("acts_won", {})[map_key(act, k)] = 1.0
        self.map_plan = None
        self.stats.setdefault("map_fights", []).append(slot)

    def play(self):
        cfg, c, rng = self.cfg, self.c, self.rng
        self.seed_base = rng.getrandbits(48)
        timed = cfg.get("relics_timed", 0)
        costs = cfg.get("relic_costs", 0)
        check = int(cfg.get("checkpoint", 0)) if self.judge_kind == "played" else 0
        acts = boss_acts(cfg)
        first_elite = {**({1: ELITE} if cfg.get("act1_elite") else {}), **(ACT_ELITE if cfg.get("act_elites") else {})}
        self.elite_kept = self.last_end = None
        self.pre = check > 0
        boss_won, post_from = 1.0, 0
        relics = {1: 0, 2: 0, 3: 0}
        for _ in range(0 if cfg.get("map") else _counts(cfg["relics"], rng)):  # on the map relics come from its rooms
            if timed:
                relics[rng.randint(1, 3)] += 1
            else:
                self.random_relic()
        if not timed:
            for r in self.boss_offer(int(cfg["boss_relics"])):
                c.obtain_relic(r)
        factor = c.card_rarity_factor
        self.factor = factor
        asc12 = c.asc(12)
        carry = cfg.get("gold_carry")
        if carry:
            c.gold, self.bank_broken = START_GOLD, False
        for act in (1, 2, 3):
            self.act_now = act  # the act being played, for drivers that act per act (scripts/plan_oracle.py --choose)
            if cfg.get("see_boss") and act in acts:
                self.boss_seen = boss_index(act, BOSSES[act][self.seed_base // 3 ** act % len(BOSSES[act])])
            if cfg.get("map"):
                unit = 15.0  # gold per share: a monster's 10 to 20, an elite's 25 to 35, the boss's 75 at A13
                yield from self.map_act(act, unit)
                left, total, factor = dict.fromkeys("reulx", 0), 1, self.factor
            else:
                n = {"r": _counts(cfg["rewards"], rng), "e": _counts(cfg["elites"], rng),
                     "u": _counts(cfg["upgrades"], rng), "x": _counts(cfg["removals"], rng), "l": relics[act]}
                slots = []  # what each relic event of the act gives, None for a random one
                if cfg.get("world_relics"):
                    slots = [None] * relics[act] + self.world_extras(act)
                    rng.shuffle(slots)
                    n["l"] = len(slots)
                if cfg.get("shops"):
                    n["s"] = _counts(cfg["shops"], rng)
                held = {r.id for r in c.relics}
                chest = costs and RID.CURSED_KEY in held
                if RID.ECTOPLASM in held and "s" in n:
                    n["s"] = 0
                if costs:
                    for k, share in events_kept(held).items():
                        n[k] = sum(rng.random() < share for _ in range(n[k]))
                two = act == 1 and cfg.get("act1_elites", 1) >= 2
                ahead = ([first_elite[act]] if act in first_elite else []) + [ELITE2] * two
                n["e"] = max(len(ahead), n["e"])
                halls = int(cfg.get("hallways", 0)) if act == 1 else int(cfg.get("late_hallways", 0))
                if act > 1 or two:
                    n["r"] = max(halls, n["r"])
                events = [k for k, m in n.items() for _ in range(m)]
                rng.shuffle(events)
                if act == 1 and cfg.get("elite_rewards"):
                    events = (elite_right_after if halls else elites_later)(events, int(cfg["elite_rewards"]))
                if two:
                    events = second_elite_after(events, ELITE2_AFTER)
                if act > 1 and halls:
                    events = elite_right_after(events, LATE_ELITE_AFTER)
                hall = 0
                left = dict(n)
                total = len(events) + 1  # and the boss's rares
                unit = ACT_GOLD[act] * rng.uniform(0.8, 1.2) / (sum(GOLD_SHARES.get(e, 0) for e in events) + BOSS_GOLD_SHARES) if carry else 0.0
                for ev in events:
                    left[ev] -= 1
                    if carry and ev in GOLD_SHARES:
                        self.earn(unit * GOLD_SHARES[ev])
                    if ev in "re":
                        played = False
                        if ev == "e" and ahead:
                            elite = ahead.pop(0)
                            self.stats.setdefault("before_boss", {})[elite] = self.fight_spec()
                            yield from self.own_fight(elite)
                            played = True
                        elif ev == "r" and hall < halls:
                            hall += 1
                            yield from self.own_fight(HALL + hall if act == 1 else late_hall(act, hall))
                            played = True
                        room = sts.Room.ELITE if ev == "e" else sts.Room.MONSTER
                        feed_here = not (played and cfg.get("hp_chain") and self.judge_kind == "played")  # else the fight did it
                        if cfg.get("feed_hp") and feed_here and any(x.id == sts.CardId.FEED for x in c.deck):
                            c.max_hp += _counts(cfg["feed_hp"], rng)
                        cards, factor = card_reward({r.id for r in c.relics}, asc12, room, act, factor, rng)
                        self.factor = factor
                        yield from self.card_choice(cards, act, left, total)
                        if costs and ev == "e" and any(r.id == RID.BLACK_STAR for r in c.relics):
                            self.random_relic()
                    elif ev == "s":
                        yield from self.shop(act, left, total)
                    elif ev == "l":
                        special = slots.pop() if slots else None
                        if chest and special is None:
                            chest = False
                            yield from self.chest(act, left, total)
                        else:
                            yield from self.relic_event(special, act, left, total)
                    else:
                        yield from self.deck_edit(ev, act, left, total)
            self.stats.setdefault("before_boss", {})[act] = self.fight_spec()  # for scripts/builder_probe.py
            if act == check:
                spec = self.checkpoint_spec(act)
                boss_won = (yield ("fight", spec))[0]
                self.pre, post_from = False, len(self.trace)
                self.stats.update(boss_won=boss_won, boss=spec["encounter"])
                if boss_won == 0.0 and self.mode == "learn":
                    self.stats.update(forecast=0.0, won=0.0, dealt=0.0, kept=0.0, reward=0.0)
                    return self.finish(0.0, boss_won, post_from)
            if act in acts:
                yield from self.own_fight(act)
            if act == 3 and cfg.get("act3_second"):
                yield from self.own_fight(SECOND)
            if carry:
                self.earn(unit * BOSS_GOLD_SHARES)
            self.boss_seen = 0
            cards, factor = card_reward({r.id for r in c.relics}, asc12, sts.Room.BOSS, act, factor, rng)
            yield from self.card_choice(cards, act, left, total)
            if timed and act <= int(cfg["boss_relics"]):
                yield from self.boss_relic(act, left, total)
            self.hp_seen += (0.75 if c.asc(5) else 1.0) * (1.0 - self.hp_seen)  # the next act's start heals, at A5 75% of what is missing
        self.act_now = 4
        if cfg.get("shops") and not any(r.id == RID.ECTOPLASM for r in c.relics):  # act 4's shop, always there before the Heart
            yield from self.shop(3, dict.fromkeys("reuxl", 0), 1, gold_act=4)
        if carry:
            self.stats["gold_left"] = c.gold
        if cfg.get("keys"):
            self.stats["keys"] = sum(self.keys.values())
        if cfg.get("keys") and not all(self.keys.values()):  # without the three keys there is no act 4: the Heart counts as lost
            self.stats.update(forecast=0.0, won=0.0, dealt=0.0, kept=0.0, reward=0.0)
        else:
            res = yield from self.judge([(4, ME.THE_HEART, sts.Room.BOSS, BOSS_FLOOR[4])],
                                        self.judge_kind == "forecast" and bool(cfg.get("forecast_state")))
            p = res[0]
            self.stats["forecast"] = float(p[0])
            if self.judge_kind == "forecast":
                self.stats["reward"] = float(p[0])
            else:
                spec = self.with_potions(self.with_entry_hp(self.fight_spec(), 4), 4)
                if cfg.get("potions"):
                    spec = {**spec, "potions": list(self.potions)}
                won, dealt, kept = (yield ("fight", spec))[:3]
                self.stats.update(won=won, dealt=dealt, kept=kept,
                                  reward=won + (1.0 - won) * cfg["dealt"] * dealt + cfg["hp_bonus"] * kept)
        if acts:
            boss_won = float(np.prod(list(self.stats["acts_won"].values())))
        return self.finish(self.stats["reward"], boss_won, post_from)

    def finish(self, heart: float, boss_won: float, post_from: int):
        """The episode's result: each decision's target and the stats."""
        c = self.c
        self.stats["reward"] = boss_won * heart
        self.stats["heart"] = self.stats.get("won", self.stats["forecast"])
        self.stats["deck_size"] = len(c.deck)
        self.stats["powers"] = sum(x.type == TYPE.POWER for x in c.deck)
        self.stats["upgraded"] = sum(x.upgrade_count > 0 for x in c.deck) / max(1, len(c.deck))
        self.stats["final"] = self.fight_spec()
        self.stats["score"] = self.stats["reward"]
        if self.cfg.get("map"):  # each head learns from its half of the episodes (HeartEpisode.map_choose)
            for item in self.trace:
                if item[0] == "d":
                    item[1]["head"] = self.seed_base & 1
        if "acts_won" in self.stats:
            results = (*self.stats["acts_won"].values(), heart)
            return [(item[1], results) for item in self.trace if item[0] == "d"], self.stats
        return [(item[1], boss_won * heart if i < post_from else heart) for i, item in enumerate(self.trace) if item[0] == "d"], self.stats


def run_episodes(gens: list, value_fn, judge_fn, fight_fn=None) -> list:
    """Drive generators in lockstep: per round one value call and one judge call for all of them;
    fight_fn(specs) -> [(won, dealt, kept), ...] answers the ("fight", spec) requests of a round at once."""
    out = [None] * len(gens)
    pending = {}
    for i, g in enumerate(gens):
        pending[i] = (g, g.send(None))
    while pending:
        vals = [i for i, (_, r) in pending.items() if r[0] == "value"]
        judges = [i for i, (_, r) in pending.items() if r[0] == "judge"]
        fights = [i for i, (_, r) in pending.items() if r[0] == "fight"]
        answers = {}
        if fights and len(fights) == len(pending):  # played fights only once every episode waits for one
            for i, a in zip(fights, fight_fn([pending[i][1][1] for i in fights])):
                answers[i] = a
        if vals:
            feats = [f for i in vals for f in pending[i][1][1]]
            v = value_fn(feats)
            off = 0
            for i in vals:
                n = len(pending[i][1][1])
                answers[i] = v[off:off + n]
                off += n
        if judges:
            from stsbot.battle import concat_inputs
            rows = [r for i in judges for r in pending[i][1][1]]
            res = judge_fn(concat_inputs(rows))  # (P(win), HP fraction after) and maybe the potions kept
            off = 0
            for i in judges:
                n = len(pending[i][1][1])
                answers[i] = tuple(a[off:off + n] for a in res)
                off += n
        for i, a in answers.items():
            g = pending[i][0]
            try:
                pending[i] = (g, g.send(a))
            except StopIteration as e:
                out[i] = e.value
                del pending[i]
    return out


def boss_specs(deck: dict, game_seed: int, act: int, hp_share: float = 1.0) -> list:
    """One fight against each boss of the act. The same fight seeds for one game seed on every side and HP."""
    hp = {"hp": max(1, round(deck["max_hp"] * hp_share))} if hp_share < 1 else {}
    bottled = {"bottled": deck["bottled"]} if "bottled" in deck else {}
    return [{"deck": deck["deck"], "relics": deck["relics"], "max_hp": deck["max_hp"], "seed": game_seed * 100 + 10 * act + i,
             "n": 1, "act": act, "floor": BOSS_FLOOR[act], "encounter": e.name, **hp, **bottled} for i, e in enumerate(BOSSES[act])]


# ---------------------------------------------------------------------- the value network
def make_net(d: int = 64, layers: int = 2, heads: int = 4, stages: int = 1, outputs: int = 1, joint: int = 0, boss: int = 0, gold: int = 0,
             hp: int = 0, path: int = 0, keys: int = 0, potions: int = 0, asc: int = 0, judge_in: int = 0, tree_in: int = 0,
             policy: int = 0, policy_tau: float = 0.0):
    import torch
    from torch import nn

    from stsbot.nn.strategic_net import Layer

    class BuilderNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = {"d": d, "layers": layers, "heads": heads, **({"stages": stages} if stages > 1 else {}),
                        **({"outputs": outputs} if outputs > 1 else {}), **({"joint": 1} if joint else {}), **({"boss": 1} if boss else {}),
                        **({"gold": 1} if gold else {}), **({"hp": 1} if hp else {}), **({"path": 1} if path else {}),
                        **({"keys": 1} if keys else {}), **({"potions": 1} if potions else {}), **({"asc": 1} if asc else {}),
                        **({"judge_in": 1} if judge_in else {}), **({"tree_in": 1} if tree_in else {}),
                        **({"policy": 1, "policy_tau": float(policy_tau)} if policy else {})}
            self.outputs = outputs
            # joint_weight > 0: the value mixes in the joint output (heart_builder --joint, PLAN.md 14.2, "Czy mocniej nagradzać Hearta")
            self.joint_weight = 0.0
            self.card = nn.Embedding(len(sts.CardId.__members__) * (MAX_UP + 1) + 1, d, padding_idx=0)
            self.relic = nn.Embedding(len(sts.RelicId.__members__) + 1, d, padding_idx=0)
            self.kind = nn.Embedding(3, d)
            self.scal = nn.Linear(N_SCALARS, d)
            # the strategic network's layers: on ROCm their attention is plain matrix products
            # (scaled_dot_product_attention fails there in training, stsbot.nn.strategic_net._SDPA)
            self.layers = nn.ModuleList([Layer(d, heads, 2 * d) for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, outputs))
            # stages 2: decisions before the checkpoint fight have their own output (their value also holds the boss)
            self.pre = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1)) if stages > 1 else None
            # joint: per stage the logit of winning every fight from that one on; fights' results of one deck go
            # together, so the product of the outputs is not that chance (registered last: an optimizer's state
            # of a network without it still fits its other parameters)
            self.joint = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, outputs)) if joint else None
            # boss: scalars[BOSS], added to the scalars' token; starts at zero, so weights without it play as they did (registered last too)
            self.boss = nn.Embedding(10, d) if boss else None
            if boss:
                nn.init.zeros_(self.boss.weight)
            # gold: scalars[GOLD], the purse, added to the scalars' token; starts at zero as boss does (registered last)
            self.gold = nn.Linear(1, d) if gold else None
            if gold:
                nn.init.zeros_(self.gold.weight)
                nn.init.zeros_(self.gold.bias)
            # hp: scalars[HP], the share of max HP, added to the scalars' token; starts at zero as boss does (registered last)
            self.hp = nn.Linear(1, d) if hp else None
            if hp:
                nn.init.zeros_(self.hp.weight)
                nn.init.zeros_(self.hp.bias)
            # path (map mode): the rooms still ahead as tokens (ROOM_TOKEN, by their place), and a second per fight head: the two
            # heads learn from the two halves of the episodes, one picks a path and the other values the pick (HeartEpisode.map_choose)
            self.path = path
            if path:
                self.room = nn.Embedding(len(ROOM_TOKEN) + 1 + bool(keys), d, padding_idx=0)  # keys: the burning elite's token too
                self.place = nn.Embedding(MAP_FLOORS + 2, d)
                self.path_kind = nn.Parameter(torch.zeros(d))
                self.head2 = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, outputs))
            # keys: scalars[KEYS:KEYS + 3], the keys held; potions: scalars[POTS:], the potions held; both added to the scalars'
            # token, starting at zero as boss does (registered last)
            self.keys = nn.Linear(3, d) if keys else None
            self.potion = nn.Linear(N_POTIONS, d) if potions else None
            for layer in (self.keys, self.potion):
                if layer is not None:
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
            # asc: scalars[ASC:ASC_SCALARS], the ascension modifiers off in this game (N4), added to the scalars' token,
            # starting at zero as boss does (registered last)
            self.asc = nn.Linear(len(ASC_LEVELS), d) if asc else None
            if asc:
                nn.init.zeros_(self.asc.weight)
                nn.init.zeros_(self.asc.bias)
            # judge_in: scalars[JUDGE:JUDGE_SCALARS], the fight judge's forecasts (N2 step c), added to the scalars' token;
            # zero weights and no bias, so weights without it play as they did and samples without the forecasts (zeros
            # there) never move it (registered last)
            self.judge_in = nn.Linear(JUDGE_SCALARS - JUDGE, d, bias=False) if judge_in else None
            if judge_in:
                nn.init.zeros_(self.judge_in.weight)
            # tree_in: scalars[TREE:TREE_SCALARS], the elites, shops and campfires ahead on the map (the user's decision
            # 2026-11-12), as judge_in: zero weights and no bias (registered last)
            self.tree_in = nn.Linear(TREE_SCALARS - TREE, d, bias=False) if tree_in else None
            if tree_in:
                nn.init.zeros_(self.tree_in.weight)
            # S8, PPO (PLAN.md 14.2, "PPO"): a policy head on the body, the bias it adds to an option's logit
            # log(value) / policy_tau; its last layer starts at zero, so the policy starts as the value's softmax
            self.pol = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1)) if policy else None
            if policy:
                nn.init.zeros_(self.pol[2].weight)
                nn.init.zeros_(self.pol[2].bias)

        def body(self, cards, relics, scalars, path=None):
            # ids shifted by one: 0 is padding
            scal = self.scal(scalars[:, :N_SCALARS])
            if self.boss is not None:
                scal = scal + self.boss(scalars[:, BOSS].long())
            if self.gold is not None:
                scal = scal + self.gold(scalars[:, GOLD:GOLD + 1])
            if self.hp is not None:
                scal = scal + self.hp(scalars[:, HP:HP + 1])
            if self.keys is not None:  # a batch of older samples alone is narrower, without the keys and the potions
                k = scalars[:, KEYS:KEYS + 3]
                if k.shape[1] < 3:
                    k = torch.nn.functional.pad(k, (0, 3 - k.shape[1]))
                scal = scal + self.keys(k)
            if self.potion is not None:  # (a widened run's buffer: none of its older samples has the potions, so zeros)
                pt = scalars[:, POTS:POTS + N_POTIONS]
                if pt.shape[1] < N_POTIONS:
                    pt = torch.nn.functional.pad(pt, (0, N_POTIONS - pt.shape[1]))
                scal = scal + self.potion(pt)
            if self.asc is not None:  # a batch of older samples alone is narrower: all of them A20's (zeros)
                a = scalars[:, ASC:ASC_SCALARS]
                if a.shape[1] < len(ASC_LEVELS):
                    a = torch.nn.functional.pad(a, (0, len(ASC_LEVELS) - a.shape[1]))
                scal = scal + self.asc(a)
            if self.judge_in is not None:  # likewise a batch of samples without the forecasts: zeros
                j = scalars[:, JUDGE:JUDGE_SCALARS]
                if j.shape[1] < JUDGE_SCALARS - JUDGE:
                    j = torch.nn.functional.pad(j, (0, JUDGE_SCALARS - JUDGE - j.shape[1]))
                scal = scal + self.judge_in(j)
            if self.tree_in is not None:  # and samples without the counts ahead
                tr = scalars[:, TREE:TREE_SCALARS]
                if tr.shape[1] < TREE_SCALARS - TREE:
                    tr = torch.nn.functional.pad(tr, (0, TREE_SCALARS - TREE - tr.shape[1]))
                scal = scal + self.tree_in(tr)
            x = torch.cat([scal[:, None] + self.kind.weight[0],
                           self.card(cards) + self.kind.weight[1], self.relic(relics) + self.kind.weight[2]], 1)
            keep = torch.cat([torch.ones_like(cards[:, :1], dtype=torch.bool), cards != 0, relics != 0], 1)
            if self.path:
                if path is None:
                    path = torch.zeros_like(cards[:, :1])
                places = torch.arange(path.shape[1], device=path.device).clamp(max=MAP_FLOORS + 1)
                x = torch.cat([x, self.room(path) + self.place(places)[None] + self.path_kind], 1)
                keep = torch.cat([keep, path != 0], 1)
            for layer in self.layers:
                x = layer(x, keep)
            return self.norm(x[:, 0])

        def logits(self, cards, relics, scalars, path=None, head=None):
            """outputs > 1: per fight of the episode, the logit of winning it (with path: the head of each row's head, the first for -1)."""
            h = self.body(cards, relics, scalars, path)
            out = self.head(h)
            if self.path and head is not None:
                out = torch.where((head == 1)[:, None], self.head2(h), out)
            return out

        def policy_bias(self, h):
            """The policy head's bias of each row's option, from the body's output h (zeros without a head)."""
            if self.pol is None:
                return torch.zeros(h.shape[0], device=h.device)
            return self.pol(h)[:, 0]

        def joint_logit(self, h, scalars):
            """The joint output at each decision's stage: the logit of winning every fight still ahead."""
            at = scalars[:, PRE].long().clamp(0, self.outputs - 1)
            return self.joint(h).gather(1, at[:, None])[:, 0]

        def heads(self, cards, relics, scalars, path=None, head=None):
            """(per fight logits, the joint output's logit or None), from one pass of the body; with path each row's head
            (in learning: the half of its episode)."""
            h = self.body(cards, relics, scalars, path)
            out = self.head(h)
            if self.path and head is not None:
                out = torch.where((head == 1)[:, None], self.head2(h), out)
            return out, (self.joint_logit(h, scalars) if self.joint is not None else None)

        def forward(self, cards, relics, scalars, path=None, head=None):
            h = self.body(cards, relics, scalars, path)
            if self.outputs > 1:  # the chance of winning all the fights still ahead
                behind = torch.arange(self.outputs, device=h.device) < scalars[:, PRE:PRE + 1]
                p = torch.sigmoid(self.head(h)).masked_fill(behind, 1.0).prod(1)
                if self.path:  # head: 0 or 1 that head alone, else (-1) the mean of both
                    p2 = torch.sigmoid(self.head2(h)).masked_fill(behind, 1.0).prod(1)
                    if head is None:
                        return (p + p2) / 2
                    return torch.where(head == 0, p, torch.where(head == 1, p2, (p + p2) / 2))
                if self.joint is None or self.joint_weight <= 0:
                    return p
                w = self.joint_weight
                return p ** (1 - w) * torch.sigmoid(self.joint_logit(h, scalars)) ** w
            v = self.head(h)[:, 0]
            return v if self.pre is None else torch.where(scalars[:, PRE] > 0, self.pre(h)[:, 0], v)

    return BuilderNet()


def load_builder(net, ck: dict) -> bool:
    """A checkpoint's weights; the output before the checkpoint fight starts as a copy of the only output of a
    network trained without one, and with one more fight per episode, ahead of the others, its output as a copy of the
    next fight's (True then: its optimizer's state does not fit). A joint output the checkpoint has not starts as a
    copy of the per fight head: at the last stage that is the right chance, before it too high."""
    new_joint = net.joint is not None and "joint.0.weight" not in ck["state"]
    new_boss = net.boss is not None and "boss.weight" not in ck["state"]  # keeps its zeros
    new_boss = new_boss or (net.gold is not None and "gold.weight" not in ck["state"])  # so do the purse's weights
    new_boss = new_boss or (net.hp is not None and "hp.weight" not in ck["state"])  # and the HP's
    new_boss = new_boss or (net.keys is not None and "keys.weight" not in ck["state"])  # the keys'
    new_boss = new_boss or (net.potion is not None and "potion.weight" not in ck["state"])  # and the potions'
    new_boss = new_boss or (getattr(net, "asc", None) is not None and "asc.weight" not in ck["state"])  # the modifiers' (N4)
    new_boss = new_boss or (getattr(net, "judge_in", None) is not None and "judge_in.weight" not in ck["state"])  # the judge's (N2 c)
    new_boss = new_boss or (getattr(net, "tree_in", None) is not None and "tree_in.weight" not in ck["state"])  # the map ahead's
    new_boss = new_boss or (getattr(net, "pol", None) is not None and "pol.2.weight" not in ck["state"])  # the policy head's (S8)
    if net.outputs == ck["cfg"].get("outputs", 1) + 1:
        import torch
        state = dict(ck["state"])
        for k in ("head.2.weight", "head.2.bias"):
            state[k] = torch.cat([state[k][:1], state[k]], 0)
        net.load_state_dict(state, strict=not (new_joint or new_boss))
        fresh = True
    else:
        fresh = net.pre is not None and "pre.0.weight" not in ck["state"]
        net.load_state_dict(ck["state"], strict=not (fresh or new_joint or new_boss))
        if fresh:
            net.pre.load_state_dict(net.head.state_dict())
    if new_joint:
        net.joint.load_state_dict(net.head.state_dict())
    net.joint_weight = float(ck.get("joint_weight", 0.0)) if net.joint is not None else 0.0
    return fresh


def load_optimizer(opt, sd: dict) -> None:
    """An optimizer's saved state; a network that has since got a joint output keeps the state of its other
    parameters (the joint ones come last and start without one)."""
    now = opt.state_dict()["param_groups"][0]["params"]
    if len(now) > len(sd["param_groups"][0]["params"]):
        sd = {"state": sd["state"], "param_groups": [{**sd["param_groups"][0], "params": now}]}
    opt.load_state_dict(sd)


def load_wider(net, ck: dict, cfg: dict) -> None:
    """A checkpoint's weights in a world with more fights (cfg): each fight it knows keeps its output, and a new one starts as a
    copy of the closest: act 3's bosses of act 2's boss, the hallways and the other elites of act 1's elite. The Heart stays last."""
    known = fight_order(ck["heart"])
    picks = [known.index(k if k in known else 2 if k in (3, SECOND) else ELITE) for k in fight_order(cfg)] + [len(known)]
    state = dict(ck["state"])
    for k in ("head.2.weight", "head.2.bias"):
        state[k] = state[k][picks]
    net.load_state_dict(state, strict=net.joint is None and net.boss is None and net.gold is None and net.hp is None
                        and net.keys is None and net.potion is None and getattr(net, "judge_in", None) is None
                        and getattr(net, "tree_in", None) is None and getattr(net, "pol", None) is None)
    if net.joint is not None:
        net.joint.load_state_dict(net.head.state_dict())


def adopt_timed_relics(net, ck: dict):
    """A network trained with all relics from the start never saw the input "relics left in the act" other
    than 0, so its random weights mean nothing: zero them, the input then starts without any effect."""
    if not ck.get("heart", {}).get("relics_timed", 0):
        net.scal.weight.data[:, 8] = 0.0


def batch(feats: list, device):
    """Padded tensors of a list of features (ids shifted by one, 0 is padding)."""
    import torch
    n = len(feats)
    lc = max(1, max(len(f["cards"]) for f in feats))
    lr = max(1, max(len(f["relics"]) for f in feats))
    cards = np.zeros((n, lc), np.int64)
    relics = np.zeros((n, lr), np.int64)
    for i, f in enumerate(feats):
        cards[i, :len(f["cards"])] = np.asarray(f["cards"], np.int64) + 1
        relics[i, :len(f["relics"])] = np.asarray(f["relics"], np.int64) + 1
    width = max(len(f["scalars"]) for f in feats)  # some with room for keys and potions (wide_scalars)
    scal = np.zeros((n, width), np.float32)
    for i, f in enumerate(feats):
        scal[i, :len(f["scalars"])] = f["scalars"]
    out = (torch.from_numpy(cards).to(device), torch.from_numpy(relics).to(device), torch.from_numpy(scal).to(device))
    if any("path" in f for f in feats):  # map mode: the rooms ahead and the head of each row
        lp = max(1, max(len(f.get("path", ())) for f in feats))
        path = np.zeros((n, lp), np.int64)
        for i, f in enumerate(feats):
            path[i, :len(f.get("path", ()))] = f.get("path", ())
        head = np.array([f.get("head", -1) for f in feats], np.int64)
        out += (torch.from_numpy(path).to(device), torch.from_numpy(head).to(device))
    return out
