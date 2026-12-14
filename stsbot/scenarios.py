"""Battle scenarios: the battle camp's random fights (PLAN.md 6.4, days 1-2) and fixed test sets (7.1).

A scenario is a small JSON-able record (deck, relics, potions, HP, act, floor, encounter, seed).
build() turns it into a GameContext and a BattleContext against that encounter, so a test set
is just a list of scenarios and plays the same fights for every checkpoint.

The random generator makes plausible decks without any bot's choices in them (PLAN.md 1: from
scratch): the Ironclad starter deck plus random cards of the act's rarity mix, random upgrades and
removals, random relics and potions, HP between 40% and 100%. A20 structure throughout. Act-4
fights can also take decks from human runs (stsbot.human_decks); those scenarios carry their exact
max HP and HP.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import slaythespire as sts

from stsbot.fileio import replace_file

GENERATOR_VERSION = 1

ENCOUNTERS = {
    1: {"weak": ["CULTIST", "JAW_WORM", "TWO_LOUSE", "SMALL_SLIMES"],
        "strong": ["GREMLIN_GANG", "LOTS_OF_SLIMES", "RED_SLAVER", "EXORDIUM_THUGS", "EXORDIUM_WILDLIFE",
                   "BLUE_SLAVER", "LOOTER", "LARGE_SLIME", "THREE_LOUSE", "TWO_FUNGI_BEASTS"],
        "elite": ["GREMLIN_NOB", "LAGAVULIN", "THREE_SENTRIES"],
        "boss": ["SLIME_BOSS", "THE_GUARDIAN", "HEXAGHOST"]},
    2: {"weak": ["SPHERIC_GUARDIAN", "CHOSEN", "SHELL_PARASITE", "THREE_BYRDS", "TWO_THIEVES"],
        "strong": ["CHOSEN_AND_BYRDS", "SENTRY_AND_SPHERE", "SNAKE_PLANT", "SNECKO", "CENTURION_AND_HEALER",
                   "CULTIST_AND_CHOSEN", "THREE_CULTIST", "SHELLED_PARASITE_AND_FUNGI"],
        "elite": ["GREMLIN_LEADER", "SLAVERS", "BOOK_OF_STABBING"],
        "boss": ["AUTOMATON", "COLLECTOR", "CHAMP"]},
    3: {"weak": ["THREE_DARKLINGS", "ORB_WALKER", "THREE_SHAPES"],
        "strong": ["SPIRE_GROWTH", "TRANSIENT", "FOUR_SHAPES", "MAW", "SPHERE_AND_TWO_SHAPES",
                   "JAW_WORM_HORDE", "WRITHING_MASS"],
        "elite": ["GIANT_HEAD", "NEMESIS", "REPTOMANCER"],
        "boss": ["AWAKENED_ONE", "TIME_EATER", "DONU_AND_DECA"]},
    4: {"elite": ["SHIELD_AND_SPEAR"], "boss": ["THE_HEART"]},
}
ROOM = {"weak": "MONSTER", "strong": "MONSTER", "elite": "ELITE", "boss": "BOSS"}
# Floors where each kind of fight happens, per act (inclusive ranges).
FLOORS = {
    1: {"weak": (1, 3), "strong": (4, 15), "elite": (6, 14), "boss": (16, 16)},
    2: {"weak": (18, 19), "strong": (20, 32), "elite": (23, 31), "boss": (33, 33)},
    3: {"weak": (35, 36), "strong": (37, 49), "elite": (40, 48), "boss": (50, 50)},
    4: {"elite": (53, 53), "boss": (55, 55)},
}
# How far into the run each fight is: drives deck size, upgrades, relics. 0 = floor 1, 1 = the Heart.
PROGRESS = {(1, "weak"): (0.0, 0.03), (1, "strong"): (0.03, 0.25), (1, "elite"): (0.08, 0.25),
            (1, "boss"): (0.25, 0.3), (2, "weak"): (0.3, 0.33), (2, "strong"): (0.33, 0.55),
            (2, "elite"): (0.38, 0.55), (2, "boss"): (0.55, 0.6), (3, "weak"): (0.6, 0.63),
            (3, "strong"): (0.63, 0.85), (3, "elite"): (0.68, 0.85), (3, "boss"): (0.85, 0.9),
            (4, "elite"): (0.93, 0.95), (4, "boss"): (0.97, 1.0)}

# Relics a scenario may hold: everything in Ironclad's pools that needs no choice when picked up.
RELICS_COMMON = ["WHETSTONE", "THE_BOOT", "BLOOD_VIAL", "MEAL_TICKET", "PEN_NIB", "AKABEKO", "LANTERN",
                 "REGAL_PILLOW", "BAG_OF_PREPARATION", "ANCIENT_TEA_SET", "SMILING_MASK", "POTION_BELT",
                 "PRESERVED_INSECT", "OMAMORI", "MAW_BANK", "ART_OF_WAR", "TOY_ORNITHOPTER", "CERAMIC_FISH",
                 "VAJRA", "CENTENNIAL_PUZZLE", "STRAWBERRY", "HAPPY_FLOWER", "ODDLY_SMOOTH_STONE", "WAR_PAINT",
                 "BRONZE_SCALES", "JUZU_BRACELET", "DREAM_CATCHER", "NUNCHAKU", "TINY_CHEST", "ORICHALCUM",
                 "ANCHOR", "BAG_OF_MARBLES", "RED_SKULL"]
RELICS_UNCOMMON = ["SUNDIAL", "KUNAI", "PEAR", "BLUE_CANDLE", "ETERNAL_FEATHER", "STRIKE_DUMMY", "SINGING_BOWL",
                   "MATRYOSHKA", "INK_BOTTLE", "THE_COURIER", "FROZEN_EGG", "ORNAMENTAL_FAN", "GREMLIN_HORN",
                   "HORN_CLEAT", "TOXIC_EGG", "LETTER_OPENER", "QUESTION_CARD", "SHURIKEN", "MOLTEN_EGG",
                   "MEAT_ON_THE_BONE", "DARKSTONE_PERIAPT", "MUMMIFIED_HAND", "PANTOGRAPH",
                   "WHITE_BEAST_STATUE", "MERCURY_HOURGLASS", "SELF_FORMING_CLAY", "PAPER_PHROG"]
RELICS_RARE = ["GINGER", "OLD_COIN", "BIRD_FACED_URN", "UNCEASING_TOP", "TORII", "STONE_CALENDAR", "SHOVEL",
               "WING_BOOTS", "THREAD_AND_NEEDLE", "TURNIP", "ICE_CREAM", "CALIPERS", "LIZARD_TAIL",
               "PRAYER_WHEEL", "GIRYA", "DEAD_BRANCH", "DU_VU_DOLL", "POCKETWATCH", "MANGO", "INCENSE_BURNER",
               "GAMBLING_CHIP", "PEACE_PIPE", "CAPTAINS_WHEEL", "FOSSILIZED_HELIX", "TUNGSTEN_ROD",
               "MAGIC_FLOWER", "CHARONS_ASHES", "CHAMPION_BELT"]
RELICS_BOSS = ["FUSION_HAMMER", "VELVET_CHOKER", "RUNIC_DOME", "SLAVERS_COLLAR", "SNECKO_EYE", "CURSED_KEY",
               "BUSTED_CROWN", "ECTOPLASM", "SOZU", "PHILOSOPHERS_STONE", "BLACK_STAR", "SACRED_BARK",
               "RUNIC_PYRAMID", "COFFEE_DRIPPER", "BLACK_BLOOD", "MARK_OF_PAIN", "RUNIC_CUBE"]
RELICS_SHOP = ["SLING_OF_COURAGE", "HAND_DRILL", "TOOLBOX", "CHEMICAL_X", "LEES_WAFFLE", "ORANGE_PELLETS",
               "CLOCKWORK_SOUVENIR", "FROZEN_EYE", "THE_ABACUS", "MEDICAL_KIT", "STRANGE_SPOON",
               "MEMBERSHIP_CARD", "BRIMSTONE"]
POTIONS = ["ATTACK_POTION", "BLOCK_POTION", "DEXTERITY_POTION", "ENERGY_POTION", "EXPLOSIVE_POTION",
           "FEAR_POTION", "FIRE_POTION", "FLEX_POTION", "POWER_POTION", "SKILL_POTION", "STRENGTH_POTION",
           "SWIFT_POTION", "WEAK_POTION", "BLOOD_POTION", "COLORLESS_POTION", "SPEED_POTION",
           "ANCIENT_POTION", "DISTILLED_CHAOS", "DUPLICATION_POTION", "ESSENCE_OF_STEEL", "GAMBLERS_BREW",
           "LIQUID_BRONZE", "LIQUID_MEMORIES", "REGEN_POTION", "ELIXIR_POTION", "CULTIST_POTION",
           "ENTROPIC_BREW", "FAIRY_POTION", "FRUIT_JUICE", "SMOKE_BOMB", "SNECKO_OIL", "HEART_OF_IRON"]
CURSES = ["CLUMSY", "DECAY", "DOUBT", "INJURY", "NORMALITY", "PAIN", "PARASITE", "REGRET", "SHAME", "WRITHE"]


def _pool(card_type, rarity) -> list[str]:
    return [c.name for c in sts.get_card_pool(sts.CharacterClass.IRONCLAD, card_type, rarity)]


_CARDS = None


def card_pools() -> dict[str, list[str]]:
    global _CARDS
    if _CARDS is None:
        T, R = sts.CardType, sts.CardRarity
        _CARDS = {r: sum((_pool(t, getattr(R, r)) for t in (T.ATTACK, T.SKILL, T.POWER)), [])
                  for r in ("COMMON", "UNCOMMON", "RARE")}
        _CARDS["COLORLESS"] = [c.name for c in sts.get_colorless_card_pool()]
    return _CARDS


@dataclass
class Scenario:
    id: str
    seed: int
    act: int
    kind: str                       # weak | strong | elite | boss
    floor: int
    encounter: str
    deck: list = field(default_factory=list)      # [card id name, upgrades]
    relics: list = field(default_factory=list)    # relic id names (Burning Blood included)
    potions: list = field(default_factory=list)   # potion names
    hp_frac: float = 1.0
    max_hp_bonus: int = 0
    gold: int = 100
    ascension: int = 20
    ascension_flags: int | None = None  # the modifiers, bit k-1 for level k's (None: 1..ascension)
    max_hp: int | None = None       # exact max HP and HP (decks from human runs); None: from the
    hp: int | None = None           # starting max HP + max_hp_bonus, and hp_frac
    relic_values: dict = field(default_factory=dict)   # stored relic counters, e.g. Girya's lifts
    bottled: dict = field(default_factory=dict)        # bottle relic -> the card id in it

    @property
    def room(self) -> str:
        return ROOM[self.kind]

    def build(self):
        """-> (GameContext, BattleContext) at the start of the fight."""
        gc = sts.GameContext(sts.CharacterClass.IRONCLAD, self.seed, self.ascension,
                             ascension_flags=self.ascension_flags)
        if self.max_hp is None:
            gc.clear_deck()
            for name, ups in self.deck:
                gc.obtain_card(sts.Card(getattr(sts.CardId, name), int(ups)))
            held = {r.id.name for r in gc.relics}
            for name in self.relics:
                if name not in held:
                    gc.obtain_relic(getattr(sts.RelicId, name))
                    held.add(name)
        else:
            self._exact_deck_and_relics(gc)
        for name in self.potions:
            if gc.potion_count < gc.potion_capacity:
                gc.obtain_potion(getattr(sts.Potion, name))
        gc.act = self.act
        gc.floor_num = self.floor
        gc.cur_room = getattr(sts.Room, self.room)
        gc.gold = self.gold
        if self.max_hp is None:
            gc.max_hp = gc.max_hp + self.max_hp_bonus
            gc.cur_hp = max(1, min(gc.max_hp, round(self.hp_frac * gc.max_hp)))
        else:
            gc.max_hp = self.max_hp
            gc.cur_hp = max(1, min(self.max_hp, self.hp if self.hp is not None else self.max_hp))
        bc = sts.bot.battle_for_encounter(gc, getattr(sts.MonsterEncounter, self.encounter))
        return gc, bc

    # Relics that change cards obtained after them (an egg upgrades them, Omamori stops curses)
    # and the bottles, which ask for a card of the deck. The rest change the deck when obtained
    # (Whetstone and War Paint upgrade cards, Pandora's Box transforms the starter cards).
    _AFTER_CARDS = ("MOLTEN_EGG", "TOXIC_EGG", "FROZEN_EGG", "OMAMORI", "DARKSTONE_PERIAPT", "CERAMIC_FISH",
                    "BOTTLED_FLAME", "BOTTLED_LIGHTNING", "BOTTLED_TORNADO")

    def _exact_deck_and_relics(self, gc) -> None:
        """A deck from a human run as it was: relics first, so whatever they do to the deck when
        obtained is done to the starter deck that is thrown away next; then the cards; then the
        relics that would change the cards, and the bottles with their cards."""
        held = {r.id.name for r in gc.relics}
        later = [n for n in self.relics if n in self._AFTER_CARDS]
        for name in self.relics:
            if name not in held and name not in later:
                gc.obtain_relic(getattr(sts.RelicId, name))
                held.add(name)
        gc.clear_deck()
        for name, ups in self.deck:
            # Card(id, n) only sets the upgraded flag, and Searing Blow counts its upgrades in misc:
            # upgrade it n times. (The random generator keeps Card(id, n), so that the fixed test
            # set camp-v1 stays the same fights.)
            card = sts.Card(getattr(sts.CardId, name), 0)
            for _ in range(int(ups)):
                card.upgrade()
            gc.obtain_card(card)
        for name in later:
            if name in held:
                continue
            screen = gc.screen_state
            gc.obtain_relic(getattr(sts.RelicId, name))
            held.add(name)
            if name in self.bottled:     # a bottle: its card, instead of its card select screen
                card = getattr(sts.CardId, self.bottled[name])
                idx = next((i for i, c in enumerate(gc.deck) if c.id == card), None)
                if idx is None:
                    raise ValueError(f"{name}: {self.bottled[name]} is not in the deck")
                gc.bottle_card(idx)
                gc.screen_state = screen
        for name, value in self.relic_values.items():
            gc.set_relic_value(getattr(sts.RelicId, name), int(value))

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Scenario":
        return Scenario(**d)


def _pick_kind(rng: random.Random, act: int) -> str:
    if act == 4:
        return rng.choice(["elite", "boss", "boss"])
    return rng.choices(["weak", "strong", "elite", "boss"], weights=[1, 3, 2, 2])[0]


def random_scenario(rng: random.Random, act: int | None = None, kind: str | None = None,
                    ascension: int = 20, sid: str = "") -> Scenario:
    act = act or rng.choices([1, 2, 3, 4], weights=[0.34, 0.3, 0.26, 0.1])[0]
    kind = kind or _pick_kind(rng, act)
    lo, hi = PROGRESS[(act, kind)]
    t = rng.uniform(lo, hi)                       # progress through the run
    pools = card_pools()

    deck = [["STRIKE_RED", 0]] * 5 + [["DEFEND_RED", 0]] * 4 + [["BASH", 0]]
    deck = [list(c) for c in deck]
    n_add = max(0, round(rng.gauss(24 * t, 2 + 3 * t)))
    rare = 0.03 + 0.12 * t
    unc = 0.33 + 0.07 * t
    for _ in range(n_add):
        if rng.random() < 0.06:
            name = rng.choice(pools["COLORLESS"])
        else:
            r = rng.random()
            name = rng.choice(pools["RARE"] if r < rare else pools["UNCOMMON"] if r < rare + unc else pools["COMMON"])
        deck.append([name, 0])
    n_remove = min(8, max(0, round(rng.gauss(4 * t, 1))))
    basics = [i for i, (n, _) in enumerate(deck) if n in ("STRIKE_RED", "DEFEND_RED")]
    for i in sorted(rng.sample(basics, min(n_remove, len(basics))), reverse=True):
        del deck[i]
    p_up = min(0.85, 0.05 + 0.7 * t)
    for c in deck:
        if rng.random() < p_up:
            c[1] = rng.randint(1, 3) if c[0] == "SEARING_BLOW" else 1
    if ascension >= 10:
        deck.append(["ASCENDERS_BANE", 0])
    if t > 0.25 and rng.random() < 0.25:
        deck.append([rng.choice(CURSES), 0])

    relics = ["BURNING_BLOOD"]
    n_rel = max(0, round(rng.gauss(14 * t, 1 + 2 * t)))
    for _ in range(n_rel):
        r = rng.random()
        pool = RELICS_COMMON if r < 0.45 else RELICS_UNCOMMON if r < 0.78 else RELICS_RARE if r < 0.93 else RELICS_SHOP
        relics.append(rng.choice(pool))
    for _ in range(min(3, int(t / 0.3))):        # a boss relic after each act boss
        relics.append(rng.choice(RELICS_BOSS))
    relics = list(dict.fromkeys(relics))
    if "BLACK_BLOOD" in relics:
        relics.remove("BURNING_BLOOD")

    potions = [rng.choice(POTIONS) for _ in range(rng.choice([0, 0, 1, 1, 2, 2, 3]))]
    if kind == "boss":
        hp = rng.uniform(0.55, 1.0)
    elif kind == "elite":
        hp = rng.uniform(0.45, 1.0)
    else:
        hp = rng.uniform(0.35, 1.0)
    flo, fhi = FLOORS[act][kind]
    return Scenario(id=sid, seed=rng.randrange(1, 2**62), act=act, kind=kind, floor=rng.randint(flo, fhi),
                    encounter=rng.choice(ENCOUNTERS[act][kind]), deck=deck, relics=relics, potions=potions,
                    hp_frac=round(hp, 3), max_hp_bonus=max(0, round(rng.gauss(18 * t, 3))),
                    gold=rng.randint(0, 400), ascension=ascension)


# ---------------------------------------------------------------------------------- test sets
TESTSETS = Path(__file__).resolve().parent.parent / "data" / "testsets"
# Fights per (act, kind) in the standard camp test set: 640 fights, every encounter repeatedly.
CAMP_CELLS = {(1, "weak"): 24, (1, "strong"): 48, (1, "elite"): 48, (1, "boss"): 48,
              (2, "weak"): 24, (2, "strong"): 48, (2, "elite"): 48, (2, "boss"): 48,
              (3, "weak"): 24, (3, "strong"): 48, (3, "elite"): 48, (3, "boss"): 48,
              (4, "elite"): 48, (4, "boss"): 88}


TEST_SETS = {
    "camp-v1": CAMP_CELLS,
    "camp-mini": {k: 2 for k in CAMP_CELLS},   # 28 fights, for smoke tests
    # 50 fights with each boss of acts 2 and 3 and each elite of acts 3 and 4, for paired
    # comparisons of searches (PLAN.md 14.2, MCTS for bosses).
    "boss-elite-v1": {(2, "boss"): 150, (3, "boss"): 150, (3, "elite"): 150, (4, "elite"): 50},
    "boss-elite-v2": {(2, "boss"): 600, (3, "boss"): 600, (3, "elite"): 600, (4, "elite"): 200},
    "boss-elite-v3": {(2, "boss"): 150, (3, "boss"): 150},
    # New decks for training on the search's values, each played once (PLAN.md 14.2).
    "boss-elite-v4": {(2, "boss"): 600, (3, "boss"): 600},
    # More new decks for the policy head (A0 with more data, PLAN.md 14.2), each played once.
    "boss-elite-v5": {(2, "boss"): 2400, (3, "boss"): 2400},
    # The policy head's run to about 100k fights (A0, user's decision 2026-11-15 12:09: "zbieraj walki"), each deck
    # played once: v6 and v7 on two machines.
    "boss-elite-v6": {(2, "boss"): 15000, (3, "boss"): 15000},
    "boss-elite-v7": {(2, "boss"): 5000, (3, "boss"): 5000},
    # The other fights that may be long or close enough for a search: the bosses of act 1, the
    # elites of act 2 and the strong hallway fights of act 3.
    "other-fights-v1": {(1, "boss"): 450, (2, "elite"): 450, (3, "strong"): 210},
    # Elites of every act, for paired tests of cheaper searches at elites (tm_ufast's tuning; PLAN.md 14.2,
    # "Ostrzejszy wcześniejszy koniec searcha i krótsze strojenie", user's decision 2026-11-23 11:31).
    "elite-v1": {(1, "elite"): 2000, (2, "elite"): 2000, (3, "elite"): 2000, (4, "elite"): 2000},
    # Hallway fights at low HP (TEST_SET_HP), for paired tests of the full games' hallway search (MCTS 1000) against tm
    # where a hallway can end the run (Q2, user's decision 2026-11-26 08:55; PLAN.md 14.2, part 10, "Pięć razy większy
    # budżet dla `tm`").
    "hallway-lowhp-v1": {(1, "weak"): 200, (1, "strong"): 600, (2, "strong"): 600, (3, "strong"): 600},
    # The same above 40% HP, acts 2 and 3 only (act 1 gained nothing at low HP), for the HP threshold of that setting
    # (danger_fights; user's request 2026-11-26 12:42).
    "hallway-hp-v2": {(2, "strong"): 2000, (3, "strong"): 2000},
    # Act 1's hallways above 40% HP, whether tm pays there too (user's request 2026-11-26 13:30).
    "hallway-act1-v1": {(1, "weak"): 500, (1, "strong"): 1500},
}
# Test sets drawn from a seed of their own, so that they share no fight with camp-v1.
TEST_SET_SEEDS = {"boss-elite-v1": 20261029, "boss-elite-v2": 20261031, "boss-elite-v3": 20261101,
                  "boss-elite-v4": 20261107, "boss-elite-v5": 20261114,
                  "boss-elite-v6": 20261115, "boss-elite-v7": 20261116,
                  "other-fights-v1": 20261102, "elite-v1": 20261123, "hallway-lowhp-v1": 20261126,
                  "hallway-hp-v2": 20261127, "hallway-act1-v1": 20261128}
# Test sets whose fights start at an HP share drawn uniformly from their own range instead of random_scenario's range
# for the kind, from a generator of their own (seed + 1), so decks, relics and encounters are as they would be without it.
TEST_SET_HP = {"hallway-lowhp-v1": (0.10, 0.40), "hallway-hp-v2": (0.40, 1.00),
               "hallway-act1-v1": (0.40, 1.00)}
# Test sets made of fights of other test sets, each part with the number of fights per encounter
# (None: all of them), picked at random from a seed of their own: boss-elite-mix-v1 has random decks
# (boss-elite-v1), human decks (Spire Shield and Spear of act4-human-v1) and decks of our own full
# games before the bosses of acts 2 and 3 (act2-boss-games-v2 and act3-boss-games-v1, built on
# Windows by scripts/act2_boss_2x2.py), 750 fights (PLAN.md 14.2, MCTS for bosses). A part asking
# for more fights of an encounter than it has takes them all and tops them up with copies under
# other seeds (other draws and enemy rolls with the same deck), id suffix ":s<k>".
# boss-elite-mix-v2 has 250 fights per encounter and deck source: random decks with every boss of
# acts 2 and 3 and every elite of acts 3 and 4 (all of boss-elite-v1 and 200 of boss-elite-v2),
# decks of our games with the bosses of acts 2 and 3, human decks with Spire Shield and Spear, and
# all 480 human-deck Heart fights of act4-human-v1 and act4-human-heart-v2.
# boss-net-v1 compares battle networks inside the search on fights none of the above plays: a mix
# with "fresh" gives every fight a seed of its own (id suffix ":f"), so even a game deck already
# played elsewhere meets other draws and enemy rolls.
RANDOM_BOSS_ELITES = ("AUTOMATON", "COLLECTOR", "CHAMP", "AWAKENED_ONE", "TIME_EATER", "DONU_AND_DECA",
                      "GIANT_HEAD", "NEMESIS", "REPTOMANCER", "SHIELD_AND_SPEAR")
MIXED_TEST_SETS = {
    "boss-elite-mix-v1": {"seed": 20261030, "parts": [
        ("random", "boss-elite-v1", {e: 30 for e in RANDOM_BOSS_ELITES}),
        ("human", "act4-human-v1", {"SHIELD_AND_SPEAR": None}),
        ("games", "act2-boss-games-v2", {"AUTOMATON": 55, "COLLECTOR": 55, "CHAMP": 54}),
        ("games", "act3-boss-games-v1", {"AWAKENED_ONE": 54, "TIME_EATER": 54, "DONU_AND_DECA": 54}),
    ]},
    "boss-elite-mix-v2": {"seed": 20261032, "parts": [
        ("random", "boss-elite-v1", {e: None for e in RANDOM_BOSS_ELITES}),
        ("random", "boss-elite-v2", {e: 200 for e in RANDOM_BOSS_ELITES}),
        ("games", "act2-boss-games-v2", {"AUTOMATON": 250, "COLLECTOR": 250, "CHAMP": 250}),
        ("games", "act3-boss-games-v1", {"AWAKENED_ONE": 250, "TIME_EATER": 250, "DONU_AND_DECA": 250}),
        ("human", "act4-human-v1", {"SHIELD_AND_SPEAR": 250, "THE_HEART": None}),
        ("human", "act4-human-heart-v2", {"THE_HEART": None}),
    ]},
    "boss-net-v1": {"seed": 20261103, "fresh": True, "parts": [
        ("random", "boss-elite-v3", {e: None for e in RANDOM_BOSS_ELITES[:6]}),
        ("games", "act2-boss-games-v2", {"AUTOMATON": 100, "COLLECTOR": 100, "CHAMP": 100}),
        ("games", "act3-boss-games-v1", {"AWAKENED_ONE": 100, "TIME_EATER": 100, "DONU_AND_DECA": 100}),
        ("human", "act4-human-heart-v3", {"THE_HEART": None}),
    ]},
}


def deck_source(sid: str) -> str:
    """Where the deck of a fight of a mixed test set comes from (random, human, games), by its id."""
    for mix in MIXED_TEST_SETS.values():
        for label, name, _ in mix["parts"]:
            if sid.startswith(name + ":"):
                return label
    return ""
# Test sets of act-4 fights with decks from human runs (stsbot.human_decks), each deck as the player
# brought it, with two seeds: act4-human-v1 plays the test part of data/human/act4-decks.json;
# act4-human-train-v1 plays 120 Heart decks of the train part, the decks the camp trains on. The
# two side by side show whether the network learns the train decks by heart (PLAN.md 14.2).
# act4-human-heart-v2 plays the Heart decks of the test part again with six other seeds each, for
# paired comparisons of searches that need more Heart fights (PLAN.md 14.2, MCTS for bosses);
# act4-human-heart-v3 six more seeds each, for boss-net-v1.
HUMAN_TEST_SETS = {"act4-human-v1": {"split": "test"},
                   "act4-human-train-v1": {"split": "train", "encounter": "THE_HEART", "decks": 120},
                   "act4-human-heart-v2": {"split": "test", "encounter": "THE_HEART", "per_record": 6,
                                           "seed": 20261029},
                   "act4-human-heart-v3": {"split": "test", "encounter": "THE_HEART", "per_record": 6,
                                           "seed": 20261104},
                   # Every training deck with the Heart once: data for the policy head (PLAN.md 14.2).
                   "act4-human-train-heart-v2": {"split": "train", "encounter": "THE_HEART", "per_record": 1,
                                                 "seed": 20261105},
                   # Four more seeds per training deck: more data for the policy head.
                   "act4-human-train-heart-v3": {"split": "train", "encounter": "THE_HEART", "per_record": 4,
                                                 "seed": 20261106},
                   # Every training deck once more, on another seed: training on the search's values.
                   "act4-human-train-heart-v4": {"split": "train", "encounter": "THE_HEART", "per_record": 1,
                                                 "seed": 20261108},
                   # Four more seeds per training deck: A0 with more data (PLAN.md 14.2).
                   "act4-human-train-heart-v5": {"split": "train", "encounter": "THE_HEART", "per_record": 4,
                                                 "seed": 20261114},
                   # Sixteen more seeds per training deck: the policy head's run to about 100k fights.
                   "act4-human-train-heart-v6": {"split": "train", "encounter": "THE_HEART", "per_record": 16,
                                                 "seed": 20261115}}
# A human-deck set again, the same fights except that the relic counters the run files do not keep (Incense
# Burner, Happy Flower, Pen Nib, Nunchaku, Ink Bottle, Sundial; human_decks.COUNTER_RELICS) are drawn from each
# fight's seed instead of starting at 0. Ids keep the base set's after its name, so results pair fight by fight.
COUNTER_TEST_SETS = {"act4-human-v1c": "act4-human-v1", "act4-human-heart-v3c": "act4-human-heart-v3"}


def make_test_set(name: str = "camp-v1", seed: int = 20261024) -> list[Scenario]:
    if name in MIXED_TEST_SETS:
        mix = MIXED_TEST_SETS[name]
        rng = random.Random(mix["seed"])
        out = []
        for _, part, per_encounter in mix["parts"]:
            scen = load_test_set(part)
            for enc, n in per_encounter.items():
                pool = [s for s in scen if s.encounter == enc]
                out += pool if n is None or n >= len(pool) else sorted(rng.sample(pool, n), key=pool.index)
                for k in range(max(0, (n or 0) - len(pool))):
                    s = pool[k % len(pool)]
                    out.append(replace(s, id=f"{s.id}:s{k // len(pool) + 1}", seed=rng.randrange(1, 2**62)))
        if mix.get("fresh"):
            out = [replace(s, id=f"{s.id}:f", seed=rng.randrange(1, 2**62)) for s in out]
        return out
    if name in HUMAN_TEST_SETS:
        from stsbot.human_decks import make_test_set as human_test_set
        opts = dict(HUMAN_TEST_SETS[name])
        return human_test_set(name, opts.pop("seed", seed), **opts)
    if name in COUNTER_TEST_SETS:
        from stsbot.human_decks import draw_counters
        base = COUNTER_TEST_SETS[name]
        return [replace(s, id=name + s.id[len(base):] if s.id.startswith(base + ":") else f"{name}:{s.id}",
                        relic_values={**s.relic_values, **draw_counters(s)})
                for s in load_test_set(base)]
    if name not in TEST_SETS:
        raise ValueError(f"unknown test set {name!r} (known: {', '.join(sorted({*TEST_SETS, *HUMAN_TEST_SETS, *COUNTER_TEST_SETS}))})")
    rng = random.Random(TEST_SET_SEEDS.get(name, seed))
    hp_range = TEST_SET_HP.get(name)
    hp_rng = random.Random(TEST_SET_SEEDS.get(name, seed) + 1)
    out = []
    for (act, kind), n in TEST_SETS[name].items():
        for i in range(n):
            s = random_scenario(rng, act=act, kind=kind, sid=f"{name}:{act}-{kind}-{i:03d}")
            # Spread the encounters evenly instead of leaving it to chance.
            pool = ENCOUNTERS[act][kind]
            s.encounter = pool[i % len(pool)]
            if hp_range:
                s.hp_frac = round(hp_rng.uniform(*hp_range), 3)
            out.append(s)
    return out


def load_test_set(name: str = "camp-v1") -> list[Scenario]:
    """The named test set, written to data/testsets/ the first time so it never changes later."""
    path = TESTSETS / f"{name}.json"
    if path.exists():
        return [Scenario.from_json(d) for d in json.loads(path.read_text(encoding="utf-8"))["scenarios"]]
    scen = make_test_set(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"name": name, "generator_version": GENERATOR_VERSION,
                               "scenarios": [s.to_json() for s in scen]}), encoding="utf-8")
    replace_file(tmp, path)
    return scen
