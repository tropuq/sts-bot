"""The projected deck for the battle network's hint (games.hint_projection, PLAN.md 14.2 "Pomysł:
przewidywana talia").

The bosses of later acts are fought by the deck a few rewards from now, not by today's deck: an act-1
deck has no chance against an act-3 boss with any card added, so the boss cannot tell two cards apart,
while the deck it will have grown into can. project() plays that growth on an honest copy:

  - per act still to pass (the rest of the current one by its floor, then whole acts), `rewards`
    card rewards of hallway fights (the shop's cards counted in), `elites` of elites, `upgrades`
    upgrades and `removals` removals, in a random order, then the act boss's reward of three rares;
  - a card reward as the engine makes one (GameContext::createCardReward): rarities rolled with the
    room's chances and the rarity offset (card_rarity_factor), class cards drawn evenly from the
    engine's pools without repeats, from act 2 some non-rare cards upgraded;
  - a pick from a reward by a fixed choice model (PickTable: one weight per card and one for
    skipping, P(pick c) = w_c / (w_skip + sum of the offered weights)), so the bot's own taste
    without a network;
  - upgrades by a fixed order (powers, then rares, uncommons, commons, Bash, Strike and Defend last;
    ties by an order of the cards drawn once per future, so one more card in the deck moves no other
    card's upgrade), removals of curses first, then Strikes, then Defends, unupgraded ones first;
  - per act `relics` relics (elites, chests, events and the shop together; 50% common, 33% uncommon,
    17% rare as an elite's) and, after the act's boss, one boss relic of three offered, drawn from the
    Ironclad's pools (RelicPools.h) without the ones held and without the ones that open a screen of
    their own (BLOCKED); the pick is even, since a boss relic's worth hangs on the deck;
  - max HP (but for relics), potions and everything else as they are.

Fair play: the rewards come from the rules (pools, chances), drawn by the projection's own generator,
never from the game's rng. Common random numbers: the generator of the rewards and picks is seeded by
the draw and by what every option of one decision shares (the act's visible map, the act, the
stretch of 4 floors), never by the deck, so all options of a decision get the same future rewards and picks, and the
difference between their hints is the option's own. Only upgrades and removals look at the deck.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import OrderedDict

import slaythespire as sts

BOT = sts.bot
CID = sts.CardId
RID = sts.RelicId
RAR = sts.CardRarity
TYPE = sts.CardType

# Per act, near the bot's own games (joint1's policy, PLAN.md 14.2): about 8.4 cards added an act (6
# hallway rewards, 0.8 elite ones, the boss's, 1.2 bought), 3 upgrades, 0.7-1 removals, 2-2.3 relics
# besides the boss relic.
DEFAULTS = {"draws": 0, "rewards": 8.5, "elites": 1.0, "upgrades": 3.0, "removals": 0.8, "relics": 2.0,
            "table": None}
BOSS_FLOOR = {1: 16, 2: 33, 3: 50}
ACT_FLOORS = 16
FLOOR_BUCKET = 4
_POOLS: dict = {}
_UNREMOVABLE = {CID.ASCENDERS_BANE, CID.NECRONOMICURSE, CID.CURSE_OF_THE_BELL}
_BASIC = {CID.STRIKE_RED: 0, CID.DEFEND_RED: 1}
_RANK: dict = {}
_PLANS: OrderedDict = OrderedDict()
MAX_PLANS = 4096

# The Ironclad's relic pools (engine/include/constants/RelicPools.h).
RELICS = {
    "common": "WHETSTONE THE_BOOT BLOOD_VIAL MEAL_TICKET PEN_NIB AKABEKO LANTERN REGAL_PILLOW BAG_OF_PREPARATION "
              "ANCIENT_TEA_SET SMILING_MASK POTION_BELT PRESERVED_INSECT OMAMORI MAW_BANK ART_OF_WAR TOY_ORNITHOPTER "
              "CERAMIC_FISH VAJRA CENTENNIAL_PUZZLE STRAWBERRY HAPPY_FLOWER ODDLY_SMOOTH_STONE WAR_PAINT BRONZE_SCALES "
              "JUZU_BRACELET DREAM_CATCHER NUNCHAKU TINY_CHEST ORICHALCUM ANCHOR BAG_OF_MARBLES RED_SKULL",
    "uncommon": "BOTTLED_TORNADO SUNDIAL KUNAI PEAR BLUE_CANDLE ETERNAL_FEATHER STRIKE_DUMMY SINGING_BOWL MATRYOSHKA "
                "INK_BOTTLE THE_COURIER FROZEN_EGG ORNAMENTAL_FAN BOTTLED_LIGHTNING GREMLIN_HORN HORN_CLEAT TOXIC_EGG "
                "LETTER_OPENER QUESTION_CARD BOTTLED_FLAME SHURIKEN MOLTEN_EGG MEAT_ON_THE_BONE DARKSTONE_PERIAPT "
                "MUMMIFIED_HAND PANTOGRAPH WHITE_BEAST_STATUE MERCURY_HOURGLASS SELF_FORMING_CLAY PAPER_PHROG",
    "rare": "GINGER OLD_COIN BIRD_FACED_URN UNCEASING_TOP TORII STONE_CALENDAR SHOVEL WING_BOOTS THREAD_AND_NEEDLE "
            "TURNIP ICE_CREAM CALIPERS LIZARD_TAIL PRAYER_WHEEL GIRYA DEAD_BRANCH DU_VU_DOLL POCKETWATCH MANGO "
            "INCENSE_BURNER GAMBLING_CHIP PEACE_PIPE CAPTAINS_WHEEL FOSSILIZED_HELIX TUNGSTEN_ROD MAGIC_FLOWER "
            "CHARONS_ASHES CHAMPION_BELT",
    "boss": "FUSION_HAMMER VELVET_CHOKER RUNIC_DOME SLAVERS_COLLAR SNECKO_EYE PANDORAS_BOX CURSED_KEY BUSTED_CROWN "
            "ECTOPLASM TINY_HOUSE SOZU PHILOSOPHERS_STONE ASTROLABE BLACK_STAR SACRED_BARK EMPTY_CAGE RUNIC_PYRAMID "
            "CALLING_BELL COFFEE_DRIPPER BLACK_BLOOD MARK_OF_PAIN RUNIC_CUBE",
}
# Relics whose pickup opens a screen (a card to choose, cards to transform or remove).
BLOCKED = {"BOTTLED_TORNADO", "BOTTLED_LIGHTNING", "BOTTLED_FLAME", "PANDORAS_BOX", "TINY_HOUSE", "ASTROLABE",
           "EMPTY_CAGE", "CALLING_BELL"}
_RELIC_POOLS = {k: [getattr(RID, n) for n in v.split() if n not in BLOCKED] for k, v in RELICS.items()}
_RELIC_POOLS["boss_all"] = [getattr(RID, n) for n in RELICS["boss"].split()]  # stsbot.strategy.builder plays their screens
_RELIC_POOLS["uncommon_all"] = [getattr(RID, n) for n in RELICS["uncommon"].split()]  # with the bottles, which it fills


def settings(given: dict | None) -> dict:
    out = dict(DEFAULTS)
    out.update(given or {})
    return out


def pool(rarity) -> list:
    """The Ironclad's reward cards of one rarity (every type), as the engine's RarityCardPool."""
    if rarity not in _POOLS:
        cc = sts.CharacterClass.IRONCLAD
        _POOLS[rarity] = [c for t in (TYPE.ATTACK, TYPE.SKILL, TYPE.POWER) for c in sts.get_card_pool(cc, t, rarity)]
    return _POOLS[rarity]


def upgraded_chance(act: int, asc12: bool) -> float:
    """getUpgradedCardChance of the engine."""
    if act < 2:
        return 0.0
    if act == 2:
        return 0.125 if asc12 else 0.25
    return 0.25 if asc12 else 0.5


class PickTable:
    """A choice model for card rewards: a weight per card and one for skipping the reward."""

    def __init__(self, weights: dict | None = None, skip: float = 0.75, default: float = 1.0):
        self.weights = {int(k): float(v) for k, v in (weights or {}).items()}
        self.skip = skip
        self.default = default

    @classmethod
    def load(cls, path: str | None) -> "PickTable":
        """A table written by scripts/pick_table.py; None: every card the same, a fifth of rewards skipped."""
        if not path:
            return cls()
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        ids = sts.CardId.__members__
        return cls({int(ids[k]): v for k, v in d["cards"].items() if k in ids}, d["skip"], d.get("default", 1.0))

    def weight(self, card_id) -> float:
        return self.weights.get(int(card_id), self.default)

    def pick(self, offered: list, rng: random.Random):
        """The index of the picked card, or None for a skip."""
        w = [self.weight(c.id) for c in offered]
        x = rng.random() * (self.skip + sum(w))
        for i, v in enumerate(w):
            x -= v
            if x < 0:
                return i
        return None


def card_reward(held: set, asc12: bool, room, act: int, factor: int, rng: random.Random) -> tuple[list, int]:
    """Cards of one reward as GameContext::createCardReward makes them (held: the relics), and the new
    rarity offset."""
    n = 3 + (RID.QUESTION_CARD in held) - 2 * (RID.BUSTED_CROWN in held)
    rare = 10 if room == sts.Room.ELITE else 3
    uncommon = 40 if room == sts.Room.ELITE else 37
    if RID.NLOTHS_GIFT in held:
        rare *= 3
    ids, rarities = [], []
    for _ in range(max(1, n)):
        if room == sts.Room.BOSS:
            r = RAR.RARE
        else:
            roll = rng.randrange(100) + factor
            r = RAR.RARE if roll < rare else RAR.UNCOMMON if roll < rare + uncommon else RAR.COMMON
        if r == RAR.COMMON:
            factor = max(factor - 1, -40)
        elif r == RAR.RARE:
            factor = 5
        cards = pool(r)
        cid = rng.choice(cards)
        while cid in ids:
            cid = rng.choice(cards)
        ids.append(cid)
        rarities.append(r)
    up = upgraded_chance(act, asc12)
    return [sts.Card(c, int(r != RAR.RARE and rng.random() < up)) for c, r in zip(ids, rarities)], factor


def _upgrade_rank(card_id) -> int:
    """Powers first, then rares, uncommons, commons, Bash, Strike and Defend; 9 for curses and statuses."""
    r = _RANK.get(card_id)
    if r is None:
        c = sts.Card(card_id, 0)
        r = 9 if c.type in (TYPE.CURSE, TYPE.STATUS) else 0 if c.type == TYPE.POWER else \
            {RAR.RARE: 1, RAR.UNCOMMON: 2, RAR.COMMON: 3}.get(c.rarity, 5 if card_id in _BASIC else 4)
        _RANK[card_id] = r
    return r


def upgrade_one(gc, seed: int) -> bool:
    deck = gc.deck
    cand = [i for i, c in enumerate(deck) if _upgrade_rank(c.id) < 9 and c.upgradable]
    if not cand:
        return False
    # Ties by a fixed order of the cards for this future (hash of ints: the same in every process).
    i = min(cand, key=lambda i: (_upgrade_rank(deck[i].id), hash((seed, int(deck[i].id), deck[i].upgrade_count))))
    c = deck[i]
    gc.remove_card(i)
    gc.obtain_card(sts.Card(c.id, c.upgrade_count + 1))
    return True


def remove_one(gc) -> bool:
    deck = gc.deck
    for want in (lambda c: c.type == TYPE.CURSE and c.id not in _UNREMOVABLE, lambda c: c.id == CID.STRIKE_RED,
                 lambda c: c.id == CID.DEFEND_RED):
        group = [i for i, c in enumerate(deck) if want(c)]
        if group:
            gc.remove_card(min(group, key=lambda i: deck[i].upgrade_count))
            return True
    return False


def relic_offer(held: set, tier: str, n: int, rng: random.Random) -> list:
    pool = [r for r in _RELIC_POOLS[tier] if r not in held]
    return rng.sample(pool, min(n, len(pool)))


def map_print(gc) -> int:
    """A fingerprint of the act's visible map: the same in every option of a decision, new each game."""
    m = gc.map
    if m is None:
        return 0
    rooms = bytes(int(m.get_room_type(x, y)) & 0xFF for y in range(15) for x in range(7))
    return int.from_bytes(hashlib.blake2b(rooms, digest_size=8).digest(), "little")


def floor_bucket(gc) -> int:
    """The first floor of the run's stretch of FLOOR_BUCKET floors: the futures (their length and
    seeds) change only between stretches, so states of one stretch with the same deck share them."""
    return gc.floor_num - gc.floor_num % FLOOR_BUCKET


def draw_seed(gc, base: int, draw: int, fingerprint: int | None = None) -> int:
    fp = map_print(gc) if fingerprint is None else fingerprint
    key = f"{base}:{draw}:{fp}:{gc.act}:{floor_bucket(gc)}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") >> 1


def _counts(x: float, rng: random.Random) -> int:
    n = int(x)
    return n + (rng.random() < x - n)


def plan(gc, targets: list, seed: int, table: PickTable, cfg: dict) -> list:
    """The steps of one future, without the deck: ("card", Card), ("relic", RelicId), ("upgrade",),
    ("remove",) and ("boss", act) before each target's boss. They depend on the seed, where the run is
    and the relics, not on the deck, so the options of a decision share them (cached)."""
    key = (seed, tuple(targets), gc.act, floor_bucket(gc), gc.card_rarity_factor, gc.asc(12),
           frozenset(int(r.id) for r in gc.relics), id(table), tuple((k, cfg[k]) for k in sorted(cfg) if k != "table"))
    got = _PLANS.get(key)
    if got is not None:
        _PLANS.move_to_end(key)
        return got
    steps = []
    rng = random.Random(seed)
    factor = gc.card_rarity_factor
    held = {r.id for r in gc.relics}
    act = gc.act
    last = max(targets)
    while act <= last:
        if act == gc.act:
            share = min(1.0, max(0.0, (BOSS_FLOOR.get(act, 0) - floor_bucket(gc)) / ACT_FLOORS))
        else:
            share = 1.0
        events = (["r"] * _counts(cfg["rewards"] * share, rng) + ["e"] * _counts(cfg["elites"] * share, rng)
                  + ["u"] * _counts(cfg["upgrades"] * share, rng) + ["x"] * _counts(cfg["removals"] * share, rng)
                  + ["l"] * _counts(cfg.get("relics", 0.0) * share, rng))
        rng.shuffle(events)
        for ev in events:
            if ev in "re":
                room = sts.Room.ELITE if ev == "e" else sts.Room.MONSTER
                cards, factor = card_reward(held, gc.asc(12), room, act, factor, rng)
                i = table.pick(cards, rng)
                if i is not None:
                    steps.append(("card", cards[i]))
            elif ev == "l":
                roll = rng.randrange(100)
                offer = relic_offer(held, "common" if roll < 50 else "rare" if roll > 82 else "uncommon", 1, rng)
                if offer:
                    held.add(offer[0])
                    steps.append(("relic", offer[0]))
            else:
                steps.append(("upgrade",) if ev == "u" else ("remove",))
        if act in targets:
            steps.append(("boss", act))
        if act < last:
            cards, factor = card_reward(held, gc.asc(12), sts.Room.BOSS, act, factor, rng)
            i = table.pick(cards, rng)
            if i is not None:
                steps.append(("card", cards[i]))
            if cfg.get("relics", 0.0) > 0:
                offer = relic_offer(held, "boss", 3, rng)
                if offer:
                    r = rng.choice(offer)
                    held.add(r)
                    steps.append(("relic", r))
        act += 1
    _PLANS[key] = steps
    if len(_PLANS) > MAX_PLANS:
        _PLANS.popitem(last=False)
    return steps


def project(gc, targets: list, seed: int, table: PickTable, cfg: dict, on_target) -> None:
    """Grow the deck of an honest copy of gc towards the bosses of the acts in targets (ascending),
    calling on_target(act, copy) just before each one's boss fight."""
    c = BOT.resampled_copy(gc, seed)
    for step in plan(gc, targets, seed, table, cfg):
        kind = step[0]
        if kind == "card":
            c.obtain_card(step[1])
        elif kind == "relic":
            c.obtain_relic(step[1])
        elif kind == "upgrade":
            upgrade_one(c, seed)
        elif kind == "remove":
            remove_one(c)
        else:
            on_target(step[1], c)
