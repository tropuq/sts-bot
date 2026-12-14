"""Variants of a game state for learning from the end's data (PLAN.md 14.2, "Nauka sieci strategicznej od końca",
part 11, the user's decision of 2026-11-15 08:27): many different act 4 starts, good ones among them, made from the
wide generator's real states. A variant is a list of changes a run could make (ops), applied to an honest copy of the
game through the engine, so that relics' pickup effects, the eggs and Omamori work as in a run:

    ("add", card, upgrades)     a card from Ironclad's pools (rarities weighted towards good rewards) or the colorless one
    ("remove", card, upgrades)  a card out of the deck (a Strike, a Defend or a curse more often than not; never
                                Ascender's Bane, Curse of the Bell or Necronomicurse, which a run cannot take out)
    ("upgrade", card, upgrades) one copy upgraded
    ("relic", relic)            a relic from Ironclad's pools (engine/include/constants/RelicPools.h), never one whose
                                pickup opens a screen, nor Prismatic Shard (other classes' cards in the rewards)
    ("potion", potion)          into a free slot (Ironclad's and the shared potions)
    ("hp", share)               the current HP as a share of max HP
    ("gold", gold)
    ("key", color)              a key (red: ruby, blue: sapphire, green: emerald) already held; only as a twin kind
                                (KEY_TWINS: ruby, sapphire, emerald), never drawn by default. The emerald key also
                                takes the act's burning elite off the map: the caller rebuilds the map (act3_play's
                                no_burning), as the engine builds it for a run that holds the key
    ("counter", relic, value)   a held relic's counter (GameContext.set_relic_data) set to the other end of its range
                                (COUNTER_FLIPS: a spent Lizard Tail made ready and back, Omamori emptied or filled, Maw
                                Bank broken or working, Girya lifted three times or not at all, Wing Boots emptied or
                                filled); only as a twin kind (COUNTER_TWINS), never drawn by default

twin(state, rng, n) draws n random changes; climb(judge, state, rng, ...) keeps, step by step, the change among a few
drawn ones that raises the fight judge's W_4 most (stsbot.strategy.boss_step.values_w4, on a log scale), each climb with
its own focus (a random part of the card and relic pools), so that the good decks it finds differ. A climb only finds
decks: their labels come from real playouts, never from the judge, because it climbs to where the judge overrates decks
and those decks' real fights are what corrects it. apply(gc, ops) makes the changes on a game (an honest copy:
slaythespire.bot.resampled_copy, never gc.copy()), after(state, ops) on the act judge's state dict.
"""
from __future__ import annotations

import math
import random

import slaythespire as sts

RELICS = {  # Ironclad's pools, engine/include/constants/RelicPools.h
    "common": ("WHETSTONE", "THE_BOOT", "BLOOD_VIAL", "MEAL_TICKET", "PEN_NIB", "AKABEKO", "LANTERN", "REGAL_PILLOW",
               "BAG_OF_PREPARATION", "ANCIENT_TEA_SET", "SMILING_MASK", "POTION_BELT", "PRESERVED_INSECT", "OMAMORI",
               "MAW_BANK", "ART_OF_WAR", "TOY_ORNITHOPTER", "CERAMIC_FISH", "VAJRA", "CENTENNIAL_PUZZLE", "STRAWBERRY",
               "HAPPY_FLOWER", "ODDLY_SMOOTH_STONE", "WAR_PAINT", "BRONZE_SCALES", "JUZU_BRACELET", "DREAM_CATCHER",
               "NUNCHAKU", "TINY_CHEST", "ORICHALCUM", "ANCHOR", "BAG_OF_MARBLES", "RED_SKULL"),
    "uncommon": ("BOTTLED_TORNADO", "SUNDIAL", "KUNAI", "PEAR", "BLUE_CANDLE", "ETERNAL_FEATHER", "STRIKE_DUMMY",
                 "SINGING_BOWL", "MATRYOSHKA", "INK_BOTTLE", "THE_COURIER", "FROZEN_EGG", "ORNAMENTAL_FAN",
                 "BOTTLED_LIGHTNING", "GREMLIN_HORN", "HORN_CLEAT", "TOXIC_EGG", "LETTER_OPENER", "QUESTION_CARD",
                 "BOTTLED_FLAME", "SHURIKEN", "MOLTEN_EGG", "MEAT_ON_THE_BONE", "DARKSTONE_PERIAPT", "MUMMIFIED_HAND",
                 "PANTOGRAPH", "WHITE_BEAST_STATUE", "MERCURY_HOURGLASS", "SELF_FORMING_CLAY", "PAPER_PHROG"),
    "rare": ("GINGER", "OLD_COIN", "BIRD_FACED_URN", "UNCEASING_TOP", "TORII", "STONE_CALENDAR", "SHOVEL", "WING_BOOTS",
             "THREAD_AND_NEEDLE", "TURNIP", "ICE_CREAM", "CALIPERS", "LIZARD_TAIL", "PRAYER_WHEEL", "GIRYA",
             "DEAD_BRANCH", "DU_VU_DOLL", "POCKETWATCH", "MANGO", "INCENSE_BURNER", "GAMBLING_CHIP", "PEACE_PIPE",
             "CAPTAINS_WHEEL", "FOSSILIZED_HELIX", "TUNGSTEN_ROD", "MAGIC_FLOWER", "CHARONS_ASHES", "CHAMPION_BELT"),
    "boss": ("FUSION_HAMMER", "VELVET_CHOKER", "RUNIC_DOME", "SLAVERS_COLLAR", "SNECKO_EYE", "PANDORAS_BOX",
             "CURSED_KEY", "BUSTED_CROWN", "ECTOPLASM", "TINY_HOUSE", "SOZU", "PHILOSOPHERS_STONE", "ASTROLABE",
             "BLACK_STAR", "SACRED_BARK", "EMPTY_CAGE", "RUNIC_PYRAMID", "CALLING_BELL", "COFFEE_DRIPPER",
             "BLACK_BLOOD", "MARK_OF_PAIN", "RUNIC_CUBE"),
    "shop": ("SLING_OF_COURAGE", "HAND_DRILL", "TOOLBOX", "CHEMICAL_X", "LEES_WAFFLE", "ORRERY", "DOLLYS_MIRROR",
             "ORANGE_PELLETS", "PRISMATIC_SHARD", "CLOCKWORK_SOUVENIR", "FROZEN_EYE", "THE_ABACUS", "MEDICAL_KIT",
             "CAULDRON", "STRANGE_SPOON", "MEMBERSHIP_CARD", "BRIMSTONE"),
}
# a screen on pickup (GameContext::obtainRelic), Burning Blood's replacement, other classes' cards in the rewards
NO_RELIC = {"ASTROLABE", "BOTTLED_FLAME", "BOTTLED_LIGHTNING", "BOTTLED_TORNADO", "CAULDRON", "CALLING_BELL",
            "DOLLYS_MIRROR", "EMPTY_CAGE", "ORRERY", "TINY_HOUSE", "BLACK_BLOOD", "PRISMATIC_SHARD"}
RELIC_TIER_WEIGHTS = {"common": 0.42, "uncommon": 0.3, "rare": 0.16, "shop": 0.06, "boss": 0.06}
# Ironclad's and the shared potions (no other class's)
POTIONS = ("ANCIENT_POTION", "ATTACK_POTION", "BLESSING_OF_THE_FORGE", "BLOCK_POTION", "BLOOD_POTION",
           "COLORLESS_POTION", "CULTIST_POTION", "DEXTERITY_POTION", "DISTILLED_CHAOS", "DUPLICATION_POTION",
           "ELIXIR_POTION", "ENERGY_POTION", "ENTROPIC_BREW", "ESSENCE_OF_STEEL", "EXPLOSIVE_POTION", "FAIRY_POTION",
           "FEAR_POTION", "FIRE_POTION", "FLEX_POTION", "FRUIT_JUICE", "GAMBLERS_BREW", "HEART_OF_IRON",
           "LIQUID_BRONZE", "LIQUID_MEMORIES", "POWER_POTION", "REGEN_POTION", "SKILL_POTION", "SMOKE_BOMB",
           "SNECKO_OIL", "SPEED_POTION", "STRENGTH_POTION", "SWIFT_POTION", "WEAK_POTION")
CARD_RARITY_WEIGHTS = {"common": 0.45, "uncommon": 0.4, "rare": 0.12, "colorless": 0.03}
TWIN_KINDS = {"add": 0.3, "remove": 0.15, "upgrade": 0.2, "relic": 0.13, "potion": 0.07, "hp": 0.07, "gold": 0.08}
CLIMB_KINDS = {"add": 0.35, "remove": 0.2, "upgrade": 0.25, "relic": 0.2}
KEY_TWINS = {"ruby": "red", "sapphire": "blue", "emerald": "green"}  # twin kinds of a key held from the start
# twin kinds of the potions held (the user's potion plan of 2026-11-28 10:04, M0): unpotion takes one held potion away;
# never drawn by default, so TWIN_KINDS' draws stay as they were
POTION_TWINS = ("unpotion",)
# Map twins (the user's idea of 2026-11-25 12:55, PLAN.md 14.2 part 11): one map row k rows ahead made all plain fights
# (mwall, the reference), all elites (ewall: an elite on every road) or plain fights and one elite (eone: an elite one can
# go round), with one HP share; a start's map twins share the row, the HP and the elite's node. Needs an engine with
# SpireMap.set_room_type; measured with seeds by place (act2_play.py --place-seeds). Shop and ? twins (the user's idea of
# 2026-12-10 10:38, after the loop-retrained V_3 went from shops to ? rooms): the row all shops (swall) or all ? rooms
# (qwall), or plain fights and one shop (sone) or one ? room (qone) on the node eone would use; scripts/map_twins.py
# --set shop prices them.
MAP_TWINS = ("mwall", "ewall", "eone", "swall", "qwall", "sone", "qone")
MAP_WALL = {"mwall": "MONSTER", "ewall": "ELITE", "swall": "SHOP", "qwall": "EVENT", "eone": "MONSTER",
            "sone": "MONSTER", "qone": "MONSTER"}  # the row's rooms
MAP_ONE = {"eone": "ELITE", "sone": "SHOP", "qone": "EVENT"}  # the one node's room of a "one" twin
# Counter twins (Gemini's audit of 2026-11-30, item 4; PLAN.md 2.2): the real price of a relic's counter, which the act
# judge's networks read from a state's relic_values (act_judge.RELIC_COUNTERS). Only states that record the counter
# (boundary.state from 2026-11-30 on) take one; the counter goes to the other end of COUNTER_FLIPS' (low, high).
COUNTER_TWINS = ("counter",)
COUNTER_FLIPS = {"LIZARD_TAIL": (0, 1), "OMAMORI": (0, 2), "MAW_BANK": (0, 1), "GIRYA": (0, 3), "WING_BOOTS": (0, 3)}
# Extra opt-in twins (multi-act loop, 2026-12-07): never drawn by default in TWIN_KINDS.
EXTRA_TWINS = ("max_hp", "curse", "boss_relic", "pot_swap", "multi_remove", "trade")
CURSES = ("REGRET", "PAIN", "NORMALITY", "DOUBT", "SHAME", "INJURY", "WRITHE", "PARASITE", "DECAY", "CLUMSY")
MAX_HP_DELTAS = (-15, -10, 10, 15)
CLIMB_LIMITS = {"add": 10, "remove": 6, "upgrade": 10, "relic": 4}
BASICS = {"STRIKE_RED", "DEFEND_RED"}
UNREMOVABLE = {"ASCENDERS_BANE", "CURSE_OF_THE_BELL", "NECRONOMICURSE"}  # a run cannot take these out
HP_RANGE = (0.75, 1.0)  # act 4's start: A5+ heals 75% of the missing HP between acts
GOLD_RANGE = (0, 700)
POTION_SLOTS = 2  # A11+: one slot less (Potion Belt adds two)

_cards = None


def card_pools() -> dict:
    """Ironclad's obtainable cards by rarity (the engine's card reward pools) and the colorless pool."""
    global _cards
    if _cards is None:
        cc = sts.CharacterClass.IRONCLAD
        out = {}
        for name, r in (("common", sts.CardRarity.COMMON), ("uncommon", sts.CardRarity.UNCOMMON),
                        ("rare", sts.CardRarity.RARE)):
            out[name] = [c.name for t in (sts.CardType.ATTACK, sts.CardType.SKILL, sts.CardType.POWER)
                         for c in sts.get_card_pool(cc, t, r)]
        out["colorless"] = [c.name for c in sts.get_colorless_card_pool()]
        _cards = out
    return _cards


def _upgradable(name: str, up: int) -> bool:
    card = sts.Card(getattr(sts.CardId, name), int(up))
    return bool(card.upgradable) and card.type not in (sts.CardType.CURSE, sts.CardType.STATUS)


def _is_curse(name: str) -> bool:
    return sts.Card(getattr(sts.CardId, name), 0).type in (sts.CardType.CURSE, sts.CardType.STATUS)


def _weighted(rng: random.Random, weights: dict) -> str:
    r = rng.random() * sum(weights.values())
    for k, w in weights.items():
        r -= w
        if r <= 0:
            return k
    return k


def focus(rng: random.Random, share: float = 0.35) -> dict:
    """A climb's focus: a random part of the card pools (each card kept with this share) and of the relic pools."""
    cards = {r: [c for c in cs if rng.random() < share] or cs[:1] for r, cs in card_pools().items()}
    relics = {t: [x for x in rs if x not in NO_RELIC and rng.random() < 0.5] for t, rs in RELICS.items()}
    return {"cards": cards, "relics": {t: rs for t, rs in relics.items() if rs}}


def draw_op(state: dict, rng: random.Random, kinds: dict, fx: dict | None = None):
    """One random change of this state (None when the drawn kind has nothing to change)."""
    kind = _weighted(rng, kinds)
    if kind in KEY_TWINS:
        color = KEY_TWINS[kind]
        return None if int((state.get("keys") or {}).get(color, 0)) else ("key", color)
    deck, relics = state["deck"], state["relics"]
    if kind == "add":
        pools = (fx or {}).get("cards") or card_pools()
        rarity = _weighted(rng, {r: w for r, w in CARD_RARITY_WEIGHTS.items() if pools.get(r)})
        name = rng.choice(pools[rarity])
        up = 1 if rng.random() < 0.25 and _upgradable(name, 0) else 0
        return ("add", name, up)
    if kind == "remove":
        cards = [c for c in deck if c[0] not in UNREMOVABLE]
        if len(cards) <= 5:
            return None
        weak = [c for c in cards if c[0] in BASICS or _is_curse(c[0])]
        name, up = rng.choice(weak if weak and rng.random() < 0.6 else cards)
        return ("remove", name, int(up))
    if kind == "upgrade":
        ups = [c for c in deck if _upgradable(c[0], c[1])]
        if not ups:
            return None
        name, up = rng.choice(ups)
        return ("upgrade", name, int(up))
    if kind == "relic":
        tiers = (fx or {}).get("relics") or {t: [x for x in rs if x not in NO_RELIC] for t, rs in RELICS.items()}
        held = set(relics)
        tiers = {t: [x for x in rs if x not in held] for t, rs in tiers.items()}
        tiers = {t: rs for t, rs in tiers.items() if rs}
        if not tiers:
            return None
        tier = _weighted(rng, {t: RELIC_TIER_WEIGHTS[t] for t in tiers})
        return ("relic", rng.choice(tiers[tier]))
    if kind == "potion":
        slots = POTION_SLOTS + (2 if "POTION_BELT" in relics else 0)
        if "SOZU" in relics or len(state.get("potions") or []) >= slots:
            return None
        pool = (fx or {}).get("potions") or POTIONS
        return ("potion", rng.choice(pool))
    if kind == "unpotion":  # POTION_TWINS: one potion held taken away (its real price where the bot holds it)
        pots = list(state.get("potions") or [])
        return ("unpotion", rng.choice(pots)) if pots else None
    if kind == "counter":  # COUNTER_TWINS: a recorded counter to the other end of its range
        vals = state.get("relic_values") or {}
        held = [r for r in relics if r in COUNTER_FLIPS and r in vals]
        if not held:
            return None
        name = rng.choice(held)
        lo, hi = COUNTER_FLIPS[name]
        return ("counter", name, lo if int(vals[name]) > lo else hi)
    if kind == "max_hp":
        delta = rng.choice(MAX_HP_DELTAS)
        if int(state.get("max_hp", 80)) + delta < 20:
            return None
        return ("max_hp", int(delta))
    if kind == "curse":
        return ("add", rng.choice(CURSES), 0)
    if kind == "boss_relic":
        held = set(relics)
        avail = [r for r in RELICS["boss"] if r not in NO_RELIC and r not in held]
        return ("relic", rng.choice(avail)) if avail else None
    if kind == "pot_swap":
        pots = list(state.get("potions") or [])
        if not pots:
            return None
        old = rng.choice(pots)
        pool = [p for p in ((fx or {}).get("potions") or POTIONS) if p != old]
        return ("pot_swap", old, rng.choice(pool)) if pool else None
    if kind == "multi_remove":
        cards = [c for c in deck if c[0] not in UNREMOVABLE]
        if len(cards) <= 6:
            return None
        c1 = rng.choice(cards)
        rem = list(cards)
        rem.remove(c1)
        c2 = rng.choice(rem)
        return ("multi_remove", [c1[0], int(c1[1])], [c2[0], int(c2[1])])
    if kind == "trade":
        choices = []
        gold = int(state.get("gold", 0))
        hp, mx = int(state.get("hp", 1)), max(1, int(state.get("max_hp", 80)))
        if gold >= 50:
            choices.append("card_for_gold")
        if hp > 0.35 * mx:
            choices.append("relic_for_hp")
        choices.append("card_for_curse")
        mode = rng.choice(choices)
        if mode == "card_for_gold":
            op1 = draw_op(state, rng, {"add": 1.0}, fx)
            if op1 is None:
                return None
            cost = rng.randint(50, min(150, gold))
            return ("trade", [list(op1), ["gold", gold - cost]])
        if mode == "relic_for_hp":
            held = set(relics)
            avail = [r for t in ("common", "uncommon", "rare") for r in RELICS[t] if r not in NO_RELIC and r not in held]
            if not avail:
                return None
            loss = rng.uniform(0.15, 0.25)
            new_share = round(max(0.1, hp / mx - loss), 3)
            return ("trade", [["relic", rng.choice(avail)], ["hp", new_share]])
        pools = (fx or {}).get("cards") or card_pools()
        rarity = rng.choice([r for r in ("uncommon", "rare") if pools.get(r)])
        name = rng.choice(pools[rarity])
        up = 1 if rng.random() < 0.25 and _upgradable(name, 0) else 0
        return ("trade", [["add", name, up], ["add", rng.choice(CURSES), 0]])
    if kind == "hp":
        return ("hp", round(rng.uniform(*HP_RANGE), 3))
    return ("gold", rng.randint(*GOLD_RANGE))


def after(state: dict, ops: list) -> dict:
    """The act judge's state dict with these changes (no pickup effects: the game shows those after apply)."""
    s = {**state, "deck": [list(c) for c in state["deck"]], "relics": list(state["relics"]),
         "potions": list(state.get("potions") or [])}
    if "relic_values" in state:
        s["relic_values"] = dict(state["relic_values"])
    if "card_misc" in state:
        s["card_misc"] = [list(x) for x in state["card_misc"]]
    for op in ops:
        k = op[0]
        if k == "add":
            s["deck"].append([op[1], int(op[2])])
        elif k in ("remove", "upgrade"):
            i = next((j for j, c in enumerate(s["deck"]) if c[0] == op[1] and int(c[1]) == int(op[2])), None)
            if i is None:
                continue
            if k == "remove":
                s["deck"].pop(i)
                if "card_misc" in s:
                    s["card_misc"] = [[idx - 1 if idx > i else idx, m] for idx, m in s["card_misc"] if idx != i]
            else:
                s["deck"][i] = [op[1], int(op[2]) + 1]
        elif k == "relic":
            s["relics"].append(op[1])
        elif k == "potion":
            s["potions"].append(op[1])
        elif k == "unpotion":
            if op[1] in s["potions"]:
                s["potions"].remove(op[1])
        elif k == "hp":
            s["hp"] = max(1, min(int(s["max_hp"]), int(round(op[1] * s["max_hp"]))))
        elif k == "gold":
            s["gold"] = int(op[1])
        elif k == "key":
            s["keys"] = {**(s.get("keys") or {}), op[1]: 1}
        elif k == "counter":
            if op[1] in s["relics"]:
                s["relic_values"] = {**(s.get("relic_values") or {}), op[1]: int(op[2])}
        elif k == "max_hp":
            delta = int(op[1])
            s["max_hp"] = max(20, int(s["max_hp"]) + delta)
            s["hp"] = max(1, min(s["max_hp"], int(s["hp"]) + max(0, delta)))
        elif k == "pot_swap":
            if op[1] in s["potions"]:
                s["potions"][s["potions"].index(op[1])] = op[2]
        elif k == "multi_remove":
            s = after(s, [("remove", op[1][0], op[1][1]), ("remove", op[2][0], op[2][1])])
        elif k == "trade":
            s = after(s, op[1])
        elif k == "map":  # the map is not in the state dict; the HP is
            s["hp"] = max(1, min(int(s["max_hp"]), int(round(op[3] * s["max_hp"]))))
    return s


def map_row(gc, depth: int):
    """(row, xs, reachable xs) of the first map row at least depth rows past the current one whose nodes are all plain
    fights, events or elites (no campfire, shop, treasure or the burning elite), or None."""
    from stsbot.strategy.act3_policy import room_name
    from stsbot.strategy.builder import burning_elite, map_reach
    m = gc.map
    y0 = int(gc.cur_map_node_y)
    b = burning_elite(m, 0)
    reach = None if y0 < 0 else map_reach(m, int(gc.cur_map_node_x), y0, {})
    for r in range(max(y0 + depth, 0), 14):
        xs = [x for x in range(7) if room_name(m, x, r) != "NONE"]
        if not xs or not all(room_name(m, x, r) in ("MONSTER", "EVENT", "ELITE") for x in xs) or (b and b[1] == r):
            continue
        ok = [x for x in xs if reach is None or (x, r) in reach]
        if ok:
            return r, xs, ok
    return None


def apply(gc, ops: list) -> int:
    """Make the changes on a game (an honest copy); the number made (a remove or upgrade of a card no longer in the deck,
    for instance after an egg upgraded it, is skipped)."""
    done = 0
    for op in ops:
        k = op[0]
        if k == "add":
            gc.obtain_card(sts.Card(getattr(sts.CardId, op[1]), int(op[2])))
        elif k in ("remove", "upgrade"):
            idx = next((i for i, c in enumerate(gc.deck) if c.id.name == op[1] and int(c.upgrade_count) == int(op[2])),
                       None)
            if idx is None:
                continue
            gc.remove_card(idx)
            if k == "upgrade":
                gc.obtain_card(sts.Card(getattr(sts.CardId, op[1]), int(op[2]) + 1))
        elif k == "relic":  # obtain_relic returns nothing: a relic counts as made when the relics grew
            before = len(gc.relics)
            gc.obtain_relic(getattr(sts.RelicId, op[1]))
            if len(gc.relics) <= before:
                continue
        elif k == "potion":
            gc.obtain_potion(getattr(sts.Potion, op[1]))
        elif k == "unpotion":
            idx = next((i for i, p in enumerate(gc.potion_slots) if p.name == op[1]), None)
            if idx is None:
                continue
            gc.discard_potion(idx)
        elif k == "hp":
            gc.cur_hp = max(1, min(int(gc.max_hp), int(round(op[1] * gc.max_hp))))
        elif k == "gold":
            gc.gold = int(op[1])
        elif k == "key":
            setattr(gc, f"{op[1]}_key", True)
        elif k == "counter":  # ("counter", relic, value): COUNTER_TWINS, on a relic the game holds
            if not hasattr(gc, "set_relic_data") or all(r.id.name != op[1] for r in gc.relics):
                continue
            gc.set_relic_data(getattr(sts.RelicId, op[1]), int(op[2]))
        elif k == "max_hp":
            delta = int(op[1])
            gc.max_hp = max(20, int(gc.max_hp) + delta)
            gc.cur_hp = max(1, min(int(gc.max_hp), int(gc.cur_hp) + max(0, delta)))
        elif k == "pot_swap":
            idx = next((i for i, p in enumerate(gc.potion_slots) if p.name == op[1]), None)
            if idx is None:
                continue
            gc.discard_potion(idx)
            gc.obtain_potion(getattr(sts.Potion, op[2]))
        elif k == "multi_remove":
            if apply(gc, [("remove", op[1][0], op[1][1]), ("remove", op[2][0], op[2][1])]) == 0:
                continue
        elif k == "trade":
            if apply(gc, op[1]) == 0:
                continue
        elif k == "map":  # ("map", kind, depth, HP share, u): MAP_TWINS
            _, kind, depth, hp, u = op
            gc.cur_hp = max(1, min(int(gc.max_hp), int(round(hp * gc.max_hp))))
            found = map_row(gc, int(depth))
            if found is None:
                continue
            r, xs, ok = found
            for x in xs:
                gc.map.set_room_type(x, r, getattr(sts.Room, MAP_WALL[kind]))
            if kind in MAP_ONE:
                gc.map.set_room_type(ok[min(len(ok) - 1, int(u * len(ok)))], r, getattr(sts.Room, MAP_ONE[kind]))
        done += 1
    return done


def twin(state: dict, rng: random.Random, n: int, kinds: dict | None = None, fx: dict | None = None) -> list:
    """n random changes (of these kinds, with these weights; TWIN_KINDS by default), each drawn on the state the
    earlier ones made."""
    ops, s = [], state
    for _ in range(20 * n):
        if len(ops) >= n:
            break
        op = draw_op(s, rng, kinds or TWIN_KINDS, fx=fx)
        if op is not None:
            ops.append(op)
            s = after(s, [op])
    return ops


def climb(judge, state: dict, rng: random.Random, steps: int, proposals: int = 16, min_gain: float = 0.01,
          patience: int = 3, device: str = "cpu", value=None) -> tuple[list, list]:
    """Up to `steps` changes, each the one among `proposals` drawn (from this climb's focus) that raises log W_4 most,
    kept when it raises it by at least min_gain; it stops after `patience` steps without one. The changes and the
    W_4 after each kept one (the first value is the start's). value: a function of a list of states giving their W_4
    (e.g. a learnt W_4 network, scripts/act4_data.py --climb-net) instead of the judge's computed W_4."""
    from stsbot.strategy import boss_step
    if value is None:
        def value(states):
            return boss_step.values_w4(judge, states, device)
    fx = focus(rng)
    used = {k: 0 for k in CLIMB_LIMITS}
    ops, s = [], state
    cur = float(value([s])[0])
    path, misses = [cur], 0
    while len(ops) < steps and misses < patience:
        kinds = {k: w for k, w in CLIMB_KINDS.items() if used[k] < CLIMB_LIMITS[k]}
        if not kinds:
            break
        cands = []
        for _ in range(4 * proposals):
            if len(cands) >= proposals:
                break
            op = draw_op(s, rng, kinds, fx)
            if op is not None and op not in cands:
                cands.append(op)
        if not cands:
            break
        states = [after(s, [op]) for op in cands]
        vals = value(states)
        k = max(range(len(cands)), key=lambda i: vals[i])
        if math.log(max(float(vals[k]), 1e-9)) - math.log(max(cur, 1e-9)) < min_gain:
            misses += 1
            continue
        misses = 0
        ops.append(cands[k])
        used[cands[k][0]] += 1
        s, cur = states[k], float(vals[k])
        path.append(cur)
    return ops, path
