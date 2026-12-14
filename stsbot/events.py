"""Names for the engine's event options.

The engine describes an event choice only as 'event option N'. N is the engine's own option index
(GameContext::chooseEventOption); it does not follow the order of the texts in the game's
localization files, so the names here are read from that engine code, option by option.
Multi-screen events use separate indexes per screen (Golden Idol 0-1, then its trap 2-4), except
the Colosseum, whose option 0 is the first fight and later the way out.
"""
from __future__ import annotations

import re

# Engine Event enum name -> label of option 0, 1, 2, ...  Numbers that change with the
# ascension are left out of the labels.
EVENT_OPTIONS: dict[str, list[str]] = {
    "OMINOUS_FORGE": ["[Forge] upgrade a card", "[Rummage] Warped Tongs + Pain", "[Leave]"],
    "PLEADING_VAGRANT": ["[Offer gold] pay 85 gold: relic", "[Rob] relic + Shame", "[Leave]"],
    "ANCIENT_WRITING": ["[Elegance] remove a card", "[Simplicity] upgrade all Strikes and Defends"],
    "OLD_BEGGAR": ["[Offer gold] pay 75 gold: remove a card", "[Leave]"],
    "BIG_FISH": ["[Banana] heal 1/3 of max HP", "[Donut] +5 max HP", "[Box] relic + Regret"],
    "CURSED_TOME": ["[Read]", "[Leave]", "[Continue] page 1, lose 1 HP", "[Continue] page 2, lose 2 HP",
                    "[Continue] page 3, lose 3 HP", "[Take] lose HP, book relic", "[Stop] lose 3 HP"],
    "DEAD_ADVENTURER": ["[Search] loot, the elite may wake up", "[Leave]"],
    "DESIGNER_IN_SPIRE": ["[Adjustments] pay gold: upgrade a card", "[Adjustments] pay gold: upgrade 2 random cards",
                          "[Clean up] pay gold: remove a card", "[Clean up] pay gold: transform 2 random cards",
                          "[Full service] pay gold: remove a card, upgrade a random card", "[Punch] lose HP"],
    "AUGMENTER": ["[Test J.A.X.] obtain J.A.X.", "[Become a test subject] transform 2 cards",
                  "[Ingest mutagens] Mutagenic Strength"],
    "DUPLICATOR": ["[Pray] duplicate a card", "[Leave]"],
    "FACE_TRADER": ["[Touch] gain gold, take damage", "[Trade] random face relic", "[Leave]"],
    "FALLING": ["[Land] lose a Skill", "[Channel] lose a Power", "[Strike] lose an Attack", "[Land safely] nothing to lose"],
    "FORGOTTEN_ALTAR": ["[Offer] Golden Idol for Bloody Idol", "[Sacrifice] +5 max HP, lose HP", "[Desecrate] Decay curse"],
    "THE_DIVINE_FOUNTAIN": ["[Drink] remove all curses", "[Leave]"],
    "GHOSTS": ["[Accept] lose max HP, Apparitions", "[Refuse]"],
    "GOLDEN_IDOL": ["[Take] Golden Idol, springs a trap", "[Leave]", "[Outrun] Injury curse",
                    "[Smash] take damage", "[Hide] lose max HP"],
    "GOLDEN_SHRINE": ["[Pray] gain gold", "[Desecrate] 275 gold + Regret", "[Leave]"],
    "WING_STATUE": ["[Pray] lose 7 HP, remove a card", "[Destroy] gain gold", "[Leave]"],
    "KNOWING_SKULL": ["[Riches] 90 gold, lose HP", "[Success] colorless card, lose HP",
                      "[A pick-me-up] potion, lose HP", "[Leave] lose 6 HP"],
    "THE_SSSSSERPENT": ["[Agree] gold + Doubt", "[Disagree]"],
    "LIVING_WALL": ["[Forget] remove a card", "[Change] transform a card", "[Grow] upgrade a card"],
    "MASKED_BANDITS": ["[Pay] lose all gold", "[Fight] Red Mask"],
    "MINDBLOOM": ["[I am War] fight an Act 1 boss, rare relic", "[I am Awake] upgrade all cards, no more healing",
                  "[I am Rich] 999 gold + 2 Normality", "[I am Healthy] full heal + Doubt"],
    "HYPNOTIZING_COLORED_MUSHROOMS": ["[Stomp] fight, Odd Mushroom", "[Eat] heal, Parasite"],
    "MYSTERIOUS_SPHERE": ["[Open] fight, rare relic", "[Leave]"],
    "THE_NEST": ["[Smash and grab] gain gold", "[Stay in line] lose 6 HP, Ritual Dagger"],
    "NLOTH": ["[Offer] the 1st relic for N'loth's Gift", "[Offer] the 2nd relic for N'loth's Gift", "[Leave]"],
    "NOTE_FOR_YOURSELF": ["[Take and give] take the stored card, store one of yours", "[Ignore]"],
    "PURIFIER": ["[Pray] remove a card", "[Leave]"],
    "SCRAP_OOZE": ["[Reach inside] lose HP, chance of a relic", "[Leave]"],
    "SECRET_PORTAL": ["[Enter] go straight to the boss", "[Leave]"],
    "SENSORY_STONE": ["[Recall] 1 colorless card", "[Recall] 2 colorless cards, lose 5 HP",
                      "[Recall] 3 colorless cards, lose 10 HP"],
    "SHINING_LIGHT": ["[Enter] upgrade 2 random cards, take damage", "[Leave]"],
    "THE_CLERIC": ["[Heal] pay 35 gold", "[Purify] pay gold: remove a card", "[Leave]"],
    "THE_JOUST": ["[Murderer] bet 50 gold, win 100", "[Owner] bet 50 gold, win 250"],
    "THE_LIBRARY": ["[Read] pick 1 of 20 cards", "[Sleep] heal"],
    "THE_MAUSOLEUM": ["[Open coffin] relic, maybe Writhe", "[Leave]"],
    "THE_MOAI_HEAD": ["[Jump inside] lose max HP, full heal", "[Offer] Golden Idol for 333 gold", "[Leave]"],
    "THE_WOMAN_IN_BLUE": ["[Buy 1 potion] 20 gold", "[Buy 2 potions] 30 gold", "[Buy 3 potions] 40 gold", "[Leave]"],
    "TOMB_OF_LORD_RED_MASK": ["[Don the Red Mask] 222 gold", "[Offer] all gold for the Red Mask", "[Leave]"],
    "TRANSMORGRIFIER": ["[Pray] transform a card", "[Leave]"],
    "UPGRADE_SHRINE": ["[Pray] upgrade a card", "[Leave]"],
    "VAMPIRES": ["[Offer] Blood Vial: Strikes become 5 Bites", "[Accept] lose max HP: Strikes become 5 Bites", "[Refuse]"],
    "WE_MEET_AGAIN": ["[Give potion] relic", "[Give gold] relic", "[Give card] relic", "[Attack] leave"],
    "WHEEL_OF_CHANGE": ["[Play] spin the wheel"],
    "WINDING_HALLS": ["[Embrace madness] lose HP, 2 Madness", "[Focus] heal, Writhe", "[Retrace your steps] lose max HP"],
    "WORLD_OF_GOOP": ["[Gather gold] 75 gold, take 11 damage", "[Leave it] lose some gold"],
}
# The Colosseum: the first choice starts the Slaver fight; after it the same index 0 leaves.
COLOSSEUM_FIRST = ["[Fight] the Slavers"]
COLOSSEUM_LATER = ["[Cowardice] leave with the spoils", "[Victory] fight the Nobs, rare relic"]

# Neow: the recorder stores 'neow <bonus> <drawback>' (engine NeowBonus / NeowDrawback names).
NEOW_BONUS = {
    "THREE_CARDS": "choose a card", "ONE_RANDOM_RARE_CARD": "random rare card", "REMOVE_CARD": "remove a card",
    "UPGRADE_CARD": "upgrade a card", "TRANSFORM_CARD": "transform a card", "RANDOM_COLORLESS": "choose a colorless card",
    "THREE_SMALL_POTIONS": "3 potions", "RANDOM_COMMON_RELIC": "random common relic", "TEN_PERCENT_HP_BONUS": "+10% max HP",
    "THREE_ENEMY_KILL": "Neow's Lament", "HUNDRED_GOLD": "100 gold", "RANDOM_COLORLESS_2": "choose a rare colorless card",
    "REMOVE_TWO": "remove 2 cards", "ONE_RARE_RELIC": "random rare relic", "THREE_RARE_CARDS": "choose a rare card",
    "TWO_FIFTY_GOLD": "250 gold", "TRANSFORM_TWO_CARDS": "transform 2 cards", "TWENTY_PERCENT_HP_BONUS": "+20% max HP",
    "BOSS_RELIC": "swap the starter relic for a boss relic",
}
NEOW_DRAWBACK = {
    "TEN_PERCENT_HP_LOSS": "lose 10% max HP", "NO_GOLD": "lose all gold", "CURSE": "obtain a curse",
    "PERCENT_DAMAGE": "take damage",
}

_OPTION = re.compile(r"event option (\d+)")


def option_label(event: str | None, chosen: str | None, step: int = 1) -> str:
    """Readable name of one event choice. `step` counts the event screens of this visit
    (1 = first choice); only the Colosseum needs it."""
    if (chosen or "").startswith("neow "):
        _, bonus, drawback = (chosen.split() + ["", ""])[:3]
        cost = NEOW_DRAWBACK.get(drawback)
        return f"[Neow] {NEOW_BONUS.get(bonus, bonus)}" + (f", {cost}" if cost else "")
    m = _OPTION.fullmatch(chosen or "")
    if not m:
        return "[Match] pick two cards" if event == "MATCH_AND_KEEP" else (chosen or "?")
    i = int(m.group(1))
    if event == "NEOW":
        return f"[Neow] option {i + 1}"  # older data; the rewards are random, so no fixed names
    if event == "COLOSSEUM":
        labels = COLOSSEUM_FIRST if step == 1 else COLOSSEUM_LATER
    else:
        labels = EVENT_OPTIONS.get(event or "", [])
    return labels[i] if i < len(labels) else f"option {i + 1}"
