"""Helpers around the engine bindings: stable names, state snapshots and what changed between them.

Everything the recorder stores uses the game's own string ids ('Bash', 'Anchor', 'Fire Potion',
'JawWorm'), so the dashboard can join it with the game's text files and art.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import slaythespire as sts

EMPTY_POTION = sts.Potion.EMPTY_POTION_SLOT
INVALID_POTION = sts.Potion.INVALID
KEY_NAMES = ("ruby", "emerald", "sapphire")


def enum_name(value) -> str:
    """'ScreenState.REWARDS' -> 'REWARDS'."""
    return str(value).split(".")[-1]


def card_id(card) -> str:
    """The game's id of a card without upgrades: 'Bash', 'Strike_R'."""
    return sts.getCardStringId(card.id)


def card_key(card) -> str:
    """Card id plus upgrade count: 'Bash', 'Bash+1', 'Searing Blow+3'."""
    n = card.upgrade_count
    base = card_id(card)
    return f"{base}+{n}" if n else base


def split_card_key(key: str) -> tuple[str, int]:
    """'Bash+1' -> ('Bash', 1); 'Bash' -> ('Bash', 0)."""
    base, sep, n = key.rpartition("+")
    if sep and n.isdigit():
        return base, int(n)
    return key, 0


def relic_id(relic) -> str:
    """Relic id from a RelicId enum value: 'Anchor'."""
    return sts.getRelicId(relic)


def potion_id(potion) -> str:
    """Potion id from a Potion enum value: 'Fire Potion'."""
    return sts.getPotionStringId(potion)


def potion_list(slots) -> list[str]:
    return [potion_id(p) for p in slots if p not in (EMPTY_POTION, INVALID_POTION)]


def monster_id(monster) -> str:
    return sts.getMonsterIdString(monster.id)


@dataclass
class Snapshot:
    floor: int
    act: int
    hp: int
    max_hp: int
    gold: int
    deck: Counter
    relics: Counter
    potions: Counter
    keys: tuple  # (ruby, emerald, sapphire)

    @property
    def deck_size(self) -> int:
        return sum(self.deck.values())


def snapshot(gc) -> Snapshot:
    return Snapshot(
        floor=gc.floor_num,
        act=gc.act,
        hp=gc.cur_hp,
        max_hp=gc.max_hp,
        gold=gc.gold,
        deck=Counter(card_key(c) for c in gc.deck),
        relics=Counter(relic_id(r.id) for r in gc.relics),
        potions=Counter(potion_list(gc.potion_slots)),
        keys=(bool(gc.red_key), bool(gc.green_key), bool(gc.blue_key)),
    )


@dataclass
class Delta:
    cards_added: list = field(default_factory=list)
    cards_removed: list = field(default_factory=list)
    cards_upgraded: list = field(default_factory=list)  # base ids of cards that gained an upgrade
    relics_added: list = field(default_factory=list)
    relics_removed: list = field(default_factory=list)
    potions_added: list = field(default_factory=list)
    potions_removed: list = field(default_factory=list)
    keys_added: list = field(default_factory=list)
    gold: int = 0
    hp: int = 0
    max_hp: int = 0


def delta(a: Snapshot, b: Snapshot) -> Delta:
    added = b.deck - a.deck
    removed = a.deck - b.deck
    upgraded = []
    # An upgrade shows up as one copy removed and the same card with a higher count added.
    for key in list(removed.elements()):
        base, n = split_card_key(key)
        for cand in sorted(added):
            cb, cn = split_card_key(cand)
            if cb == base and cn > n and added[cand] > 0 and removed[key] > 0:
                added[cand] -= 1
                removed[key] -= 1
                upgraded.append(base)
                break
    return Delta(
        cards_added=sorted((+added).elements()),
        cards_removed=sorted((+removed).elements()),
        cards_upgraded=sorted(upgraded),
        relics_added=sorted((b.relics - a.relics).elements()),
        relics_removed=sorted((a.relics - b.relics).elements()),
        potions_added=sorted((b.potions - a.potions).elements()),
        potions_removed=sorted((a.potions - b.potions).elements()),
        keys_added=[name for name, x, y in zip(KEY_NAMES, a.keys, b.keys) if y and not x],
        gold=b.gold - a.gold,
        hp=b.hp - a.hp,
        max_hp=b.max_hp - a.max_hp,
    )
