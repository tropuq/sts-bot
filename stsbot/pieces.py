"""The pieces of the data rounds (scripts/act2_play.py, scripts/act3_play.py): a piece is one start with all its variants
(h00043: the start itself and its twins), or with --per-variant one variant (h00043v0, h00043v1, ...). The variants of a
start do not depend on each other, so the games are the same either way; the pieces are about four times smaller."""
from __future__ import annotations

import re

_VARIANT = re.compile(r"(?<=\d)v\d+$")


def start_of(stem: str) -> str:
    """The start's piece name of a part file's name: the same for all the variants of a start."""
    return _VARIANT.sub("", stem)


def most_variants(kind_twins: dict, twin_pick: int) -> int:
    """The most variants a start can have (act3_play.variants): the start itself and its twins."""
    ns = sorted((int(n) for n in kind_twins.values()), reverse=True)
    return 1 + sum(ns[:twin_pick] if 0 < twin_pick < len(ns) else ns)


def per_variant(items: list, kind_twins: dict, twin_pick: int) -> list:
    """The items split into one variant each. A start that has fewer variants leaves its last pieces empty."""
    return [{**it, "key": f"{it['key']}v{v}", "only_variant": v} for it in items
            for v in range(most_variants(kind_twins, twin_pick))]
