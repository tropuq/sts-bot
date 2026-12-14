"""Boundaries of a full game for learning from the end (PLAN.md 14.2, "Nauka sieci strategicznej od końca"): the
start of acts 2-4 (the map before the act's first room) and the rest site in the last row before the boss of acts 1-3
(B_k's state, before the campfire's choice). boundary(gc) names the one a game is at; state(gc, name) is the act
judge's state there (stsbot.strategy.act_judge.put_state), read from the game itself: gold and the three keys known,
the act's boss as the map shows it (a player sees it from the act's start).

Game.play(..., on_boundary=f) calls f(name, gc) at each boundary a game passes, and stop_at={names} ends the game at
the first of them (GameResult.stopped and .stop_gc, the live game: take honest copies of it,
slaythespire.bot.resampled_copy, never gc.copy()).
"""
from __future__ import annotations

import slaythespire as sts

BOUNDARIES = ("act1-boss", "act2", "act2-boss", "act3", "act3-boss", "act4")
_NO_POTION = (int(sts.Potion.INVALID), int(sts.Potion.EMPTY_POTION_SLOT))
# Relics whose r.data counter changes their strategic value even when 0 (spent Lizard Tail, empty Omamori, broken Maw Bank,
# unlifted Girya, Wing Boots, etc.): always recorded in relic_values so 0 is distinct from "not recorded" in older data.
DATA_RELICS = frozenset({
    "GIRYA", "LIZARD_TAIL", "OMAMORI", "MAW_BANK", "WING_BOOTS", "MATRYOSHKA", "NEOWS_LAMENT", "TINY_CHEST",
    "HAPPY_FLOWER", "INCENSE_BURNER", "INK_BOTTLE", "NUNCHAKU", "PEN_NIB", "SUNDIAL",
})


def boundary(gc) -> str | None:
    """The boundary a game is at, or None: the map before the first room of acts 2-4 ("act<k>"), and the rest site in
    the last row before the boss of acts 1-3 ("act<k>-boss")."""
    if gc.outcome != sts.GameOutcome.UNDECIDED:
        return None
    screen, act, y = gc.screen_state, int(gc.act), int(gc.cur_map_node_y)
    if screen == sts.ScreenState.MAP_SCREEN and y == -1 and act >= 2:
        return f"act{act}"
    if screen == sts.ScreenState.REST_ROOM and y == 14 and act in (1, 2, 3):
        return f"act{act}-boss"
    return None


def state(gc, name: str | None = None) -> dict:
    """The act judge's state of a game at a boundary (name: boundary(gc) when not given)."""
    name = name or boundary(gc) or ""
    pots = [p.name for p in gc.potion_slots if int(p) not in _NO_POTION]
    rvals = {r.id.name: int(r.data) for r in gc.relics if r.id.name in DATA_RELICS or int(r.data) != 0}
    cmisc = [[i, int(c.misc)] for i, c in enumerate(gc.deck) if int(c.misc) != 0]
    out = {"deck": [[c.id.name, int(c.upgrade_count)] for c in gc.deck], "relics": [r.id.name for r in gc.relics],
           "potions": pots, "act": int(gc.act), "point": "pre_boss" if name.endswith("-boss") else "act_start",
           "floor": int(gc.floor_num), "hp": int(gc.cur_hp), "max_hp": int(gc.max_hp),
           "keys": {"green": int(bool(gc.green_key)), "red": int(bool(gc.red_key)), "blue": int(bool(gc.blue_key))},
           "gold": int(gc.gold), "boss": gc.boss.name}
    if rvals:
        out["relic_values"] = rvals
    if cmisc:
        out["card_misc"] = cmisc
    return out
