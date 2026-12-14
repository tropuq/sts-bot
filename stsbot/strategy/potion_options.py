"""The value policies' potion options (PLAN.md 2.2, proposals P1 and P2 of research/2026-12-03-recenzja-tabeli-cen-mikstur.md).

A policy's spec may say "potions=take" or "potions=swap" (off by default; stsbot.strategy.estimate):

- take: on a reward screen a potion into a free slot is taken at once, like gold, without asking the networks. A potion can
  be thrown away for free at any time, so holding it is never worth less than not holding it, but the networks, which met
  few such pairs, value it below. Not a Smoke Bomb (the bot can flee from an elite with it and lose the relic).
- swap: take, and with every slot taken each potion on offer (reward screen or shop) gives an option a slot: make room there
  and take the new potion. The networks value the state after both, beside the screen's other options. Room is made by
  drinking a Fruit Juice or Blood Potion, which work outside battle, by throwing any other away.

The second half of a chosen swap (the potion itself) is played on the policy's next decision on the same screen (pending), so
that a network's other opinion after the first half cannot lose both potions. Without the option nothing here runs.
"""
from __future__ import annotations

import slaythespire as sts

SCREEN = sts.ScreenState
RAT = sts.RewardsActionType
DROP, DRINK = 0xC0000000, 0x80000000
DRUNK_FOR_ROOM = (sts.Potion.FRUIT_JUICE, sts.Potion.BLOOD_POTION)
EMPTY = (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID)


def _is_potion(a) -> bool:
    return not int(a.bits) & DRINK and a.rewards_action_type == RAT.POTION


def _offered(gc, a):
    info = gc.screen_state_info
    return (info.rewards_container if gc.screen_state == SCREEN.REWARDS else info.shop).potions[int(a.idx1)]


def take_free(gc, actions):
    """The reward screen's first potion that goes into a free slot (no Sozu, no Smoke Bomb), or None."""
    from stsbot.strategy.options import potion_free_slot
    if gc.screen_state != SCREEN.REWARDS or not potion_free_slot(gc):
        return None
    return next((a for a in actions if _is_potion(a) and _offered(gc, a) != sts.Potion.SMOKE_BOMB and a.isValidAction(gc)), None)


def swaps(gc) -> list:
    """[[make room, take the new potion]] for every slot and potion on offer; [] when a slot is free, with Sozu, or on
    another screen."""
    from stsbot.strategy.options import gc_has, potion_free_slot
    if gc.screen_state not in (SCREEN.REWARDS, SCREEN.SHOP_ROOM) or potion_free_slot(gc) or gc_has(gc, "SOZU"):
        return []
    new = [a for a in sts.GameAction.getAllActionsInState(gc) if _is_potion(a) and _offered(gc, a) != sts.Potion.SMOKE_BOMB]
    out = []
    for j, p in enumerate(gc.potion_slots):
        if p in EMPTY:
            continue
        room = sts.GameAction((DRINK if p in DRUNK_FOR_ROOM else DROP) | j)
        if room.isValidAction(gc):
            out += [[room, a] for a in new]
    return out


class PotionOptions:
    """A policy's potion options and the second half of the swap it chose."""

    def __init__(self, mode: str | None = None):
        self.mode = mode
        self.take = mode in ("take", "swap")
        self.swap = mode == "swap"
        self.pending = None  # (floor, screen, action)

    def fresh(self):
        """The same options for a new game: an object of its own, since a helper thread's policy is a shallow copy
        (spread.twin) that calls reset()."""
        return PotionOptions(self.mode)

    def forced(self, gc, actions):
        """The action to play without asking the networks, or None."""
        if not self.take:
            return None
        p, self.pending = self.pending, None
        if p is not None and p[:2] == (int(gc.floor_num), gc.screen_state) and p[2].isValidAction(gc):
            return p[2]
        return take_free(gc, actions)

    def options(self, gc, actions) -> list:
        """(index in actions, [actions to play]) of every option; a swap's index is -1."""
        out = [(j, [a]) for j, a in enumerate(actions)]
        return out + [(-1, m) for m in swaps(gc)] if self.swap else out

    def chose(self, gc, macro):
        """The first action of the chosen option; the rest is kept for the next decision."""
        if len(macro) > 1:
            self.pending = (int(gc.floor_num), gc.screen_state, macro[1])
        return macro[0]
