"""The state bank, first version (PLAN.md 6.2): training games that start from snapshots of the
workers' own games instead of from Neow.

A game passes phase points (PHASES): the start of acts 2, 3 and 4 (the map, before the first room;
act 4 is what comes before the Heart) and the rest site before the boss of acts 2 and 3. The worker
keeps a snapshot of the game at each of them in its bank, and a share of its games starts from a
snapshot instead of from Neow. Such a game plays on to the end of the run as a full game does, so
its samples and TD(lambda) targets are the same as a full game's.

Fair play: a snapshot is an honest copy (slaythespire.bot.resampled_copy) with its own map and
every hidden thing drawn anew, and every game from it starts on another honest copy with a new
seed. One rare late state gives many different games, and the bot sees nothing a player could not.
Never gc.copy(): that copy knows the hidden state and shares its map with the real game (the next
act's map would overwrite it).

The bank lives in the worker's memory: up to `capacity` snapshots per phase point (the oldest goes
first), each played `repeats` times, the newest snapshot with plays left first, so the games start
from states of the current policy. A game from the bank keeps snapshots of the later points it
passes, so act 3 and act 4 get snapshots even when few full games get there. Each snapshot carries
the lineage of the full game it comes from: the trainer holds out whole lineages, so a held-out
game never shares its first states with a game it trains on.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import slaythespire as sts

# Phase points in the order a run passes them; index + 1 is a sample's "start" (0: from Neow).
PHASES = ("act2", "act2-boss", "act3", "act3-boss", "act4")
START_INDEX = {"": 0, **{p: i + 1 for i, p in enumerate(PHASES)}}


def phase_point(gc) -> str | None:
    """The phase point a game is at, or None: the map before the first room of acts 2-4, and the rest
    site in the last row before the boss of acts 2 and 3."""
    if gc.outcome != sts.GameOutcome.UNDECIDED:
        return None
    screen, act, y = gc.screen_state, gc.act, gc.cur_map_node_y
    if screen == sts.ScreenState.MAP_SCREEN and y == -1 and act >= 2:
        return f"act{act}"
    if screen == sts.ScreenState.REST_ROOM and y == 14 and act in (2, 3):
        return f"act{act}-boss"
    return None


@dataclass
class Snapshot:
    gc: object      # an honest copy of the game at the phase point; only copies of it are played
    lineage: int    # the full game it comes from
    plays: int      # games still to start from it
    floor: int


class StateBank:
    """Snapshots per phase point and the draw of the next game from them (see the module docstring).

    shares: each phase point's share of the games from the bank; a point without a share keeps no
    snapshots, and the draw skips points without one (the others share its games)."""

    def __init__(self, shares: dict, capacity: int, repeats: int, rng: random.Random):
        unknown = set(shares) - set(PHASES)
        if unknown:
            raise ValueError(f"unknown bank phases {sorted(unknown)}; known: {', '.join(PHASES)}")
        self.shares = {p: float(shares.get(p) or 0.0) for p in PHASES}
        if min(self.shares.values()) < 0:
            raise ValueError(f"a negative phase share: {self.shares}")
        self.capacity = max(1, int(capacity))
        self.repeats = max(1, int(repeats))
        self.rng = rng
        self.items: dict[str, list[Snapshot]] = {p: [] for p in PHASES}
        self.kept = dict.fromkeys(PHASES, 0)      # snapshots taken
        self.played = dict.fromkeys(PHASES, 0)    # games started from them
        self.dropped = dict.fromkeys(PHASES, 0)   # snapshots dropped for room before all their plays

    def keep(self, phase: str, gc, lineage: int):
        """A game is at a phase point: keep an honest copy of it."""
        if self.shares.get(phase, 0.0) <= 0:
            return
        items = self.items[phase]
        if len(items) >= self.capacity:
            items.pop(0)
            self.dropped[phase] += 1
        items.append(Snapshot(sts.bot.resampled_copy(gc, self.rng.getrandbits(63)), lineage, self.repeats,
                              gc.floor_num))
        self.kept[phase] += 1

    def draw(self):
        """The next game from the bank: (phase, honest copy of a snapshot with a new seed, that seed,
        lineage), or None while every phase point with a share is empty."""
        ready = [p for p in PHASES if self.shares[p] > 0 and self.items[p]]
        if not ready:
            return None
        r = self.rng.random() * sum(self.shares[p] for p in ready)
        phase = ready[-1]
        for p in ready:
            r -= self.shares[p]
            if r < 0:
                phase = p
                break
        items = self.items[phase]
        snap = items[-1]
        snap.plays -= 1
        if snap.plays <= 0:
            items.pop()
        self.played[phase] += 1
        seed = self.rng.getrandbits(63)
        return phase, sts.bot.resampled_copy(snap.gc, seed), seed, snap.lineage

    def stats(self) -> dict:
        """phase -> size, kept, played, dropped (for the heartbeat)."""
        return {p: {"size": len(self.items[p]), "kept": self.kept[p], "played": self.played[p],
                    "dropped": self.dropped[p]} for p in PHASES if self.shares[p] > 0}
