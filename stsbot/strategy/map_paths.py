"""Paths of an act's map for V_3's input (PLAN.md 14.2, part 11, the user's idea of 2026-11-19 10:05: the rooms of a
node's whole subtree do not tell what lies on one path). From a node (itself included) to the act's last row, every
distinct path description: the rooms of each kind on the path, whether the burning elite is on it, how often a rest
site comes right before an elite, an elite right before a rest site, two elites in a row, a shop right before an elite,
and how many rows to the first elite and to the first rest site. A path a state can still hold the three keys on
(feasible) needs the burning elite without the emerald key, a rest site without the ruby key, a treasure without the
sapphire key.

Maps come as rooms (15 strings of 7 letters, row 0 first: M monster, E elite, R rest, S shop, T treasure, Q event,
. none), edges ({"x,y": [next x, ...]}) and the burning elite's (x, y) or None: scripts/act3_maps.py's records, or
from_engine(m) for a live game's map.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

ROWS, COLS = 15, 7
KINDS = "MERSTQ"
DIM = 13  # M, E, R, S, T, Q, burning, R->E, E->R, E->E, S->E, rows to the first E, rows to the first R
FAR = 15  # no such room on the path
MAX_PATHS = 128  # a node keeps at most this many descriptions (rows 0-1 have about 30, rarely more than 128)
SCALE = np.array([0.2] * 6 + [1.0] + [1 / 3] * 4 + [1 / FAR] * 2, np.float32)
N_STATS = 2 * DIM + 1  # min and max of each scaled feature over the feasible paths, and log(1 + their number) / 5
LETTER = {"MONSTER": "M", "ELITE": "E", "REST": "R", "SHOP": "S", "TREASURE": "T", "EVENT": "Q", "NONE": "."}


def node_paths(rooms, edges, burning) -> dict:
    """{(x, y): int8 array [n, DIM]} of every node's distinct path descriptions (the node included)."""
    burn = tuple(burning) if burning else None
    memo = {}

    def from_node(x: int, y: int) -> set:  # {(first room, *description)}
        key = (x, y)
        if key in memo:
            return memo[key]
        r = rooms[y][x]
        tails = set()
        if y < ROWS - 1:
            for nx in edges.get(f"{x},{y}", ()):
                tails |= from_node(int(nx), y + 1)
        out = set()
        for t in tails or (None,):
            c = [0] * DIM if t is None else list(t[1:])
            if r in KINDS:
                c[KINDS.index(r)] += 1
            if burn == (x, y):
                c[6] += 1
            if t is None:
                c[11] = 0 if r == "E" else FAR
                c[12] = 0 if r == "R" else FAR
            else:
                first = t[0]
                c[7] += int(r == "R" and first == "E")
                c[8] += int(r == "E" and first == "R")
                c[9] += int(r == "E" and first == "E")
                c[10] += int(r == "S" and first == "E")
                c[11] = 0 if r == "E" else min(FAR, t[12] + 1)
                c[12] = 0 if r == "R" else min(FAR, t[13] + 1)
            out.add((r, *c))
        memo[key] = out
        return out

    res = {}
    for y in range(ROWS):
        for x in range(COLS):
            if rooms[y][x] != ".":
                vecs = sorted({t[1:] for t in from_node(x, y)})
                if len(vecs) > MAX_PATHS:  # an even spread over the sorted descriptions
                    vecs = [vecs[int(i * len(vecs) / MAX_PATHS)] for i in range(MAX_PATHS)]
                res[(x, y)] = np.array(vecs, np.int8).reshape(-1, DIM)
    return res


def from_engine(m) -> tuple:
    """(rooms, edges, burning) of an engine map (sts.SpireMap or a game's map)."""
    from stsbot.strategy.builder import burning_elite
    rooms = ["".join(LETTER.get(str(m.get_room_type(x, y)).split(".")[-1], "?") for x in range(COLS))
             for y in range(ROWS)]
    edges = {f"{x},{y}": [int(n) for n in m.edges(x, y)] for y in range(ROWS) for x in range(COLS) if rooms[y][x] != "."}
    b = burning_elite(m, 0)
    return rooms, edges, (tuple(b) if b is not None else None)


_ENGINE = OrderedDict()  # a few maps' node paths, by the map's rooms and burning elite (edges follow from the seed)


def engine_paths(m) -> dict:
    """node_paths of a live game's map, cached for the last few maps."""
    rooms, edges, burning = from_engine(m)
    key = ("".join(rooms), burning, tuple(sorted((k, tuple(v)) for k, v in edges.items())))
    hit = _ENGINE.get(key)
    if hit is None:
        hit = node_paths(rooms, edges, burning)
        _ENGINE[key] = hit
        while len(_ENGINE) > 8:
            _ENGINE.popitem(last=False)
    else:
        _ENGINE.move_to_end(key)
    return hit


def feasible(vecs: np.ndarray, keys: dict | None) -> np.ndarray:
    """[n] whether a state with these keys can hold all three at act 3's end on each path."""
    k = keys or {}
    v = np.asarray(vecs)
    if not len(v):
        return np.zeros(0, bool)
    return ((bool(k.get("green")) | (v[:, 6] > 0)) & (bool(k.get("red")) | (v[:, 2] > 0))
            & (bool(k.get("blue")) | (v[:, 4] > 0)))


def stats(vecs: np.ndarray | None, keys: dict | None) -> np.ndarray:
    """[N_STATS]: over the feasible paths, the min and the max of each scaled feature and log(1 + their number) / 5
    (all 0 without a feasible path)."""
    out = np.zeros(N_STATS, np.float32)
    if vecs is None or not len(vecs):
        return out
    f = np.asarray(vecs)[feasible(vecs, keys)].astype(np.float32) * SCALE
    if not len(f):
        return out
    out[:DIM], out[DIM:2 * DIM] = f.min(0), f.max(0)
    out[2 * DIM] = np.log1p(len(f)) / 5.0
    return out
