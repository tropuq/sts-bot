"""The act 3 map of every start of scripts/act3_play.py data, rebuilt from its seed (PLAN.md 14.2, part 11, the user's
idea of 2026-11-19 10:05: paths in V_3's map input). An act's map comes only from the game's seed, the A1 flag, the act
and whether the emerald key is held at the act's start (engine Map::fromSeed: integer generators only, so the same on
every machine). A start's frame is a generator game with seed = the start's seed + 10 000 000 per retry (act3_play's
_frame), and the retry it took can differ between machines, so every retry is tried in turn and the first map that
agrees with every node the start's playouts entered (their rooms, and the rooms still ahead at the first one) is kept.

    python scripts/act3_maps.py --name h35at,h35at1

A line with map_seed (scripts/act2_play.py a3data: act 3 of an act 2 playout, played on an honest copy whose run seed
built that act's map) gets the map of map_seed itself, one map per map_seed and emerald key, not per start.

Output: data/act3/<name>/maps.jsonl, one line a start or map_seed: {"key" (map_key), "seed", "map_seed" (when the line
had one), "try", "rooms": 15 strings of 7 room letters (row 0
first; M monster, E elite, R rest, S shop, T treasure, Q event, . none), "edges": {"x,y": [next x, ...]}, "burning":
[x, y] or null, "checked": the nodes compared}; and a summary of the retries found and the starts left unmatched.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
DATA = ROOT / "data" / "act3"
ROWS, COLS, RETRY = 15, 7, 10_000_000
LETTER = {"MONSTER": "M", "ELITE": "E", "REST": "R", "SHOP": "S", "TREASURE": "T", "EVENT": "Q", "NONE": "."}


def nodes_of(x: dict) -> list:
    """(x, y, room, ahead or None) of every act 3 row node one variant's playouts (and their options' lines) entered."""
    out = []
    for q in x.get("playouts") or ():
        lines = [q.get("points") or []]
        for b in ("branch", "camp_branch"):
            lines += [o.get("points") or [] for o in (q.get(b) or {}).get("options") or ()]
        for pts in lines:
            for pt in pts:
                if pt.get("room") != "BOSS" and 0 <= int(pt.get("y", -1)) < ROWS:
                    out.append((int(pt["x"]), int(pt["y"]), pt["room"], pt.get("ahead")))
    return out


def map_key(x: dict) -> str:
    """The key of a line's act 3 map in maps.jsonl: its start's seed, or its map_seed and emerald key (act 2 playouts:
    one start's playouts entered act 3 on different maps)."""
    if x.get("map_seed") is not None:
        return f"{int(x['map_seed'])}:{int(bool((x['state'].get('keys') or {}).get('green')))}"
    # Key twins change burning elites; independently scheduled variants can use different frame retries.
    return f"{int(x['seed'])}:{int(bool((x['state'].get('keys') or {}).get('green')))}:{int(x.get('v', 0))}"


def build(seed: int, green: bool):
    import slaythespire as sts
    return sts.SpireMap(seed, 20, 3, not green)


def agrees(m, nodes: list, green: bool) -> bool:
    from stsbot.strategy.act3_policy import ahead_counts, room_name
    from stsbot.strategy.builder import map_reach
    memo = {}
    for x, y, room, ahead in nodes:
        if room_name(m, x, y) != room:
            return False
        if ahead:
            got = ahead_counts(m, map_reach(m, x, y, memo) - {(x, y)}, green)
            if any(int(got.get(k, 0)) != int(v) for k, v in ahead.items()):
                return False
    return True


def encode(m) -> dict:
    from stsbot.strategy.act3_policy import room_name
    from stsbot.strategy.builder import burning_elite
    rooms = ["".join(LETTER.get(room_name(m, x, y), "?") for x in range(COLS)) for y in range(ROWS)]
    edges = {f"{x},{y}": [int(n) for n in m.edges(x, y)] for y in range(ROWS) for x in range(COLS)
             if rooms[y][x] != "."}
    b = burning_elite(m, 0)
    return {"rooms": rooms, "edges": edges, "burning": list(b) if b is not None else None}


def run(name: str, tries: int) -> None:
    starts = {}  # map_key -> (green key, nodes, seed, map_seed)
    for path in sorted((DATA / name / "parts").glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                x = json.loads(line)
                green = bool((x["state"].get("keys") or {}).get("green"))
                ms = x.get("map_seed")
                g, nodes, _, _ = starts.setdefault(map_key(x), (green, [], int(x["seed"]), None if ms is None else int(ms)))
                nodes.extend(nodes_of(x))
    found, unmatched, out = Counter(), [], []
    for key in sorted(starts):
        green, nodes, seed, ms = starts[key]
        nodes = list(dict.fromkeys((a, b, c, json.dumps(d, sort_keys=True) if d else None) for a, b, c, d in nodes))
        nodes = [(a, b, c, json.loads(d) if d else None) for a, b, c, d in nodes]
        if not nodes:
            unmatched.append(key)
            continue
        if ms is not None:  # the map of map_seed itself, no frame retries
            m = build(ms, green)
            if agrees(m, nodes, green):
                found["map_seed"] += 1
                out.append({"key": key, "seed": seed, "map_seed": ms, "try": 0, **encode(m), "checked": len(nodes)})
            else:
                unmatched.append(key)
            continue
        for t in range(tries):
            m = build(seed + t * RETRY, green)
            if agrees(m, nodes, green):
                found[t] += 1
                out.append({"key": key, "seed": seed, "try": t, **encode(m), "checked": len(nodes)})
                break
        else:
            unmatched.append(key)
    dst = DATA / name / "maps.jsonl"
    tmp = dst.with_name(dst.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    tmp.replace(dst)
    print(f"{name}: {len(starts)} starts or map seeds, {len(out)} maps "
          f"({', '.join(f'try {t}: {n}' if t != 'map_seed' else f'map_seed: {n}' for t, n in sorted(found.items(), key=str))}), "
          f"{len(unmatched)} unmatched{(' (first: ' + ', '.join(map(str, unmatched[:5])) + ')') if unmatched else ''}; "
          f"nodes compared a start: {sum(r['checked'] for r in out) / max(len(out), 1):.1f} -> {dst}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="act3_play.py data sets (data/act3/<name>/parts), comma-separated")
    ap.add_argument("--tries", type=int, default=12, help="frame retries to try (act3_play's _frame tries 12)")
    a = ap.parse_args(argv)
    for name in [n for n in a.name.split(",") if n]:
        run(name, a.tries)


if __name__ == "__main__":
    main()
