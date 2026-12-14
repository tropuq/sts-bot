"""Panel batches of real_builder's evaluations (data/runs/<batch>/ in the dashboard's format: stsbot.schema, collect.py).

real_builder's games fill a RunRecorder like game_eval's (rooms, fights, decisions, offers), and its evaluations write
them as a batch: start() and finish() write meta.json and progress.json, and each piece of games (game_work) its rows
through a TableSink. The batch is the run's name for --eval-only, else <run>-eval-<games done>.

Evaluations from before that (2026-11-14) only have evals.jsonl and, with --log-fights, fights.jsonl: convert() builds
their runs and battles tables from those (the deck, relics and potions at each fight's start, its result and the HP
kept), and empty rooms, decisions and offers tables, so the panel's overview, deaths, encounters and batch comparison
work on them, and the views of paths, card picks, shops and events have nothing.

  python -m stsbot.train.builder_batch data/builder/<run> [--games-done <k>] [--batch <name>]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stsbot.train.common import DATA, dump_json, git_commit, now_utc

ROOM = {"hallway": "MONSTER", "monster": "MONSTER", "weak": "MONSTER", "strong": "MONSTER", "elite": "ELITE",
        "boss": "BOSS", "event": "EVENT"}


def summary(games: list) -> dict:
    n = max(1, len(games))
    return {"games": len(games), "hearts": sum(g["outcome"] == "heart" for g in games),
            "floor": round(sum(g["floor"] for g in games) / n, 3),
            **{f"act{a}": round(sum(g["act"] >= a for g in games) / n, 4) for a in (2, 3, 4)}}


def start(name: str, agent: dict, version: str, seeds: list, extra: dict | None = None) -> Path:
    """The batch's folder with meta.json (running) and progress.json (0 done)."""
    d = DATA / name
    d.mkdir(parents=True, exist_ok=True)
    dump_json(d / "meta.json", {"batch": name, "status": "running", "kind": "games", "source": "real_builder",
                                "agent": agent, "agent_version": version, "games": len(seeds),
                                "seed_start": seeds[0] if seeds else None, "seed_set": "dev", "ascension": 20,
                                "created_at": now_utc(), "git_commit": git_commit(), **(extra or {})})
    dump_json(d / "progress.json", {"done": 0, "outcomes": {"heart": 0}, "updated_at": now_utc(), "final": False})
    return d


def finish(d: Path, games: list, seconds: float) -> None:
    """meta.json done, with the games' summary; progress.json final."""
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    s = summary(games)
    meta.update(status="done", finished_at=now_utc(), duration_s=round(seconds, 1), summary=s)
    dump_json(d / "meta.json", meta)
    out = {}
    for g in games:
        out[g["outcome"]] = out.get(g["outcome"], 0) + 1
    out.setdefault("heart", 0)
    dump_json(d / "progress.json", {"done": len(games), "outcomes": out, "updated_at": now_utc(), "final": True,
                                    "games_per_hour": round(len(games) / seconds * 3600, 1) if seconds > 0 else None})


def empty_tables(d: Path, tables=("rooms", "decisions", "offers")) -> None:
    """A file with no rows for each table that has none, so the panel's queries of the batch find them."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from stsbot.schema import SCHEMAS
    for t in tables:
        td = d / t
        if td.exists() and any(td.glob("*.parquet")):
            continue
        td.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist([], schema=SCHEMAS[t]), td / "empty-00001.parquet", compression="zstd")


def _names(spec: dict):
    import slaythespire as sts
    deck = []
    for n, up in spec["deck"]:
        base = sts.getCardStringId(getattr(sts.CardId, n))
        deck.append(f"{base}+{up}" if up else base)
    relics = [sts.getRelicId(getattr(sts.RelicId, n)) for n in spec["relics"]]
    pots = [sts.getPotionStringId(getattr(sts.Potion, n)) for n in spec.get("potions") or ()]
    return sorted(deck), sorted(relics), sorted(pots)


def blocks(path: Path) -> list:
    """The evaluation blocks of a fights.jsonl (learning fights between them): each a list of fights."""
    out, prev = [], True
    if not path.exists():
        return out
    for line in open(path, encoding="utf-8"):
        learning = '"learning": true' in line
        if not learning and prev:
            out.append([])
        prev = learning
        if not learning:
            try:
                out[-1].append(json.loads(line))
            except ValueError:
                pass
    return out


def convert(run_dir: Path, games_done: int | None = None, batch: str | None = None) -> Path:
    """The batch of one evaluation of a real_builder run from its evals.jsonl and fights.jsonl (the k-th evaluation
    line goes with the k-th block of fights)."""
    from stsbot.train.game_common import TableSink
    evals = [json.loads(x) for x in open(run_dir / "evals.jsonl", encoding="utf-8") if x.strip()]
    k = len(evals) - 1 if games_done is None else next(i for i, e in enumerate(evals) if e["games_done"] == games_done)
    ev = evals[k]
    fb = blocks(run_dir / "fights.jsonl")
    fights = fb[k] if k < len(fb) else []
    name = batch or (run_dir.name if len(evals) == 1 else f"{run_dir.name}-eval-{ev['games_done']}")
    old = DATA / name
    if (old / "meta.json").exists():  # a conversion again: its own tables go, a batch of played games stays
        if "converted_from" not in json.loads((old / "meta.json").read_text(encoding="utf-8")):
            raise SystemExit(f"{old} holds a batch of played games; give another --batch")
        for f in old.glob("*/*.parquet"):
            f.unlink()
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").exists() else {}
    seeds = sorted(g["seed"] for g in ev["games"])
    d = start(name, {"name": "real_builder", "run": run_dir.name, **({"config": cfg} if cfg else {})},
              f"{run_dir.name}@{ev['games_done']}", seeds,
              {"converted_from": str(run_dir), "tables_converted": ["runs", "battles"]})
    by_seed: dict = {}
    for f in fights:
        by_seed.setdefault(f["seed"], []).append(f)
    sink = TableSink(d, "convert", every_games=1 << 30, every_s=1e12)
    for g in ev["games"]:
        s = g["seed"]
        rid = f"{name}:{s}"
        fs = sorted(by_seed.get(s, []), key=lambda f: f["floor"])
        battles = []
        for f in fs:
            deck, relics, pots = _names(f)
            won = bool(f.get("won"))
            hp_after = int(round(f.get("kept", 0.0) * f["max_hp"])) if won else 0
            battles.append({"run_id": rid, "floor": f["floor"], "act": f.get("act", 4), "room": ROOM.get(f.get("kind"), "BOSS"),
                            "encounter": f.get("encounter"), "hp_before": f["hp"], "hp_end": hp_after, "hp_after": hp_after,
                            "max_hp_before": f["max_hp"], "max_hp_after": f["max_hp"], "potions_before": pots,
                            "won": won, "deck_size": len(deck)})
        last = fs[-1] if fs else None
        died = g["outcome"] == "loss"
        deck, relics, pots = _names(last) if last else ([], [], [])
        run = {"run_id": rid, "batch": name, "agent": "real_builder", "agent_version": f"{run_dir.name}@{ev['games_done']}",
               "source": "real_builder", "seed_set": "dev", "seed": s, "ascension": 20, "character": "IRONCLAD",
               "outcome": g["outcome"], "victory": g["outcome"] in ("heart", "act3"), "floor": g["floor"], "act": g["act"],
               "death_room": (ROOM.get(last.get("kind"), "BOSS") if last and not last.get("won") else None) if died else None,
               "death_encounter": (last.get("encounter") if last and not last.get("won") else None) if died else None,
               "hp": (battles[-1]["hp_after"] if battles else None), "max_hp": (last["max_hp"] if last else None),
               "deck": deck, "relics": relics, "potions": pots, "n_battles": len(battles)}
        sink.add({"runs": [run], "battles": battles})
    sink.flush()
    empty_tables(d)
    finish(d, ev["games"], 0.0)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="data/builder/<run>")
    ap.add_argument("--games-done", type=int, help="the evaluation (default: the last)")
    ap.add_argument("--batch", help="the batch's name (default: the run's, or <run>-eval-<games done>)")
    a = ap.parse_args(argv)
    d = convert(Path(a.run), a.games_done, a.batch)
    print("batch", d)


if __name__ == "__main__":
    main()
