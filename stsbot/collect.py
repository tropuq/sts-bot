"""Play games in parallel and store them as Parquet for the dashboard.

    .venv\\Scripts\\python.exe -m stsbot.collect --agent mcts --sims 500 --games 1000

A batch goes to data/runs/<batch>/:
  meta.json        configuration and final counts
  progress.json    games done so far (the dashboard shows it while the batch runs)
  <table>/*.parquet  rows from schema.py; each worker writes a file every --chunk games

Workers run at below-normal priority so the machine stays usable. The same seeds give the same
games for every agent, which makes paired comparisons possible (PLAN.md 7.1).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
from pathlib import Path

from stsbot.fileio import replace_file

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "runs"

_STATE: dict = {}


def _low_priority():
    if os.name == "nt":
        import ctypes
        below_normal = 0x00004000
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), below_normal)
    else:
        os.nice(5)


def _init_worker(spec, out_dir, info, ascension, detail_every, low_priority):
    if low_priority:
        _low_priority()
    from stsbot.agents import make_agent
    _STATE.update(agent=make_agent(spec, seed=os.getpid()), out=Path(out_dir), info=info,
                  ascension=ascension, detail_every=detail_every, chunk=0, tag=f"w{os.getpid()}")


def _write(rows_by_table, out: Path, tag: str, chunk: int):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from stsbot.schema import SCHEMAS
    for table, rows in rows_by_table.items():
        if not rows:
            continue
        d = out / table
        d.mkdir(parents=True, exist_ok=True)
        name = f"{tag}-{chunk:05d}.parquet"
        tmp = d / f".{name}.tmp"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMAS[table]), tmp, compression="zstd")
        replace_file(tmp, d / name)  # atomic, so readers never see a half-written file


def _run_chunk(seeds):
    from stsbot.driver import play_game
    from stsbot.schema import TABLES
    st = _STATE
    rows = {t: [] for t in TABLES}
    summary = []
    for seed in seeds:
        detail = st["detail_every"] > 0 and seed % st["detail_every"] == 0
        rec = play_game(seed, st["agent"], st["ascension"], run_id=f"{st['info']['batch']}:{seed}",
                        info={**st["info"], "seed": seed}, detail=detail)
        for t in TABLES:
            rows[t].extend(rec.rows[t])
        r = rec.rows["runs"][0]
        summary.append({"seed": seed, "outcome": r["outcome"], "floor": r["floor"],
                        "duration_s": r["duration_s"], "error": r["error"]})
    st["chunk"] += 1
    _write(rows, st["out"], st["tag"], st["chunk"])
    return summary


def _git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _engine_built_at() -> str | None:
    import slaythespire as sts
    try:
        return datetime.fromtimestamp(Path(sts.__file__).stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        return None


def _agent_version(spec: dict) -> str:
    if spec["name"] == "mcts":
        return "ziegler-84ab3ea"
    if spec["name"] in ("heart1", "net"):
        return Path(spec["model"]).stem
    return "1"


def _dump(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    replace_file(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="mcts", choices=["random", "mcts", "heart1", "net"])
    ap.add_argument("--sims", type=int, default=500, help="MCTS simulations per battle decision")
    ap.add_argument("--model", default=None,
                    help="heart1: the checkpoint (default models/heart1.pt); net: a checkpoint, a run "
                         "directory or a run name (its newest checkpoint)")
    ap.add_argument("--temperature", type=float, default=0.0, help="heart1 sampling (0 = greedy)")
    ap.add_argument("--reuse-tree", action="store_true",
                    help="mcts, heart1: one search tree for the whole fight, as Ziegler's own games play it")
    ap.add_argument("--device", default="cpu", help="network device: cpu or cuda (ROCm GPU)")
    ap.add_argument("--ascension", type=int, default=20)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--seed-set", default="dev", help="label for the seed range (dev, test, ...)")
    ap.add_argument("--source", default="eval", choices=["eval", "train", "test", "smoke"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--chunk", type=int, default=5, help="games per written file")
    ap.add_argument("--detail-every", type=int, default=1,
                    help="record every in-battle action for seeds divisible by this (1 = every game, the default since "
                         "2026-11-24; 0 = never)")
    ap.add_argument("--batch", help="batch name (default: time-agent-sims-ascension)")
    ap.add_argument("--normal-priority", action="store_true", help="do not lower worker priority")
    args = ap.parse_args(argv)

    spec = {"name": args.agent, "sims": args.sims}
    if args.reuse_tree and args.agent in ("mcts", "heart1"):
        spec["reuse_tree"] = True
    labels = {}
    if args.agent == "heart1":
        spec.update(model=args.model or str(REPO / "models" / "heart1.pt"), temperature=args.temperature,
                    device=args.device)
    if args.agent == "net":
        from stsbot.agents import resolve_model
        from stsbot.train.common import checkpoint_label
        import torch
        model = resolve_model(args.model or "")
        spec.update(model=model, device=args.device)
        spec.pop("sims")
        ck = torch.load(model, map_location="cpu", weights_only=False)
        labels = {"train_run": ck.get("run"), "checkpoint": checkpoint_label(ck.get("step", 0)),
                  "train_step": ck.get("step"), "train_hours": ck.get("hours"), "alpha": 1.0}
    sims = 0 if args.agent in ("random", "net") else args.sims
    batch = args.batch or (f"{datetime.now():%Y%m%d-%H%M%S}-{args.agent}"
                           f"{'' if args.agent in ('random', 'net') else sims}-a{args.ascension}")
    out = DATA / batch
    out.mkdir(parents=True, exist_ok=False)

    meta = {
        "batch": batch, "status": "running", "created_at": datetime.now(timezone.utc),
        "agent": spec, "agent_version": _agent_version(spec), "ascension": args.ascension,
        "games": args.games, "seed_start": args.seed_start, "seed_set": args.seed_set,
        "source": args.source, "workers": args.workers, "chunk": args.chunk,
        "detail_every": args.detail_every, "git_commit": _git_commit(),
        "engine_built_at": _engine_built_at(), "host": platform.node(),
        "python": sys.version.split()[0],
    }
    _dump(out / "meta.json", meta)
    meta.update(labels)
    _dump(out / "meta.json", meta)
    info = {"batch": batch, "agent": args.agent, "agent_version": meta["agent_version"],
            "source": args.source, "seed_set": args.seed_set, "ascension": args.ascension, "sims": sims,
            **labels}

    seeds = list(range(args.seed_start, args.seed_start + args.games))
    pending = [seeds[i:i + args.chunk] for i in range(0, len(seeds), args.chunk)]
    attempts = Counter()
    outcomes = Counter()
    floors = []
    crashed = []
    done = 0
    t0 = time.time()

    def progress(final=False):
        el = time.time() - t0
        rate = done / el * 3600 if el > 0 else 0.0
        state = {"batch": batch, "done": done, "total": args.games, "outcomes": dict(outcomes),
                 "mean_floor": sum(floors) / len(floors) if floors else None,
                 "games_per_hour": rate, "elapsed_s": el, "crashed_seeds": crashed,
                 "updated_at": datetime.now(timezone.utc), "final": final}
        _dump(out / "progress.json", state)
        eta = (args.games - done) / rate * 3600 if rate > 0 else 0
        print(f"[{done:6d}/{args.games}] " + " ".join(f"{k} {v}" for k, v in sorted(outcomes.items()))
              + f" | mean floor {state['mean_floor'] or 0:.1f} | {rate:,.0f} games/h | ETA {eta / 60:.0f} min",
              flush=True)

    initargs = (spec, str(out), info, args.ascension, args.detail_every, not args.normal_priority)
    while pending:
        retry = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=initargs) as ex:
            futures = {ex.submit(_run_chunk, c): c for c in pending}
            for fut in as_completed(futures):
                chunk = futures[fut]
                try:
                    summary = fut.result()
                except BrokenProcessPool:
                    retry.append(chunk)
                    continue
                for s in summary:
                    done += 1
                    outcomes[s["outcome"]] += 1
                    floors.append(s["floor"])
                progress()
        pending = []
        for chunk in retry:
            # A worker died (an engine assertion aborts the process) and took every chunk in
            # flight with it. Retry each chunk once as it was; a chunk that fails again is split
            # into single seeds, and a seed that still kills its worker is skipped and listed.
            attempts[tuple(chunk)] += 1
            n = attempts[tuple(chunk)]
            if n == 1:
                pending.append(chunk)
            elif len(chunk) > 1:
                pending.extend([[s] for s in chunk])
            elif n < 3:
                pending.append(chunk)
            else:
                crashed.extend(chunk)
        if pending:
            print(f"worker crashed; retrying {sum(map(len, pending))} seeds", flush=True)

    progress(final=True)
    meta.update(status="done", finished_at=datetime.now(timezone.utc), outcomes=dict(outcomes),
                crashed_seeds=crashed, duration_s=time.time() - t0)
    _dump(out / "meta.json", meta)
    print(f"batch {batch} done: {dict(outcomes)} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
