"""Start or resume a joint training run on full games (PLAN.md 14.2): both networks learn together.

    .venv\\Scripts\\python.exe -m stsbot.train.games --name joint1 --battle-from runs\\camp4\\checkpoints\\ckpt-00012345.pt --workers 7
    .venv\\Scripts\\python.exe -m stsbot.train.games --name joint1 --resume
    .venv\\Scripts\\python.exe -m stsbot.train.games --name smoke --battle-from <ckpt> --workers 2 --hours 0.3 --set games.trainer.min_samples=500

Processes (a crashed one is restarted):
  trainer            the battle network's trainer (stsbot.train.trainer), from --battle-from's weights
                     (with games.train_battle=false: none, the games play the --battle-from network)
  strategic          the strategic network's trainer (stsbot.train.strategic_trainer)
  g00..              game workers (stsbot.train.game_worker): full A20 games with both networks; their
                     fights also feed the battle trainer. With games.bank.share (say 0.5) that share
                     of their games starts from the state bank's snapshots of their own games
                     (PLAN.md 6.2). With games.alpha (say start=0.3, auto=true) they play against
                     weaker enemies, alpha rising as they get further (PLAN.md 6.3). With
                     games.branch.share (say 0.01) that share of the card rewards of acts 1-2 is
                     played on twice to the end of the run, the chosen option and an alternative on
                     one new seed, and the pairs teach the strategic network
  w100..             battle-camp workers (stsbot.train.selfplay), games.camp_workers of them: random
                     fights and act-4 fights with human decks, as in the camp
  eval, geval        the battle evaluator (camp-v1 and the extra test sets) and the full-game evaluator
  rounds             every games.eval.round_minutes (90) picks the newest battle and strategic
                     checkpoints for both evaluators to play at once, and sends one report per round to
                     Telegram (stsbot.train.rounds, stsbot.notify); round_minutes=0: each evaluator on its
                     own clock, no reports

The settings are the battle camp's (stsbot.train.camp.DEFAULTS, for the battle trainer, evaluator
and camp workers) plus "games" (stsbot.train.game_common.GAME_DEFAULTS); --set changes any of them by
its dotted name (games.temperature=0.02, games.trainer.lr=1e-4) and they are frozen into
runs/<name>/config.json. Stop the run with an empty file runs/<name>/STOP (scripts\\stop-train.ps1).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import random
import sys
import time

from stsbot.train.camp import DEFAULTS, Child, _check, _engine_built_at, _set
from stsbot.train.common import LOGS, REPO, Run, RunLimit, dump_json, git_commit, now_utc
from stsbot.train.game_common import (GAME_DEFAULTS, alpha_settings, elite_bonus_settings, fight_kinds, game_settings, make_bank,
                                     make_brancher)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=None,
                    help="game workers (default: the run's on --resume, else the CPU count less 5)")
    ap.add_argument("--battle-from", default=None, help="the battle network's starting checkpoint (.pt)")
    ap.add_argument("--hours", type=float, default=0.0, help="stop after this many hours (0 = until STOP)")
    ap.add_argument("--resume", action="store_true", help="continue an existing run")
    ap.add_argument("--no-eval", action="store_true", help="start neither evaluator")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)

    run = Run(args.name)
    if run.dir.exists() and not args.resume:
        raise SystemExit(f"{run.dir} exists; use --resume to continue it or pick another --name")
    if args.resume and not (run.dir / "config.json").exists():
        raise SystemExit(f"no run {args.name} to resume")
    run.dir.mkdir(parents=True, exist_ok=True)
    (run.dir / "STOP").unlink(missing_ok=True)
    if args.resume:
        cfg = run.config
        for kv in args.set:
            k, _, v = kv.partition("=")
            _set(cfg, k, v)
        cfg.setdefault("resumed_at", []).append(now_utc().isoformat())
        args.workers = args.workers if args.workers is not None else cfg.get("workers", 1)
        cfg["workers"] = args.workers
    else:
        import torch
        if args.workers is None:
            args.workers = max(1, (os.cpu_count() or 4) - 5)
        cfg = copy.deepcopy(DEFAULTS)
        cfg["temperature"] = 1.0  # the camp's exploration since camp2 (the default 2.0 is camp1's)
        cfg["games"] = copy.deepcopy(GAME_DEFAULTS)
        if args.battle_from:
            cfg["trainer"]["init_from"] = args.battle_from
        for kv in args.set:
            k, _, v = kv.partition("=")
            _set(cfg, k, v)
        if not cfg["trainer"].get("init_from"):
            raise SystemExit("a joint run starts from a trained battle network: give --battle-from <checkpoint>")
        cfg.update(name=args.name, kind="games", started_at=now_utc().isoformat(), git_commit=git_commit(),
                   engine_built_at=_engine_built_at(), host=platform.node(), python=sys.version.split()[0],
                   torch=torch.__version__, workers=args.workers)
    _check(cfg)
    try:
        make_bank(game_settings(cfg), random.Random(0))
    except ValueError as e:
        raise SystemExit(f"games.bank: {e}")
    try:
        alpha_settings(game_settings(cfg))
        elite_bonus_settings(game_settings(cfg))
    except ValueError as e:
        raise SystemExit(str(e))
    try:
        make_brancher(game_settings(cfg), random.Random(0))
    except ValueError as e:
        raise SystemExit(f"games.branch: {e}")
    for key in ("deep_kinds", "eval.deep_kinds"):
        try:
            gs = game_settings(cfg)
            fight_kinds(gs["eval"]["deep_kinds"] if key.startswith("eval") else gs["deep_kinds"])
        except ValueError as e:
            raise SystemExit(f"games.{key}: {e}")
    from stsbot.battle import deep_settings
    for key in ("deep_search", "eval.deep_search"):
        try:
            gs = game_settings(cfg)
            deep_settings(gs["eval"]["deep_search"] if key.startswith("eval") else gs["deep_search"])
        except ValueError as e:
            raise SystemExit(f"games.{key}: {e}")
    from stsbot.train.game_common import deep_by_kind
    for key in ("deep_by_kind", "eval.deep_by_kind"):
        try:
            gs = game_settings(cfg)
            deep_by_kind(gs["eval"]["deep_by_kind"] if key.startswith("eval") else gs["deep_by_kind"])
        except ValueError as e:
            raise SystemExit(f"games.{key}: {e}")
    if not 0.0 <= float(game_settings(cfg)["deep_share"]) <= 1.0:
        raise SystemExit(f"games.deep_share {game_settings(cfg)['deep_share']}: from 0 to 1")
    dump_json(run.dir / "config.json", cfg)
    games = cfg.get("games", {})

    # The camp workers' batch (their fights), as in a camp, so the dashboard lists it.
    dump_json(run.train_batch / "meta.json", {
        "batch": run.train_batch.name, "status": "running", "kind": "camp", "source": "train",
        "agent": {"name": "net"}, "agent_version": args.name, "train_run": args.name, "ascension": 20,
        "created_at": cfg["started_at"], "git_commit": cfg["git_commit"], "engine_built_at": cfg["engine_built_at"]})

    LOGS.mkdir(parents=True, exist_ok=True)
    train_battle = games.get("train_battle", True)
    children = [Child("strategic", ["stsbot.train.strategic_trainer", "--run", args.name],
                      LOGS / f"{args.name}-strategic.log")]
    if train_battle:
        children.append(Child("trainer", ["stsbot.train.trainer", "--run", args.name], LOGS / f"{args.name}-trainer.log"))
    children += [Child(f"g{i:02d}", ["stsbot.train.game_worker", "--run", args.name, "--worker", str(i)],
                       LOGS / f"{args.name}-g{i:02d}.log") for i in range(args.workers)]
    children += [Child(f"w{100 + j}", ["stsbot.train.selfplay", "--run", args.name, "--worker", str(100 + j)],
                       LOGS / f"{args.name}-w{100 + j}.log")
                 for j in range(int(games.get("camp_workers", 0)) if train_battle else 0)]
    if not args.no_eval:
        # Evaluation rounds: both evaluators play the checkpoints of the same moment, together, and one
        # report per round goes to Telegram (stsbot.train.rounds). round_minutes 0: each on its own clock.
        rounds = ["--rounds"] if float(game_settings(cfg)["eval"]["round_minutes"]) > 0 else []
        if train_battle and games.get("battle_eval", True):
            children.append(Child("eval", ["stsbot.train.evaluate", "--run", args.name] + rounds,
                                  LOGS / f"{args.name}-eval.log"))
        children.append(Child("geval", ["stsbot.train.game_eval", "--run", args.name] + rounds,
                              LOGS / f"{args.name}-geval.log"))
        if rounds:
            children.append(Child("rounds", ["stsbot.train.rounds", "--run", args.name],
                                  LOGS / f"{args.name}-rounds.log"))
    for c in children:
        c.start()
    print(f"run {args.name}: {', '.join(c.name for c in children)}; logs in {LOGS}", flush=True)

    t0 = time.time()
    limit = RunLimit(run.dir / "control.json", t0, args.hours)
    try:
        while True:
            time.sleep(5)
            limit.poll()
            if limit.expired():
                print("time limit reached, stopping", flush=True)
                break
            if run.stop_requested():
                print("STOP file found, stopping", flush=True)
                break
            for c in children:
                if not c.alive():
                    code = c.proc.returncode if c.proc else None
                    if c.restarts >= 50:
                        continue
                    print(f"{c.name} exited with {code}; restarting", flush=True)
                    c.restarts += 1
                    time.sleep(min(60, 2 ** min(c.restarts, 6)) if time.time() - c.started < 60 else 0)
                    c.start()
            try:
                dump_json(run.dir / "launcher.json", {
                    "pid": os.getpid(), "updated_at": now_utc(), "hours_limit": limit.hours_limit, "ends_at": limit.ends_at,
                    "children": {c.name: {"pid": c.proc.pid if c.proc else None, "alive": c.alive(),
                                          "restarts": c.restarts} for c in children}})
            except OSError as e:
                print(f"launcher.json not written, next try in 5 s: {e}", flush=True)
    finally:
        (run.dir / "STOP").touch()
        deadline = time.time() + 180
        for c in children:
            while c.alive() and time.time() < deadline:
                time.sleep(1)
            if c.alive():
                c.proc.kill()
        for batch in (run.train_batch, REPO / "data" / "runs" / f"{args.name}-games",
                      REPO / "data" / "runs" / f"{args.name}-games-bank",
                      REPO / "data" / "runs" / f"{args.name}-games-branch"):
            meta_path = batch / "meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta.update(status="stopped", stopped_at=now_utc().isoformat())
                dump_json(meta_path, meta)
        print(f"run {args.name} stopped after {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
