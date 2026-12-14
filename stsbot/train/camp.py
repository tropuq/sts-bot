"""Start or resume a battle-camp run (PLAN.md 6.4, days 1-2): trainer, self-play workers, evaluator.

    .venv\\Scripts\\python.exe -m stsbot.train.camp --name camp1 --workers 9 --hours 24
    .venv\\Scripts\\python.exe -m stsbot.train.camp --name camp1 --resume
    .venv\\Scripts\\python.exe -m stsbot.train.camp --name smoke1 --workers 2 --hours 0.2 --set trainer.min_samples=2000

--set changes any setting of DEFAULTS by its dotted name. The settings are frozen into
runs/<name>/config.json when the run starts. Stop a run with an empty file runs/<name>/STOP
(scripts\\stop-train.ps1 makes it); every process finishes its current fight and the trainer writes
a last checkpoint. Crashed workers are restarted.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

from stsbot.train.common import LOGS, REPO, Run, RunLimit, dump_json, git_commit, now_utc

DEFAULTS = {
    "device": "cuda",
    "seed": 0,
    "temperature": 2.0,             # softmax temperature over root values (HP units) while training
    "decision_rate": 0.3,           # share of mid-turn states recorded (end of turn: all)
    "samples_per_fight": 4,         # recorded states kept per fight, at random; camp1 kept all (~12)
                                    # and the network memorised fights (PLAN.md 14.2)
    "samples_share": None,          # instead this part of a fight's recorded states (on average),
    "samples_max": None,            # from samples_per_fight to samples_max: long fights give more
    # TD(lambda) targets for the battle network (PLAN.md 5.2): the HP and potion heads learn the
    # fight's result mixed with the network's forecasts of the end-of-turn states after the sample,
    # lambda per turn. None (or 1): the result alone. games.td_lambda is the strategic network's.
    "td_lambda": None,
    "concurrent_fights": 16,        # fights per worker played at once, valued in one network call
    "gpu_fraction": 0.07,           # GPU memory cap per worker and for the evaluator (0.07 of 16 GB)
    "shard_samples": 4096,
    "shard_seconds": 120,
    "fights_per_file": 2000,        # training fights per Parquet file (or file_seconds, whichever first)
    "file_seconds": 600,
    "act_weights": None,            # None = the generator's default mix of acts
    # Act-4 fights with decks from human runs (stsbot.human_decks): share = the part of act-4
    # fights that take a deck of the file's train part, one number or one per kind of fight
    # ({"boss": 0.85, "elite": 0.5}; --set human_decks.share.boss=0.85). Off unless path is set
    # and a share is above 0.
    "human_decks": {"path": None, "share": 0.0},
    # Deeper search (PLAN.md 5.1) in some kinds of training fights (camp4): share = the part of
    # fights of a kind played with it ({"4-boss-human": 0.3}; kinds "<act>-<kind>", and
    # "4-elite-human", "4-boss-human" for decks from human runs; --set deep.share.4-boss-human=0.3),
    # max_concurrent = at most so many of a worker's fights at once (each holds a second planner and
    # costs several times the compute), settings = stsbot.battle.DEEP_DEFAULTS changed. Off while no
    # share is above 0. Two speeds (PLAN.md 5.1): settings.turns below 1 gives the search only to
    # that share of a fight's turns, and only those turns give samples; target_weight above 0 gives
    # the state where each deep turn ends HP and potion targets that are this much the search's
    # forecast and the rest the fight's result (--set deep.settings.turns=0.25 --set deep.target_weight=0.5),
    # and with mid_turn_targets the decision states recorded earlier in that turn get it too.
    "deep": {"share": {}, "max_concurrent": 4, "settings": {}, "target_weight": 0.0, "mid_turn_targets": True},
    "planner": {"max_nodes": 2000, "chance_samples": 3, "max_chance_depth": 1, "potion_depth": 0},
    "net": {"d": 128, "width": 384, "depth": 2},
    # Fewer samples per fight come slower, so smaller minibatches (learning rate scaled by the square
    # root) keep the steps coming, and the heuristic fades out over fewer samples.
    "trainer": {"lr": 1.5e-4, "batch": 256, "capacity": 1_000_000, "min_samples": 20_000, "max_reuse": 1.5,
                "ckpt_minutes": 10, "log_seconds": 60, "beta_samples": 1_000_000, "warmup": 1000,
                "weight_decay": 1e-4, "clip": 1.0, "keep_samples": False,
                "val_every": 20, "val_capacity": 50_000,      # every 20th shard is held out for validation
                # Checkpoints carry a moving average of the weights (about the last 1000 steps):
                # camp2's raw checkpoints jumped by several points in their forecasts.
                "ema_decay": 0.999,
                "lr_steps": None,              # [[step, lr], ...]: lower the learning rate from that step on
                "init_from": None},            # a checkpoint (.pt) a new run starts from, without the heuristic
    # extra_testsets: more test sets every checkpoint plays after the main one, each with its own
    # results file (runs/<name>/evals-<set>.jsonl): a list, or "a,b" from --set.
    "evaluate": {"testset": "camp-v1", "every_minutes": 30, "concurrent": 16, "extra_testsets": []},
}


def _set(cfg: dict, dotted: str, raw: str):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        if not isinstance(d.get(k), dict):  # a number becomes a dict: human_decks.share.boss=0.85
            d[k] = {}
        d = d[k]
    try:
        value = json.loads(raw)
    except ValueError:
        value = raw
    d[keys[-1]] = value


def _check(cfg: dict):
    """Settings the workers would only trip over later, one restart after another."""
    from stsbot.train.selfplay import human_deck_shares
    try:
        shares = human_deck_shares(cfg.get("human_decks"))
    except ValueError as e:
        raise SystemExit(str(e))
    if not all(0.0 <= v <= 1.0 for v in shares.values()):
        raise SystemExit(f"human_decks.share: {shares} (each from 0 to 1)")
    from stsbot.battle import deep_settings
    from stsbot.train.selfplay import deep_shares
    dc = cfg.get("deep") or {}
    try:
        deep_shares(dc)
        deep_settings(dc.get("settings") or {})
    except ValueError as e:
        raise SystemExit(str(e))
    if not 0.0 <= float(dc.get("target_weight") or 0.0) <= 1.0:
        raise SystemExit(f"deep.target_weight {dc.get('target_weight')}: from 0 to 1")
    if dc.get("target_weight") and (dc.get("settings") or {}).get("mcts") is not None:
        raise SystemExit("deep.target_weight: the turn-level MCTS (deep.settings.mcts) gives no targets yet")
    if not isinstance(dc.get("mid_turn_targets", True), bool):
        raise SystemExit(f"deep.mid_turn_targets {dc.get('mid_turn_targets')!r}: true or false")
    share, k, top = cfg.get("samples_share"), cfg.get("samples_per_fight"), cfg.get("samples_max")
    if share and not (k and 0.0 < share <= 1.0 and (top is None or top >= k)):
        raise SystemExit(f"samples_share {share} needs samples_per_fight > 0, a share up to 1 and "
                         f"samples_max >= samples_per_fight (now {k} and {top})")
    lam = cfg.get("td_lambda")
    if lam is not None and not (isinstance(lam, (int, float)) and 0.0 <= lam <= 1.0):
        raise SystemExit(f"td_lambda {lam!r}: a number from 0 to 1, or null for the fights' results")
    if lam is not None and lam < 1 and float(dc.get("target_weight") or 0.0) > 0:
        raise SystemExit(f"td_lambda {lam} with deep.target_weight {dc['target_weight']}: TD(lambda) targets and "
                         f"targets from the deeper search cannot be on at once yet (PLAN.md 14.2); turn one off")


def _engine_built_at() -> str | None:
    import slaythespire as sts
    from pathlib import Path
    try:
        return datetime.fromtimestamp(Path(sts.__file__).stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        return None


class Child:
    def __init__(self, name: str, args: list[str], log_path):
        self.name = name
        self.args = args
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.restarts = 0
        self.started = 0.0

    def start(self):
        env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        log = open(self.log_path, "a", encoding="utf-8")
        log.write(f"\n=== {now_utc().isoformat()} start {' '.join(self.args)}\n")
        log.flush()
        self.proc = subprocess.Popen([sys.executable, "-m", *self.args], cwd=REPO, env=env,
                                     stdout=log, stderr=subprocess.STDOUT)
        self.started = time.time()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 3))
    ap.add_argument("--hours", type=float, default=0.0, help="stop after this many hours (0 = until STOP)")
    ap.add_argument("--resume", action="store_true", help="continue an existing run")
    ap.add_argument("--no-eval", action="store_true", help="do not start the evaluator")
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
    else:
        import torch
        cfg = copy.deepcopy(DEFAULTS)
        for kv in args.set:
            k, _, v = kv.partition("=")
            _set(cfg, k, v)
        cfg.update(name=args.name, kind="camp", started_at=now_utc().isoformat(), git_commit=git_commit(),
                   engine_built_at=_engine_built_at(), host=platform.node(), python=sys.version.split()[0],
                   torch=torch.__version__, workers=args.workers)
    _check(cfg)
    dump_json(run.dir / "config.json", cfg)

    # The training fights' batch, so the dashboard lists it while the run goes.
    dump_json(run.train_batch / "meta.json", {
        "batch": run.train_batch.name, "status": "running", "kind": "camp", "source": "train",
        "agent": {"name": "net"}, "agent_version": args.name, "train_run": args.name, "ascension": 20,
        "created_at": cfg["started_at"], "git_commit": cfg["git_commit"], "engine_built_at": cfg["engine_built_at"]})

    LOGS.mkdir(parents=True, exist_ok=True)
    children = [Child("trainer", ["stsbot.train.trainer", "--run", args.name], LOGS / f"{args.name}-trainer.log")]
    children += [Child(f"w{i:02d}", ["stsbot.train.selfplay", "--run", args.name, "--worker", str(i)],
                       LOGS / f"{args.name}-w{i:02d}.log") for i in range(args.workers)]
    if not args.no_eval:
        children.append(Child("eval", ["stsbot.train.evaluate", "--run", args.name], LOGS / f"{args.name}-eval.log"))
    for c in children:
        c.start()
    print(f"run {args.name}: trainer, {args.workers} workers{'' if args.no_eval else ', evaluator'}; "
          f"logs in {LOGS}", flush=True)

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
                # Something held the file for over 10 s (camp3, 04:44); that stopped the whole run once.
                print(f"launcher.json not written, next try in 5 s: {e}", flush=True)
    finally:
        (run.dir / "STOP").touch()
        deadline = time.time() + 180
        for c in children:
            while c.alive() and time.time() < deadline:
                time.sleep(1)
            if c.alive():
                c.proc.kill()
        meta = json.loads((run.train_batch / "meta.json").read_text(encoding="utf-8"))
        meta.update(status="stopped", stopped_at=now_utc().isoformat())
        dump_json(run.train_batch / "meta.json", meta)
        print(f"run {args.name} stopped after {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
