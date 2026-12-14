"""Plays a fixed test set of fights (PLAN.md 7.1) with each checkpoint, or with a baseline.

    .venv\\Scripts\\python.exe -m stsbot.train.evaluate --run camp1            # follow a run
    .venv\\Scripts\\python.exe -m stsbot.train.evaluate --run camp1 --once     # newest checkpoint only
    .venv\\Scripts\\python.exe -m stsbot.train.evaluate --run joint5 --rounds  # a joint run's evaluation rounds
    .venv\\Scripts\\python.exe -m stsbot.train.evaluate --run camp1 --once --testset act4-human-v1
    .venv\\Scripts\\python.exe -m stsbot.train.evaluate --run camp3 --step 11889 --deep "{}"   # deeper search
    .venv\\Scripts\\python.exe -m stsbot.train.evaluate --run camp3 --step 11889 --utility potions_if_won=true --variant potwin
    .venv\\Scripts\\python.exe -m stsbot.train.evaluate --run camp4 --step 13074 --planner "{\"chance_mode\": 1}" --variant exact
    .venv\\Scripts\\python.exe -m stsbot.train.evaluate --baseline mcts --sims 500 --workers 11
    .venv\\Scripts\\python.exe -m stsbot.train.evaluate --baseline mcts --sims 13500 --reseed --testset act4-human-v1
    .venv\\Scripts\\python.exe -m stsbot.train.evaluate --baseline heuristic

Checkpoints play greedily (no exploration). Each evaluation is a batch of its own,
data/runs/<run>-eval-<step>/camp/, labelled with the checkpoint, step and hours, plus one line in
runs/<run>/evals.jsonl with the results by act and room. Test sets other than the run's main one
(evaluate.extra_testsets, or --testset) get data/runs/<run>-eval-<step>-<set>/ and
runs/<run>/evals-<set>.jsonl. Following a run it plays the newest checkpoint every
evaluate.every_minutes; with --rounds (a joint run's launcher, stsbot.train.rounds) the checkpoint of
each evaluation round instead, at the same time as the full-game evaluator. Baselines go to data/runs/testset-<set>-<baseline>/ and
data/testsets/<set>-baselines.jsonl. The same scenarios and seeds every time, so any two
evaluations compare fight by fight. The MCTS baseline searches the battle itself, so its rollouts
go on with the battle's own rng; with --reseed it searches a copy whose rng is drawn from what the
player sees (stsbot.battle.reseeded_copy), the fair way (baseline mcts<sims>r). Each baseline line
records the platform it was played on: results differ by a few fights between Windows and Linux.

--step plays one checkpoint once (default: the newest). --deep plays with the deeper search
(PLAN.md 5.1; its settings as JSON, "{}" for stsbot.battle.DEEP_DEFAULTS): that is a variant
(--variant, "deep" by default) with a batch of its own, data/runs/<run>-eval-<step>[-<set>]-<variant>/,
policy = the variant in its fights, and a line in runs/<run>/evals-variants.jsonl that also gives
the variant and its settings. The dashboard pairs it with the plain evaluation of the same step.
--utility KEY=VALUE (repeatable) changes a setting of the utility the planner maximizes
(stsbot.nn.battle_net.Utility); that is a variant too, named with --variant. So is --planner, planner
settings that differ from the run's (JSON; chance_mode 1 lists the outcomes of random actions,
PLAN.md 5.1).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

from stsbot.train.common import (DATA, Run, append_jsonl, checkpoint_label, dump_json, extra_testsets, git_commit,
                                 now_utc, read_jsonl)


def summarize(rows: list[dict]) -> dict:
    cells = defaultdict(lambda: {"n": 0, "won": 0, "hp_lost": 0.0, "turns": 0.0})
    for r in rows:
        for key in (f"{r['act']}-{r['kind']}", "all"):
            c = cells[key]
            c["n"] += 1
            c["won"] += int(r["won"])
            c["turns"] += r["turns"]
            if r["won"]:
                c["hp_lost"] += r["hp_before"] - r["hp_end"]
    out = {}
    for k, c in sorted(cells.items()):
        out[k] = {"n": c["n"], "won": c["won"], "win_rate": c["won"] / c["n"] if c["n"] else None,
                  "hp_lost_when_won": c["hp_lost"] / c["won"] if c["won"] else None,
                  "turns": c["turns"] / c["n"] if c["n"] else None}
    return out


class ReseededAgent:
    """An agent that decides on a copy of the battle with an rng drawn from what the player sees,
    never from the battle's own rng."""

    def __init__(self, agent):
        self.agent = agent

    def battle_action(self, bc):
        from stsbot.battle import reseeded_copy
        return self.agent.battle_action(reseeded_copy(bc))


class AgentBattle:
    """Plays a whole fight with an stsbot agent's battle_action (the MCTS baseline)."""

    def __init__(self, agent):
        self.agent = agent

    def play(self, bc):
        import slaythespire as sts
        from stsbot.battle import BattleRecord, endless
        from stsbot.game import potion_id
        t0 = time.perf_counter()
        rec = BattleRecord(hp_start=bc.player.curHp, max_hp=bc.player.maxHp)
        mark = [None, 0]
        while bc.outcome == sts.BattleOutcome.UNDECIDED and rec.n_actions < 4000 and not endless(bc, rec.n_actions, mark):
            a = self.agent.battle_action(bc)
            if a is None:
                raise RuntimeError("no legal battle action")
            if a.get_action_type() == sts.ActionType.POTION:
                rec.potions_used.append(potion_id(bc.potion_slots[a.get_source_idx()]))
            a.execute(bc)
            rec.n_actions += 1
        rec.won = bc.outcome == sts.BattleOutcome.PLAYER_VICTORY
        rec.stalled = bc.outcome == sts.BattleOutcome.UNDECIDED
        rec.hp_end = bc.player.curHp if rec.won else 0
        rec.turns = bc.turn
        rec.duration_s = time.perf_counter() - t0
        return rec


def play_scenarios(scenarios, player, labels: dict, prefix: str) -> list[dict]:
    from stsbot.train.records import camp_row, start_info
    rows = []
    for sc in scenarios:
        try:
            gc, bc = sc.build()
            info = start_info(gc, bc)
            rec = player.play(bc)
        except Exception as e:
            print(f"{sc.id}: {type(e).__name__}: {e}", flush=True)
            continue
        rows.append(camp_row(f"{prefix}:{sc.id}", sc, info, rec, labels))
    return rows


def play_scenarios_batched(scenarios, battles, evaluator, labels: dict, prefix: str,
                           on_row=None) -> list[dict]:
    """Like play_scenarios, with one fight per NetBattle at a time and one network call for all.
    on_row(rows) runs after each finished fight."""
    from stsbot.battle import play_many
    from stsbot.train.records import camp_row, start_info
    rows = []
    todo = iter(scenarios)

    def next_fight():
        for sc in todo:
            try:
                gc, bc = sc.build()
                return (sc, start_info(gc, bc)), bc, gc
            except Exception as e:
                print(f"{sc.id}: {type(e).__name__}: {e}", flush=True)
        return None

    def on_done(key, rec):
        sc, info = key
        if rec.stalled:
            print(f"{sc.id}: no end after {rec.n_actions} actions, counted as lost", flush=True)
        rows.append(camp_row(f"{prefix}:{sc.id}", sc, info, rec, labels))
        if on_row:
            on_row(rows)

    def on_error(key, e):
        print(f"{key[0].id}: {type(e).__name__}: {e}", flush=True)

    play_many(battles, evaluator, next_fight, on_done, on_error)
    return rows


# ---------------------------------------------------------------------------------- baselines (parallel)
_W: dict = {}


def _init_baseline(kind: str, sims: int, planner: dict | None, reseed: bool = False):
    from stsbot.train.common import low_priority
    low_priority()
    if kind == "mcts":
        from stsbot.agents import MctsAgent
        agent = MctsAgent(sims)
        _W["player"] = AgentBattle(ReseededAgent(agent) if reseed else agent)
    else:
        from stsbot.battle import HeuristicEvaluator, NetBattle
        _W["player"] = NetBattle(HeuristicEvaluator(), planner=planner)


def _baseline_chunk(args):
    scen, labels, prefix = args
    return play_scenarios(scen, _W["player"], labels, prefix)


def run_baseline(kind: str, testset: str, sims: int, workers: int, planner: dict | None,
                 reseed: bool = False) -> None:
    from concurrent.futures import ProcessPoolExecutor
    from stsbot.scenarios import load_test_set
    from stsbot.train.records import ParquetSink, write_batch_meta
    scen = load_test_set(testset)
    name = f"{kind}{sims}{'r' if reseed else ''}" if kind == "mcts" else kind
    batch = DATA / f"testset-{testset}-{name}"
    if batch.exists():
        raise SystemExit(f"{batch} exists; delete it to evaluate again")
    labels = {"batch": batch.name, "source": "baseline", "train_run": None, "checkpoint": None,
              "train_step": None, "train_hours": None, "policy": kind, "testset": testset,
              "temperature": 0.0, "beta": None, "alpha": 1.0}
    t0 = time.time()
    meta = {"batch": batch.name, "status": "running", "kind": "camp", "source": "baseline",
            "agent": {"name": kind, "sims": sims if kind == "mcts" else None, "reseed": reseed},
            "agent_version": name, "testset": testset, "games": len(scen), "ascension": 20,
            "created_at": now_utc(), "git_commit": git_commit(), "platform": sys.platform}
    write_batch_meta(batch, meta)
    chunks = [(scen[i:i + 8], labels, batch.name) for i in range(0, len(scen), 8)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_baseline, initargs=(kind, sims, planner, reseed)) as ex:
        for part in ex.map(_baseline_chunk, chunks):
            rows.extend(part)
            print(f"[{len(rows)}/{len(scen)}] won {sum(r['won'] for r in rows)}", flush=True)
    sink = ParquetSink(batch, "camp", "baseline", every_rows=10**9)
    for r in rows:
        sink.add(r)
    sink.flush()
    summary = summarize(rows)
    meta.update(status="done", finished_at=now_utc(), duration_s=time.time() - t0, summary=summary["all"])
    write_batch_meta(batch, meta)
    dump_json(batch / "progress.json", {"done": len(rows), "outcomes": {"won": summary["all"]["won"]},
                                        "updated_at": now_utc(), "final": True})
    from stsbot.scenarios import TESTSETS
    append_jsonl(TESTSETS / f"{testset}-baselines.jsonl", {"baseline": name, "batch": batch.name,
                                                          "summary": summary, "at": now_utc(),
                                                          "platform": sys.platform})
    print(f"{name} on {testset}: {summary['all']}")


# ---------------------------------------------------------------------------------- checkpoints
def evaluate_checkpoint(run: Run, latest: dict, testset: str, device: str, planner: dict | None,
                        concurrent: int = 16, extra: bool = False, deep: dict | None = None,
                        variant: str | None = None, utility: dict | None = None,
                        planner_changes: dict | None = None) -> dict:
    """extra: testset is not the run's main test set; its batch and results file carry its name.
    deep: play with the deeper search, as the variant `variant` (its own batch and results file).
    utility: Utility settings that differ from the defaults, also as the variant `variant`.
    planner_changes: planner settings that differ from the run's, also as the variant `variant`."""
    from stsbot.battle import HeuristicEvaluator, NetBattle, NetEvaluator, LAYOUT, deep_settings
    from stsbot.nn.battle_net import Utility, load_checkpoint
    from stsbot.scenarios import load_test_set
    from stsbot.train.records import ParquetSink, write_batch_meta

    step = latest["step"]
    label = checkpoint_label(step)
    beta = float(latest.get("beta", 0.0))
    settings = deep_settings(deep)
    util = Utility(**(utility or {}))
    if beta >= 1.0:
        ev = HeuristicEvaluator(utility=util)
    else:
        net, _ = load_checkpoint(latest["path"], LAYOUT, device)
        ev = NetEvaluator(net, device, beta=beta, utility=util)
    # Fights played at once. Each holds a planner of up to 8000 states, so 32 of them took 2.5 GB
    # of RAM during every evaluation of camp2 (with the deeper search a second planner as well).
    planner = {**(planner or {}), **(planner_changes or {})}
    battles = [NetBattle(ev, planner=planner, temperature=0.0, seed=step + i, deep=settings)
               for i in range(concurrent)]
    scen = load_test_set(testset)
    batch = run.eval_batch(step, testset if extra else None, variant)
    policy = "heuristic" if beta >= 1 else variant or "net"
    labels = {"batch": batch.name, "source": "eval", "train_run": run.name, "checkpoint": label,
              "train_step": step, "train_hours": latest.get("hours"), "policy": policy,
              "testset": testset, "temperature": 0.0, "beta": beta, "alpha": 1.0}
    meta = {"batch": batch.name, "status": "running", "kind": "camp", "source": "eval",
            "agent": {"name": "net", **({"deep": settings} if settings else {}),
                      **({"utility": utility} if utility else {}),
                      **({"planner": planner_changes} if planner_changes else {})}, "agent_version": label,
            "train_run": run.name, "checkpoint": label,
            "train_step": step, "train_hours": latest.get("hours"), "samples": latest.get("samples"),
            "testset": testset, "games": len(scen), "ascension": 20, "created_at": now_utc(),
            "git_commit": git_commit()}
    if variant:
        meta["variant"] = variant
    write_batch_meta(batch, meta)
    t0 = time.time()

    def progress(rows):
        # The dashboard's status bar shows it while the set plays.
        if len(rows) % 16 == 0:
            dump_json(batch / "progress.json", {"done": len(rows), "total": len(scen),
                                                "outcomes": {"won": sum(r["won"] for r in rows)},
                                                "updated_at": now_utc(), "final": False})

    rows = play_scenarios_batched(scen, battles, ev, labels, batch.name, on_row=progress)
    sink = ParquetSink(batch, "camp", "eval", every_rows=10**9)
    for r in rows:
        sink.add(r)
    sink.flush()
    summary = summarize(rows)
    meta.update(status="done", finished_at=now_utc(), duration_s=time.time() - t0, summary=summary["all"])
    write_batch_meta(batch, meta)
    dump_json(batch / "progress.json", {"done": len(rows), "total": len(scen), "outcomes": {"won": summary["all"]["won"]},
                                        "updated_at": now_utc(), "final": True})
    line = {"step": step, "checkpoint": label, "hours": latest.get("hours"), "samples": latest.get("samples"),
            "beta": beta, "testset": testset, "batch": batch.name, "cells": summary,
            "evaluated_at": now_utc(), "duration_s": time.time() - t0}
    if variant:
        line.update(variant=variant, settings={**(settings or {}), **({"utility": utility} if utility else {}),
                                               **({"planner": planner_changes} if planner_changes else {})})
    append_jsonl(run.evals_file(testset if extra else None, variant=bool(variant)), line)
    a = summary["all"]
    print(f"{label}{f' on {testset}' if extra else ''}{f' ({variant})' if variant else ''}: "
          f"won {a['won']}/{a['n']} ({a['win_rate']:.1%}), {time.time() - t0:.0f} s", flush=True)
    return line


def evaluate_once(run: Run, step: int | None, sets: list[str], main_set: str, device: str, cfg: dict,
                  deep: dict | None, variant: str | None, utility: dict | None = None,
                  planner_changes: dict | None = None) -> None:
    """One checkpoint (the newest when step is None) on each test set it has not played yet,
    plainly or as a variant."""
    latest = run.latest() if step is None else run.checkpoint(step)
    if latest is None:
        raise SystemExit(f"no checkpoint {'yet' if step is None else step} in {run.dir}")
    ec = cfg.get("evaluate", {})
    for t in sets:
        extra = t != main_set
        lines = read_jsonl(run.evals_file(None if not extra else t, variant=bool(variant)))
        if any(x["step"] == latest["step"] and (not variant or (x.get("testset"), x.get("variant")) == (t, variant))
               for x in lines):
            print(f"{checkpoint_label(latest['step'])} already played {t}{f' as {variant}' if variant else ''}")
            continue
        evaluate_checkpoint(run, latest, t, device, cfg.get("planner"), ec.get("concurrent", 16), extra=extra,
                            deep=deep, variant=variant, utility=utility, planner_changes=planner_changes)


def utility_settings(pairs: list[str]) -> dict | None:
    """--utility KEY=VALUE pairs (values as JSON: true, 0.5) -> Utility settings, None for none."""
    from dataclasses import fields
    from stsbot.nn.battle_net import Utility
    known = {f.name for f in fields(Utility)}
    out = {}
    for kv in pairs:
        k, _, v = kv.partition("=")
        if k not in known:
            raise ValueError(f"unknown utility setting {k!r} (known: {', '.join(sorted(known))})")
        out[k] = json.loads(v)
    return out or None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--once", action="store_true", help="evaluate the newest checkpoint and exit")
    ap.add_argument("--baseline", choices=["mcts", "heuristic"])
    ap.add_argument("--sims", type=int, default=500)
    ap.add_argument("--reseed", action="store_true",
                    help="MCTS baseline: search a copy with an rng from what the player sees (baseline mcts<sims>r)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--testset", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--every-minutes", type=float, default=None)
    ap.add_argument("--rounds", action="store_true",
                    help="play the battle checkpoint of each evaluation round (stsbot.train.rounds), not on a clock")
    ap.add_argument("--step", type=int, default=None, help="play this checkpoint once (default: the newest)")
    ap.add_argument("--deep", default=None, metavar="JSON",
                    help='play with the deeper search, these settings ("{}": the defaults), as a variant')
    ap.add_argument("--utility", action="append", default=[], metavar="KEY=VALUE",
                    help="play with this Utility setting (e.g. potions_if_won=true), as the variant --variant")
    ap.add_argument("--planner", default=None, metavar="JSON",
                    help='play with these planner settings changed from the run\'s (e.g. \'{"chance_mode": 1}\'), '
                         'as the variant --variant')
    ap.add_argument("--variant", default=None, help="the variant's name (default with --deep: deep)")
    args = ap.parse_args(argv)

    if args.baseline:
        run_baseline(args.baseline, args.testset or "camp-v1", args.sims, args.workers, None, args.reseed)
        return
    if not args.run:
        ap.error("--run or --baseline is needed")
    if args.variant and args.deep is None and not args.utility and args.planner is None:
        ap.error("--variant names a variant: give --deep, --utility or --planner too")
    if (args.utility or args.planner is not None) and not args.variant:
        ap.error("--utility and --planner play a variant: name it with --variant")
    deep = None if args.deep is None else json.loads(args.deep)
    utility = utility_settings(args.utility)
    planner_changes = None if args.planner is None else json.loads(args.planner)
    if planner_changes is not None:
        from stsbot.battle import planner_config
        planner_config(**planner_changes)   # unknown settings fail here, not after the first fights
    variant = args.variant or ("deep" if deep is not None else None)
    if variant is not None and not variant.replace("-", "").replace("_", "").isalnum():
        ap.error("--variant: letters, digits, - and _ only")
    import torch
    torch.set_num_threads(2)
    from stsbot.train.common import camp_device, low_priority
    low_priority()
    run = Run(args.run)
    cfg = run.config
    ec = cfg.get("evaluate", {})
    main_set = ec.get("testset", "camp-v1")
    # The main test set first, then the extra ones; --testset plays only that one.
    sets = [args.testset] if args.testset else [main_set] + extra_testsets(cfg)
    device = camp_device(args.device or cfg.get("device", "cpu"))
    if device == "cuda":
        # A hard cap per process: going over raises an error we can see, instead of the card
        # spilling into RAM and every process crawling.
        torch.cuda.set_per_process_memory_fraction(cfg.get("gpu_fraction", 0.07))
    if args.step is not None or variant is not None:
        evaluate_once(run, args.step, sets, main_set, device, cfg, deep, variant, utility, planner_changes)
        return
    every = 60 * (args.every_minutes if args.every_minutes is not None else ec.get("every_minutes", 30))
    done = {t: {x["step"] for x in read_jsonl(run.evals_file(None if t == main_set else t))} for t in sets}
    if args.rounds:
        from stsbot.train.rounds import newest_round
        handled = None
        while not run.stop_requested():
            rd = newest_round(run)
            if rd and rd["round"] != handled and rd.get("battle"):
                latest = rd["battle"]
                for t in sets:
                    if latest["step"] not in done[t]:
                        evaluate_checkpoint(run, latest, t, device, cfg.get("planner"), ec.get("concurrent", 16),
                                            extra=t != main_set)
                        done[t].add(latest["step"])
                handled = rd["round"]
            time.sleep(10)
        return
    last = 0.0
    while True:
        latest = run.latest()
        if args.once and latest and all(latest["step"] in done[t] for t in sets):
            print(f"{checkpoint_label(latest['step'])} is already evaluated")
            return
        if latest and latest["step"] not in done[sets[0]] and (args.once or time.time() - last >= every):
            for t in sets:
                if latest["step"] not in done[t]:
                    evaluate_checkpoint(run, latest, t, device, cfg.get("planner"), ec.get("concurrent", 16),
                                        extra=t != main_set)
                    done[t].add(latest["step"])
            last = time.time()
            if args.once:
                return
        if args.once and latest is None:
            raise SystemExit("no checkpoint yet")
        if run.stop_requested():
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
