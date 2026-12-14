"""Self-play worker of the battle camp: plays random fights with the newest checkpoint.

    .venv\\Scripts\\python.exe -m stsbot.train.selfplay --run camp1 --worker 0

Started by stsbot.train.camp. Every fight goes to data/runs/<run>-train/camp/ (one row, with the
checkpoint and the hours since the run started) and its decision states go to runs/<run>/samples/
as training samples. The worker picks up a new checkpoint within a minute of the trainer writing it.
With the run's deep.share some kinds of fights are played with the deeper search (PLAN.md 5.1,
camp4); their rows have policy "deep". With deep.settings.turns below 1 only that share of their
turns gets it (two speeds) and only those turns give samples; with deep.target_weight the states
where their deep turns end learn the search's forecast too, and with deep.mid_turn_targets (on by
default) so do the decision states recorded earlier in those turns (stsbot.battle).
"""
from __future__ import annotations

import argparse
import os
import random
import time
import traceback

import numpy as np

from stsbot.fileio import replace_file
from stsbot.train.common import (Run, append_jsonl, camp_device, checkpoint_label, dump_json, low_priority, now_utc,
                                 read_json)


class Shards:
    """Collects samples and writes them as compressed .npz shards for the trainer."""

    def __init__(self, run: Run, tag: str, every_samples: int, every_s: float):
        self.run = run
        self.tag = tag
        self.every_samples = every_samples
        self.every_s = every_s
        self.parts: list[dict] = []
        self.count = 0
        self.seq = 0
        self.last = time.time()
        self.written = 0

    def add(self, samples: dict | None, policy_step: int):
        if samples is None:
            return
        samples = dict(samples)
        n = len(samples["dead"])
        samples["policy_step"] = np.full(n, policy_step, np.int32)
        self.parts.append(samples)
        self.count += n
        if self.count >= self.every_samples or time.time() - self.last >= self.every_s:
            self.flush()

    def flush(self):
        self.last = time.time()
        if not self.parts:
            return
        from stsbot.battle import stack_samples
        data = stack_samples(self.parts)
        self.run.samples.mkdir(parents=True, exist_ok=True)
        self.seq += 1
        name = f"{self.tag}-{int(time.time())}-{self.seq:06d}.npz"
        tmp = self.run.samples / f".{name}.tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **data)
        replace_file(tmp, self.run.samples / name)
        self.written += self.count
        self.parts, self.count = [], 0


def human_deck_shares(hdc: dict | None) -> dict[str, float]:
    """human_decks.share per kind of act-4 fight: one number for both, or one per kind
    ({"boss": 0.85, "elite": 0.5}; a kind left out gets none)."""
    share = (hdc or {}).get("share") or 0.0
    if not isinstance(share, dict):
        return {"elite": float(share), "boss": float(share)}
    unknown = set(share) - {"elite", "boss"}
    if unknown:
        raise ValueError(f"human_decks.share: no act-4 fights of kind {sorted(unknown)} (elite, boss)")
    return {k: float(share.get(k, 0.0)) for k in ("elite", "boss")}


def fight_kind(sc) -> str:
    """The kind of fight deep.share goes by: "<act>-<kind>", and "-human" for decks from human runs."""
    return f"{sc.act}-{sc.kind}" + ("-human" if (sc.id or "").startswith("human:") else "")


FIGHT_KINDS = {f"{a}-{k}" for a in (1, 2, 3, 4) for k in ("weak", "strong", "elite", "boss")} - {"4-weak", "4-strong"}
FIGHT_KINDS |= {"4-elite-human", "4-boss-human"}


def deep_shares(dc: dict | None) -> dict[str, float]:
    """deep.share: the part of fights of each kind ({"4-boss-human": 0.5}) played with the deeper search."""
    share = (dc or {}).get("share") or {}
    unknown = set(share) - FIGHT_KINDS
    if unknown:
        raise ValueError(f"deep.share: no fights of kind {sorted(unknown)} ({', '.join(sorted(FIGHT_KINDS))})")
    return {k: float(v) for k, v in share.items() if float(v) > 0}


class _Current:
    """The evaluator in force; play_many calls it, the reload swaps what is inside."""

    def __init__(self, ev):
        self.ev = ev

    def evaluate(self, x):
        return self.ev.evaluate(x)

    def forecast(self, x):
        return self.ev.forecast(x)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--worker", type=int, required=True)
    ap.add_argument("--device", default=None, help="network device (default: the run's setting)")
    args = ap.parse_args(argv)

    low_priority()
    import torch
    torch.set_num_threads(1)
    from stsbot.battle import HeuristicEvaluator, NetBattle, NetEvaluator, LAYOUT, deep_settings, fill_td, play_many
    from stsbot.nn.battle_net import load_checkpoint
    from stsbot.scenarios import random_scenario
    from stsbot.train.records import ParquetSink, camp_row, start_info

    run = Run(args.run)
    cfg = run.config
    device = camp_device(args.device or cfg.get("device", "cpu"))
    if device == "cuda":
        # A hard cap per process: going over raises an error we can see, instead of the card
        # spilling into RAM and every process crawling.
        torch.cuda.set_per_process_memory_fraction(cfg.get("gpu_fraction", 0.07))
    tag = f"w{args.worker:02d}"
    rng = random.Random((cfg.get("seed", 0) * 1000003 + args.worker * 7919 + int(time.time())) & 0xFFFFFFFF)
    temperature = cfg.get("temperature", 2.0)
    dc = cfg.get("deep") or {}
    # Several fights at once: their leaves go to the network in one call (play_many).
    battles = [NetBattle(HeuristicEvaluator(), planner=cfg.get("planner"), temperature=temperature,
                         seed=rng.randrange(2**31), record=True, decision_rate=cfg.get("decision_rate", 0.3),
                         samples_per_fight=cfg.get("samples_per_fight"), samples_share=cfg.get("samples_share"),
                         samples_max=cfg.get("samples_max"), search_targets=float(dc.get("target_weight") or 0.0),
                         mid_turn_targets=dc.get("mid_turn_targets", True), td_lambda=cfg.get("td_lambda"))
               for _ in range(cfg.get("concurrent_fights", 16))]
    current = _Current(HeuristicEvaluator())
    shards = Shards(run, tag, cfg.get("shard_samples", 4096), cfg.get("shard_seconds", 120))
    # Samples waiting for their TD(lambda) targets: the end-of-turn states of 16 fights go to the
    # network in one call (stsbot.battle.fill_td).
    td_wait: list = []
    # Few, larger files: the dashboard lists and reads every file of a batch on each refresh.
    sink = ParquetSink(run.train_batch, "camp", tag, every_rows=cfg.get("fights_per_file", 2000),
                       every_s=cfg.get("file_seconds", 600))
    act_weights = cfg.get("act_weights")
    # Act-4 fights with decks from human runs (stsbot.human_decks): this share of them (one for both
    # kinds of fight, or one per kind) takes a record of the decks file's train part instead of a
    # random deck.
    hdc = cfg.get("human_decks") or {}
    shares = human_deck_shares(hdc)
    human = None
    if hdc.get("path") and any(v > 0 for v in shares.values()):
        from stsbot.human_decks import human_scenario, load
        recs = load(hdc["path"], "train")
        human = {k: [r for r in recs if r["kind"] == k] for k in ("elite", "boss")}

    # Deeper search in some kinds of fights, at most max_concurrent of them at once: each holds a
    # second planner, and in a Heart fight it costs several times the compute.
    deep_share = deep_shares(dc)
    deep = deep_settings(dc.get("settings") or {}) if deep_share else None
    deep_max = dc.get("max_concurrent") or len(battles)
    deep_now: set = set()

    # A restarted worker carries on from its last heartbeat: the counts keep adding up and the
    # fight ids in the files do not repeat.
    prev = read_json(run.workers / f"{tag}.json", {})
    st = {"step": -1, "beta": 1.0, "label": "heuristic", "fights": prev.get("fights", 0),
          "wins": prev.get("wins", 0), "errors": prev.get("errors", 0), "stalled": prev.get("stalled", 0),
          "deep": prev.get("deep_fights", 0), "search_targets": prev.get("search_targets", 0),
          "last_beat": time.time(), "last_poll": 0.0}
    shards.written = prev.get("samples", 0)
    fights0, t_start = st["fights"], time.time()

    def heartbeat():
        dump_json(run.workers / f"{tag}.json", {
            "worker": args.worker, "pid": os.getpid(), "device": device, "checkpoint": st["label"],
            "step": st["step"], "beta": st["beta"], "fights": st["fights"], "wins": st["wins"],
            "errors": st["errors"], "stalled": st["stalled"], "deep_fights": st["deep"],
            "search_targets": st["search_targets"],
            "samples": shards.written, "concurrent": len(battles),
            "fights_per_hour": (st["fights"] - fights0) / max(1e-6, time.time() - t_start) * 3600,
            "updated_at": now_utc()})

    def reload():
        st["last_poll"] = time.time()
        latest = run.latest()
        if not latest or latest["step"] == st["step"]:
            return
        try:
            beta = float(latest.get("beta", 0.0))
            if beta >= 1.0:
                ev = HeuristicEvaluator()
            else:
                net, _ = load_checkpoint(latest["path"], LAYOUT, device)
                ev = NetEvaluator(net, device, beta=beta)
        except Exception:  # a checkpoint being replaced; try again at the next poll
            traceback.print_exc()
            return
        current.ev = ev
        for b in battles:
            b.set_evaluator(ev)
        st.update(step=latest["step"], beta=beta, label=checkpoint_label(latest["step"]))

    def next_fight():
        if time.time() - st["last_poll"] > 20:
            reload()
        while True:
            sc = random_scenario(rng) if not act_weights else random_scenario(
                rng, act=rng.choices([1, 2, 3, 4], weights=act_weights)[0])
            if human and sc.act == 4 and human.get(sc.kind) and rng.random() < shares[sc.kind]:
                sc = human_scenario(rng, rng.choice(human[sc.kind]))
            try:
                gc, bc = sc.build()
            except Exception as e:
                on_error((sc, None), e)
                continue
            key = (sc, start_info(gc, bc))
            share = deep_share.get(fight_kind(sc), 0.0) if st["beta"] < 1 else 0.0
            if share and len(deep_now) < deep_max and rng.random() < share:
                deep_now.add(id(key))
                return key, bc, gc, deep
            return key, bc, gc, None

    def on_done(key, rec):
        sc, info = key
        is_deep = id(key) in deep_now
        deep_now.discard(id(key))
        st["fights"] += 1
        st["deep"] += is_deep
        st["wins"] += rec.won
        st["stalled"] += rec.stalled
        st["search_targets"] += rec.search_targets
        if rec.samples is not None and "_td" in rec.samples:
            td_wait.append((rec.samples, st["step"]))
            if len(td_wait) >= len(battles):
                fill_targets()
        else:
            shards.add(rec.samples, st["step"])
        files = sink.seq
        sink.add(camp_row(f"{run.name}:{tag}:{st['fights']}", sc, info, rec, {
            "batch": run.train_batch.name, "source": "train", "train_run": run.name, "checkpoint": st["label"],
            "train_step": st["step"], "train_hours": run.hours(),
            "policy": "heuristic" if st["beta"] >= 1 else "deep" if is_deep else "net", "testset": None,
            "temperature": temperature, "beta": st["beta"], "alpha": 1.0}))
        # Also after every new file: a restarted worker numbers its fights on from this count.
        if sink.seq != files or time.time() - st["last_beat"] > 30:
            st["last_beat"] = time.time()
            heartbeat()

    def fill_targets():
        fill_td([s for s, _ in td_wait], current)
        for s, step in td_wait:
            shards.add(s, step)
        td_wait.clear()

    def on_error(key, e):
        deep_now.discard(id(key))
        st["errors"] += 1
        append_jsonl(run.dir / "errors.jsonl", {"worker": args.worker, "scenario": key[0].to_json(),
                                               "error": f"{type(e).__name__}: {e}", "at": now_utc()})

    reload()
    play_many(battles, current, next_fight, on_done, on_error, stop=run.stop_requested)
    fill_targets()
    shards.flush()
    sink.flush()
    heartbeat()


if __name__ == "__main__":
    main()
