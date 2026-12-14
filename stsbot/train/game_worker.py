"""Game worker of the joint training (PLAN.md 14.2): full A20 games with the newest checkpoints.

    .venv\\Scripts\\python.exe -m stsbot.train.game_worker --run joint1 --worker 0

Started by stsbot.train.games. The strategic network (runs/<run>/strategic/checkpoints) makes the
decisions outside battle, with exploration, and the engine's heuristic makes the share beta of them
that the strategic checkpoint carries (1 before the first one). The battle network of the same run
(runs/<run>/checkpoints, the battle trainer's) plays the fights. Both are picked up within a minute
of a new checkpoint.

Every finished game gives: strategic samples with TD(lambda) targets (runs/<run>/strategic/samples),
the battle samples of its fights (runs/<run>/samples, for the battle trainer, as a camp worker's),
and its runs/rooms/battles rows (data/runs/<run>-games/; every tables_every-th game it starts, full
or from the bank, also records its decisions and offers), labelled with both checkpoints.

With games.bank.share above 0 the worker keeps a state bank (stsbot.strategy.bank, PLAN.md 6.2):
snapshots of its games at phase points, and that share of its games starts from one of them, on an
honest copy with a new seed. Those games go to data/runs/<run>-games-bank/ (seed_set "bank-<phase>").
Every sample carries where its game started ("start": 0 from Neow, else the phase point's number)
and its lineage ("group": the full game a bank game descends from), and the heartbeat counts the
games of each start apart ("by_start"), so the full games stay comparable with a run without bank.

The enemy strength alpha of a game (PLAN.md 6.3, games.alpha) is the one the newest strategic
checkpoint carries (games.alpha.start before the first), or 1 for the share anchor_share of the
games (bank_anchor_share of those from the bank, when given), or with spread a draw just below it
(game_common.game_alpha). The heartbeat counts the full games per alpha ("by_alpha", a game of the
spread at the checkpoint's alpha), from which the strategic trainer raises alpha.

With games.branch.share above 0 the worker branches that share of the card rewards of acts 1-2 of
its ordinary games (stsbot.strategy.branch, PLAN.md 6.2): honest copies with one new seed play the
chosen option and an alternative to the end of the run. Branch games start before any new game,
never branch themselves and keep no bank snapshots. They carry their parent's start, lineage and
alpha, their samples are marked "branch" (1: the chosen option's side, 2: an alternative's), their
rows go to data/runs/<run>-games-branch/ and the finished pairs to runs/<run>/strategic/pairs. The
heartbeat counts branch games and pairs apart ("branch"); by_start and by_alpha keep the ordinary
games only.
"""
from __future__ import annotations

import argparse
import os
import random
import time

from stsbot.train.common import Run, camp_device, checkpoint_label, dump_json, low_priority, now_utc, read_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--worker", type=int, required=True)
    ap.add_argument("--device", default=None, help="network device (default: the run's setting)")
    ap.add_argument("--games", type=int, default=0, help="stop after this many games (tests)")
    args = ap.parse_args(argv)

    low_priority()
    import torch
    torch.set_num_threads(1)
    from stsbot.battle import fill_td
    from stsbot.nn.strategic_net import Reward, StrategicEvaluator
    from stsbot.strategy.bank import START_INDEX
    from stsbot.strategy.runner import BattleEvaluator, run_games
    from stsbot.train.game_common import (NpzShards, StrategicRun, TableSink, alpha_key, alpha_settings,
                                          battle_checkpoint, elite_bonus_settings, game_alpha, game_config,
                                          game_elite_bonus, game_settings, hint_model, load_battle,
                                          load_strategic, make_bank, make_brancher, make_slots)
    from stsbot.train.selfplay import Shards

    run = Run(args.run)
    sr = StrategicRun(run)
    cfg = run.config
    gs = game_settings(cfg)
    ac = alpha_settings(gs)
    ec = elite_bonus_settings(gs)
    device = camp_device(args.device or cfg.get("device", "cpu"))
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(cfg.get("gpu_fraction", 0.07))
    tag = f"g{args.worker:02d}"
    rng = random.Random((cfg.get("seed", 0) * 1000003 + args.worker * 7919 + int(time.time())) & 0xFFFFFFFF)

    battle_eval = BattleEvaluator(None, device)
    strat_eval = StrategicEvaluator(None, device)
    hint = hint_model(cfg, gs, device)
    reward = Reward(**gs["reward"]).vector()
    gcfg = game_config(gs, training=True)
    gcfg.heuristic_share = 1.0
    detail_tables = tuple(gcfg.tables) + ("decisions", "offers")  # every tables_every-th game's
    # A frozen battle network learns nothing from exploring in fights: then the fights play their best
    # (frozen_battle_temperature, 0 unless an experiment needs it otherwise).
    slots = make_slots(gs["concurrent"], gcfg, battle_eval, cfg, reward, rng.randrange(1 << 30),
                       record=bool(gs["record_battles"]) and gs["train_battle"],
                       battle_temperature=gs["battle_temperature"] if gs["train_battle"]
                       else gs.get("frozen_battle_temperature", 0.0))
    strat_shards = NpzShards(sr.samples, tag, gs["shard_samples"], gs["shard_seconds"])
    battle_shards = Shards(run, tag, cfg.get("shard_samples", 4096), cfg.get("shard_seconds", 120))
    tables = TableSink(sr.train_batch, tag, gs["games_per_file"], gs["file_seconds"])
    bank = make_bank(gs, random.Random(rng.getrandbits(64)))
    bank_share = float(gs["bank"]["share"])
    bank_tables = TableSink(sr.bank_batch, tag, gs["games_per_file"], gs["file_seconds"]) if bank else None
    brancher = make_brancher(gs, rng)

    prev = read_json(sr.workers / f"{tag}.json", {})
    if brancher is not None:
        pair_shards = NpzShards(sr.pairs, tag, 256, gs["shard_seconds"])
        branch_tables = TableSink(sr.branch_batch, tag, gs["games_per_file"], gs["file_seconds"])
        branch_samples = bool(gs["branch"]["td_samples"])
        before = prev.get("branch") or {}
        brancher.counts.update({k: before.get(k, 0) for k in brancher.counts})
        pair_shards.written = before.get("samples", 0)
    st = {"battle_step": -1, "battle_label": "heuristic", "step": -1, "label": "untrained", "beta": 1.0,
          "games": prev.get("games", 0), "hearts": prev.get("hearts", 0), "errors": prev.get("errors", 0),
          "floors": prev.get("floors", 0), "fights": prev.get("fights", 0), "fights_won": prev.get("fights_won", 0),
          "decisions": dict(prev.get("decisions", {})), "last_poll": 0.0, "last_beat": time.time(), "started": 0,
          # Per start ("full": from Neow, else the bank's phase point): games, floors, hearts, errors,
          # the floors they started on and how many ended in act 1, 2, 3 and 4.
          "by_start": {k: dict(v) for k, v in (prev.get("by_start") or {}).items()},
          # Full games per alpha (alpha_key): games, floors, hearts and how many ended in each act.
          "alpha": float(ac["start"]), "by_alpha": {k: dict(v) for k, v in (prev.get("by_alpha") or {}).items()},
          # Full games at alpha 1 with and without the elite bonus ("bonus", "plain"), as by_alpha's.
          "by_elite_bonus": {k: dict(v) for k, v in (prev.get("by_elite_bonus") or {}).items()},
          # The branch games' counts, as by_start's (the branchings' own are the brancher's).
          "branch_games": dict(((prev.get("branch") or {}).get("games_by") or {}))}
    strat_shards.written = prev.get("samples", 0)
    games0, t_start = st["games"], time.time()
    pairs0 = brancher.counts["pairs"] if brancher else 0

    def branch_beat() -> dict | None:
        if brancher is None:
            return None
        n = brancher.counts["pairs"]
        return {**brancher.stats(), "games_by": st["branch_games"], "samples": pair_shards.written,
                "pairs_per_hour": (n - pairs0) / max(1e-6, time.time() - t_start) * 3600}

    def heartbeat():
        dump_json(sr.workers / f"{tag}.json", {
            "worker": args.worker, "pid": os.getpid(), "device": device, "checkpoint": st["label"],
            "step": st["step"], "battle_checkpoint": st["battle_label"], "beta": st["beta"],
            "games": st["games"], "hearts": st["hearts"], "errors": st["errors"], "floors": st["floors"],
            "fights": st["fights"], "fights_won": st["fights_won"], "decisions": st["decisions"],
            "samples": strat_shards.written,
            "battle_samples": battle_shards.written, "concurrent": len(slots),
            "games_per_hour": (st["games"] - games0) / max(1e-6, time.time() - t_start) * 3600,
            "by_start": st["by_start"], "bank_share": bank_share, "bank": bank.stats() if bank else None,
            "alpha": st["alpha"], "by_alpha": st["by_alpha"], "by_elite_bonus": st["by_elite_bonus"],
            "branch": branch_beat(), "updated_at": now_utc()})

    def reload():
        st["last_poll"] = time.time()
        b = battle_checkpoint(run, cfg)
        if b and b["step"] != st["battle_step"]:
            try:
                battle_eval.net = None if float(b.get("beta", 0.0)) >= 1.0 else load_battle(b["path"], device)
                for s in slots:
                    s.battle.set_evaluator(s.fight_eval)
                st.update(battle_step=b["step"],
                          battle_label="frozen" if b.get("frozen") else checkpoint_label(b["step"]))
            except Exception as e:  # a checkpoint being replaced: next poll
                print(f"battle checkpoint not loaded: {e}", flush=True)
        s = sr.latest()
        if s and s["step"] != st["step"]:
            try:
                strat_eval.net = load_strategic(s["path"], device)
                gcfg.heuristic_share = float(s.get("beta", 0.0))
                st.update(step=s["step"], label=checkpoint_label(s["step"]), beta=gcfg.heuristic_share)
            except Exception as e:
                print(f"strategic checkpoint not loaded: {e}", flush=True)
        # An idle trainer (max_reuse) writes its checkpoint again with the same step, maybe with a new alpha.
        if s and s.get("alpha") is not None:
            st["alpha"] = float(s["alpha"])

    def on_round():
        if time.time() - st["last_poll"] > 30:
            reload()
        if time.time() - st["last_beat"] > 30:
            st["last_beat"] = time.time()
            heartbeat()

    def next_game():
        nxt = brancher.next_start() if brancher is not None else None
        if nxt is not None:  # branch games first: their branchings wait for every side
            start, br, parent = nxt
            info = {"batch": sr.branch_batch.name, "agent": "strategic",
                    "agent_version": f"{st['label']}+{st['battle_label']}", "source": "train", "seed_set": "branch",
                    "seed": start.seed, "ascension": gs["ascension"], "sims": 0, "train_run": run.name,
                    "checkpoint": st["label"], "train_step": st["step"], "train_hours": run.hours(),
                    "alpha": parent["alpha"]}
            return ((st["step"], st["battle_step"], parent["phase"], parent["group"], None, br, False), start.seed,
                    f"{run.name}:{tag}:p{br.pair}.{br.side}", info,
                    {"start": start, "alpha": parent["alpha"], "branch": br})
        if args.games and st["started"] >= args.games:
            return None
        st["started"] += 1
        n = st["games"] + st["started"]
        drawn = bank.draw() if bank is not None and rng.random() < bank_share else None
        if drawn is None:  # a full game from Neow, the first of its lineage
            phase, start, seed, lineage = "", None, rng.getrandbits(62), rng.getrandbits(31)
            batch, seed_set, run_id = sr.train_batch, "train", f"{run.name}:{tag}:{n}"
        else:
            phase, start, seed, lineage = drawn
            batch, seed_set, run_id = sr.bank_batch, f"bank-{phase}", f"{run.name}:{tag}:b{n}"
        alpha = game_alpha(ac, st["alpha"], drawn is not None, rng)
        counted = 1.0 if alpha >= 1.0 else st["alpha"]  # a game of the spread counts at the schedule's alpha
        info = {"batch": batch.name, "agent": "strategic", "agent_version": f"{st['label']}+{st['battle_label']}",
                "source": "train", "seed_set": seed_set, "seed": seed, "ascension": gs["ascension"], "sims": 0,
                "train_run": run.name, "checkpoint": st["label"], "train_step": st["step"],
                "train_hours": run.hours(), "alpha": alpha}
        bonus = game_elite_bonus(ec, rng)
        kw = {"start": start, "alpha": alpha, "elite_bonus": bonus}
        if st["started"] % max(1, gs["tables_every"]) == 0:
            kw["tables"] = detail_tables
        if bank is not None:
            kw["on_phase"] = lambda p, gc: bank.keep(p, gc, lineage)
        if brancher is not None:
            parent = {"phase": phase, "group": lineage, "start": START_INDEX[phase], "alpha": alpha}
            kw["on_branch"] = lambda gc, d: brancher.offer(gc, d, {**parent, "policy_step": st["step"]})
        return (st["step"], st["battle_step"], phase, lineage, counted, None, bonus > 0), seed, run_id, info, kw

    def on_done(key, res):
        step, battle_step, phase, lineage, alpha, br, bonus = key
        st["games"] += 1
        st["hearts"] += res.won
        st["errors"] += res.error is not None
        st["floors"] += res.floor
        st["fights"] += len(res.fights)
        st["fights_won"] += sum(f[1] for f in res.fights)
        for k, v in res.decisions.items():
            st["decisions"][k] = st["decisions"].get(k, 0) + v
        counts = st["by_start"] if br is None else st["branch_games"]
        src = counts.setdefault((phase or "full") if br is None else ("chosen", "alternative")[min(1, br.side)],
                                {"games": 0, "floors": 0, "hearts": 0, "errors": 0, "start_floors": 0,
                                 "acts": [0, 0, 0, 0]})
        src["games"] += 1
        src["floors"] += res.floor
        src["hearts"] += res.won
        src["errors"] += res.error is not None
        src["start_floors"] += res.start_floor
        src["acts"][min(4, max(1, res.act)) - 1] += 1
        if not phase and br is None:
            a = st["by_alpha"].setdefault(alpha_key(alpha), {"games": 0, "floors": 0, "hearts": 0,
                                                             "acts": [0, 0, 0, 0]})
            a["games"] += 1
            a["floors"] += res.floor
            a["hearts"] += res.won
            a["acts"][min(4, max(1, res.act)) - 1] += 1
            if float(ec["amount"]) > 0 and alpha >= 1.0:
                b = st["by_elite_bonus"].setdefault("bonus" if bonus else "plain",
                                                    {"games": 0, "floors": 0, "hearts": 0, "acts": [0, 0, 0, 0]})
                b["games"] += 1
                b["floors"] += res.floor
                b["hearts"] += res.won
                b["acts"][min(4, max(1, res.act)) - 1] += 1
        if res.error:
            print(f"game {res.seed} ({phase or 'full'}{'' if br is None else ', branch'}): {res.error}", flush=True)
        if br is None:
            strat_shards.add(res.samples, policy_step=step, start=START_INDEX[phase], group=lineage,
                             **({} if brancher is None else {"branch": 0}))
        else:
            pairs = brancher.done(br, res)
            if pairs is not None:
                pair_shards.add(pairs)
            if branch_samples:
                strat_shards.add(res.samples, policy_step=step, start=START_INDEX[phase], group=lineage,
                                 branch=1 if br.side == 0 else 2)
        if gs["train_battle"]:
            fill_td(res.battle_samples, battle_eval)
            for b in res.battle_samples:
                battle_shards.add(b, battle_step)
        (branch_tables if br is not None else bank_tables if phase else tables).add(res.rows)

    reload()
    for b, seed_set in ((sr.train_batch, "train"), (sr.bank_batch if bank else None, "bank"),
                        (sr.branch_batch if brancher else None, "branch")):
        if b is not None:
            dump_json(b / "meta.json", read_json(b / "meta.json") or {
                "batch": b.name, "status": "running", "kind": "games", "source": "train", "seed_set": seed_set,
                "agent": {"name": "strategic"}, "agent_version": run.name, "train_run": run.name,
                "ascension": gs["ascension"], "created_at": now_utc()})
    run_games(slots, strat_eval, battle_eval, next_game, on_done, stop=run.stop_requested, on_round=on_round,
              hint=hint)
    strat_shards.flush()
    battle_shards.flush()
    tables.flush()
    if bank_tables is not None:
        bank_tables.flush()
    if brancher is not None:
        pair_shards.flush()
        branch_tables.flush()
    heartbeat()


if __name__ == "__main__":
    main()
