"""Trainer of the battle camp: replay buffer in RAM, network on the GPU.

    .venv\\Scripts\\python.exe -m stsbot.train.trainer --run camp1

Started by stsbot.train.camp. Loads the workers' sample shards into a ring buffer, trains on
uniform minibatches, and every few minutes writes a checkpoint (runs/<run>/checkpoints/) that the
workers and the evaluator pick up. The learning curves go to logs/train/<run>.jsonl once a minute:
step, samples, hours since the start, every loss, throughput. Nothing in them is aggregated away,
so later charts can use any of it.

beta, the share of the hand-made heuristic in the workers' leaf values, falls from 1 to 0 as the
first beta_samples samples arrive (PLAN.md 6.4: the heuristic fades out during the first day).

With ema_decay the checkpoints carry an exponential moving average of the weights instead of the
latest ones: in camp2 the forecast level of consecutive checkpoints jumped by several points.
lr_steps lowers the learning rate in steps: [[step, lr], ...] (PLAN.md 14.2).

init_from starts a new run from another run's checkpoint (a warm start): its weights, a fresh
optimizer and an empty buffer, and no heuristic (beta 0 from the first checkpoint on).

With targets of their own the HP and potion heads learn those instead of the fights' results: the
TD(lambda) targets the workers wrote with the run's td_lambda (stsbot.battle.fill_td), or with
deep.target_weight the targets from the deeper search of the samples that have one (has_target; two
speeds, PLAN.md 5.1). A shard without them gives the fight's result. The validation losses stay on
the fights' results, so they compare with runs without such targets.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from stsbot.fileio import replace_file
from stsbot.train.common import REPO, Run, append_jsonl, camp_device, checkpoint_label, dump_json, now_utc, read_json

TARGETS = ("dead", "hp_frac", "potions_kept", "turns_left", "next_hp")


def with_targets(d: dict) -> dict:
    """A shard's samples with hp_target, potions_target and has_target: TD(lambda) shards have their
    own for every sample, search-target shards for the samples has_target marks, and the rest get
    the fight's result (has_target false)."""
    if "has_target" in d:
        return d
    n = len(d["dead"])
    if "hp_target" in d:  # TD(lambda): every sample has its own
        return {**d, "has_target": np.ones(n, np.bool_)}
    from stsbot.nn.battle_net import two_hot  # none: the fight's result
    return {**d, "hp_target": two_hot(d["dead"], d["hp_frac"]),
            "potions_target": np.clip(d["potions_kept"], 0, 1), "has_target": np.zeros(n, np.bool_)}


def batch_xy(b: dict, device, targets: bool = False) -> tuple[dict, dict]:
    """A minibatch of samples (numpy, cards trimmed) on the device: the network's inputs and the
    targets of stsbot.nn.battle_net.losses; with targets also the samples' own HP and potion targets."""
    import torch
    from stsbot.nn.battle_net import INPUT_KEYS
    x = {k: torch.from_numpy(np.ascontiguousarray(b[k])).to(device, non_blocking=True) for k in INPUT_KEYS}
    y = {"dead": torch.from_numpy(b["dead"]).to(device),
         "hp_frac": torch.from_numpy(b["hp_frac"].astype(np.float32)).to(device),
         "potions_kept": torch.from_numpy(b["potions_kept"]).to(device),
         "turns_left": torch.from_numpy(b["turns_left"].astype(np.float32)).to(device),
         "next_hp": torch.from_numpy(b["next_hp"].astype(np.float32)).to(device)}
    if targets:
        y["hp_target"] = torch.from_numpy(b["hp_target"].astype(np.float32)).to(device)
        y["potions_target"] = torch.from_numpy(b["potions_target"].astype(np.float32)).to(device)
        y["has_target"] = torch.from_numpy(b["has_target"]).to(device)
    return x, y


class Replay:
    """Ring buffer of samples. Floats are kept in float16 to halve the memory."""

    def __init__(self, capacity: int, layout: dict, targets: bool = False):
        L = layout
        c = capacity
        self.capacity = c
        self.size = 0
        self.pos = 0
        self.added = 0
        self.a = {
            "cards": np.zeros((c, L["max_cards"], L["card_fields"]), np.int16),
            "monster_ids": np.zeros((c, L["max_monsters"], L["monster_ids"]), np.int16),
            "monster_floats": np.zeros((c, L["max_monsters"], L["monster_floats"]), np.float16),
            "relics": np.zeros((c, L["max_relics"]), np.int16),
            "potions": np.zeros((c, L["max_potions"]), np.int16),
            "context": np.zeros((c, L["context_ids"]), np.int16),
            "player_floats": np.zeros((c, L["player_floats"]), np.float16),
            "dead": np.zeros(c, np.bool_),
            "hp_frac": np.zeros(c, np.float16),
            "potions_kept": np.zeros((c, L["max_potions"]), np.int8),
            "turns_left": np.zeros(c, np.float16),
            "next_hp": np.zeros(c, np.float16),
            "policy_step": np.zeros(c, np.int32),
        }
        if targets:  # TD(lambda) or from the deeper search; has_target: the sample has its own
            from stsbot.nn.battle_net import HP_BINS
            self.a["hp_target"] = np.zeros((c, 1 + HP_BINS), np.float16)
            self.a["potions_target"] = np.zeros((c, L["max_potions"]), np.float16)
            self.a["has_target"] = np.zeros(c, np.bool_)

    def add(self, d) -> int:
        n = len(d["dead"])
        if n == 0:
            return 0
        if "hp_target" in self.a:
            d = with_targets(d)
        idx = (self.pos + np.arange(n)) % self.capacity
        for k, arr in self.a.items():
            v = d[k] if k in d else 0
            if arr.dtype == np.float16:
                v = np.clip(np.asarray(v, np.float32), -60000, 60000)
            arr[idx] = v
        self.pos = int((self.pos + n) % self.capacity)
        self.size = min(self.capacity, self.size + n)
        self.added += n
        return n

    def sample(self, n: int, rng: np.random.Generator) -> dict:
        idx = rng.integers(0, self.size, n)
        return {k: arr[idx] for k, arr in self.a.items()}


def ingest(run: Run, replay: Replay, keep: bool, val: Replay | None = None, val_every: int = 0,
           counter: list | None = None) -> tuple[int, int]:
    """Load every finished shard; returns (samples, files). Every val_every-th shard goes to the
    validation buffer instead: whole shards, so its fights are never trained on. Shards from before
    encoder version 2 lose their relic copies (upgrade_samples)."""
    from stsbot.battle import LAYOUT
    from stsbot.nn.battle_net import upgrade_samples
    if not run.samples.exists():
        return 0, 0
    counter = counter if counter is not None else [0]
    n = files = 0
    for p in sorted(run.samples.glob("*.npz")):
        try:
            with np.load(p) as z:
                d = upgrade_samples({k: z[k] for k in z.files}, LAYOUT)
            counter[0] += 1
            if val is not None and val_every and counter[0] % val_every == 0:
                val.add(d)
            else:
                n += replay.add(d)
            files += 1
        except Exception as e:  # a damaged shard: set it aside rather than retry forever
            p.rename(p.with_suffix(".bad"))
            print(f"bad shard {p.name}: {e}", flush=True)
            continue
        if keep:
            done = run.samples / "done"
            done.mkdir(exist_ok=True)
            p.rename(done / p.name)
        else:
            p.unlink(missing_ok=True)
    return n, files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)

    import torch
    from stsbot.battle import LAYOUT
    from stsbot.nn.battle_net import (BattleNet, NetConfig, count_params, losses, lr_at, save_checkpoint, trim_cards,
                                      upgrade_optimizer_state, upgrade_state_dict)

    run = Run(args.run)
    cfg = run.config
    tc = cfg["trainer"]
    device = torch.device(camp_device(cfg.get("device", "cpu")))
    torch.manual_seed(cfg.get("seed", 0))
    rng = np.random.default_rng(cfg.get("seed", 0))
    net = BattleNet(LAYOUT, NetConfig(**cfg.get("net", {}))).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 1e-4))
    td = cfg.get("td_lambda") is not None and cfg["td_lambda"] < 1
    search = float((cfg.get("deep") or {}).get("target_weight") or 0.0) > 0
    replay = Replay(tc["capacity"], LAYOUT, targets=td or search)
    val = Replay(tc.get("val_capacity", 50_000), LAYOUT)
    val_every = tc.get("val_every", 50)
    shard_counter = [0]
    run.checkpoints.mkdir(parents=True, exist_ok=True)

    step = 0
    trained = 0          # samples drawn into minibatches
    ingested = 0
    state_path = run.dir / "trainer_state.pt"
    latest = run.latest()
    st = None
    if latest and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        # The encoder the state was trained with (states before encoder version 2 do not say it,
        # their checkpoints do); a version-1 state comes converted (stsbot.nn.battle_net).
        version = st.get("encoder_version") or torch.load(latest["path"], map_location="cpu",
                                                            weights_only=False)["layout"].get("version")
        net.load_state_dict(upgrade_state_dict(st["model"], version, LAYOUT))
        opt.load_state_dict(upgrade_optimizer_state(st["opt"], net, version, LAYOUT))
        if st.get("ema"):
            st["ema"] = upgrade_state_dict(st["ema"], version, LAYOUT)
        step, trained, ingested = st["step"], st["trained"], st["ingested"]
        print(f"resumed at step {step} ({ingested} samples ingested before)"
              + (f", converted from encoder version {version}" if version != LAYOUT["version"] else ""), flush=True)
    elif tc.get("init_from"):
        from dataclasses import asdict
        from pathlib import Path
        src = Path(tc["init_from"])
        src = src if src.is_absolute() else REPO / src
        ck = torch.load(src, map_location=device, weights_only=False)
        if ck["net_config"] != asdict(net.cfg):
            raise SystemExit(f"{src}: another network shape than this run's")
        version = ck["layout"].get("version")
        net.load_state_dict(upgrade_state_dict(ck["model"], version, LAYOUT))
        print(f"starting from {src} (step {ck.get('step')} of {ck.get('run')})"
              + (f", converted from encoder version {version}" if version != LAYOUT["version"] else ""), flush=True)
    ema_decay = tc.get("ema_decay") or 0.0
    ema = None
    if ema_decay:
        ema = BattleNet(LAYOUT, NetConfig(**cfg.get("net", {}))).to(device)
        ema.load_state_dict(st["ema"] if st and st.get("ema") else net.state_dict())
        ema.eval()
        ema.requires_grad_(False)

    def update_ema():
        # Short memory at first, so a new run's average does not drag its random start along.
        d = min(ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1.0 - d)
            for be, b in zip(ema.buffers(), net.buffers()):
                be.copy_(b)

    def lr_now() -> float:
        lr = tc["lr"]
        for s, v in tc.get("lr_steps") or []:
            if step >= s:
                lr = v
        return lr_at(step, lr, tc.get("warmup", 1000))

    def beta_now() -> float:
        if tc.get("init_from"):
            return 0.0
        return max(0.0, 1.0 - ingested / max(1, tc["beta_samples"]))

    def checkpoint():
        path = run.checkpoints / f"{checkpoint_label(step)}.pt"
        meta = {"run": run.name, "step": step, "samples": ingested, "trained": trained,
                "hours": run.hours(), "beta": beta_now(), "ema_decay": ema_decay, "created_at": now_utc().isoformat()}
        save_checkpoint(path, ema if ema is not None else net, meta)
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "trained": trained,
                    "ingested": ingested, "ema": ema.state_dict() if ema is not None else None,
                    "encoder_version": LAYOUT["version"]},
                   str(state_path) + ".tmp")
        replace_file(str(state_path) + ".tmp", state_path)
        info = {**meta, "path": str(path), "label": checkpoint_label(step)}
        append_jsonl(run.dir / "checkpoints.jsonl", info)
        dump_json(run.checkpoints / "latest.json", info)
        print(f"checkpoint {path.name}: {ingested} samples, beta {meta['beta']:.3f}", flush=True)

    vrng = np.random.default_rng(12345)

    def validate(buf: Replay, models: list, n: int = 8192) -> list[dict]:
        """Losses on held-out fights (never trained on), same estimator as the training losses;
        one dict per model, all on the same sample."""
        b = trim_cards(buf.sample(min(n, buf.size), vrng))
        sums: list[dict[str, float]] = [{} for _ in models]
        with torch.no_grad():
            for i in range(0, len(b["dead"]), 2048):
                sl = {k: v[i:i + 2048] for k, v in b.items()}
                x, y = batch_xy(sl, device)
                w = len(sl["dead"])
                for model, out_sums in zip(models, sums):
                    model.eval()
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        out = model(x)
                    for k, v in losses(out, y).items():
                        out_sums[k] = out_sums.get(k, 0.0) + float(v) * w
        tot = len(b["dead"])
        return [{k: v / tot for k, v in out_sums.items()} for out_sums in sums]

    if latest is None:
        checkpoint()  # step 0: an untrained network with beta = 1, so the workers start on the heuristic

    sums: dict[str, float] = {}
    nsum = 0
    t_log = t_ckpt = t_ingest = time.time()
    t0 = time.time()
    step0, trained0, ingested0 = step, trained, ingested
    print(f"trainer on {device}: {count_params(net):,} parameters, buffer {tc['capacity']:,}", flush=True)
    while not run.stop_requested():
        if time.time() - t_ingest > 2 or replay.size < tc["min_samples"]:
            n, _ = ingest(run, replay, tc.get("keep_samples", False), val, val_every, shard_counter)
            ingested += n
            t_ingest = time.time()
        if replay.size < tc["min_samples"] or trained > tc["max_reuse"] * max(1, ingested):
            time.sleep(0.5)
        else:
            x, y = batch_xy(trim_cards(replay.sample(tc["batch"], rng)), device, td or search)
            for g in opt.param_groups:
                g["lr"] = lr_now()
            net.train()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = net(x)
            L = losses(out, y)
            opt.zero_grad(set_to_none=True)
            L["total"].backward()
            gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), tc.get("clip", 1.0))
            opt.step()
            step += 1
            if ema is not None:
                update_ema()
            trained += tc["batch"]
            # Sum on the GPU; reading the numbers every step would wait for the GPU each time.
            for k, v in L.items():
                sums[k] = sums.get(k, 0.0) + v.detach()
            sums["grad_norm"] = sums.get("grad_norm", 0.0) + gnorm.detach()
            if search:
                sums["search_share"] = sums.get("search_share", 0.0) + y["has_target"].float().mean()
            nsum += 1

        now = time.time()
        if now - t_log >= tc.get("log_seconds", 60):
            dt = now - t_log
            workers = [read_json(p, {}) for p in run.workers.glob("*.json")] if run.workers.exists() else []
            fresh = [w for w in workers if w.get("updated_at")]
            line = {
                "t": now_utc().isoformat(), "hours": run.hours(), "step": step, "samples_ingested": ingested,
                "samples_trained": trained, "buffer": replay.size, "reuse": trained / max(1, ingested),
                "lr": lr_now(), "beta": beta_now(),
                "perf/steps_per_s": (step - step0) / dt, "perf/train_samples_per_s": (trained - trained0) / dt,
                "perf/new_samples_per_s": (ingested - ingested0) / dt,
                "selfplay/workers": len(fresh),
                "selfplay/fights_per_hour": sum(w.get("fights_per_hour", 0) for w in fresh),
                "selfplay/fights": sum(w.get("fights", 0) for w in fresh),
                "selfplay/errors": sum(w.get("errors", 0) for w in fresh),
            }
            if nsum:
                line.update({f"loss/{k}": float(v) / nsum for k, v in sums.items()})
            if val.size >= 1024:
                got = validate(val, [net] if ema is None else [net, ema])
                line.update({f"val/{k}": v for k, v in got[0].items()})
                if ema is not None:  # the averaged weights the workers play with
                    line.update({f"val_ema/{k}": v for k, v in got[1].items()})
                line["val/samples"] = val.size
            if device.type == "cuda":
                line["gpu/mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            append_jsonl(run.log, line)
            dump_json(run.dir / "status.json", {**line, "pid": os.getpid(),
                                                "last_checkpoint": (run.latest() or {}).get("label")})
            sums, nsum = {}, 0
            t_log, step0, trained0, ingested0 = now, step, trained, ingested
        if now - t_ckpt >= 60 * tc.get("ckpt_minutes", 10) and step > 0:
            checkpoint()
            t_ckpt = now
    if step > 0:
        checkpoint()
    print(f"trainer stopped at step {step} after {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()

