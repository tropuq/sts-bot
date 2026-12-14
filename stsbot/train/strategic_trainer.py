"""Trainer of the strategic network (PLAN.md 5.3, 14.2): replay buffer in RAM, network on the GPU.

    .venv\\Scripts\\python.exe -m stsbot.train.strategic_trainer --run joint1

Started by stsbot.train.games. Loads the game workers' sample shards (runs/<run>/strategic/samples)
into a ring buffer and trains on uniform minibatches: cross-entropy with the TD(lambda) target of
each state (a distribution over how the run ends). Every few minutes it writes a checkpoint with a
moving average of the weights (runs/<run>/strategic/checkpoints/) that the workers pick up. Each
sample is used about max_reuse times on average, at most. Whole games are held out to see whether
the network learns games instead of states: whole lineages (a full game and the state bank's games
from its snapshots, which share their first states with it; the samples' "group"), 1 in val_every,
or for shards without groups every val_every-th shard. The val/ losses are those of the full games
(as before the bank), val_bank/ those of the games from the bank.

The games/ numbers come from the game workers' heartbeats: games/games and games/games_per_hour
count every game, the floors and Hearts are of full games only (comparable with a run without the
bank), and games/bank/ has the games from the bank, also per phase point, with the bank's size.

With branches on (games.branch, stsbot.strategy.branch) the workers also write pairs: two options of
one card reward, each played on to the end of the run on an honest copy with one seed. A step then
also takes pair_batch pairs (while each pair has been used fewer than pair_max_reuse times on
average) and adds pair_weight times stsbot.nn.strategic_net.pair_loss: the difference of the two
options' values against the difference of their runs' rewards. Pairs are held out by lineage too.
The log has the branch games (games/branch/), the branchings and pairs per hour (branch/), how the
two ends of a pair go together (pairs/corr: one seed on both sides, pairs/corr_indep: seeds of their
own, with games.branch.independent; pairs/var_diff* the variance of the reward difference, what the
common seed is to lower), and on the held-out pairs how often the network's difference has the sign
of the runs' (val_pairs/acc; acc_play: the values the playing network gave), the loss and the
correlation. val/ and val_bank/ leave the branch games out, val_branch/ has them.

beta, the share of decisions the engine's heuristic still makes in the workers, falls from 1 to 0
as the first heuristic_samples samples arrive and goes out with every checkpoint (a run started
from another run's weights with init_from has none). So does alpha, the enemy strength of the
training games (PLAN.md 6.3, games.alpha; AlphaSchedule): with games.alpha.auto the trainer raises it
from the workers' counts of full games per alpha, and it stays across a resume.

The learning curves go to logs/train/<run>-strategic.jsonl once a minute.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from stsbot.fileio import replace_file
from stsbot.strategy.encode import pad_scalars
from stsbot.train.common import REPO, Run, append_jsonl, camp_device, checkpoint_label, dump_json, now_utc, read_json

INPUTS = ("cards", "relics", "potions", "ids", "scalars", "map", "floor")


def state_arrays(c: int, layout: dict, hint: int = 0, prefix: str = "") -> dict:
    """Room for c encoded states (the network's inputs), floats in float16."""
    L = layout
    a = {
        "cards": np.zeros((c, L["max_cards"], L["card_fields"]), np.int16),
        "relics": np.zeros((c, L["max_relics"], L["relic_fields"]), np.int16),
        "potions": np.zeros((c, L["max_potions"]), np.int16),
        "ids": np.zeros((c, L["n_ids"]), np.int16),
        "scalars": np.zeros((c, L["n_scalars"]), np.float16),
        "map": np.zeros((c, L["n_map"]), np.float16),
        "floor": np.zeros((c, 1), np.int16),
    }
    if hint:
        a["hint"] = np.zeros((c, hint), np.float16)
    return {prefix + k: v for k, v in a.items()}


class Replay:
    """Ring buffer of strategic samples; floats in float16."""

    COUNT = "target"  # the key whose length is the number of rows added

    def __init__(self, capacity: int, layout: dict, hint: int = 0):
        L = layout
        c = capacity
        self.capacity = c
        self.size = self.pos = self.added = 0
        self.a = {
            **state_arrays(c, L),
            "target": np.zeros((c, L["n_classes"]), np.float16),
            "won": np.zeros(c, np.bool_),
            "kind": np.zeros(c, np.int8),
            "policy_step": np.zeros(c, np.int32),
            "start": np.zeros(c, np.int8),     # where the game started: 0 Neow, else the bank's phase point
            "branch": np.zeros(c, np.int8),    # 0: an ordinary game, 1: a branch's chosen side, 2: an alternative
        }
        if hint:
            self.a["hint"] = np.zeros((c, hint), np.float16)

    def add(self, d) -> int:
        n = len(d[self.COUNT])
        if n == 0:
            return 0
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

    def sample(self, n: int, rng: np.random.Generator, among: np.ndarray | None = None) -> dict:
        """n samples drawn uniformly, from among these indices when given."""
        idx = rng.integers(0, self.size, n) if among is None else among[rng.integers(0, len(among), n)]
        return {k: arr[idx] for k, arr in self.a.items()}


class PairReplay(Replay):
    """Ring buffer of the branches' pairs (stsbot.strategy.branch): the two states after the decision
    (a_*: the chosen option's, b_*: an alternative's), the classes their runs ended in (ra, rb), the
    values the playing network gave the two (va, vb), whether both had one seed (crn) and a few facts
    for the log. The state before the decision stays in the shards."""

    COUNT = "ra"
    INFO = {"ra": np.int16, "rb": np.int16, "va": np.float32, "vb": np.float32, "crn": np.int8, "act": np.int8,
            "start": np.int8, "card_a": np.int16, "card_b": np.int16, "rank_b": np.int8}

    def __init__(self, capacity: int, layout: dict, hint: int = 0):
        self.capacity = capacity
        self.size = self.pos = self.added = 0
        self.a = {**state_arrays(capacity, layout, hint, "a_"), **state_arrays(capacity, layout, hint, "b_"),
                  **{k: np.zeros(capacity, t) for k, t in self.INFO.items()}}


def ingest(directory, replay: Replay, val: Replay, val_every: int, counter: list, keep: bool) -> int:
    """Load every finished shard into the buffer; the samples of 1 lineage in val_every (whole shards
    without lineages, every val_every-th) go to the validation buffer instead."""
    if not directory.exists():
        return 0
    n = 0
    for p in sorted(directory.glob("*.npz")):
        try:
            with np.load(p) as z:
                d = {k: z[k] for k in z.files}
            d["scalars"] = pad_scalars(d["scalars"])   # shards from before the last added scalar
            counter[0] += 1
            if val_every and "group" in d:
                held = d["group"] % val_every == 0
                val.add({k: v[held] for k, v in d.items()})
                n += replay.add({k: v[~held] for k, v in d.items()})
            elif val_every and counter[0] % val_every == 0:
                val.add(d)
            else:
                n += replay.add(d)
        except Exception as e:  # a damaged shard: set it aside
            p.rename(p.with_suffix(".bad"))
            print(f"bad shard {p.name}: {e}", flush=True)
            continue
        if keep:
            (directory / "done").mkdir(exist_ok=True)
            p.rename(directory / "done" / p.name)
        else:
            p.unlink(missing_ok=True)
    return n


def ingest_pairs(directory, pairs: PairReplay, val: PairReplay, val_every: int, keep: bool) -> tuple[int, int]:
    """Load every finished pair shard; the pairs of 1 lineage in val_every go to val. -> (pairs for
    training, pairs held out)."""
    if not directory.exists():
        return 0, 0
    n = h = 0
    for p in sorted(directory.glob("*.npz")):
        try:
            with np.load(p) as z:
                d = {k: z[k] for k in z.files}
            held = d["group"] % val_every == 0 if val_every else np.zeros(len(d["ra"]), bool)
            h += val.add({k: v[held] for k, v in d.items()})
            n += pairs.add({k: v[~held] for k, v in d.items()})
        except Exception as e:  # a damaged shard: set it aside
            p.rename(p.with_suffix(".bad"))
            print(f"bad pair shard {p.name}: {e}", flush=True)
            continue
        if keep:
            (directory / "done").mkdir(exist_ok=True)
            p.rename(directory / "done" / p.name)
        else:
            p.unlink(missing_ok=True)
    return n, h


def pair_scores(va: np.ndarray, vb: np.ndarray, ra: np.ndarray, rb: np.ndarray, scale: float) -> dict:
    """How well value differences va - vb match the runs' reward differences ra - rb: acc, the share
    of pairs with a winner whose sign they get right, mse, the pair loss, and corr, their correlation."""
    dv, dr = va - vb, ra - rb
    out = {"n": len(dv), "mse": float(np.mean(((dv - dr) / scale) ** 2)) if len(dv) else 0.0}
    decided = dr != 0
    if decided.any():
        out["acc"] = float(np.mean(np.sign(dv[decided]) == np.sign(dr[decided])))
    if len(dv) > 2 and dv.std() > 0 and dr.std() > 0:
        out["corr"] = float(np.corrcoef(dv, dr)[0, 1])
    return out


def pair_outcomes(pairs: PairReplay, reward: np.ndarray) -> dict:
    """How the two ends of the pairs in the buffer go together: per kind of seeds (one for both sides,
    "_indep": seeds of their own) their correlation and the variance of the reward difference and of
    one side; the mean difference (chosen side minus alternative) in floors and the share of ties."""
    n = pairs.size
    if n == 0:
        return {}
    ra = reward[pairs.a["ra"][:n].astype(np.int64)].astype(np.float64)
    rb = reward[pairs.a["rb"][:n].astype(np.int64)].astype(np.float64)
    crn = pairs.a["crn"][:n] > 0
    out = {"pairs/mean_diff_floors": float(np.mean(ra - rb) / (reward[1] - reward[0])),
           "pairs/ties": float(np.mean(ra == rb))}
    for name, m in (("", crn), ("_indep", ~crn)):
        if m.sum() < 20:
            continue
        a, b = ra[m], rb[m]
        out[f"pairs/n{name}"] = int(m.sum())
        out[f"pairs/var_diff{name}"] = float(np.var(a - b))
        out[f"pairs/var_side{name}"] = float((np.var(a) + np.var(b)) / 2)
        if a.std() > 0 and b.std() > 0:
            out[f"pairs/corr{name}"] = float(np.corrcoef(a, b)[0, 1])
    return out


def tensors(b: dict, device, hint: bool, pb: dict | None = None, pad: int = 1, shapes: set | None = None) -> tuple:
    """(network inputs, targets, results) of a batch of samples on the device; with pairs pb, the
    inputs go on with the pairs' a sides and then their b sides (one pass for all). The card and relic
    tokens are cut to the batch's longest list rounded up to a multiple of pad (games.trainer.pad_tokens:
    few shapes for the GPU allocator); shapes, when given, collects the inputs' shapes."""
    import torch
    from stsbot.nn.strategic_net import trim
    if pb is not None:
        b = {**b, **{k: np.concatenate([b[k], pb["a_" + k], pb["b_" + k]]) for k in INPUTS + (("hint",) if hint else ())}}
    b = trim(b, pad)
    if shapes is not None:
        shapes.add((len(b["cards"]), b["cards"].shape[1], b["relics"].shape[1]))
    x = {k: torch.from_numpy(np.ascontiguousarray(b[k])).to(device) for k in INPUTS}
    if hint:
        x["hint"] = torch.from_numpy(np.ascontiguousarray(b["hint"])).to(device)
    return x, torch.from_numpy(b["target"].astype(np.float32)).to(device), torch.from_numpy(b["won"]).to(device)


def step_losses(model, b: dict, device, hint: bool, pb: dict | None = None, reward=None, weight: float = 1.0,
                scale: float = 0.1, pad: int = 1, shapes: set | None = None) -> dict:
    """The losses of one training step on samples b: the TD(lambda) cross-entropy and, with pairs pb,
    the pair loss (stsbot.nn.strategic_net.pair_loss with the reward vector reward, a tensor) in
    "pair" and weight times it in "total". Without pairs, exactly the step from before the branches.
    pad and shapes: as in tensors."""
    import torch
    from stsbot.nn.strategic_net import losses, pair_loss
    x, y, won = tensors(b, device, hint, pb, pad, shapes)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(x)
    if pb is None:
        return losses(out, y, won)
    n, m = len(y), len(pb["ra"])
    L = losses(out[:n], y, won)
    ends = [torch.from_numpy(pb[k].astype(np.int64)).to(device) for k in ("ra", "rb")]
    L["pair"], _ = pair_loss(out[n:n + m], out[n + m:], ends[0], ends[1], reward, scale)
    L["total"] = L["total"] + weight * L["pair"]
    return L


def _no_games() -> dict:
    return {"games": 0, "floors": 0, "hearts": 0, "start_floors": 0, "acts": [0, 0, 0, 0]}


def _add_games(total: dict, c: dict):
    for k in ("games", "floors", "hearts", "start_floors"):
        total[k] += c.get(k, 0)
    for i, v in enumerate((c.get("acts") or [])[:4]):
        total["acts"][i] += v


def games_by_start(workers: list) -> dict:
    """The game workers' counts per start ("full": from Neow, else the bank's phase point), summed;
    a worker from before the bank played only full games."""
    by = {}
    for w in workers:
        parts = w.get("by_start") or {"full": {k: w.get(k, 0) for k in ("games", "floors", "hearts")}}
        for src, c in parts.items():
            _add_games(by.setdefault(src, _no_games()), c)
    return by


def _games_since(now: dict, before: dict | None) -> dict:
    out = _no_games()
    _add_games(out, now)
    if before:
        for k in ("games", "floors", "hearts", "start_floors"):
            out[k] -= before[k]
        out["acts"] = [a - b for a, b in zip(out["acts"], before["acts"])]
    return out


class AlphaSchedule:
    """The enemy strength alpha of the training games (PLAN.md 6.3, games.alpha). It goes out with
    every checkpoint. With auto it rises by step once the full games at the current alpha got to act
    pass_act in pass_share of the last min_games of them or more (the workers' counts per alpha)."""

    def __init__(self, ac: dict, alpha: float):
        self.ac = ac
        self.alpha = alpha
        self.seen: list = []    # (games, got to act pass_act) at the current alpha, at each update

    def update(self, workers: list) -> dict:
        """-> the log line's alpha fields; raises alpha when it is time."""
        from stsbot.train.game_common import alpha_key
        c = _no_games()
        for w in workers:
            _add_games(c, (w.get("by_alpha") or {}).get(alpha_key(self.alpha), {}))
        act = int(self.ac["pass_act"])
        games, passed = c["games"], sum(c["acts"][act - 1:])
        out = {"alpha": self.alpha, "alpha/games": games}
        m = max(1, int(self.ac["min_games"]))
        base = next(((g, p) for g, p in reversed(self.seen) if games - g >= m), (0, 0) if games >= m else None)
        self.seen = self.seen[-10_000:] + [(games, passed)]
        if base is None:
            return out
        share = (passed - base[1]) / (games - base[0])
        out[f"alpha/act{act}_share"] = share
        if self.ac["auto"] and self.alpha < 1.0 and share >= self.ac["pass_share"]:
            self.alpha = min(1.0, round(self.alpha + float(self.ac["step"]), 6))
            self.seen = []
            out["alpha/raised_to"] = self.alpha
            print(f"alpha raised to {self.alpha:.3f}: {share:.1%} of {games - base[0]} full games got to act {act}",
                  flush=True)
        return out


def _recent_line(prefix: str, c: dict) -> dict:
    """The games since the last log line: how many, their mean end floor and the shares that got to
    acts 2, 3 and 4."""
    n = c["games"]
    if n <= 0:
        return {}
    out = {f"{prefix}recent_games": n, f"{prefix}recent_mean_floor": c["floors"] / n}
    if sum(c["acts"]) == n:  # workers from before the bank count no acts
        for a in (2, 3, 4):
            out[f"{prefix}recent_act{a}"] = sum(c["acts"][a - 1:]) / n
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    import torch
    from stsbot.nn.battle_net import lr_at
    from stsbot.nn.strategic_net import (NetConfig, Reward, StrategicNet, count_params, losses, save_checkpoint, trim,
                                         upgrade_optimizer, upgrade_state, widen_hint)
    from stsbot.strategy.encode import LAYOUT
    from stsbot.train.game_common import StrategicRun, alpha_settings, game_settings, net_config

    run = Run(args.run)
    sr = StrategicRun(run)
    cfg = run.config
    gs = game_settings(cfg)
    tc = gs["trainer"]
    ac = alpha_settings(gs)
    device = torch.device(camp_device(args.device or cfg.get("device", "cpu")))
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 4)))
    elif device.type == "cuda" and tc.get("gpu_fraction"):
        # Off by default: freeing the cache at the cap grows the process on Windows (see
        # games.trainer in game_common).
        torch.cuda.set_per_process_memory_fraction(tc["gpu_fraction"])
    torch.manual_seed(cfg.get("seed", 0))
    rng = np.random.default_rng(cfg.get("seed", 0) + 1)
    ncfg = NetConfig(**net_config(gs))
    net = StrategicNet(LAYOUT, ncfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 1e-4))
    replay = Replay(tc["capacity"], LAYOUT, ncfg.hint)
    val = Replay(tc.get("val_capacity", 30_000), LAYOUT, ncfg.hint)
    val_every = tc.get("val_every", 20)
    counter = [0]
    sr.checkpoints.mkdir(parents=True, exist_ok=True)
    # The branches' pairs (empty unless games.branch is on): their own buffers, rng and budget.
    pairs = PairReplay(tc["pair_capacity"], LAYOUT, ncfg.hint)
    val_pairs = PairReplay(tc["pair_val_capacity"], LAYOUT, ncfg.hint)
    pair_rng = np.random.default_rng(cfg.get("seed", 0) + 2)
    reward = Reward(**gs["reward"]).vector()
    reward_t = torch.from_numpy(reward).to(device)
    pairs_in = pairs_held = pairs_trained = 0

    step = trained = ingested = 0
    forgiven = 0  # samples trained above max_reuse before a resume that lowered it
    state_path = sr.dir / "trainer_state.pt"
    st = None
    if sr.latest() and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        net.load_state_dict(upgrade_state(net, st["model"]))
        opt.load_state_dict(upgrade_optimizer(net, st["opt"]))
        step, trained, ingested = st["step"], st["trained"], st["ingested"]
        pairs_in, pairs_held, pairs_trained = st.get("pairs_in", 0), st.get("pairs_held", 0), st.get("pairs_trained", 0)
        # A lower max_reuse holds from now on; without this the trainer would idle until new samples
        # made up for the training the earlier cap allowed (hours in a long run).
        forgiven = max(0, trained - int(tc["max_reuse"] * ingested))
        print(f"resumed at step {step} ({ingested} samples ingested before"
              + (f", {forgiven} trained samples over max_reuse forgiven" if forgiven else "") + ")", flush=True)
    elif tc.get("init_from"):
        from dataclasses import asdict
        from pathlib import Path
        src = Path(tc["init_from"])
        src = src if src.is_absolute() else REPO / src
        ck = torch.load(src, map_location=device, weights_only=False)
        state, shape = ck["model"], ck["net_config"]
        if shape.get("hint") and ncfg.hint > shape["hint"]:
            # A run with the later acts' bosses in the hint (games.hint_bosses) from a network without.
            state, shape = widen_hint(state, shape, ncfg.hint)
            print(f"hint input widened from {ck['net_config']['hint']} to {ncfg.hint} (new weights 0)", flush=True)
        if ck["layout"].get("version") != LAYOUT["version"] or shape != asdict(ncfg):
            raise SystemExit(f"{src}: another encoder version or network shape than this run's")
        net.load_state_dict(upgrade_state(net, state))
        print(f"starting from {src} (step {ck.get('step')} of {ck.get('run')})", flush=True)
    alpha = float(ac["start"])
    if st and st.get("alpha") is not None and ac["auto"]:
        alpha = max(alpha, float(st["alpha"]))     # a resume keeps the alpha reached
    sched = AlphaSchedule(ac, alpha)
    ema_decay = tc.get("ema_decay") or 0.0
    ema = None
    if ema_decay:
        ema = StrategicNet(LAYOUT, ncfg).to(device)
        ema.load_state_dict(upgrade_state(ema, st["ema"]) if st and st.get("ema") else net.state_dict())
        ema.eval()
        ema.requires_grad_(False)

    def update_ema():
        d = min(ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1.0 - d)

    def beta_now() -> float:
        if tc.get("init_from"):
            return 0.0
        return max(0.0, 1.0 - ingested / max(1, tc.get("heuristic_samples", 150_000)))

    def checkpoint():
        path = sr.checkpoints / f"{checkpoint_label(step)}.pt"
        meta = {"run": run.name, "step": step, "samples": ingested, "trained": trained, "hours": run.hours(),
                "beta": beta_now(), "alpha": sched.alpha, "ema_decay": ema_decay, "reward": gs["reward"],
                "created_at": now_utc().isoformat()}
        save_checkpoint(path, ema if ema is not None else net, meta)
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "trained": trained,
                    "ingested": ingested, "ema": ema.state_dict() if ema is not None else None,
                    "alpha": sched.alpha, "pairs_in": pairs_in, "pairs_held": pairs_held,
                    "pairs_trained": pairs_trained},
                   str(state_path) + ".tmp")
        replace_file(str(state_path) + ".tmp", state_path)
        info = {**meta, "path": str(path), "label": checkpoint_label(step)}
        append_jsonl(sr.dir / "checkpoints.jsonl", info)
        dump_json(sr.checkpoints / "latest.json", info)
        print(f"checkpoint {path.name}: {ingested} samples, beta {meta['beta']:.3f}", flush=True)

    pad = tc.get("pad_tokens", 1)
    shapes = set()  # batch shapes seen, logged as gpu/shapes
    keys = INPUTS + (("hint",) if ncfg.hint else ())

    def batch_tensors(b, pb=None):
        return tensors(b, device, bool(ncfg.hint), pb, pad, shapes)

    def pair_values(models, buf: PairReplay, idx) -> list:
        """Each model's values (expected reward) of the a and b sides of the pairs idx of buf."""
        got = [([], []) for _ in models]
        with torch.no_grad():
            for i in range(0, len(idx), 512):   # 1024 states a chunk, as validate's
                j = idx[i:i + 512]
                x = trim({k: np.concatenate([buf.a["a_" + k][j], buf.a["b_" + k][j]]) for k in keys}, pad)
                shapes.add((2 * len(j), x["cards"].shape[1], x["relics"].shape[1]))
                x = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in x.items()}
                for model, (va, vb) in zip(models, got):
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        out = model(x)
                    # Outside autocast: there the product with reward_t is bfloat16, which numpy lacks.
                    v = (torch.softmax(out.float(), -1) @ reward_t).cpu().numpy()
                    va.append(v[:len(j)])
                    vb.append(v[len(j):])
        return [(np.concatenate(va), np.concatenate(vb)) for va, vb in got]

    def pair_ends(buf: PairReplay, idx) -> tuple:
        return reward[buf.a["ra"][idx].astype(np.int64)], reward[buf.a["rb"][idx].astype(np.int64)]

    vrng = np.random.default_rng(12345)

    def validate(models, among, n=8192):
        # A multiple of 512 samples, so the last chunk has one of few sizes too.
        b = val.sample(min(n, len(among)) // 512 * 512, vrng, among)
        sums = [{} for _ in models]
        with torch.no_grad():
            for i in range(0, len(b["target"]), 1024):   # chunks of 1024: a lower peak under gpu_fraction
                x, y, won = batch_tensors({k: v[i:i + 1024] for k, v in b.items()})
                w = len(y)
                for model, s in zip(models, sums):
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        out = model(x)
                    for k, v in losses(out, y, won).items():
                        s[k] = s.get(k, 0.0) + float(v) * w
        tot = len(b["target"])
        return [{k: v / tot for k, v in s.items()} for s in sums]

    branch_before = {}  # the workers' branch games at the last log line

    def pair_lines(branches: list, models: list) -> dict:
        """The log's numbers of the branches: branch games (from the heartbeats), branchings and pairs,
        how the two ends of a pair go together, and the pairs' loss and sign accuracy."""
        out = {}
        if branches:
            for k in ("eligible", "branched", "crn", "skipped", "failed", "sides", "pairs", "dropped", "queued", "open"):
                out[f"branch/{k}"] = sum(b.get(k, 0) for b in branches)
            out["branch/pairs_per_hour"] = sum(b.get("pairs_per_hour", 0) for b in branches)
            by = {}
            for b in branches:
                for side, c in (b.get("games_by") or {}).items():
                    _add_games(by.setdefault(side, _no_games()), c)
            games = _no_games()
            for c in by.values():
                _add_games(games, c)
            out.update({"games/branch/games": games["games"], "games/branch/hearts": games["hearts"]})
            if branch_before:
                out.update(_recent_line("games/branch/", _games_since(games, branch_before.get("all"))))
                for side, c in by.items():
                    out.update(_recent_line(f"games/branch/{side}/", _games_since(c, branch_before.get(side))))
            branch_before.clear()
            branch_before.update(by, all=games)
        out.update({"pairs/ingested": pairs_in, "pairs/held_out": pairs_held, "pairs/trained": pairs_trained,
                    "pairs/reuse": pairs_trained / max(1, pairs_in)})
        if npair_sum:
            out["loss/pair"] = float(pair_sum) / npair_sum
        out.update(pair_outcomes(pairs, reward))
        scale = tc["pair_scale"]
        for name, buf, n in (("val_pairs", val_pairs, 1024), ("pairs/train", pairs, 512)):
            if buf.size < 64:
                continue
            # A multiple of 64 pairs, so the chunks have few shapes too (games.trainer.pad_tokens).
            idx = np.arange(buf.size)[-(min(n, buf.size) // 64 * 64):]
            ra, rb = pair_ends(buf, idx)
            got = pair_values(models if name == "val_pairs" else models[:1], buf, idx)
            for model_name, (va, vb) in zip(("", "_ema"), got):
                prefix = name if not model_name else "val_ema_pairs"
                out.update({f"{prefix}/{k}": v for k, v in pair_scores(va, vb, ra, rb, scale).items()})
            if name == "val_pairs":  # the values the playing network gave, before any training on them
                play = pair_scores(buf.a["va"][idx].astype(np.float64), buf.a["vb"][idx].astype(np.float64), ra, rb, scale)
                out.update({f"val_pairs/{k}_play": v for k, v in play.items() if k != "n"})
        return out

    if sr.latest() is None:
        checkpoint()  # step 0: the workers start (with the heuristic) at once

    sums, nsum = {}, 0
    pair_sum, npair_sum = 0.0, 0
    games_before = None  # the workers' games per start at the last log line
    t_log = t_line = t_ckpt = t_ingest = time.time()  # t_line: the previous log line (for the rates)
    t0 = time.time()
    step0, ingested0 = step, ingested
    print(f"strategic trainer on {device}: {count_params(net):,} parameters, buffer {tc['capacity']:,}", flush=True)
    while not run.stop_requested():
        if time.time() - t_ingest > 2 or replay.size < tc["min_samples"]:
            ingested += ingest(sr.samples, replay, val, val_every, counter, tc.get("keep_samples", False))
            got_pairs, held_pairs = ingest_pairs(sr.pairs, pairs, val_pairs, val_every, tc.get("keep_samples", False))
            pairs_in += got_pairs
            pairs_held += held_pairs
            t_ingest = time.time()
        if replay.size < tc["min_samples"] or trained - forgiven > tc["max_reuse"] * max(1, ingested):
            time.sleep(0.5)
        else:
            b = replay.sample(tc["batch"], rng)
            pb = None
            if tc["pair_weight"] > 0 and pairs.size >= tc["pair_min"] and pairs_trained < tc["pair_max_reuse"] * pairs_in:
                pb = pairs.sample(tc["pair_batch"], pair_rng)
                pairs_trained += tc["pair_batch"]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, tc["lr"], tc.get("warmup", 500))
            net.train()
            L = step_losses(net, b, device, bool(ncfg.hint), pb, reward_t, tc["pair_weight"], tc["pair_scale"],
                            pad, shapes)
            opt.zero_grad(set_to_none=True)
            L["total"].backward()
            gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), tc.get("clip", 1.0))
            opt.step()
            step += 1
            if ema is not None:
                update_ema()
            trained += tc["batch"]
            if "pair" in L:
                pair_sum += L.pop("pair").detach()
                npair_sum += 1
            for k, v in L.items():
                sums[k] = sums.get(k, 0.0) + v.detach()
            sums["grad_norm"] = sums.get("grad_norm", 0.0) + gnorm.detach()
            nsum += 1

        now = time.time()
        if now - t_log >= tc.get("log_seconds", 60):
            dt = now - t_line
            workers = [read_json(p, {}) for p in sr.workers.glob("*.json")] if sr.workers.exists() else []
            line = {
                "t": now_utc().isoformat(), "hours": run.hours(), "step": step, "samples_ingested": ingested,
                "samples_trained": trained, "buffer": replay.size, "reuse": trained / max(1, ingested),
                "lr": lr_at(step, tc["lr"], tc.get("warmup", 500)), "beta": beta_now(),
                "perf/steps_per_s": (step - step0) / dt, "perf/new_samples_per_s": (ingested - ingested0) / dt,
                "games/workers": len(workers),
                "games/games_per_hour": sum(w.get("games_per_hour", 0) for w in workers),
                "games/games": sum(w.get("games", 0) for w in workers),
                "games/errors": sum(w.get("errors", 0) for w in workers),
            }
            by = games_by_start(workers)
            full = by.get("full", _no_games())
            bank = _no_games()
            for src, c in by.items():
                if src != "full":
                    _add_games(bank, c)
            line.update({"games/hearts": full["hearts"], "games/mean_floor": full["floors"] / max(1, full["games"]),
                         "games/bank/games": bank["games"], "games/bank/hearts": bank["hearts"]})
            line.update(sched.update(workers))
            # Full games at alpha 1 with and without the elite bonus (games.elite_bonus), since the
            # workers' start: the bonus games' end against the others'.
            for k in ("bonus", "plain"):
                c = _no_games()
                for w in workers:
                    _add_games(c, (w.get("by_elite_bonus") or {}).get(k, {}))
                if c["games"]:
                    line.update({f"games/elite_bonus/{k}/games": c["games"],
                                 f"games/elite_bonus/{k}/mean_floor": c["floors"] / c["games"],
                                 f"games/elite_bonus/{k}/act3": sum(c["acts"][2:]) / c["games"],
                                 f"games/elite_bonus/{k}/act4": c["acts"][3] / c["games"],
                                 f"games/elite_bonus/{k}/hearts": c["hearts"]})
            for w in workers:
                for phase, b in (w.get("bank") or {}).items():
                    for k in ("size", "kept", "played"):
                        line[f"bank/{phase}/{k}"] = line.get(f"bank/{phase}/{k}", 0) + b.get(k, 0)
            # Decisions by who made them (rule, only, heuristic, net, explore): explore_share is the
            # part of the network's own decisions that were not its best option (card_net and
            # card_explore: those on reward screens with cards, also counted in net and explore;
            # path_net and path_explore: the same on the map).
            dec = {}
            for w in workers:
                for k, v in (w.get("decisions") or {}).items():
                    dec[k] = dec.get(k, 0) + v
            line.update({f"games/decisions_{k}": v for k, v in dec.items()})
            if dec.get("net", 0) + dec.get("explore", 0):
                line["games/explore_share"] = dec.get("explore", 0) / (dec.get("net", 0) + dec.get("explore", 0))
            for part in ("card", "path"):  # the same on reward screens with cards and on the map
                if dec.get(f"{part}_net", 0) + dec.get(f"{part}_explore", 0):
                    line[f"games/{part}_explore_share"] = dec.get(f"{part}_explore", 0) / (
                        dec.get(f"{part}_net", 0) + dec.get(f"{part}_explore", 0))
            # The games finished since the last line (the workers' counts are totals since their start):
            # full games under the old names, the bank's under games/bank/ (all of them, and per phase).
            if games_before is not None:
                recent = {src: _games_since(c, games_before.get(src)) for src, c in by.items()}
                recent_bank = _no_games()
                for src, c in recent.items():
                    if src != "full":
                        _add_games(recent_bank, c)
                        line.update(_recent_line(f"games/bank/{src}/", c))
                line.update(_recent_line("games/", recent.get("full", _no_games())))
                line.update(_recent_line("games/bank/", recent_bank))
                n_all = recent.get("full", _no_games())["games"] + recent_bank["games"]
                if n_all:
                    line["games/bank/recent_share"] = recent_bank["games"] / n_all
            games_before = by
            if nsum:
                line.update({f"loss/{k}": float(v) / nsum for k, v in sums.items()})
            models = [net] if ema is None else [net, ema]
            branches = [w["branch"] for w in workers if w.get("branch")]
            if branches or pairs.added or val_pairs.added:
                line.update(pair_lines(branches, models))
            # Held-out games: full ones under val/ (as before the bank), the bank's under val_bank/,
            # branch games under val_branch/.
            starts = val.a["start"][:val.size]
            branch = val.a["branch"][:val.size]
            # The branch games' and the pairs' checks are smaller: on a CPU (a small trial) the full
            # ones took most of each minute and starved the training.
            for name, among, n in (("", np.flatnonzero((starts == 0) & (branch == 0)), 8192),
                                   ("_bank", np.flatnonzero((starts > 0) & (branch == 0)), 8192),
                                   ("_branch", np.flatnonzero(branch > 0), 2048)):
                if len(among) >= 1024:
                    got = validate(models, among, n)
                    line.update({f"val{name}/{k}": v for k, v in got[0].items()})
                    if ema is not None:
                        line.update({f"val_ema{name}/{k}": v for k, v in got[1].items()})
                    line[f"val{name}/samples"] = len(among)
            if device.type == "cuda":
                line["gpu/mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                line["gpu/reserved_gb"] = torch.cuda.memory_reserved() / 1e9   # PyTorch's cache included
                line["gpu/alloc_retries"] = torch.cuda.memory_stats().get("num_alloc_retries", 0)
            line["gpu/shapes"] = len(shapes)
            append_jsonl(sr.log, line)
            dump_json(sr.dir / "status.json", {**line, "pid": os.getpid(),
                                               "last_checkpoint": (sr.latest() or {}).get("label")})
            sums, nsum = {}, 0
            pair_sum, npair_sum = 0.0, 0
            # From the end of the checks: when they are slow (a CPU trainer beside busy workers), the
            # next ones still wait log_seconds of training instead of following at once.
            t_line, t_log, step0, ingested0 = now, time.time(), step, ingested
        if now - t_ckpt >= 60 * tc.get("ckpt_minutes", 10) and step > 0:
            checkpoint()
            t_ckpt = now
    if step > 0:
        checkpoint()
    print(f"strategic trainer stopped at step {step} after {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
