"""Sequential rotating-seed gate, option-set regret analyzer, and frozen benchmark definition (Step 8 of multi-act loop).

- sequential_decision: two-stage paired game gate preventing noise drift & selection overfitting:
    Stage 1 (e.g. 900 pairs): z >= +1.5 -> accept, z <= -1.0 -> reject, else continue to Stage 2.
    Stage 2 (e.g. 1800-2000 pairs): z >= +0.5 -> accept, else reject.
- rotating_seed_range: deterministic non-overlapping evaluation seed spans per (iteration, act, stage).
- option_set_regret: computes cross-fitted regret (or single-seed upper bound) by decision kind from completed
  playout part files, plus recommends the top 1-2 weakest decision categories to boost in the next round.
- frozen_benchmark_spec: defines the fixed, out-of-loop benchmark (1500 Neow + h25ev9 + blev) run every 1-2 full
  rotations to measure true long-term progress without selection bias.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

# Frozen benchmark (never used for loop promotion decisions)
FROZEN_BENCHMARK = {
    "neow": {"seeds": "7700001-7701500", "count": 1500},
    "act2_human": {"states": "h25ev9", "count": 900},
    "top_player": {"states": "bl25", "count": 300},
}


def sequential_decision(delta: float, se: float, n_pairs: int, *,
                        stage1_n: int = 900, stage2_n: int = 1800,
                        accept_z1: float = 1.5, reject_z1: float = -1.0,
                        accept_z2: float = 0.5) -> dict:
    """Evaluate a paired Heart-win delta under the two-stage sequential gate.

    Returns {"decision": "accept"|"reject"|"continue", "stage": 1|2, "z": float, "delta": float, "se": float, "pairs": int}.
    """
    z = float(delta) / float(se) if se and se > 0 else (math.inf if delta > 0 else (-math.inf if delta < 0 else 0.0))
    if n_pairs < stage2_n:
        if n_pairs < stage1_n:
            dec = "continue"
        elif z >= accept_z1:
            dec = "accept"
        elif z <= reject_z1:
            dec = "reject"
        else:
            dec = "continue"
        return {"decision": dec, "stage": 1, "z": round(z, 4), "delta": float(delta), "se": float(se), "pairs": int(n_pairs)}
    dec = "accept" if z >= accept_z2 else "reject"
    return {"decision": dec, "stage": 2, "z": round(z, 4), "delta": float(delta), "se": float(se), "pairs": int(n_pairs)}


def rotating_seed_range(iteration: int, act: int, count: int, stage: int = 1, base: int = 80_000_000) -> tuple[int, int]:
    """Deterministic, non-overlapping seed span [lo, hi] (inclusive) for rotating-seed gate evaluation."""
    stride_act = 10_000_000
    stride_iter = 20_000
    stage_off = 0 if stage == 1 else 10_000
    lo = int(base) + int(act) * stride_act + int(iteration) * stride_iter + stage_off
    return lo, lo + int(count) - 1


def _seed_outs(x) -> list:
    """The per-seed outcome lists (flat lists, the Heart last) in an option's out or outs, however deep they nest
    (act 3: outs [[...], ...]; acts 1-2: out [[...], ...]; some act 1-2 options nest one level more)."""
    if isinstance(x, (list, tuple)) and x and not any(isinstance(v, (list, tuple)) for v in x):
        return [x]
    found = []
    for v in x if isinstance(x, (list, tuple)) else ():
        if isinstance(v, (list, tuple)):
            found += _seed_outs(v)
    return found


def _opt_heart(opt: dict) -> list[float]:
    return [float(o[-1]) for o in _seed_outs(opt.get("outs") or opt.get("out"))]


def option_set_regret(part_files: list[Path], min_sets: int = 5) -> dict:
    """From part files or parts directories: compute per-decision-kind cross-fitted regret (multi-seed) or
    upper-bound regret (single-seed).

    Cross-fitted regret splits seeds into two halves (even/odd), picks the option with highest mean Heart on half A
    and evaluates (best_A - chosen) on half B (and symmetrically B -> A), avoiding selection bias.
    """
    by_kind: dict[str, list[float]] = defaultdict(list)
    by_kind_ub: dict[str, list[float]] = defaultdict(list)
    n_sets = 0

    # a parts directory stands for its *.jsonl files (on_recycle passes data/act1/<set>/parts; 2026-12-13 it crashed)
    files = [q for fp in part_files for q in (sorted(Path(fp).glob("*.jsonl")) if Path(fp).is_dir() else [Path(fp)])]
    for fp in files:
        with Path(fp).open(encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                line = json.loads(raw)
                for p in line.get("playouts") or ():
                    if not isinstance(p, dict) or p.get("error"):  # act 4's playouts are plain result lists, no sets
                        continue
                    for bname in ("branch", "camp_branch"):
                        br = p.get(bname)
                        if not isinstance(br, dict):
                            continue
                        opts = br.get("options") or []
                        if len(opts) < 2:
                            continue
                        kind = str(br.get("kind") or ("camp" if bname == "camp_branch" else "other"))
                        # the policy's option (2026-12-10: only acts 1-2's row options carry "chosen"; until then act 3's
                        # rows and the campfires gave no set): a flag on the option (acts 1-2 rows), the policy's own
                        # campfire option ("own", acts 1-2), or the branch's "chosen" index j (act 3 rows, act3_play.py)
                        chosen_idx = next((i for i, o in enumerate(opts) if o.get("chosen") is True), None)
                        if chosen_idx is None and kind in ("rest", "camp"):
                            chosen_idx = next((i for i, o in enumerate(opts) if o.get("own") is True), None)
                        c = br.get("chosen")
                        if chosen_idx is None and isinstance(c, int) and not isinstance(c, bool):
                            chosen_idx = next((i for i, o in enumerate(opts) if o.get("j") == c), None)
                        if chosen_idx is None:
                            continue
                        hearts = [_opt_heart(o) for o in opts]
                        m = min(len(h) for h in hearts)
                        if m == 0:
                            continue
                        n_sets += 1
                        arr = np.array([h[:m] for h in hearts], dtype=np.float64)  # [n_opt, m]
                        means = arr.mean(axis=1)
                        by_kind_ub[kind].append(float(means.max() - means[chosen_idx]))
                        if m >= 2:
                            a_idx = np.arange(0, m, 2)
                            b_idx = np.arange(1, m, 2)
                            best_a = int(np.argmax(arr[:, a_idx].mean(axis=1)))
                            best_b = int(np.argmax(arr[:, b_idx].mean(axis=1)))
                            cf = 0.5 * (
                                float(arr[best_a, b_idx].mean() - arr[chosen_idx, b_idx].mean())
                                + float(arr[best_b, a_idx].mean() - arr[chosen_idx, a_idx].mean())
                            )
                            by_kind[kind].append(cf)
                        else:
                            by_kind[kind].append(float(means.max() - means[chosen_idx]))

    summary = {}
    for k, vals in sorted(by_kind.items()):
        a = np.asarray(vals, dtype=np.float64)
        se = float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
        summary[k] = {
            "sets": int(len(a)),
            "regret": round(float(a.mean()), 5),
            "se": round(se, 5),
            "upper_bound": round(float(np.mean(by_kind_ub[k])), 5),
        }
    ranked = sorted(
        [(k, v["regret"]) for k, v in summary.items() if v["sets"] >= min_sets and v["regret"] > 0],
        key=lambda t: -t[1],
    )
    return {
        "total_sets": n_sets,
        "by_kind": summary,
        "boost_recommendations": [k for k, _ in ranked[:2]],
    }


def frozen_benchmark_spec(tag: str, policies: dict) -> dict:
    """Build a standardized frozen-benchmark evaluation spec (out-of-loop, never used for promotion)."""
    return {
        "tag": tag,
        "benchmark": FROZEN_BENCHMARK,
        "policies": dict(policies),
        "price_weights": "potlogit34f,ib",
        "bot": "tm",
    }
