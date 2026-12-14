"""What each ascension modifier costs the bot (PLAN.md 6.3): full games at A20 without one modifier.

    .venv\\Scripts\\python.exe -m stsbot.train.ascension_cost --run joint1 --step 10553
    .venv\\Scripts\\python.exe -m stsbot.train.ascension_cost --run joint1 --step 10553 --levels 2,17,20 --seeds 50
    .venv\\Scripts\\python.exe -m stsbot.train.ascension_cost --run joint1 --step 10553 --report
    python -m stsbot.train.ascension_cost --battle data/ckpt/joint1-ckpt-00014852.pt \\
        --strategic data/ckpt/joint1-strategic-ckpt-00010553.pt --name diag --seeds 8 --levels 11,20

Every variant is a full-game evaluation of stsbot.train.game_eval with --set ascension_flags=<the
flags of A20 without level k> --variant no-a<k>: its own batch (data/runs/<run>-games-<step>-no-a<k>/,
or games-baseline-<name>-no-a<k>/) and its own line in the evaluations file. The reference is the
same checkpoint at full A20 on the same seeds, played by this tool too (variant a20), so all of it
comes from one engine and one version of the code. The networks are told A20 in every variant (the
level stays 20): they play as they always do, and the difference is the game's.

A variant already in the evaluations file with the same seeds is not played again, so an interrupted
diagnosis goes on where it stopped (the batch of a variant that did not finish is played anew).
--report only prints the table of what is there.

The table pairs every variant with the reference seed by seed: Heart kills, act-3 wins, mean floor
and how far the games get, the gain in mean floor without the modifier (with a 95% interval from the
paired differences), and an exact sign test on the seeds where only one side killed the Heart. The
modifier whose removal gains the most is the one that costs the bot most. The table also goes to
runs/<run>/strategic/ascension-cost-<step>.json (or data/testsets/ascension-cost-<name>.json).
"""
from __future__ import annotations

import argparse
import math
import shutil

from stsbot.train.common import DATA, RUNS, dump_json, now_utc, read_json, read_jsonl

ALL_FLAGS = (1 << 20) - 1
REFERENCE = "a20"

# What each level adds (PLAN.md 6.3).
MODIFIERS = {
    1: "more elites", 2: "normal enemies hit harder", 3: "elites hit harder", 4: "bosses hit harder",
    5: "75% heal after a boss", 6: "start with 90% HP", 7: "normal enemies have more HP",
    8: "elites have more HP", 9: "bosses have more HP", 10: "Ascender's Bane", 11: "one potion slot less",
    12: "fewer upgraded cards", 13: "less boss gold", 14: "less max HP", 15: "worse events",
    16: "dearer shops", 17: "harder normal enemies", 18: "harder elites", 19: "harder bosses",
    20: "a second act-3 boss",
}


def parse_levels(text: str) -> list[int]:
    """"1-20", "2,17,20" or "1-4,17" -> levels."""
    out = []
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        out += range(int(a), int(b or a) + 1)
    if not all(1 <= k <= 20 for k in out):
        raise ValueError(f"levels go from 1 to 20: {text}")
    return sorted(set(out))


def variant_flags(variant: str) -> int:
    return ALL_FLAGS if variant == REFERENCE else ALL_FLAGS & ~(1 << (int(variant[len("no-a"):]) - 1))


def outcomes(batch: str) -> dict[int, dict]:
    """seed -> {"outcome", "floor", "act"} of a batch's games (the last row of a seed counts)."""
    d = DATA / batch / "runs"
    out = {}
    if not d.exists():
        return out
    import pyarrow.parquet as pq
    for p in sorted(d.glob("*.parquet")):
        t = pq.read_table(p, columns=["seed", "outcome", "floor", "act"]).to_pylist()
        out.update({r["seed"]: r for r in t})
    return out


def sign_test(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def compare(ref: dict[int, dict], var: dict[int, dict]) -> dict:
    """A variant against the reference on the seeds both played without an error."""
    seeds = sorted(s for s in ref if s in var and "error" not in (ref[s]["outcome"], var[s]["outcome"]))
    n = len(seeds)
    if n == 0:
        return {"n": 0}
    heart = lambda r: r["outcome"] == "heart"
    act3 = lambda r: r["outcome"] in ("act3", "heart")
    d = [var[s]["floor"] - ref[s]["floor"] for s in seeds]
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    only_var = sum(heart(var[s]) and not heart(ref[s]) for s in seeds)
    only_ref = sum(heart(ref[s]) and not heart(var[s]) for s in seeds)
    return {"n": n, "hearts": sum(heart(var[s]) for s in seeds), "act3_wins": sum(act3(var[s]) for s in seeds),
            "mean_floor": sum(var[s]["floor"] for s in seeds) / n,
            "reach_act2": sum(var[s]["act"] >= 2 for s in seeds) / n,
            "reach_act3": sum(var[s]["act"] >= 3 for s in seeds) / n,
            "reach_act4": sum(var[s]["act"] >= 4 for s in seeds) / n,
            "floor_gain": mean, "floor_gain_ci95": [mean - 1.96 * sd / math.sqrt(n), mean + 1.96 * sd / math.sqrt(n)],
            "ref_hearts": sum(heart(ref[s]) for s in seeds), "ref_act3_wins": sum(act3(ref[s]) for s in seeds),
            "ref_mean_floor": sum(ref[s]["floor"] for s in seeds) / n,
            "hearts_only_without": only_var, "hearts_only_a20": only_ref, "p_hearts": sign_test(only_var, only_ref)}


def report(variants: list[str], batch_of, out_path, header: dict) -> dict:
    ref = outcomes(batch_of(REFERENCE))
    rows = {}
    for v in variants:
        if v != REFERENCE:
            rows[v] = compare(ref, outcomes(batch_of(v)))
    print(f"\nreference {batch_of(REFERENCE)}: {len(ref)} games, Heart {sum(r['outcome'] == 'heart' for r in ref.values())}, "
          f"mean floor {sum(r['floor'] for r in ref.values()) / max(1, len(ref)):.1f}")
    print(f"{'without':<8} {'modifier':<27} {'games':>5} {'Heart':>9} {'act 3':>9} {'floor':>6} "
          f"{'gain (95%)':>20} {'act 2/3/4':>15} {'p(Heart)':>8}")
    for v, r in sorted(rows.items(), key=lambda kv: -kv[1].get("floor_gain", -1e9)):
        k = int(v[len("no-a"):])
        if not r["n"]:
            print(f"A{k:<7} {MODIFIERS[k]:<27} {'not played yet':>15}")
            continue
        lo, hi = r["floor_gain_ci95"]
        print(f"A{k:<7} {MODIFIERS[k]:<27} {r['n']:>5} {r['hearts']:>4} ({r['ref_hearts']:>2}) "
              f"{r['act3_wins']:>4} ({r['ref_act3_wins']:>2}) {r['mean_floor']:>6.1f} "
              f"{r['floor_gain']:>+6.1f} ({lo:+.1f}, {hi:+.1f}) "
              f"{r['reach_act2']:>4.0%} {r['reach_act3']:>4.0%} {r['reach_act4']:>4.0%} {r['p_hearts']:>8.3f}")
    print("(Heart and act 3: wins without the modifier, in brackets at full A20 on the same seeds; gain: "
          "mean floor without it minus at A20)")
    doc = {**header, "reference": batch_of(REFERENCE), "reference_games": len(ref), "variants": rows,
           "made_at": now_utc()}
    dump_json(out_path, doc)
    print(f"saved to {out_path}")
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None)
    ap.add_argument("--step", type=int, default=None, help="with --run: the strategic checkpoint")
    ap.add_argument("--battle", default=None, help="without --run: this battle checkpoint")
    ap.add_argument("--strategic", default=None, help="without --run: this strategic checkpoint (default: the heuristic)")
    ap.add_argument("--name", default=None, help="without --run: the diagnosis's name (its batches games-baseline-<name>-*)")
    ap.add_argument("--levels", default="1-20", help="the modifiers to leave out, one at a time (1-20, 2,17,20)")
    ap.add_argument("--seeds", type=int, default=None, help="games per variant (default the run's eval seeds, 200)")
    ap.add_argument("--first-seed", type=int, default=None)
    ap.add_argument("--concurrent", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--report", action="store_true", help="only print the table of the variants played so far")
    args = ap.parse_args(argv)
    levels = parse_levels(args.levels)
    variants = [REFERENCE] + [f"no-a{k}" for k in levels]

    from stsbot.train import game_eval
    from stsbot.train.game_common import GAME_DEFAULTS
    if args.run:
        if args.step is None:
            ap.error("--run needs --step")
        cfg = read_json(RUNS / args.run / "config.json") or {}
        ec = {**GAME_DEFAULTS["eval"], **((cfg.get("games") or {}).get("eval") or {})}
        base = ["--run", args.run, "--step", str(args.step)]
        evals = RUNS / args.run / "strategic" / "evals.jsonl"
        batch_of = lambda v: f"{args.run}-games-{args.step:08d}-{v}"
        out_path = RUNS / args.run / "strategic" / f"ascension-cost-{args.step:08d}.json"
        header = {"run": args.run, "step": args.step}
    else:
        if not (args.battle and args.name):
            ap.error("--run and --step, or --battle and --name")
        ec = GAME_DEFAULTS["eval"]
        base = ["--battle", args.battle, "--name", args.name] + (["--strategic", args.strategic] if args.strategic else [])
        evals = DATA.parent / "testsets" / "games-baselines.jsonl"
        batch_of = lambda v: f"games-baseline-{args.name}-{v}"
        out_path = DATA.parent / "testsets" / f"ascension-cost-{args.name}.json"
        header = {"name": args.name, "battle": args.battle, "strategic": args.strategic}
    first = args.first_seed if args.first_seed is not None else ec["first_seed"]
    n = args.seeds or ec["seeds"]
    seeds = [first, first + n - 1]
    header.update(seeds=seeds, levels=levels)
    for opt, val in (("--seeds", n), ("--first-seed", first), ("--concurrent", args.concurrent),
                     ("--device", args.device)):
        if val is not None:
            base += [opt, str(val)]

    if not args.report:
        for i, v in enumerate(variants):
            batch = batch_of(v)
            if any(x.get("batch") == batch and x.get("seeds") == seeds for x in read_jsonl(evals)):
                print(f"[{i + 1}/{len(variants)}] {v}: already played", flush=True)
                continue
            if (DATA / batch).exists():
                meta = read_json(DATA / batch / "meta.json") or {}
                if meta.get("status") == "done":
                    raise SystemExit(f"{DATA / batch} holds a finished evaluation of other seeds "
                                     f"({meta.get('seed_start')}, {meta.get('games')} games): move it away first")
                shutil.rmtree(DATA / batch)   # a variant that did not finish: its games are played anew
            print(f"[{i + 1}/{len(variants)}] {v}: ascension flags {variant_flags(v):#07x}", flush=True)
            game_eval.main(base + ["--set", f"ascension_flags={variant_flags(v)}", "--variant", v])
    report(variants, batch_of, out_path, header)


if __name__ == "__main__":
    main()
