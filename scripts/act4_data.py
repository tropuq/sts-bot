"""Learning from the end's act 4 data (PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11, the user's decision
of 2026-11-15 08:27: very accurate values from act 4 backwards, data generated without limits).

Each game of --seeds is the wide generator's (stsbot.strategy.gust with --gust's ranges, every fight drawn as won by the
fight judge, "judge_win"), played to act 4's start (the map before its campfire). Its state there gives variants
(stsbot.strategy.variants): the state itself ("base"), --twins twins (one to four random changes a run could make) and
--climbs climbs (changes kept while the fight judge's W_4 rises, then a random HP, potion or gold change), each with
--climb-twins twins of its own (one to three random changes of the climbed deck). Each variant
then plays --playouts real playouts of act 4 on honest copies with new seeds: the campfire, the shop, the elite, its
rewards and the Heart, both fights played by --bot (GameConfig.win_play; tm by default since 2026-11-29, the user's decision of 00:06: full
tm in all the learning data; --bot mcts1000: by MCTS 1000, the default before, tens of times faster; --bot tm_fast: by tm_fast, the old tm (3000 simulations) with tm's later free findings, about 5
times faster than tm and the bot the strategic network learns with from 2026-11-16 11:43 on (the user's request);
--bot tm_ufast: by tm_ufast, tm_fast at MCTS 1000's budget (the user's request of 2026-11-16 23:29);
--tm-name picks the version of tm for --bot tm and --bot both; --bot both: each playout seed by both, tm's in
playouts and MCTS 1000's in playouts_mcts, a pair
on the very same states), the other decisions by act 4's fixed policy
(--act4-taste: the generator's taste with fixed settings; the campfire by the computed W_4, gust's act4_rest; the card
removal first at the shop; the elite's card by the judge's gain against the Heart), so that a variant's value is a
function of its state alone. Every variant of a game plays with the same playout seeds, so differences between variants
(a climbed deck and its twins: --climb-twins) are paired. A run's games and variants are a function of the seeds and the
judge alone, so two runs on the same seeds (MCTS 1000 and tm, say) play the very same variants with the same seeds.
--act4-judge gives act 4 a judge of its own (default --judge's): the climbs, the computed W_4, act 4's policy, the fast
playouts and the fights' P(win) in playouts use it, while the generator's acts 1-3 keep --judge (a judge tuned on act 4
alone, j4a, forecasts acts 1-3 a little worse than j1g). --judge-device cuda runs every judge call of the workers on
the card: on Windows the ROCm build of torch multiplies small matrices on 6 spinning threads whatever set_num_threads
says, so CPU workers there spend about 3/4 of their CPU idle (the judge is about 70% of a game's work).
--plan gives that share of the generator's games a deck plan (stsbot.strategy.gust, the setting plan: a generator under
which decks like people's can arise, the user's request of 2026-11-16 09:54). --climb-net climbs with learnt W_4 networks (scripts/act4_value.py) instead of the judge's computed W_4: decks picked
by the value being learnt, whose real playouts show where it overrates (a4u: climbs by a judge land where that judge
errs most, and the learnt W_4 explains only 29% of those climbs' pair differences there).

    python -u scripts/act4_data.py play --name a4a --seeds 2000001-2006000 --cores 11 [--twins 2 --climbs 1 --playouts 2]
        [--act4-judge data/judge/j4a/judge.pt] [--judge-device cuda] [--climb-net w4o1,w4o2,w4o3,w4o4]
    python -u scripts/act4_data.py report --name a4a [--sources a4a,a4b] [--calib data/judge/j1gc/judge.pt]

play: data/act4/<name>/parts/<piece>.jsonl, one line per variant: {seed, v, kind (base, twin, climb, climb_twin), ops,
climb (W_4 along the climb), state (act 4's start, stsbot.strategy.boundary.state, read from the game after the
changes), w4 (the computed W_4 with the run's judge, stsbot.strategy.boss_step.values_w4), fast (--fast fast playouts
on the same seeds: act 4 played by the engine and the policy with both fights drawn by the judge as won, each worth the
product of their P(win)s: the computed step with the shop, the rewards and the potions as the game has them), fast_f
(each fast playout's P(win)s in order, the elite's and the Heart's: a judge's per-encounter calibration applies to them
afterwards; lines from 2026-11-15 11:20 on), seconds,
playouts: [[won, elite, heart]] with a fight as [the judge's P(win) at its start, won, the judge's E[share of max HP
kept], the share kept] (heart null when the elite was lost)}; --log-fights: each played fight's start with its result
(real_builder --log-fights' format) in data/act4/<name>/fights/<piece>.jsonl, the fight judge's data on these decks.
report (data/act4/<name>/report.txt): the share of variants by real win rate; for the computed W_4 and the fast
playouts (learnt predictors later) the mean against the wins, calibration by deciles, Brier, and on variants with two
playouts or more the error against the state's true chance (the playouts' own noise taken out: mean over states of
(pred - mean)^2 - mean (1 - mean) / (k - 1)) and the share of the true chance's variance it explains; the judge's
P(win) against the real fights; each by kind of variant.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "data" / "act4"
RULE_KINDS = ("bandits", "portal", "bloom")  # as scripts/boundary_states.py: N5 version 3's rules without a network
# the stronger generator of od2c and od2d (PLAN.md 14.2, part 11, the AFK decision of 07:25)
GEN_GUST = {"w_judge": [2, 12], "w_heart": [0.5, 2], "shop_remove": [1, 1], "safe_events": [1, 1],
            "rest_hp": [0.25, 0.5], "elite": [-0.5, 2.0]}
# act 4's fixed policy: no taste of its own (no preferences, no following the heuristic, skip worth 0), the judge's
# gain against the Heart for the elite's card, the campfire by the computed W_4, the removal first at the shop
ACT4_TASTE = {"sigma": [0, 0], "follow": [0, 0], "skip": [0, 0], "w_judge": [12, 12], "w_heart": [1, 1],
              "shop_remove": [1, 1], "safe_events": [1, 1], "act4_rest": [1, 1]}
PLAY = "4-elite,4-boss"
PERTURB = {"hp": 1.0, "potion": 1.0, "gold": 1.0}
KINDS = ("base", "twin", "climb", "climb_twin")


def climb_value(names: str, device: str):
    """The mean P of these learnt W_4 networks (data/act4/models/<name>/net.pt, scripts/act4_value.py, base none) as a
    function of a list of act 4 start states: --climb-net's climbs."""
    import torch

    from stsbot.strategy import act_judge as A
    nets = []
    for name in [x for x in names.split(",") if x]:
        path = OUT / "models" / name / "net.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("base", "none") != "none":
            raise ValueError(f"{path}: --climb-net takes networks trained with --base none")
        nets.append(A.load(path, device))

    def value(states):
        rows = A.empty(len(states))
        for i, s in enumerate(states):
            A.put_state(rows, i, {**s, "point": "act_start"})
        return A.predict(nets, rows, device)[:, 0]
    return value


def setup(judge_path, log_fights, bot="tm", act4_judge="", judge_device="cpu", climb_net="", value_policy="",
          value_tau=0.3, tm_name="tm", play=PLAY, cost_fights="", danger_fights="", tm_kinds="", potion_price="",
          price_weights=""):
    import torch
    torch.set_num_threads(1)
    from stsbot.strategy import judge as J
    from stsbot.train.real_builder import game_setup
    tm_name = bot if bot in ("tm_fast", "tm_ufast") else tm_name
    # "game": as the full games (real_builder --tm at every elite and boss): tm at the elites and bosses, MCTS 1000 elsewhere;
    # tm_kinds given (act2_play --tm-kinds): exactly those kinds by tm, as a benchmark's real_builder --tm
    tm_kinds = tm_kinds or (play if bot in ("tm", "tm_fast", "tm_ufast", "both") else
                            ",".join(k for k in play.split(",") if k.endswith(("-elite", "-boss"))) if bot == "game" else "")
    ctx = game_setup(None, 1000, RULE_KINDS, fight_judge=judge_path, fight_model="judge", tm_kinds=tm_kinds,
                     tm_name=tm_name, cost_fights=cost_fights, danger_fights=danger_fights, potion_price=potion_price)
    if price_weights:  # CR1 (real_builder --price-weights): the slot's value policy, set per item, prices each fight
        from stsbot.strategy.fight_prices import parse_parts
        ctx["slot"].price_weights = parse_parts(price_weights)
    ctx["tm_deep"] = dict(ctx["slot"].cfg.deep_by_kind)  # --bot both: tm's settings, swapped in and out per playout
    ctx["bot"] = bot
    ctx["tm_name"] = tm_name
    slot = ctx["slot"]
    if judge_device != "cpu":  # --judge-device: every judge call of this worker on the card
        slot.fight_judge = slot.fight_judge.to(judge_device)
    ctx["gen_judge"] = slot.fight_judge  # the generator's (acts 1-3)
    ctx["act4_judge"] = J.load(act4_judge, judge_device) if act4_judge else slot.fight_judge
    ctx["climb_value"] = climb_value(climb_net, judge_device) if climb_net else None
    ctx["value_policy"] = None
    if value_policy:  # act 4's decisions by learnt values (the user's rule of 2026-11-16 09:26), "random": iteration 0
        from stsbot.strategy import value_policy as VP
        nets = {} if value_policy == "random" else VP.load_nets(value_policy, judge_device)
        ctx["value_policy"] = VP.ValuePolicy(nets, judge_device, value_tau)
    ctx["value_spec"] = value_policy
    slot.cfg.fights = "judge_win"
    slot.log_fights = bool(log_fights)
    return ctx


def clone_worker(shared: dict) -> dict:
    """Lightweight per-thread worker context sharing PyTorch models and networks with `shared`."""
    import copy

    from stsbot.train.game_common import make_slots
    ctx = dict(shared)
    old = shared["slot"]
    gcfg = copy.copy(old.cfg)
    gcfg.deep_by_kind = dict(old.cfg.deep_by_kind)
    cfg, reward_vec = shared["_slot_base"]
    slot = make_slots(1, gcfg, shared["battle"], cfg, reward_vec, 0, record=False, battle_temperature=0.0)[0]
    slot.fight_judge = old.fight_judge
    slot.log_fights = old.log_fights
    slot.fight_prices = old.fight_prices
    if hasattr(old, "price_weights"):
        slot.price_weights = old.price_weights
    if hasattr(old, "potion_price"):
        slot.potion_price = old.potion_price
    ctx["slot"] = slot
    ctx["tm_deep"] = dict(shared["tm_deep"])
    from stsbot import spread
    ctx["value_policy"] = spread.twin(shared.get("value_policy"))
    return ctx


def play_games(slot, ctx, starts: list, prefix: str, **play_kw) -> list:
    """Play these (seed, start or None) on the slot, each with Game.play's play_kw; the results in order."""
    from stsbot.strategy.runner import run_games
    out = [None] * len(starts)
    todo = iter(range(len(starts)))

    def next_game():
        i = next(todo, None)
        if i is None:
            return None
        seed, start = starts[i]
        extra = dict(play_kw)
        if start is not None:
            extra["start"] = start
        return i, seed, f"{prefix}:{i}", {"seed": seed, "source": "act4_data"}, extra

    def on_done(key, res):
        out[key] = res

    run_games([slot], ctx["strategic"], ctx["battle"], next_game, on_done, cpu_threads=1)
    return out


def act4_fights(res, judge) -> tuple:
    """A playout's elite and Heart as [the judge's P(win), won, the judge's E[share kept], the share kept] (None when
    not played)."""
    from boundary_states import fight_lines
    elite = heart = None
    for f in fight_lines(res, judge):
        if f[0] == 4 and len(f) > 4:
            x = [f[3], f[4], f[5], f[6]]
            if f[1] == "elite":
                elite = x
            elif f[1] == "boss":
                heart = x
    return elite, heart


def work(ctx, item):
    import slaythespire as sts

    from stsbot.strategy import boss_step
    from stsbot.strategy import boundary as B
    from stsbot.strategy import variants as V
    from stsbot.strategy.options import mix
    from stsbot.train.game_common import fight_kinds
    slot = ctx["slot"]
    gen_judge = ctx.get("gen_judge") or slot.fight_judge
    judge = ctx.get("act4_judge") or gen_judge  # act 4's: climbs, the computed W_4, its policy, fast playouts, P(win)s
    lines, logged = [], []
    try:
        _seeds(ctx, item, slot, gen_judge, judge, lines, logged, sts, boss_step, B, V, mix, fight_kinds)
    finally:
        slot.fight_judge = gen_judge
        slot.value_policy = None  # the generator's games of acts 1-3 never see it
    _write(Path(item["parts"]) / f"{item['key']}.jsonl", lines)
    if item.get("fights"):
        _write(Path(item["fights"]) / f"{item['key']}.jsonl", logged)
    n = [len(x["playouts"]) for x in lines]
    return {"games": len({x["seed"] for x in lines}), "variants": len(lines), "playouts": sum(n),
            "wins": sum(p[0] for x in lines for p in x["playouts"]),
            "expected": round(sum(x["w4"] * len(x["playouts"]) for x in lines), 3)}


def _seeds(ctx, item, slot, gen_judge, judge, lines, logged, sts, boss_step, B, V, mix, fight_kinds):
    stop_name = {"start4": "act4", "elite4": "act4-elite", "heart4": "act4-heart"}[item.get("point", "start4")]
    for seed in item["seeds"]:
        slot.fight_judge, slot.value_policy = gen_judge, None
        slot.cfg.gust, slot.cfg.win_play = item["gust"], ()
        res = play_games(slot, ctx, [(seed, None)], f"a4g:{seed}", stop_at={stop_name})[0]
        if res is None or res.error or res.stopped != stop_name or res.stop_gc is None:
            continue  # no act 4 (a key missing, a death outside fights) or an error
        base = res.stop_gc
        rng = random.Random(mix(seed, 0xA4))
        s0 = B.state(base, stop_name)
        specs = [("base", [], None)]
        specs += [("twin", V.twin(s0, rng, rng.randint(1, 4)), None) for _ in range(item["twins"])]
        for _ in range(item["climbs"]):
            ops, path = V.climb(judge, s0, rng, steps=rng.randint(*item["climb_steps"]), value=ctx.get("climb_value"))
            ops = ops + V.twin(V.after(s0, ops), rng, rng.randint(0, 2), PERTURB)
            path = [round(x, 7) for x in path]
            specs.append(("climb", ops, path))
            for _ in range(item["climb_twins"]):  # the climbed deck's twins: small differences among good decks
                specs.append(("climb_twin", ops + V.twin(V.after(s0, ops), rng, rng.randint(1, 3)), path))
        slot.fight_judge = judge
        slot.cfg.gust, slot.cfg.win_play = item["act4_taste"], fight_kinds(PLAY)
        slot.value_policy = ctx.get("value_policy")  # None: act 4's taste decides, as before
        for v, (kind, ops, path) in enumerate(specs):
            t = time.time()
            vgc = sts.bot.resampled_copy(base, mix(mix(seed, 0xA41), v))
            made = V.apply(vgc, ops)
            state = B.state(vgc, "act4")
            w4 = float(boss_step.values_w4(judge, [state])[0])
            fast, fast_f = [], []
            if item["fast"]:  # act 4 played by the engine and the policy, the two fights drawn by the judge as won
                slot.cfg.win_play = ()
                fstarts = [(mix(seed, 0xA42), sts.bot.resampled_copy(vgc, mix(mix(seed, 0xA43), k)))
                           for k in range(item["fast"])]
                for r in play_games(slot, ctx, fstarts, f"a4f:{seed}:{v}"):
                    if r is not None and not r.error:
                        ps = [float(f[7]) for f in r.fights if f[6] == "judge" and f[7] is not None]
                        fast.append(round(float(np.prod(ps)) if r.won and ps else 0.0, 7))
                        fast_f.append([round(x, 7) for x in ps] if r.won else [])
                slot.cfg.win_play = fight_kinds(PLAY)
            # the same playout seeds for every variant of a game (and both bots): differences are paired
            tm = ctx.get("tm_name", "tm")
            bots = [tm, "mcts1000"] if ctx["bot"] == "both" else ["mcts1000" if ctx["bot"] == "mcts1000" else tm]
            played, trace, misses, bot_seconds = {}, [], 0, {}
            for bot in bots:
                t_bot = time.time()
                slot.cfg.deep_by_kind = ctx["tm_deep"] if bot != "mcts1000" else {}
                starts = [(mix(seed, 0xA42), sts.bot.resampled_copy(vgc, mix(mix(seed, 0xA43), k)))
                          for k in range(item["playouts"])]
                played[bot] = []
                for r in play_games(slot, ctx, starts, f"a4p:{seed}:{v}:{bot}"):
                    if r is None or r.error:
                        continue
                    elite, heart = act4_fights(r, judge)
                    played[bot].append([1 if r.won else 0, elite, heart])
                    if slot.value_policy is not None and bot == bots[0]:
                        trace.append(r.points)
                        misses += r.decisions.get("value_miss", 0)
                    if slot.log_fights:
                        from stsbot.train.real_builder import fight_log_lines
                        logged.extend(fight_log_lines(r, seed, slot.cfg.mcts))
                bot_seconds[bot] = round(time.time() - t_bot, 2)
            playouts = played[bots[0]]
            lines.append({"seed": seed, "v": v, "kind": kind, "ops": [list(o) for o in ops], "made": made,
                          "climb": path, "state": state, "w4": round(w4, 7), "fast": fast, "fast_f": fast_f,
                          "seconds": round(time.time() - t, 1), "bot": bots[0], "bot_seconds": bot_seconds,
                          "playouts": playouts, **({"playouts_mcts": played["mcts1000"]} if len(bots) > 1 else {}),
                          **({"trace": trace, "policy": ctx["value_spec"], "value_miss": misses}
                             if slot.value_policy is not None else {})})


def _write(path: Path, lines: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
    tmp.replace(path)


def cmd_play(a):
    from stsbot import elastic
    out = OUT / a.name
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    gust = json.loads(a.gust) if a.gust else GEN_GUST
    if a.plan > 0:  # a game has a plan when its draw from [share - 0.5, share + 0.5] is above 0.5
        gust = {**gust, "plan": [a.plan - 0.5, a.plan + 0.5]}
    taste = json.loads(a.act4_taste) if a.act4_taste else ACT4_TASTE
    steps = [int(x) for x in a.climb_steps.split("-")]
    items = [{"key": f"s{seeds[i]}", "seeds": seeds[i:i + a.per_piece], "parts": str(parts), "gust": gust,
              "act4_taste": taste, "twins": a.twins, "climbs": a.climbs, "climb_twins": a.climb_twins,
              "playouts": a.playouts, "fast": a.fast, "climb_steps": steps, "point": a.point,
              **({"fights": str(out / "fights")} if a.log_fights else {})} for i in range(0, len(seeds), a.per_piece)]
    (out / "config.json").write_text(json.dumps({**{k: v for k, v in vars(a).items() if k != "func"}, "gust": gust,
                                                 "act4_taste": taste}, indent=1), encoding="utf-8")

    def summary(res):
        res = list(res.values()) if isinstance(res, dict) else list(res)
        n = sum(r["playouts"] for r in res)
        return (f"{sum(r['games'] for r in res)} games, {sum(r['variants'] for r in res)} variants, {n} playouts: "
                f"{sum(r['wins'] for r in res)} Hearts won, the computed W_4 expected {sum(r['expected'] for r in res):.1f}")

    elastic.run(out / "games", items, work, setup=setup, setup_args=(a.judge, a.log_fights, a.bot, a.act4_judge, a.judge_device, a.climb_net,
                                                                     a.value_policy, a.value_tau, a.tm_name, PLAY, a.cost_fights, a.danger_fights),
                cores=a.cores,
                summary=summary, log_every=120, name=f"{a.name} act 4")
    print(time.strftime("%H:%M"), f"done -> {parts}", flush=True)


def _keep(r: dict, cond: str) -> bool:
    """A data set's filter after a colon (name:cond+cond): bot=<bot> (the bot of its playouts; records without the
    field were MCTS 1000's), policy (act 4 played by the learnt policy), taste (by act 4's taste)."""
    for c in filter(None, cond.split("+")):
        if c.startswith("bot="):
            if r.get("bot", "mcts1000") != c[4:]:
                return False
        elif c in ("policy", "taste"):
            if ("policy" in r) != (c == "policy"):
                return False
        else:
            raise SystemExit(f"unknown data filter {c!r} (bot=<bot>, policy, taste)")
    return True


def load(names: list) -> list:
    """The variants of these data sets; a set with dropped.json (scripts/dump77.py filter: people's starts past the
    limits of a realistic run) loses every variant of those starts. A name may carry filters (_keep), e.g.
    h77e:bot=tm_ufast+policy."""
    rows = []
    for name in names:
        name, _, cond = name.partition(":")
        drop = OUT / name / "dropped.json"
        drop = set(json.loads(drop.read_text(encoding="utf-8"))["ids"]) if drop.exists() else set()
        for p in sorted((OUT / name / "parts").glob("*.jsonl")):
            with open(p, encoding="utf-8") as f:
                part = [json.loads(x) for x in f if x.strip()]
            rows += [r for r in part if (not drop or (r.get("human") or {}).get("id") not in drop) and _keep(r, cond)]
    return rows


def accuracy(pred: np.ndarray, wins: np.ndarray, k: np.ndarray) -> dict:
    """A predictor against the playouts: means, Brier per playout, and on states with k >= 2 the error against the true
    chance with the playouts' noise taken out, and the share of the true chance's variance explained."""
    m = wins / k
    out = {"n": int(len(k)), "playouts": int(k.sum()), "pred": float((pred * k).sum() / k.sum()),
           "real": float(wins.sum() / k.sum())}
    out["brier"] = float(((pred ** 2) * (k - wins) + ((1 - pred) ** 2) * wins).sum() / k.sum())
    out["logloss"] = log_loss(pred, wins, k)
    out["auc"] = auc(pred, wins, k)
    out["cal_a"], out["cal_b"] = calibration(pred, wins, k)
    c = out["real"]
    out["brier_const"] = float(((c ** 2) * (k - wins) + ((1 - c) ** 2) * wins).sum() / k.sum())
    two = k >= 2
    if two.sum() >= 20:
        mm, kk, pp = m[two], k[two], pred[two]
        noise = mm * (1 - mm) / (kk - 1)
        mse = float(np.mean((pp - mm) ** 2 - noise))
        var = float(np.var(mm) - np.mean(noise))
        out.update(states2=int(two.sum()), rmse_true=math.sqrt(max(mse, 0.0)), var_true=var,
                   r2_true=(1 - mse / var) if var > 0 else float("nan"))
    return out


def log_loss(pred: np.ndarray, wins: np.ndarray, k: np.ndarray) -> float:
    """Log loss per playout of a predictor against the playouts (P clipped to [1e-6, 1 - 1e-6])."""
    p = np.clip(np.asarray(pred, dtype=float), 1e-6, 1 - 1e-6)
    return float(-(wins * np.log(p) + (k - wins) * np.log(1 - p)).sum() / k.sum())


def auc(pred: np.ndarray, wins: np.ndarray, k: np.ndarray) -> float:
    """The chance that a won playout's state has a higher forecast than a lost one's (ties count half): how well the
    forecast orders the states, whatever its level (a forecast shifted up or down by the same logit keeps its AUC)."""
    pred, pos = np.asarray(pred, dtype=float), np.asarray(wins, dtype=float)
    neg = np.asarray(k, dtype=float) - pos
    P, N = pos.sum(), neg.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    order = np.argsort(pred, kind="mergesort")
    p, pw, nw = pred[order], pos[order], neg[order]
    starts = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
    gp, gn = np.add.reduceat(pw, starts), np.add.reduceat(nw, starts)
    below = np.cumsum(gn) - gn
    return float((gp * (below + 0.5 * gn)).sum() / (P * N))


def calibration(pred: np.ndarray, wins: np.ndarray, k: np.ndarray) -> tuple:
    """(intercept, slope) of the logistic fit of the playouts' results on logit(forecast): slope 1 and intercept 0 for a
    calibrated forecast; a slope below 1 means its spread is too wide (overconfident), the intercept is its level error
    in logits. A measure only: the networks never get rescaled by it (the user's rule of 2026-11-18)."""
    p = np.clip(np.asarray(pred, dtype=float), 1e-6, 1 - 1e-6)
    x, w1 = np.log(p / (1 - p)), np.asarray(wins, dtype=float)
    kk = np.asarray(k, dtype=float)
    a, b = 0.0, 1.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + b * x)))
        r, h = w1 - kk * q, kk * q * (1 - q)
        H = np.array([[h.sum(), (h * x).sum()], [(h * x).sum(), (h * x * x).sum()]])
        try:
            da, db = np.linalg.solve(H, np.array([r.sum(), (r * x).sum()]))
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        a, b = a + da, b + db
        if max(abs(da), abs(db)) < 1e-9:
            break
    return float(a), float(b)


def paired_log_loss(p_new: np.ndarray, p_old: np.ndarray, wins: np.ndarray, k: np.ndarray, keys) -> tuple:
    """(new minus old log loss per playout, its standard error clustered by keys (a start's rows together), clusters)."""
    def ll(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return -(wins * np.log(p) + (k - wins) * np.log(1 - p))
    d = ll(p_new) - ll(p_old)
    mean = float(d.sum() / k.sum())
    clusters = {}
    for di, ki, key in zip(d, k, keys):
        c = clusters.setdefault(key, [0.0, 0.0])
        c[0] += di
        c[1] += ki
    r = np.array([dd - mean * kk for dd, kk in clusters.values()])
    se = float(math.sqrt((r ** 2).sum()) / k.sum()) if len(r) > 1 else float("nan")
    return mean, se, len(clusters)


def fmt_acc(name: str, x: dict) -> str:
    s = (f"{name}: {x['n']} states, {x['playouts']} playouts; predicted {x['pred']:.4f}, real {x['real']:.4f}; "
         f"Brier {x['brier']:.4f} (constant {x['brier_const']:.4f})")
    if "rmse_true" in x:
        s += (f"; on {x['states2']} states with 2+ playouts: error against the true chance {x['rmse_true']:.4f}, "
              f"explains {100 * x['r2_true']:.1f}% of its variance (true sd {math.sqrt(max(x['var_true'], 0)):.4f})")
    if "logloss" in x:
        s += f"; log loss {x['logloss']:.5f}"
    if "auc" in x and x["auc"] == x["auc"]:
        s += f"; AUC {x['auc']:.4f}"
    if "cal_b" in x and x["cal_b"] == x["cal_b"]:
        s += f"; slope {x['cal_b']:.3f}, intercept {x['cal_a']:+.3f}"
    return s


def cmd_report(a):
    names = (a.sources or a.name).split(",")
    rows = [x for x in load(names) if x["playouts"]]
    out = []
    if not rows:
        print("no variants yet")
        return
    k = np.array([len(x["playouts"]) for x in rows], dtype=float)
    wins = np.array([sum(p[0] for p in x["playouts"]) for x in rows], dtype=float)
    w4 = np.array([x["w4"] for x in rows])
    fast = np.array([np.mean(x["fast"]) if x.get("fast") else np.nan for x in rows])
    kinds = np.array([x["kind"] for x in rows])
    m = wins / k
    out.append(f"{len(rows)} variants of {len({x['seed'] for x in rows})} games, {int(k.sum())} playouts, "
               f"{int(wins.sum())} Hearts won ({wins.sum() / k.sum():.4f})")
    for kind in KINDS:
        sel = kinds == kind
        if sel.any():
            bins = [(m[sel] == 0).mean(), ((m[sel] > 0) & (m[sel] < 0.25)).mean(), ((m[sel] >= 0.25) & (m[sel] < 0.5)).mean(),
                    (m[sel] >= 0.5).mean()]
            out.append(f"  {kind}: {int(sel.sum())} variants, real win rate {wins[sel].sum() / k[sel].sum():.4f}; "
                       f"share with 0 wins {bins[0]:.3f}, below 0.25 {bins[1]:.3f}, 0.25-0.5 {bins[2]:.3f}, 0.5+ {bins[3]:.3f}")
    preds = [("The computed W_4 (stsbot.strategy.boss_step.values_w4, the run's judge)", w4)]
    if np.isfinite(fast).sum() >= 20:
        preds.append(("The fast playouts (the engine plays act 4, the judge draws its fights)", fast))
    if a.calib:  # the fast playouts again, each fight's P(win) through a judge's calibration (fight_judge.py calib)
        import slaythespire as sts
        from stsbot.strategy import judge as J
        cal = getattr(J.load(a.calib), "calib", None) or {}
        order = [cal.get(int(sts.MonsterEncounter.SHIELD_AND_SPEAR)), cal.get(int(sts.MonsterEncounter.THE_HEART))]

        def calibrated(ps):
            v = 1.0
            for c, q in zip(order, ps):
                if c is not None:
                    q = min(max(q, 1e-7), 1 - 1e-7)
                    q = 1 / (1 + math.exp(-(c[0] + c[1] * math.log(q / (1 - q)))))
                v *= q
            return v if len(ps) == 2 else 0.0
        fc = np.array([np.mean([calibrated(f) for f in x["fast_f"]]) if x.get("fast_f") else np.nan for x in rows])
        if np.isfinite(fc).sum() >= 20:
            preds.append((f"The fast playouts with {a.calib}'s calibration (lines with fast_f only)", fc))
    for title, pred in preds:
        ok = np.isfinite(pred)
        pr, wi, kk, ki = pred[ok], wins[ok], k[ok], kinds[ok]
        out.append("")
        out.append(title + ":")
        out.append("  " + fmt_acc("all", accuracy(pr, wi, kk)))
        for kind in KINDS:
            sel = ki == kind
            if sel.sum() >= 20:
                out.append("  " + fmt_acc(kind, accuracy(pr[sel], wi[sel], kk[sel])))
        qs = np.quantile(pr, np.linspace(0, 1, 11))
        out.append("  by deciles of the prediction: [prediction range] predicted / real (playouts)")
        for i in range(10):
            sel = (pr >= qs[i]) & ((pr < qs[i + 1]) if i < 9 else (pr <= qs[i + 1]))
            if sel.any():
                out.append(f"    [{qs[i]:.4f}, {qs[i + 1]:.4f}] {(pr[sel] * kk[sel]).sum() / kk[sel].sum():.4f} / "
                           f"{wi[sel].sum() / kk[sel].sum():.4f} ({int(kk[sel].sum())})")
    out.append("")
    for name, idx in (("elite", 1), ("Heart", 2)):
        fs = [p[idx] for x in rows for p in x["playouts"] if p[idx] is not None]
        if not fs:
            continue
        q = np.array([f[0] for f in fs])
        won = np.array([f[1] for f in fs])
        ok = q == q
        kept = [f for f in fs if f[1]]
        line = (f"The judge at act 4's {name}: {len(fs)} fights, P(win) {q[ok].mean():.4f}, won {won.mean():.4f}, "
                f"Brier {np.mean((q[ok] - won[ok]) ** 2):.4f}")
        if kept:
            line += (f"; after a win the share kept {np.mean([f[3] for f in kept]):.3f} "
                     f"(the judge {np.mean([f[2] for f in kept if f[2] == f[2]]):.3f})")
        out.append(line)
        qq = np.quantile(q[ok], np.linspace(0, 1, 6))
        for i in range(5):
            sel = ok & (q >= qq[i]) & ((q < qq[i + 1]) if i < 4 else (q <= qq[i + 1]))
            if sel.any():
                out.append(f"    [{qq[i]:.3f}, {qq[i + 1]:.3f}] {q[sel].mean():.4f} / {won[sel].mean():.4f} ({int(sel.sum())})")
    secs = [x["seconds"] for x in rows]
    out.append("")
    out.append(f"{np.mean(secs):.1f} s per variant ({np.mean([s / max(1, len(x['playouts'])) for s, x in zip(secs, rows)]):.1f} "
               f"s per playout)")
    text = "\n".join(out)
    print(text)
    (OUT / a.name / "report.txt").write_text(text + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--name", required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--per-piece", type=int, default=8)
    p.add_argument("--twins", type=int, default=1)
    p.add_argument("--climbs", type=int, default=2)
    p.add_argument("--climb-twins", type=int, default=1, help="twins of each climbed deck")
    p.add_argument("--climb-steps", default="3-16")
    p.add_argument("--playouts", type=int, default=2)
    p.add_argument("--fast", type=int, default=8, help="fast playouts a variant (the fights drawn by the judge)")
    p.add_argument("--gust", default="", help="the generator's taste ranges (JSON); default the stronger generator")
    p.add_argument("--plan", type=float, default=0.0,
                   help="the share of the generator's games with a deck plan (stsbot.strategy.gust, setting plan)")
    p.add_argument("--act4-taste", default="", help="act 4's fixed policy (JSON taste); default ACT4_TASTE")
    p.add_argument("--judge", default=str(ROOT / "data" / "judge" / "j1g" / "judge.pt"))
    p.add_argument("--act4-judge", default="", help="act 4's judge (climbs, the computed W_4, act 4's policy, fast "
                   "playouts, the fights' P(win)); default --judge")
    p.add_argument("--judge-device", default="cpu",
                   help="where the workers' judges run: cuda puts every judge call on the card. On Windows the ROCm "
                        "build of torch multiplies small matrices on 6 threads whatever set_num_threads says, so CPU "
                        "workers there spend about 3/4 of their CPU in idle-spinning threads (PLAN 14.2, part 11)")
    p.add_argument("--value-policy", default="",
                   help="act 4's decisions by learnt values (stsbot.strategy.value_policy, before any rule): "
                        "'random' (iteration 0) or 'shop=a,b;elite=c,d;heart=e,f' (data/act4/models of "
                        "act4_value.py --point); each real playout notes the states at those points (trace)")
    p.add_argument("--value-tau", type=float, default=0.3,
                   help="the value policy's softmax temperature on logit(value); 0: the best option")
    p.add_argument("--climb-net", default="",
                   help="learnt W_4 networks (names in data/act4/models, comma-separated: their mean P) that pick the "
                        "climbs instead of the act 4 judge's computed W_4, so the playouts show where the value being "
                        "learnt errs on the decks it picks (the judge still plays act 4's policy)")
    p.add_argument("--log-fights", action="store_true")
    p.add_argument("--cost-fights", default="", help="a strategy name (stsbot.battle.DEEP_NAMES, e.g. tm) for the fights with a thief or Writhing Mass (stsbot.strategy.play.COST_MONSTERS) the bot would play otherwise (\"\": as their kind)")
    p.add_argument("--danger-fights", default="", help="hallway fights that start below an HP share of max HP by a strategy (stsbot.battle.DEEP_NAMES), \"tm@0.5\" in every act or \"tm@2=0.5,3=0.6\" per act (stsbot.strategy.play.danger_fight; \"\": off)")
    p.add_argument("--tm-name", default="tm", help="the version of tm that --bot tm and --bot both play (tm, tm3; "
                   "--bot tm_fast is --bot tm with tm_fast)")
    p.add_argument("--bot", default="tm", choices=("mcts1000", "tm", "tm_fast", "tm_ufast", "both"),
                   help="the bot of act 4's real fights: MCTS 1000, tm (stsbot.battle.DEEP_NAMES), or both on the same "
                        "seeds (playouts tm's, playouts_mcts MCTS 1000's)")
    p.add_argument("--point", default="start4", choices=("start4", "elite4", "heart4"),
                   help="act 4 start point: start4 (before campfire), elite4 (after shop), heart4 (after elite)")
    p.set_defaults(func=cmd_play)
    p = sub.add_parser("report")
    p.add_argument("--name", required=True)
    p.add_argument("--sources", default="")
    p.add_argument("--calib", default="", help="a calibrated judge (fight_judge.py calib): also the fast playouts with "
                   "its calibration of each fight")
    p.set_defaults(func=cmd_report)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
