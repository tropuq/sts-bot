"""Full-game evaluation of the joint training (PLAN.md 7.1, 14.2): the dev seeds, greedily.

    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --run joint1             # follow the run
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --run joint1 --once      # newest checkpoint only
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --run joint1 --step 1200 --seeds 500
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --run joint1 --step 1200 --set currency=strategic --variant currency
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --run joint1 --step 28932 --set eval.deep_kinds=2-boss,4-boss --variant deep2
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --run joint1 --step 28932 --variant rerun   # the same settings again
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --run joint1 --heuristic # baseline: the engine's
                                                                                  # heuristic outside battle
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --battle runs\\camp4\\checkpoints\\ckpt-<step>.pt --name camp4-heuristic --seeds 300
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --battle <battle ckpt> --strategic <strategic ckpt> --like joint6 --name ours
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --battle <battle ckpt> --ziegler models\\heart1.pt --like joint6 --name heart1s
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --mcts 1000 --ziegler models\\heart1.pt --name heart1-mcts --seeds 200
    .venv\\Scripts\\python.exe -m stsbot.train.game_eval --mcts 1000 --ziegler models\\heart1.pt --deck-net data\\builder\\hb6\\builder-30208.pt --name hb6-cards --seeds 200

A strategic checkpoint plays A20 games on the seeds first_seed.. (the same as the heart1 batch
dev-heart1-500-a20-fixed, so the results pair up seed by seed) with the run's newest battle
checkpoint (a variant: the one its plain evaluation played), without exploration. The games go to data/runs/<run>-games-<step>/ (every table but
the in-battle steps, for the dashboard's Runs tab) and one line to runs/<run>/strategic/evals.jsonl:
Heart kills with a 95% interval, how far the games got, and the pairs with heart1 when its batch is
on this machine (an exact sign test on the seeds only one side won). Following a run, it waits
games.eval.interval_factor times the last evaluation's length before the next (within min_minutes
and max_minutes; --every-minutes gives a fixed wait). With --rounds (a joint run's launcher,
stsbot.train.rounds) it plays the strategic and battle checkpoints of each evaluation round instead,
at the same time as the battle evaluator.

Without --run it plays a baseline outside any training run: --battle's network in the fights and the
engine's heuristic outside them (or --strategic's network, or with --ziegler Ziegler's heart1 network),
with the default settings or (--like) those of a run. Its games go to
data/runs/games-baseline-<name>/ and its line to data/testsets/games-baselines.jsonl.

With --mcts Ziegler's search alone plays every fight on fair copies (--battle is then not needed, unless our
strategic network plays). With --ziegler and --deck-net the learned deck builder's network makes the decisions of
--deck-net-kinds, card rewards by default (stsbot.strategy.deck_net), and Ziegler's network the others. The line
counts them and how often the two networks differ. With --strategic instead of --ziegler our strategic network
makes the others (no Ziegler anywhere). Set --search-threads and --concurrent to the cores the job has.

The batch's progress.json is a stsbot.progress.Progress over its games (the end from the last games' pace), so a
queued batch gives `resources.py submit --progress data\\runs\\<batch>` (a baseline: games-baseline-<name>).
One process uses fewer cores than --search-threads (the decisions outside fights and the networks run in one
thread): measure it, and give several batches with --first-seed instead of one with many threads.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from stsbot.train.common import DATA, Run, append_jsonl, camp_device, checkpoint_label, dump_json, git_commit, now_utc, read_jsonl
from stsbot.progress import Progress


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def sign_test(b: int, c: int) -> float:
    """Two-sided exact sign test on b against c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def heart1_outcomes(batch: str) -> dict[int, str]:
    """seed -> outcome of the heart1 batch, when it is on this machine."""
    d = DATA / batch / "runs"
    if not d.exists():
        return {}
    import pyarrow.parquet as pq
    out = {}
    for p in d.glob("*.parquet"):
        t = pq.read_table(p, columns=["seed", "outcome"]).to_pydict()
        out.update(zip(t["seed"], t["outcome"]))
    return out


def summarize(results: list, heart1: dict) -> dict:
    n = len(results)
    ok = [r for r in results if r.error is None]
    hearts = sum(r.won for r in ok)
    lo, hi = wilson(hearts, len(ok))
    s = {"n": n, "errors": n - len(ok), "hearts": hearts, "heart_rate": hearts / max(1, len(ok)),
         "heart_ci95": [lo, hi], "act3_victories": sum(r.outcome == "act3" for r in ok),
         "mean_floor": sum(r.floor for r in ok) / max(1, len(ok)),
         "reach_act2": sum(r.act >= 2 for r in ok) / max(1, len(ok)),
         "reach_act3": sum(r.act >= 3 for r in ok) / max(1, len(ok)),
         "reach_act4": sum(r.act >= 4 for r in ok) / max(1, len(ok))}
    pairs = [(r.won, heart1[r.seed] == "heart") for r in ok if r.seed in heart1 and heart1[r.seed] != "error"]
    if pairs:
        only_us = sum(a and not b for a, b in pairs)
        only_h1 = sum(b and not a for a, b in pairs)
        s["heart1"] = {"pairs": len(pairs), "hearts": sum(b for _, b in pairs), "ours": sum(a for a, _ in pairs),
                       "only_ours": only_us, "only_heart1": only_h1, "p": sign_test(only_us, only_h1)}
    return s


def apply_overrides(gs: dict, overrides: dict) -> dict:
    """--set over the games settings: a dotted key sets a nested one (eval.deep_kinds=["2-boss"]).
    A training key with its own copy under eval would change nothing here, so it is refused."""
    for key, v in overrides.items():
        keys = key.split(".")
        if len(keys) == 1 and key in gs.get("eval", {}):
            raise ValueError(f"{key} is a training setting; the evaluation reads eval.{key}")
        d = gs
        for k in keys[:-1]:
            if not isinstance(d.get(k), dict):
                d[k] = {}
            d = d[k]
        d[keys[-1]] = v
    return gs


def plain_battle_step(evals: list[dict], step: int) -> int | None:
    """The battle checkpoint the plain evaluation of this strategic step played (None: no such
    evaluation, or a frozen battle network)."""
    plain = next((x for x in evals if x["step"] == step and not x.get("variant")), None)
    label = (plain or {}).get("battle_checkpoint", "")
    return int(label[len("ckpt-"):]) if label.startswith("ckpt-") else None


def evaluate(cfg: dict, battle: dict | None, strat: dict | None, seeds: list[int], device: str, concurrent: int,
             batch, evals_file, train_run: str | None, heuristic: bool = False, variant: str | None = None,
             overrides: dict | None = None, ziegler: str | None = None, ziegler_decisions: tuple = (),
             ziegler_acts: tuple = (), mcts: int = 0, deck_net: str | None = None,
             deck_net_kinds: tuple = ("cards",), deck_net_acts: tuple = (), deck_net_no_skip: tuple = (),
             deck_net_shop_first: tuple = (), deck_net_horizon: tuple = (), deck_net_fair_rest: float | None = None,
             deck_net_relic_skip: bool = True, deck_net_replan: bool = False, last_keys: bool = False) -> dict:
    """Play the seeds and write the batch and one results line. battle and strat are checkpoint lines
    ({"step", "path", ...}); without strat (or with heuristic) the engine's heuristic decides outside
    battle, and with ziegler (a heart1 checkpoint) Ziegler's network: in every decision, or with
    ziegler_decisions only in those kinds (stsbot.strategy.ziegler.KINDS) and strat's network in the rest
    (with ziegler_acts as well: only in those acts).
    overrides change games settings for this evaluation, which is then the variant `variant` (its own
    batch, and the line says which). Every fight's bot and the battle network's P(win) at its start go to
    the batch's fights.jsonl (PLAN.md 14.2, stage 0: how well the network predicts the fights). With mcts
    Ziegler's search plays the fights; with ziegler and deck_net the deck builder's network decides deck_net_kinds
    (with deck_net_acts: only in those acts; in the acts of deck_net_no_skip it takes a card of every card reward)."""
    from stsbot.nn.strategic_net import Reward, StrategicEvaluator
    from stsbot.strategy.runner import BattleEvaluator, run_games
    from stsbot.train.game_common import (TableSink, game_config, game_settings, hint_model, load_battle,
                                          load_strategic, make_slots)
    gs = apply_overrides(game_settings(cfg), overrides or {})
    if ziegler and not ziegler_decisions:
        strat, gs["hint"] = None, False  # nothing of our strategic network plays
    heuristic = heuristic or strat is None
    from stsbot.strategy.hint import N_HINT_BOSSES, N_HINT_PROJECTED
    from stsbot.train.game_common import net_config
    battle_eval = BattleEvaluator(load_battle(battle["path"], device) if battle else None, device)
    # With hint_bosses (and hint_projection) a checkpoint trained without them plays with zero weights for them.
    widen = net_config(gs)["hint"] if gs.get("hint") and gs.get("hint_bosses") else None
    strat_eval = StrategicEvaluator(None if heuristic else load_strategic(strat["path"], device, widen), device)
    if not heuristic and strat_eval.net.cfg.hint and not gs.get("hint"):
        gs["hint"] = True  # a checkpoint trained with the hint plays with it
    if not heuristic and strat_eval.net.cfg.hint in (N_HINT_BOSSES, N_HINT_PROJECTED):
        gs["hint_bosses"] = True
    if not heuristic and strat_eval.net.cfg.hint == N_HINT_PROJECTED and not gs["hint_projection"].get("draws"):
        gs["hint_projection"] = {**gs["hint_projection"], "draws": 2}
    gcfg = game_config(gs, training=False)
    gcfg.heuristic_share = 1.0 if heuristic else 0.0
    gcfg.detail_every = int(gs["eval"].get("detail_every", 1))  # every game keeps its fights' actions for the dashboard replay (--set eval.detail_every=N: every Nth, 0: none)
    # every game reseeds the bot's own generators from its seed, so a seed plays the same game whichever slot plays it
    # and whatever that slot played before (--set eval.game_rng=false: the slot's generators run on, as before 2026-11-11)
    gcfg.game_rng = bool(gs["eval"].get("game_rng", True))
    if ziegler:
        gcfg.ziegler, gcfg.ziegler_device, gcfg.ziegler_decisions = ziegler, device, tuple(ziegler_decisions)
        gcfg.ziegler_acts = tuple(ziegler_acts)
    gcfg.mcts = mcts
    gcfg.mcts_weights = {k: float(v) for k, v in (gs["eval"].get("mcts_weights") or {}).items()}
    if deck_net:
        gcfg.deck_net, gcfg.deck_net_kinds, gcfg.deck_net_acts = deck_net, tuple(deck_net_kinds), tuple(deck_net_acts)
        gcfg.deck_net_no_skip, gcfg.deck_net_shop_first = tuple(deck_net_no_skip), tuple(deck_net_shop_first)
        gcfg.deck_net_horizon = tuple(deck_net_horizon)
        gcfg.deck_net_fair_rest, gcfg.deck_net_relic_skip = deck_net_fair_rest, deck_net_relic_skip
        gcfg.deck_net_replan = deck_net_replan
    gcfg.last_keys = bool(ziegler and last_keys)
    reward = Reward(**gs["reward"]).vector()
    slots = make_slots(concurrent, gcfg, battle_eval, cfg, reward, 0, record=False, battle_temperature=0.0)
    if gs["eval"].get("plan_under_search"):
        # --set eval.plan_under_search=true: tm's fights plan and value every decision, as before 2026-11-12, though
        # the search alone picks (the same moves; other fights' network calls are batched as then)
        for s in slots:
            s.battle.plan_under_search = True
    if gs.get("fights") == "judge":  # N2 step e's gate: the fight judge draws every fight (--set fight_judge=<judge.pt>)
        if not gs.get("fight_judge"):
            raise SystemExit("--set fights=judge needs --set fight_judge=<a fight judge's judge.pt>")
        from stsbot.strategy import judge as J
        fj = J.load(gs["fight_judge"], "cpu")
        for s in slots:
            s.fight_judge = fj
    step = -1 if heuristic else strat["step"]
    label = ("heart1" if ziegler and not ziegler_decisions else "heuristic" if heuristic
             else (strat.get("label") or checkpoint_label(step)))
    if deck_net:
        label = f"{label}+deck:" + ",".join(f"{Path(d).parent.name}/{Path(d).stem}" for d in deck_net.split(","))
        if deck_net_acts:
            label += "@" + "".join(str(a) for a in deck_net_acts)
        if deck_net_no_skip:
            label += "-noskip" + "".join(str(a) for a in deck_net_no_skip)
        if deck_net_shop_first:
            label += "-shopfirst:" + ",".join(deck_net_shop_first)
        if deck_net_horizon:
            label += "-horizon:" + ",".join(f"{a}:{b}" for a, b in deck_net_horizon)
        if deck_net_fair_rest is not None:
            label += f"-fairrest{deck_net_fair_rest:g}"
        if not deck_net_relic_skip:
            label += "-relicnoskip"
        if deck_net_replan:
            label += "-replan"
    if gcfg.last_keys:
        label += "-lastkeys"
    battle_label = (f"mcts{mcts}" if mcts else
                    (battle.get("label") or ("frozen" if battle.get("frozen") else checkpoint_label(battle["step"])))
                    if battle else "heuristic")
    meta = {"batch": batch.name, "status": "running", "kind": "games", "source": "eval",
            "agent": {"name": "ziegler" if ziegler and not ziegler_decisions else "heuristic" if heuristic
                      else "strategic", "battle": battle_label, **({"ziegler": ziegler} if ziegler else {}),
                      **({"ziegler_decisions": list(ziegler_decisions)} if ziegler_decisions else {}),
                      **({"ziegler_acts": list(ziegler_acts)} if ziegler_acts else {}),
                      **({"mcts": mcts} if mcts else {}),
                      **({"mcts_weights": gcfg.mcts_weights} if mcts and gcfg.mcts_weights else {}),
                      **({"deck_net": deck_net, "deck_net_kinds": list(deck_net_kinds)} if deck_net else {}),
                      **({"deck_net_acts": list(deck_net_acts)} if deck_net_acts else {}),
                      **({"deck_net_no_skip": list(deck_net_no_skip)} if deck_net_no_skip else {}),
                      **({"deck_net_shop_first": list(deck_net_shop_first)} if deck_net_shop_first else {}),
                      **({"deck_net_horizon": [list(h) for h in deck_net_horizon]} if deck_net_horizon else {}),
                      **({"deck_net_fair_rest": deck_net_fair_rest} if deck_net_fair_rest is not None else {}),
                      **({"deck_net_relic_skip": False} if not deck_net_relic_skip else {}),
                      **({"deck_net_replan": True} if deck_net_replan else {}),
                      **({"last_keys": True} if gcfg.last_keys else {})},
            "agent_version": f"{label}+{battle_label}", "train_run": train_run, "checkpoint": label,
            "train_step": step, "train_hours": None if heuristic else strat.get("hours"), "games": len(seeds),
            "seed_start": seeds[0], "seed_set": "dev", "ascension": gs["ascension"], "created_at": now_utc(),
            "git_commit": git_commit(),
            **({"game_rng": True} if gcfg.game_rng else {}),
            **({"ascension_flags": gs["ascension_flags"]} if gs["ascension_flags"] is not None else {})}
    dump_json(batch / "meta.json", meta)
    sink = TableSink(batch, "eval", every_games=50, every_s=600)
    todo = iter(seeds)
    results = []
    t0 = time.time()
    # the job's estimate (resources.py submit --progress <batch>) and the dashboard's count, in one progress.json
    prog = Progress(batch, total=len(seeds), unit="games", name=batch.name, window=max(8, 2 * concurrent),
                    log_every=300)
    prog.extra.update(outcomes={"heart": 0}, updated_at=now_utc(), final=False)

    def next_game():
        s = next(todo, None)
        if s is None:
            return None
        info = {"batch": batch.name, "agent": meta["agent"]["name"], "agent_version": meta["agent_version"],
                "source": "eval", "seed_set": "dev", "seed": s, "ascension": gs["ascension"], "sims": mcts,
                "train_run": train_run, "checkpoint": label, "train_step": step,
                "train_hours": meta["train_hours"], "alpha": 1.0}
        return s, s, f"{batch.name}:{s}", info

    def search_stats():
        """The searches' counts over the slots, with the mean noise (se) in floors (None without a search)."""
        st = {}
        for g in slots:
            if getattr(g, "searcher", None) is not None:
                for k, v in g.searcher.stats.items():
                    st[k] = st.get(k, 0) + v
        if not st:
            return None
        n = sum(r.decisions.get(k, 0) for r in results for k in ("search", "search_heart"))
        changed = sum(r.decisions.get("search_changed", 0) for r in results)
        heart = sum(r.decisions.get("search_heart", 0) for r in results)
        return {**st, "searched": n, "changed": changed, "heart_changed": heart,
                "se_floors": st["se_sum"] / max(1, st["se_n"]) / (0.5 / 55)}

    def builder_stats():
        """How many decisions the deck judge saw and changed (None without one)."""
        judged = sum(r.decisions.get("builder_judged", 0) for r in results)
        if not judged:
            return None
        return {"judged": judged, "changed": sum(r.decisions.get("builder", 0) for r in results)}

    def deck_stats():
        """How many decisions the deck builder's network made and how often it differed from Ziegler's (None
        without one)."""
        n = sum(r.decisions.get("deck_net", 0) for r in results)
        if not n:
            return None
        count = lambda k: sum(r.decisions.get(k, 0) for r in results)
        return {"decisions": n, "no_card": count("deck_net_no_card"), "compared": count("deck_net_compared"),
                "differs": count("deck_net_differs")}

    def on_done(key, res):
        results.append(res)
        if res.error:
            print(f"seed {res.seed}: {res.error}", flush=True)
        sink.add(res.rows)
        for f in res.fights:
            if len(f) > 5:
                append_jsonl(batch / "fights.jsonl", {
                    "seed": res.seed, "kind": f[0], "won": bool(f[1]), "hp_lost": f[2], "floor": f[5], "bot": f[6],
                    "p_win_start": f[7], "value_start": f[8], "hp_start": f[9], "max_hp": f[10]})
        prog.extra.update(outcomes={"heart": sum(r.won for r in results)}, updated_at=now_utc())
        prog.step(1)
        if len(results) % 25 == 0:
            ss = search_stats()
            print(f"[{len(results)}/{len(seeds)}] hearts {sum(r.won for r in results)}, mean floor "
                  f"{sum(r.floor for r in results) / len(results):.1f}, {time.time() - t0:.0f} s"
                  + (f"; search changed {ss['changed']}/{ss['searched']} (Heart term {ss['heart_changed']}), "
                     f"noise {ss['se_floors']:.2f} floors" if ss else "")
                  + (f"; builder changed {bs['changed']}/{bs['judged']}" if (bs := builder_stats()) else "")
                  + (f"; deck net differs {ds['differs']}/{ds['compared']}" if (ds := deck_stats()) else ""), flush=True)

    run_games(slots, strat_eval, battle_eval, next_game, on_done, hint=hint_model(cfg, gs, device),
              cpu_threads=gs["eval"]["search_threads"])
    sink.flush()
    summary = summarize(results, heart1_outcomes(gs["eval"].get("heart1_batch", "")))
    meta.update(status="done", finished_at=now_utc(), duration_s=time.time() - t0, summary=summary)
    dump_json(batch / "meta.json", meta)
    prog.extra.update(outcomes={"heart": summary["hearts"]}, updated_at=now_utc(), final=True)
    prog.finish()
    line = {"step": step, "checkpoint": label, "battle_checkpoint": battle_label,
            "hours": None if heuristic else strat.get("hours"), "samples": None if heuristic else strat.get("samples"),
            "seeds": [seeds[0], seeds[-1]], "batch": batch.name, "summary": summary, "evaluated_at": now_utc(),
            "duration_s": time.time() - t0,
            **({"variant": variant or ("ziegler" if ziegler else "heuristic")} if heuristic or variant else {}),
            **({"ziegler_decisions": list(ziegler_decisions)} if ziegler_decisions else {}),
            **({"ziegler_acts": list(ziegler_acts)} if ziegler_acts else {}),
            **({"settings": overrides} if overrides else {}),
            **({"search": search_stats()} if search_stats() else {}),
            **({"builder": builder_stats()} if builder_stats() else {}),
            **({"deck_net": {"path": deck_net, "kinds": list(deck_net_kinds),
                             **({"acts": list(deck_net_acts)} if deck_net_acts else {}), **(deck_stats() or {})}}
               if deck_net else {})}
    append_jsonl(evals_file, line)
    h = summary.get("heart1")
    print(f"{label}: Heart {summary['hearts']}/{summary['n']} ({summary['heart_rate']:.1%}, 95% "
          f"{summary['heart_ci95'][0]:.1%}-{summary['heart_ci95'][1]:.1%}), mean floor {summary['mean_floor']:.1f}"
          + (f"; heart1 {h['hearts']}/{h['pairs']}, only ours {h['only_ours']}, only heart1 {h['only_heart1']}, "
             f"p = {h['p']:.3f}" if h else "") + f"; {time.time() - t0:.0f} s", flush=True)
    return line


def baseline_config(battle: str, hint: bool, bosses: bool = False, projected: bool = False,
                    like: str | None = None) -> dict:
    """Settings for a game evaluation outside any training run: the camp's planner and the game defaults,
    or (like) the settings of that run, its evaluation's fight strategies included."""
    import copy
    from stsbot.train.camp import DEFAULTS
    from stsbot.train.game_common import GAME_DEFAULTS
    if like:
        cfg = copy.deepcopy(Run(like).config)
    else:
        cfg = copy.deepcopy(DEFAULTS)
        cfg["games"] = copy.deepcopy(GAME_DEFAULTS)
    cfg["games"]["hint"] = hint
    cfg["games"]["hint_bosses"] = bosses
    if projected:
        cfg["games"]["hint_projection"]["draws"] = 2
    cfg["trainer"]["init_from"] = battle
    return cfg


def eval_interval(ec: dict, duration_s: float) -> float:
    """Seconds to wait after an evaluation that took duration_s: interval_factor times its length,
    within min_minutes..max_minutes, so a cheap evaluation comes often and a slow one cannot take over
    the machine; the fixed every_minutes when interval_factor is 0."""
    if not ec.get("interval_factor"):
        return 60.0 * ec["every_minutes"]
    return min(max(ec["interval_factor"] * duration_s, 60.0 * ec["min_minutes"]), 60.0 * ec["max_minutes"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None)
    ap.add_argument("--battle", default=None, help="without --run: this battle checkpoint (a baseline outside a run)")
    ap.add_argument("--strategic", default=None, help="without --run: this strategic checkpoint (default: the heuristic)")
    ap.add_argument("--name", default=None, help="without --run: the baseline's name (its batch games-baseline-<name>)")
    ap.add_argument("--ziegler", default=None, metavar="CKPT",
                    help="without --run: Ziegler's heart1 network outside battle (e.g. models/heart1.pt), "
                         "instead of --strategic")
    ap.add_argument("--ziegler-decisions", default=None, metavar="KINDS",
                    help="with --ziegler and --strategic: Ziegler's network only in these kinds of decisions, "
                         "comma-separated (neow, cards, rewards, path, rest, shop, boss_relic, event, card_select, other)")
    ap.add_argument("--ziegler-acts", default=None, metavar="ACTS",
                    help="with --ziegler and --strategic: Ziegler's network only in these acts, comma-separated "
                         "(every kind of decision there, or those of --ziegler-decisions), ours in the rest")
    ap.add_argument("--mcts", type=int, default=0, metavar="SIMS",
                    help="without --run: Ziegler's search alone plays every fight, on fair copies, with SIMS simulations per action")
    ap.add_argument("--deck-net", default=None, metavar="CKPT",
                    help="with --ziegler or --strategic: this deck builder's network (data/builder/<run>/builder-<n>.pt) decides --deck-net-kinds; "
                         "several, split by commas, decide together (the geometric mean of their values)")
    ap.add_argument("--deck-net-kinds", default="cards", metavar="KINDS",
                    help="what it decides, of cards (card rewards), card_select (upgrades and removals), boss_relic, shop")
    ap.add_argument("--deck-net-acts", default=None, metavar="ACTS",
                    help="only in these acts, comma-separated, Ziegler's network in the others (default: all)")
    ap.add_argument("--deck-net-no-skip", default=None, metavar="ACTS",
                    help="in these acts, comma-separated, the deck net takes a card of every card reward")
    ap.add_argument("--deck-net-shop-first", default=None, metavar="ITEMS",
                    help="at shops Ziegler's network buys these first, of potion, relic, comma-separated, the deck net the rest")
    ap.add_argument("--deck-net-horizon", default=None, metavar="A:B,...",
                    help="in act A the deck net weighs only the fights up to the boss of act B, e.g. 1:2 (default: all ahead)")
    ap.add_argument("--deck-net-fair-rest", type=float, nargs="?", const=0.4, default=None, metavar="SHARE",
                    help="with rest in --deck-net-kinds: resting counts its HP only in the fights up to the act's boss, and smith is "
                         "worth the mean upgrade plus SHARE (0.4) of the best one's lead (DeckPolicy.fair_rest)")
    ap.add_argument("--deck-net-relic-no-skip", action="store_true",
                    help="with boss_relic in --deck-net-kinds: the deck net takes one of the boss relics offered, never skips")
    ap.add_argument("--deck-net-replan", action="store_true",
                    help="with path in --deck-net-kinds: the path is picked anew at every node, at the HP and deck of now, though "
                         "the network's world binds it to the act's plan (promise)")
    ap.add_argument("--last-keys", action="store_true",
                    help="with --ziegler: the keys at their sure or last chance by rule, as in learning (options.key_rule: "
                         "the emerald key, the sapphire key at act 3's chest row, Recall at act 3's last rest row)")
    ap.add_argument("--like", default=None, metavar="RUN",
                    help="without --run: that run's settings instead of the defaults (its evaluation's fight "
                         "strategies, games.eval.deep_by_kind, included)")
    ap.add_argument("--search-threads", type=int, default=None,
                    help="threads for the searches that run beside the games (default: games.eval.search_threads)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--step", type=int, default=None, help="this strategic checkpoint, once")
    ap.add_argument("--battle-step", type=int, default=None,
                    help="with --step: this battle checkpoint of the run (default: the newest; for a --variant, "
                         "the one the plain evaluation of that step played, so the two pair up)")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--first-seed", type=int, default=None)
    ap.add_argument("--concurrent", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--heuristic", action="store_true", help="the engine's heuristic outside battle (a baseline)")
    ap.add_argument("--every-minutes", type=float, default=None)
    ap.add_argument("--rounds", action="store_true",
                    help="play the checkpoints of each evaluation round (stsbot.train.rounds), not on a clock")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="a games setting for this evaluation, dotted when nested (currency=strategic, "
                         "eval.deep_kinds=2-boss,4-boss); needs --variant")
    ap.add_argument("--variant", default=None, help="the name of an evaluation played with --set, or alone a replay with the same "
                         "settings, e.g. after an engine rebuild (its batch ends with it)")
    args = ap.parse_args(argv)
    if args.set and not args.variant:
        ap.error("--set plays a variant: name it with --variant")
    overrides = {}
    for kv in args.set:
        k, _, v = kv.partition("=")
        try:
            overrides[k] = json.loads(v)
        except ValueError:
            overrides[k] = v
    from stsbot.train.game_common import game_settings
    from stsbot.strategy.search import search_settings
    try:
        search_settings(apply_overrides(game_settings({}), dict(overrides))["eval"].get("search"))
    except ValueError as e:
        ap.error(str(e))

    import torch
    torch.set_num_threads(1)
    from stsbot.train.common import low_priority
    from stsbot.train.game_common import StrategicRun, battle_checkpoint, game_settings
    low_priority()
    if args.run is None:
        if not args.name or not (args.battle or (args.mcts and not args.strategic)):
            ap.error("--run, or --name and --battle (or --mcts) for a baseline outside a run")
        strat, hint, bosses, projected = None, False, False, False
        if args.strategic:
            ck = torch.load(args.strategic, map_location="cpu", weights_only=False)
            strat = {"step": ck.get("step", 0), "path": args.strategic, "hours": ck.get("hours"),
                     "samples": ck.get("samples"), "label": f"{ck.get('run')}:{checkpoint_label(ck.get('step', 0))}"}
            hint = bool(ck["net_config"].get("hint"))
            from stsbot.strategy.hint import N_HINT_BOSSES, N_HINT_PROJECTED
            bosses = ck["net_config"].get("hint") in (N_HINT_BOSSES, N_HINT_PROJECTED)
            projected = ck["net_config"].get("hint") == N_HINT_PROJECTED
            del ck
        zdec = tuple(k for k in (args.ziegler_decisions or "").split(",") if k)
        zacts = tuple(int(a) for a in (args.ziegler_acts or "").split(",") if a)
        from stsbot.strategy.ziegler import KINDS
        if any(a not in (1, 2, 3, 4) for a in zacts):
            ap.error("--ziegler-acts: acts are 1 to 4")
        if zacts and not zdec:
            zdec = KINDS
        if any(k not in KINDS for k in zdec):
            ap.error(f"--ziegler-decisions: kinds are {', '.join(KINDS)}")
        if zdec and not (args.ziegler and args.strategic):
            ap.error("--ziegler-decisions and --ziegler-acts need --ziegler and --strategic")
        if args.ziegler and args.strategic and not zdec:
            ap.error("--ziegler or --strategic, not both (or both with --ziegler-decisions)")
        from stsbot.strategy.deck_net import KINDS as DECK_KINDS
        deck_kinds = tuple(k for k in args.deck_net_kinds.split(",") if k)
        if any(k not in DECK_KINDS for k in deck_kinds):
            ap.error(f"--deck-net-kinds: kinds are {', '.join(DECK_KINDS)}")
        if args.deck_net and ((not args.ziegler and not args.strategic) or zdec):
            ap.error("--deck-net needs --ziegler or --strategic, without --ziegler-decisions")
        deck_acts = tuple(int(a) for a in (args.deck_net_acts or "").split(",") if a)
        deck_no_skip = tuple(int(a) for a in (args.deck_net_no_skip or "").split(",") if a)
        shop_first = tuple(k for k in (args.deck_net_shop_first or "").split(",") if k)
        horizon = tuple(tuple(int(x) for x in h.split(":")) for h in (args.deck_net_horizon or "").split(",") if h)
        if any(len(h) != 2 or h[0] not in (1, 2, 3) or not h[0] <= h[1] <= 3 for h in horizon):
            ap.error("--deck-net-horizon: pairs A:B of acts, A <= B <= 3")
        if any(k not in ("potion", "relic") for k in shop_first):
            ap.error("--deck-net-shop-first: items are potion, relic")
        if any(a not in (1, 2, 3, 4) for a in deck_acts):
            ap.error("--deck-net-acts: acts are 1 to 4")
        cfg = baseline_config(args.battle, hint, bosses, projected, args.like)
        if args.search_threads is not None:
            cfg["games"]["eval"]["search_threads"] = args.search_threads
        gs = game_settings(cfg)
        battle = None
        if args.battle:
            bck = torch.load(args.battle, map_location="cpu", weights_only=False)
            battle = {"step": bck.get("step", 0), "path": args.battle,
                      "label": f"{bck.get('run')}:{checkpoint_label(bck.get('step', 0))}"}
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(cfg.get("gpu_fraction", 0.07))
        first = args.first_seed if args.first_seed is not None else gs["eval"]["first_seed"]
        seeds = list(range(first, first + (args.seeds or gs["eval"]["seeds"])))
        evaluate(cfg, battle, strat, seeds, device, args.concurrent or gs["eval"]["concurrent"],
                 DATA / (f"games-baseline-{args.name}" + (f"-{args.variant}" if args.variant else "")),
                 DATA.parent / "testsets" / "games-baselines.jsonl", None, variant=args.variant, overrides=overrides,
                 ziegler=args.ziegler, ziegler_decisions=zdec, ziegler_acts=zacts, mcts=args.mcts,
                 deck_net=args.deck_net, deck_net_kinds=deck_kinds, deck_net_acts=deck_acts, deck_net_no_skip=deck_no_skip,
                 deck_net_shop_first=shop_first, deck_net_horizon=horizon, deck_net_fair_rest=args.deck_net_fair_rest,
                 deck_net_relic_skip=not args.deck_net_relic_no_skip, deck_net_replan=args.deck_net_replan,
                 last_keys=args.last_keys)
        return
    if args.variant and args.step is None:
        ap.error("--variant evaluates one checkpoint: give --step")
    run = Run(args.run)
    sr = StrategicRun(run)
    cfg = run.config
    gs = game_settings(cfg)
    ec = gs["eval"]
    device = camp_device(args.device or cfg.get("device", "cpu"))
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(cfg.get("gpu_fraction", 0.07))
    first = args.first_seed if args.first_seed is not None else ec["first_seed"]
    seeds = list(range(first, first + (args.seeds or ec["seeds"])))
    concurrent = args.concurrent or ec["concurrent"]
    battle = battle_checkpoint(run, cfg)
    if args.heuristic:
        evaluate(cfg, battle, None, seeds, device, concurrent, DATA / f"{run.name}-games-heuristic", sr.evals,
                 run.name, heuristic=True)
        return
    if args.step is not None:
        line = next((c for c in read_jsonl(sr.dir / "checkpoints.jsonl") if c["step"] == args.step), None)
        if line is None:
            raise SystemExit(f"no strategic checkpoint {args.step}")
        battle_step = args.battle_step
        if battle_step is None and args.variant:
            battle_step = plain_battle_step(read_jsonl(sr.evals), args.step)
        if battle_step is not None:
            battle = run.checkpoint(battle_step)
            if battle is None:
                raise SystemExit(f"no battle checkpoint {battle_step}")
        batch = sr.eval_batch(line["step"])
        if args.variant:
            batch = batch.with_name(f"{batch.name}-{args.variant}")
        evaluate(cfg, battle, line, seeds, device, concurrent, batch, sr.evals, run.name, variant=args.variant,
                 overrides=overrides)
        return
    done = {x["step"] for x in read_jsonl(sr.evals) if not x.get("variant")}
    if args.rounds:
        from stsbot.train.rounds import newest_round
        handled = None
        while not run.stop_requested():
            rd = newest_round(run)
            if rd and rd["round"] != handled and rd.get("strategic"):
                if rd["strategic"]["step"] not in done:
                    evaluate(cfg, rd.get("battle") or battle_checkpoint(run, cfg), rd["strategic"], seeds, device,
                             concurrent, sr.eval_batch(rd["strategic"]["step"]), sr.evals, run.name)
                    done.add(rd["strategic"]["step"])
                handled = rd["round"]
            time.sleep(10)
        return
    next_at = 0.0
    while True:
        latest = sr.latest()
        # Step 0 is the untrained network (the workers play it with the heuristic); --once plays it anyway.
        if latest and latest["step"] not in done and (args.once or (latest["step"] > 0 and time.time() >= next_at)):
            t0 = time.time()
            evaluate(cfg, battle_checkpoint(run, cfg), latest, seeds, device, concurrent, sr.eval_batch(latest["step"]),
                     sr.evals, run.name)
            done.add(latest["step"])
            if args.once:
                return
            wait = 60 * args.every_minutes if args.every_minutes is not None else eval_interval(ec, time.time() - t0)
            next_at = time.time() + wait
            print(f"next evaluation in {wait / 60:.0f} min", flush=True)
        if args.once and latest is None:
            raise SystemExit("no strategic checkpoint yet")
        if args.once and latest and latest["step"] in done:
            print(f"{checkpoint_label(latest['step'])} is already evaluated")
            return
        if run.stop_requested():
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
