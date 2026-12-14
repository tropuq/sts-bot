"""Teach the deck builder's network in real games (PLAN.md 14.2, "Nauka sieci budowniczego w prawdziwych grach").

    python -u -m stsbot.train.real_builder --name rb1 --init data\\builder\\hb8\\builder-30208.pt --ziegler models\\heart1.pt --device cuda
    python -u -m stsbot.train.real_builder --name rm1 --init data\\builder\\hm1\\builder-5120.pt --kinds cards,card_select,boss_relic,shop,path,rest --device cuda

Without --ziegler no network of Ziegler's takes part (PLAN.md 14.2, "Mała gra czy pełne gry"): the network makes the
decisions of --kinds, our rules (options.rule_action: gold, keys, free potions) and the engine's heuristic the rest
(Neow, events, potions); fights are still Ziegler's search, which uses no network. A network of a map world
(heart_builder --set map=1) learns per fight: each fight below a boss has an output (13 per act), and the game's own
fights give their targets (won before the one it died in, lost in that one, none after it).

The small game (stsbot.strategy.builder) gives the network its first plan, but it has no map, hallways, elites,
HP between fights, shops or events. Here the whole game is real: Ziegler's network decides outside fights, his
search plays them on fair copies (stsbot.strategy.play, GameConfig.mcts), and the network takes the card rewards with
eps-uniform exploration (stsbot.strategy.deck_net). So there is nothing of the world left to model.

Each output of the network learns from the real game, like a fight of the small game but for the whole stretch up
to it: did the game get past that act's boss, and for the last output, did it kill the Heart. An output has no
target in a game that died before its stretch began. A decision is still taken by the product of the outputs ahead.

Games are played in an elastic pool (stsbot/elastic.py; output data/builder/<name>/games/, its control.json sets the
cores), one process per core, since one process is limited by Python's lock long before its searches fill the
cores. `--round` games a round, `--per-piece` per piece. A piece's decisions go to samples/<key>.json, read and
removed by the main process, so that the pool's results.jsonl stays small.

Evaluations play seeds `--first-seed`.. greedily, the seeds of the full-game batches, so evals.jsonl pairs up
with stsbot.train.game_eval's batches of heart1 alone. Files go to data/builder/<name>/: config.json, log.jsonl,
evals.jsonl, builder.pt and builder-<games>.pt, which game_eval --deck-net takes.

At each evaluation the sample buffer (and the held-out decisions) goes to buffer.pkl, so that a run going on from
another's weights (--init with --init-opt) can take its data too (--init-buffer): a new run starting with an empty
buffer learns its first rounds from a few hundred games alone (rm3 fell 28.4 -> 24.7 floors in 2048 games).
Without a saved buffer, --fill plays that many games with the starting weights into the buffer before learning.

PLAN.md 14.2, N1, N3 and N6 (2026-11-11): --carry-steps keeps a round's fraction of a learning step, --ema plays,
validates and saves a moving average of the weights, --temperature draws the learning games' options by softmax over
their values instead of eps, and --record-options keeps all options of a few decisions of each evaluation game.
N4: --ascension-mix turns groups of ascension modifiers off in a share of the learning games, with the modifiers as a new
input of the network (make_net asc); the evaluations stay on full A20.
N2 step b: with --fight-judge (stsbot.strategy.judge, scripts/fight_judge.py) the workers note each fight's start
(Game.fight_judge) and the judge's P(win) of them after the game, in one call, and a played fight's target in the buffer is --fight-judge-share * P(win) +
(1 - share) * its 0/1 result (judge_mix; the Heart with --fight-judge-heart): the noise of the fight's own luck leaves
the target, its expectation stays. The held-out decisions keep the 0/1 targets, so the validation compares with runs
without the judge; the training loss then has the soft targets' own entropy in it and does not compare.
N2 step e's gate: --eval-only --fight-model judge plays the evaluation's games with every fight drawn from the judge's
forecast instead of played (Game._judge_fight): do such games rank the decks of different deck builders as real games do?
N2 step c (1): --judge-input gives the network the fight judge's forecasts of the fights ahead for the deck after each option
(DeckPolicy.judge_forecasts: the boss ahead, the act's elites, the Heart at full HP) as a new input (make_net judge_in, a layer
starting at zero, so the starting weights play as they did); the judge's path goes into the world, so later evaluations of the
run's weights use the same judge.
S3 arm B (checklists/siec-strategiczna.md): --judge-games gives that share of the learning games, drawn from each seed, the
fast game: the --fight-judge draws every fight from its forecast (Game._judge_fight) instead of MCTS playing it, about 20
times cheaper a game; the evaluations stay played. Such games are marked fast, the judge's calibration lines count the
played games only, and --log-fights logs played fights only. With --fight-judge-share 0 the targets stay the results. A judge with the HP head (scripts/fight_judge.py
hp-head) draws the HP after each won fight from its distribution (--judge-hp dist, the default), not one mean value.
--judge-play 4-elite plays the act 4 elite in such games instead of drawing it (the judge never saw that fight).
S3 arm D: with --judge-win those games never lose a fight (fights=judge_win: the judge draws only the HP and the potions),
so every fight is reached; each fight's target is the judge's P(win) at its start, and a decision's loss on a later fight
is weighted by the chance of reaching that fight from it, the product of the forecasts of the fights between
(sure_targets, reach_weights). Such games are never held out: the validation keeps played games' 0/1 targets.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np


POTION_PRICE_KINDS = ("hallway", "elite", "boss", "event")  # stsbot.strategy.play.fight_kind's rooms


def parse_potion_price(spec: str):
    """--potion-price: "<factor>@<keys>" specs joined by "/", the first spec naming a fight wins; a key is an act ("2")
    or a fight kind of stsbot.strategy.play.fight_kind ("2-hallway", "3-boss", "4-elite"); no keys means acts 2-3. A
    single spec of acts only keeps the old (factor, acts) form, so jobs started before the fight kinds (2026-11-27 20:50)
    play as they did; anything else is a tuple of (factor, keys)."""
    specs = []
    for part in spec.split("/"):
        factor, _, keys = part.partition("@")
        ks = set()
        for k in (k.strip() for k in keys.split(",")):
            if not k:
                continue
            act, _, kind = k.partition("-")
            if not act.isdigit() or not 1 <= int(act) <= 4 or (kind and kind not in POTION_PRICE_KINDS):
                raise ValueError(f"--potion-price: {k!r} is neither an act nor <act>-<{'|'.join(POTION_PRICE_KINDS)}>")
            ks.add(k if kind else int(act))
        specs.append((float(factor), frozenset(ks) or frozenset((2, 3))))
    if len(specs) == 1 and all(isinstance(k, int) for k in specs[0][1]):
        return specs[0]
    return tuple(specs)


# ---------------------------------------------------------------------- the elastic pool's pieces

def game_setup(ziegler: str | None, sims: int, kinds: tuple = ("cards",), rest_rule: dict | None = None,
               judge: str | None = None, judge_kinds: str = "upgrade", ascension_flags: int | None = None,
               fight_judge: str | None = None, fight_model: str = "played", log_fights: bool = False,
               judge_hp: str = "dist", judge_play: str = "", tm_kinds: str = "", ziegler_kinds: str = "",
               ziegler_acts: str = "", tm_name: str = "tm", act3_policy: str = "", value_policy: str = "",
               act2_policy: str = "", detail: bool = False, cost_fights: str = "",
               danger_fights: str = "", fight_prices: bool = False, price_weights: str = "",
               potion_price: str = ""):
    """One game slot: Ziegler's network (or, without it, our rules and the engine's heuristic) outside the fights,
    his search in them, on this process's core. rest_rule: play.rest_rule's thresholds at campfires; judge: a battle
    checkpoint, whose deck judge (stsbot.strategy.deckjudge) picks the card of judge_kinds' decisions;
    ascension_flags: the games' modifiers, bit k-1 for level k's (None: all of A20's); fight_judge: a fight judge's
    weights (stsbot.strategy.judge), whose P(win) at each fight's start goes with the game (N2 step b); fight_model
    "judge": that judge draws every fight instead of the search playing it (N2 step e's gate, Game._judge_fight);
    judge_hp: GameConfig.judge_hp of the fights the judge draws (the HP after a win from its HP head, or the mean);
    judge_play: GameConfig.judge_play, the kinds of fight such games play instead ("4-elite", comma-separated);
    tm_kinds: the kinds of fight ("1-elite,4-boss") that tm plays (stsbot.battle.DEEP_NAMES, no network needed)
    instead of the search with sims simulations, tm_name the version of tm (tm, tm_fast, tm3); ziegler_kinds: with ziegler, his network makes only these kinds of
    decision (stsbot.strategy.ziegler.KINDS, "cards,path"), and our rules, network and route all the rest, as without
    him (GameConfig.ziegler_decisions; a measure of where heart1 is ahead, never in learning); ziegler_acts: with
    ziegler_kinds, only in these acts ("1" or "3,4"; GameConfig.ziegler_acts), our network's in the others."""
    from stsbot.nn.strategic_net import Reward, StrategicEvaluator
    from stsbot.strategy.deckjudge import judge_settings
    from stsbot.strategy.runner import BattleEvaluator
    from stsbot.train.game_common import fight_kinds, game_config, game_settings, load_battle, make_slots
    from stsbot.train.game_eval import baseline_config
    cfg = baseline_config(None, False)
    gs = game_settings(cfg)
    if ascension_flags is not None:
        gs = {**gs, "ascension_flags": ascension_flags}
    gcfg = game_config(gs, training=False)
    gcfg.heuristic_share = 1.0
    gcfg.ziegler, gcfg.ziegler_device = ziegler or None, "cpu"
    gcfg.ziegler_decisions = tuple(k for k in ziegler_kinds.split(",") if k) if ziegler else ()
    gcfg.ziegler_acts = tuple(int(a) for a in ziegler_acts.split(",") if a) if ziegler else ()
    gcfg.deck_net_kinds = tuple(kinds)
    gcfg.mcts = sims
    if tm_kinds:
        from stsbot.battle import deep_settings
        gcfg.deep_by_kind = {k: deep_settings(tm_name) for k in fight_kinds(tm_kinds)}
    if cost_fights:  # --cost-fights: the fights with a thief or Writhing Mass (play.COST_MONSTERS) by that strategy
        from stsbot.battle import deep_settings
        gcfg.cost_fights = deep_settings(cost_fights)
    if danger_fights:  # --danger-fights: hallways that start at low HP (play.danger_fight) by that strategy
        from stsbot.battle import deep_settings
        from stsbot.strategy.play import parse_danger
        name, gcfg.danger_hp = parse_danger(danger_fights)
        gcfg.danger_fights = deep_settings(name)
    if fight_model == "judge":
        if not fight_judge:
            raise ValueError("fight_model judge needs fight_judge")
        gcfg.fights = "judge"
    gcfg.judge_hp = judge_hp
    gcfg.judge_play = fight_kinds(judge_play)
    gcfg.rest_rule = rest_rule
    gcfg.game_rng = True  # a game plays the same in any worker, after any other game (else the heuristic's rng runs on)
    gcfg.detail = bool(detail)  # --detail: every in-battle action into the batch's steps table (the dashboard's move player)
    gcfg.builder = judge_settings({"kinds": judge_kinds}) if judge else None
    battle = BattleEvaluator(load_battle(judge, "cpu") if judge else None, "cpu")
    reward_vec = Reward(**gs["reward"]).vector()
    slot = make_slots(1, gcfg, battle, cfg, reward_vec, 0, record=False, battle_temperature=0.0)[0]
    if fight_judge:
        from stsbot.strategy import judge as J
        slot.fight_judge = J.load(fight_judge, "cpu")
    slot.log_fights = bool(log_fights)
    slot.fight_prices = bool(fight_prices)  # --fight-prices (CR0): post-fight values in the fights.jsonl records
    if act2_policy or act3_policy or value_policy:  # --act2-policy, --act3-policy, --value-policy: acts 2-4 by learnt values
        from stsbot.strategy import act2_policy as P2
        from stsbot.strategy import act3_policy as P3
        from stsbot.strategy import value_policy as VP
        slot.value_policy = P3.Chain(
            P2.Act2Policy(P2.load_nets(act2_policy, "cpu"), "cpu", 0.0) if act2_policy else None,
            P3.Act3Policy(P3.load_nets(act3_policy, "cpu"), "cpu", 0.0) if act3_policy else None,
            VP.ValuePolicy(VP.load_nets(value_policy, "cpu"), "cpu", 0.0) if value_policy else None)
    if price_weights:  # --price-weights (CR1): each fight's tm weights from the value policies' prices
        from stsbot.strategy.fight_prices import parse_parts
        parts = parse_parts(price_weights)
        if slot.value_policy is None:
            raise ValueError("--price-weights needs the value policies of acts 2-4 (--act2-policy, --act3-policy, --value-policy)")
        slot.price_weights = parts
    if potion_price:  # --potion-price <factor>@<acts or fight kinds>[/...]: tm's potion price times factor in those fights
        slot.potion_price = parse_potion_price(potion_price)
    return {"slot": slot, "battle": battle, "strategic": StrategicEvaluator(None, "cpu"), "weights": None,
            "flags0": gcfg.ascension_flags, "fights0": gcfg.fights, "_slot_base": (cfg, reward_vec)}


def game_work(ctx, item):
    """Summaries of the piece's games; their decisions, with the targets' raw material, go to item["dir"]."""
    from stsbot.strategy import deck_net
    from stsbot.strategy.runner import run_games
    slot = ctx["slot"]
    if item["weights"] != ctx["weights"]:
        deck_net.forget_policies()
        ctx["weights"] = item["weights"]
    slot.deck_net = deck_net.policy(item["weights"], "cpu")
    slot.path_net = deck_net.policy(item["path_weights"], "cpu") if item.get("path_weights") else None  # --path-weights
    if slot.path_net is not None and slot.path_net.world != slot.deck_net.world:  # main saves it in the run's world
        raise ValueError("--path-weights: a network of another world than the run's")
    slot.cfg.deck_net_horizon = tuple(tuple(p) for p in item.get("horizon", ()))  # --horizon (U2's test)
    slot.cfg.deck_net_horizon_kinds = tuple(item.get("horizon_kinds", ()))
    slot.cfg.deck_net_eps = item["eps"]
    slot.cfg.deck_net_explore = item.get("explore", 0.0)  # learning games only (an older pool's items have neither)
    slot.cfg.deck_net_fair_rest = item.get("fair_rest")
    slot.cfg.deck_net_node_samples = bool(item.get("node_samples"))  # learning games only (an older pool's items have none)
    slot.cfg.deck_net_random_paths = item.get("random_paths", 0.0)
    slot.cfg.deck_net_replan = bool(item.get("replan"))  # evaluations of --eval-replan
    slot.cfg.deck_net_judge_route = item.get("judge_route", "")  # evaluations of --judge-route
    slot.cfg.deck_net_judge_route_mode = item.get("judge_route_mode", "full")
    slot.cfg.deck_net_elite_veto = item.get("elite_veto", "")  # --elite-veto
    slot.cfg.deck_net_elite_veto_p = item.get("elite_veto_p", 0.7)
    slot.cfg.deck_net_temperature = item.get("temperature", 0.0)  # learning games of --temperature (N3)
    slot.cfg.deck_net_record = item.get("record", 0)  # evaluations of --record-options (N6)
    slot.cfg.deck_net_ppo = item.get("ppo", 0)  # learning games of --ppo (S8)
    slot.rng = random.Random(item["seeds"][0])
    flags = item.get("flags") or {}  # learning games of --ascension-mix (N4): their own modifiers, by seed
    ctx.setdefault("flags0", slot.cfg.ascension_flags)
    fast = set(item.get("judge_seeds") or ())  # learning games of --judge-games (S3 arm B): fights drawn by the judge
    ctx.setdefault("fights0", slot.cfg.fights)
    todo = iter(item["seeds"])
    games = []
    replays = {}  # --human: each game's HumanReplay by seed
    if item.get("human") and ctx.get("human_path") != item["human"]:
        runs = {}
        with open(item["human"], encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    runs[int(r["seed_played"])] = r
        ctx["human_runs"], ctx["human_path"] = runs, item["human"]
    sink = None
    if item.get("batch"):  # an evaluation's panel batch (stsbot.train.builder_batch): the games' recorder rows
        from stsbot.train.game_common import TableSink
        sink = TableSink(Path(item["batch"]), item["key"], every_games=1 << 30, every_s=1e12)

    def next_game():
        s = next(todo, None)
        if s is None:
            return None
        slot.cfg.ascension_flags = flags.get(str(s), ctx["flags0"])  # a game reads them at its start
        if item.get("human"):  # --human: this seed's person's decisions (none for a seed without his run)
            from stsbot.strategy.human_replay import HumanReplay
            run = ctx["human_runs"].get(int(s))
            slot.human = replays[s] = (HumanReplay(run, item.get("human_start") or None, item.get("human_after", "his"),
                                                   item.get("human_potions", "free"))
                                       if run is not None else None)
        else:
            slot.human = None
        # read at each fight; one slot plays one game at a time ("judge_win": --judge-win, S3 arm D)
        slot.cfg.fights = item.get("fast_mode", "judge") if s in fast else ctx["fights0"]
        stop = ({"stop_at": {item["stop_at"]}},) if item.get("stop_at") else ()  # --stop-at: up to an act's start
        if sink is not None:
            name = item["batch_name"]
            return (s, s, f"{name}:{s}", {"seed": s, "source": "real_builder", "batch": name, "agent": "real_builder",
                                          "agent_version": item.get("version"), "seed_set": "dev", "ascension": 20,
                                          "sims": int(slot.cfg.mcts or 0)}) + stop
        return (s, s, f"{item['key']}:{s}", {"seed": s, "source": "real_builder"}) + stop

    def on_done(seed, res):
        if sink is not None:
            sink.add(getattr(res, "rows", None) or {})
        judged = getattr(res, "judge_fights", None)
        if judged:  # N2 step b: the judge's P(win) at each fight's start, the game's fights in one call
            from stsbot.strategy import judge as J
            p, _ = J.predict(slot.fight_judge, J.concat([r for _, _, r in judged]))
            judged = [[a, f, round(float(q), 5), J.ROOMS[int(r.info[0, J.ROOM])]] for (a, f, r), q in zip(judged, p)]
        heart = ppo_heart_spec(res) if slot.cfg.deck_net_ppo else None  # before fight_log_lines takes the "_n"s
        logged = fight_log_lines(res, seed, slot.cfg.mcts)
        inputs = []
        for f in res.deck_inputs:
            x = {"cards": f["cards"], "relics": f["relics"], "scalars": f["scalars"].tolist()}
            if "path" in f:  # a map world's: the planned rooms, and the head of the game's half (Double Q, as the small game)
                x["path"], x["head"] = list(f["path"]), seed & 1
            inputs.append(x)
        games.append({"seed": seed, "floor": res.floor, "act": res.act, "outcome": res.outcome, "error": res.error,
                      "no_card": res.decisions.get("deck_net_no_card", 0), "decisions": res.decisions.get("deck_net", 0),
                      "map_fights": {str(a): n for a, n in res.map_fights.items()}, "inputs": inputs,
                      **({"options": res.deck_options} if res.deck_options else {}),
                      **({"ppo": res.ppo_options} if res.ppo_options else {}),
                      **({"judge": judged} if judged else {}),
                      **({"fight_log": logged} if logged else {}),
                      **({"ppo_heart": heart} if heart else {}),
                      **({"fast": True} if seed in fast else {}),
                      **({"start": start_record(res.stop_gc, seed)} if getattr(res, "stop_gc", None) is not None else {}),
                      **({"flags": flags[str(seed)]} if str(seed) in flags else {}),
                      **({"human": replays[seed].summary()} if replays.get(seed) is not None else {})})

    run_games([slot], ctx["strategic"], ctx["battle"], next_game, on_done, cpu_threads=1)
    if sink is not None:
        sink.flush()
    if item["dir"]:
        path = Path(item["dir"]) / f"{item['key']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(games), encoding="utf-8")
        os.replace(tmp, path)
    return [{**{k: g[k] for k in ("seed", "floor", "act", "outcome", "error", "no_card", "decisions")},
             **({"start": g["start"]} if "start" in g else {})} for g in games]


def start_record(gc, seed: int) -> dict:
    """--stop-at: the game's state at the act's start as a start record of scripts/act2_play.py --states (people's
    records' fields, human_act4.transplant's input), with the potions, all three keys, the boss and the floor; the frame
    of the same seed has the same map and bosses. Bottles: the bottled card is not exposed, so a card of its type."""
    import slaythespire as sts
    relics = [r.id.name for r in gc.relics]
    return {"frame_seed": int(seed), "id": f"own:{seed}", "split": "own", "act": int(gc.act), "floor": int(gc.floor_num),
            "deck": [[c.id.name, int(c.upgrade_count)] for c in gc.deck], "relics": relics,
            "relic_values": {r.id.name: int(r.data) for r in gc.relics},
            "bottled": {r: None for r in relics if r in ("BOTTLED_FLAME", "BOTTLED_LIGHTNING", "BOTTLED_TORNADO")},
            "hp": int(gc.cur_hp), "max_hp": int(gc.max_hp), "gold": int(gc.gold),
            "potions": [p.name for p in gc.potion_slots if p != sts.Potion.EMPTY_POTION_SLOT],
            "keys_run": {"red": bool(gc.red_key), "blue": bool(gc.blue_key), "green": bool(gc.green_key)},
            "boss": gc.boss.name}


def ppo_heart_spec(res) -> dict | None:
    """S8 (--ppo-judge): the Heart fight's start (a judge's spec) for PPO's reward, also when the judge drew the fight:
    fight_log_lines keeps the played fights only, so a fast game's Heart (--judge-games) would count as never reached.
    None without a Heart fight (or without --log-fights)."""
    for spec in getattr(res, "fight_log", ()):
        if spec.get("encounter") == "THE_HEART":
            return {k: v for k, v in spec.items() if k != "_n"}
    return None


def fight_log_lines(res, seed: int, mcts: int) -> list:
    """--log-fights (S2): each played fight's start with its result, as heart_builder logs them. The result is
    res.fights[_n], recorded after the fight with the floor the game is on then: a won act 3 boss has already moved
    the game on (to the second boss, or to act 4), so its record's floor is past the start's. Until 2026-11-12 such
    records were dropped, so older fights.jsonl have no won act 3 boss."""
    out = []
    for spec in getattr(res, "fight_log", ()):
        n = spec.pop("_n")
        f = res.fights[n] if n < len(res.fights) else None
        if f is None or f[6] in ("judge", "model", "outcome"):  # no result, or drawn rather than played
            continue
        if f[5] != spec["floor"] and not (f[1] and f[5] > spec["floor"]):  # not this fight's record
            continue
        won = bool(f[1])
        kept = (f[9] - f[2]) / max(1, f[10]) if won else 0.0
        out.append({**spec, "won": float(won), "kept": round(kept, 5),
                    "bot": f"mcts{mcts}" if f[6] == "mcts" else f[6], "seed": seed})
    return out


def widened_opt_state(state: dict, old_cfg: dict, net) -> dict:
    """An optimizer's saved state for a network widened with new layers (zero weights): the state belongs to the old
    network's parameters, matched by name, wherever make_net puts the new ones; theirs start without one."""
    from stsbot.strategy.builder import make_net
    old = [n for n, _ in make_net(**old_cfg).named_parameters()]
    now = {n: i for i, (n, _) in enumerate(net.named_parameters())}
    return {"state": {now[old[int(i)]]: v for i, v in state["state"].items()},
            "param_groups": [{**state["param_groups"][0], "params": list(range(len(now)))}]}


def ppo_reward(game: dict, bonus: float, heart: float | None = None) -> float:
    """S8's reward of a game (the session's decision 2026-11-12 23:35): bonus for each of acts 1-3 passed, plus the Heart:
    heart when given (the judge's P(win) at the Heart fight's start, 0 without one), else 1 when it was killed."""
    acts = min(max(int(game["act"]) - 1, 0), 3)
    return bonus * acts + (float(game["outcome"] == "heart") if heart is None else heart)


def ppo_ends(world: dict) -> list:
    """The outputs after which acts 1-3 are passed: each act's boss (act 3's second one in a world with it)."""
    from stsbot.strategy.builder import SECOND, fight_order
    order = fight_order(world)
    return [order.index(SECOND if a == 3 and world.get("act3_second") else a) for a in (1, 2, 3)]


def ppo_q(net, inputs: list, ends: list, bonus: float, device) -> np.ndarray:
    """The critic of S8 for these inputs (an option's state): the reward expected from there, from the network's chances
    of the fights ahead: bonus x the acts passed (each act's chance of being past its boss, 1 for one behind) plus the
    chance of winning every fight to the Heart. The mean of both heads of a map world's network."""
    import torch
    from stsbot.strategy.builder import PRE, batch
    out = []
    with torch.no_grad():
        for i in range(0, len(inputs), 2048):
            x = batch(inputs[i:i + 2048], device)
            h = net.body(*x[:4])
            at = torch.arange(net.outputs, device=h.device)
            behind = at < x[2][:, PRE:PRE + 1]
            q = 0.0
            heads = [net.head] + ([net.head2] if net.path else [])
            for hd in heads:
                cum = torch.sigmoid(hd(h)).masked_fill(behind, 1.0).cumprod(1)
                q = q + bonus * sum(cum[:, e] for e in ends) + cum[:, -1]
            out.append((q / len(heads)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def ppo_samples(games: list, played, ends: list, bonus: float, device, hearts: dict | None = None) -> list:
    """S8's samples of a round's learning games: per recorded decision (DeckPolicy.ppo_note) its options' inputs, the
    logits it was drawn by (base + bias), the option drawn and the advantage: the game's reward (ppo_reward; hearts: the
    judge's P(win) at the Heart's start by seed) minus the critic's value of the decision, the mean of its options' values
    (ppo_q) under the policy that drew. Each sample keeps its game's seed, its place among the game's decisions ("i",
    DeckPolicy.ppo_note) and its options' critic values ("q"), for --ppo-dump."""
    recs, rewards, seeds = [], [], []
    for g in games:
        if g.get("error") is not None or not g.get("ppo"):
            continue
        r = ppo_reward(g, bonus, None if hearts is None else hearts.get(g["seed"], 0.0))
        for it in g["ppo"]:
            if it is not None:
                recs.append(it)
                rewards.append(r)
                seeds.append(g["seed"])
    if not recs:
        return []
    flat, where = [], []
    for d, it in enumerate(recs):
        for k, opt in enumerate(it["options"]):
            for f in opt:
                flat.append(f)
                where.append((d, k))
    q = ppo_q(played, flat, ends, bonus, device)
    out = []
    for d, it in enumerate(recs):
        n = len(it["options"])
        qs = np.zeros(n)
        cnt = np.zeros(n)
        out.append({"options": it["options"], "base": np.asarray(it["base"], np.float64),
                    "bias": np.asarray(it["bias"], np.float64), "chosen": int(it["chosen"]), "kind": it["kind"],
                    "reward": rewards[d], "_q": qs, "_cnt": cnt, "seed": seeds[d], "i": it.get("i"),
                    "act": it.get("act"), "floor": it.get("floor")})
    for (d, k), v in zip(where, q):
        out[d]["_q"][k] += float(v)
        out[d]["_cnt"][k] += 1.0
    for x in out:
        z = x["base"] + x["bias"]
        p = np.exp(z - z.max())
        p /= p.sum()
        x["logp_old"] = float(np.log(max(p[x["chosen"]], 1e-12)))
        x["q"] = x.pop("_q") / np.maximum(x.pop("_cnt"), 1.0)
        x["value"] = float((p * x["q"]).sum())
        x["adv"] = x["reward"] - x["value"]
    return out


def ppo_dump(path, samples: list, games: list, hearts: dict | None) -> None:
    """V10 (checklists/siec-strategiczna.md, part V; --ppo-dump): a line per learning game with PPO's records of its
    decisions in their order ("i"), each with its options' critic values (ppo_q, "q"), the logits' two parts and the
    option drawn, and the game's end (act, floor, outcome, the judge's P(win) at the Heart's start, the reward), so that
    advantages at any lambda (GAE) can be measured offline. With --ppo-record above a game's decisions, all of them."""
    by = {}
    for x in samples:
        by.setdefault(x["seed"], []).append(x)
    with open(path, "a", encoding="utf-8") as f:
        for g in games:
            ds = by.get(g.get("seed"))
            if not ds:
                continue
            ds.sort(key=lambda x: -1 if x["i"] is None else x["i"])
            f.write(json.dumps({"seed": g["seed"], "act": g.get("act"), "floor": g.get("floor"), "outcome": g.get("outcome"),
                                "heart": None if hearts is None else hearts.get(g["seed"], 0.0), "reward": ds[0]["reward"],
                                "decisions": [{"i": x["i"], "kind": x["kind"], "act": x["act"], "floor": x["floor"],
                                               "chosen": x["chosen"], "base": [round(float(v), 4) for v in x["base"]],
                                               "bias": [round(float(v), 5) for v in x["bias"]],
                                               "q": [round(float(v), 6) for v in x["q"]]} for x in ds]}) + "\n")


def ppo_update(net, played, opt, samples: list, epochs: int, size: int, clip: float, entropy: float, rng, device) -> dict:
    """S8: PPO's clipped steps on the policy head of net (its bias of each option), the body's output from played (the
    weights that play, so the logits start where the games drew them); the advantages normalised over the round.
    Statistics of the steps: the clipped share, the mean KL to the drawing policy, the entropy, the loss."""
    import torch
    from stsbot.strategy.builder import batch
    if not samples:
        return {}
    adv = np.array([x["adv"] for x in samples])
    adv = (adv - adv.mean()) / max(float(adv.std()), 1e-8)
    stats = {"clipped": [], "kl": [], "entropy": [], "loss": []}
    order = list(range(len(samples)))
    for _ in range(epochs):
        rng.shuffle(order)
        for i in range(0, len(order), size):
            part = [samples[j] for j in order[i:i + size]]
            a = torch.tensor(adv[order[i:i + size]], dtype=torch.float32, device=device)
            flat, opt_of = [], []
            width = max(len(x["options"]) for x in part)
            for d, x in enumerate(part):
                for k, o in enumerate(x["options"]):
                    for f in o:
                        flat.append(f)
                        opt_of.append(d * width + k)
            with torch.no_grad():
                h = played.body(*batch(flat, device)[:4])
            b = net.policy_bias(h)
            idx = torch.tensor(opt_of, device=device)
            tot = torch.zeros(len(part) * width, device=device).index_add(0, idx, b)
            cnt = torch.zeros(len(part) * width, device=device).index_add(0, idx, torch.ones_like(b))
            base = torch.full((len(part), width), -1e9, device=device)
            for d, x in enumerate(part):
                base[d, :len(x["base"])] = torch.tensor(x["base"], dtype=torch.float32, device=device)
            z = base + (tot / cnt.clamp(min=1.0)).view(len(part), width)
            logp = torch.log_softmax(z, 1)
            chosen = torch.tensor([x["chosen"] for x in part], device=device)
            new = logp.gather(1, chosen[:, None])[:, 0]
            old = torch.tensor([x["logp_old"] for x in part], dtype=torch.float32, device=device)
            ratio = torch.exp(new - old)
            surr = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
            p = logp.exp()
            ent = -(p * logp.clamp(min=-1e4)).sum(1)
            loss = -surr.mean() - entropy * ent.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            stats["clipped"].append(float(((ratio.detach() - 1).abs() > clip).float().mean()))
            stats["kl"].append(float((old - new.detach()).mean()))
            stats["entropy"].append(float(ent.detach().mean()))
            stats["loss"].append(float(loss.detach()))
    return {k: float(np.mean(v)) for k, v in stats.items()}


def game_targets(game: dict, acts: list, outputs: int) -> list:
    """A real game's target per output of the network: past that act's boss, and the Heart killed for the last one;
    NaN for a stretch the game died before."""
    y = [math.nan] * outputs
    for k, a in enumerate(acts):
        if game["act"] >= a:
            y[k] = float(game["act"] > a)
    if game["act"] > acts[-1]:
        y[outputs - 1] = float(game["outcome"] == "heart")
    return y


def map_targets(game: dict, world: dict, outputs: int) -> list:
    """A real game's target per output of a map world's network (fight_order, then the Heart): the fights before the
    one the game died in won, that one lost, none after it. A map slot the act did not use counts as won, as in the
    small game; a game that died in its 14th or later fight of an act leaves that act's boss without a target."""
    from stsbot.strategy.builder import BOSS_FLOOR, MAP, SECOND, fight_order
    order = fight_order(world)
    y = [math.nan] * outputs
    won = game["outcome"] == "heart"
    act, floor = game["act"], game["floor"]
    n = {int(a): k for a, k in game.get("map_fights", {}).items()}
    for i, key in enumerate(order):
        if MAP < key < MAP + 100:
            a, k = (key - MAP) // 20, (key - MAP) % 20
        else:
            a, k = (3, None) if key == SECOND else (key, None)
        if won or a < act or (a == act and floor > BOSS_FLOOR[a] + (key == SECOND)):
            y[i] = 1.0
        elif a > act:
            break
        elif k is not None:  # a fight below the boss of the act the game ended in
            if floor >= BOSS_FLOOR[a] or k < n.get(a, 0):
                y[i] = 1.0  # behind it (unused slots of an act whose boss was reached count as won)
            elif k == n.get(a, 0):
                y[i] = 0.0  # the fight it died in
                break
            else:
                break
        else:  # a boss of the death act: lost if the game ended on its floor
            first = BOSS_FLOOR[a]
            at = first + (key == SECOND)
            if floor < at:
                break
            y[i] = 0.0 if floor == at else 1.0
            if floor == at:
                break
    if act >= 4 or won:
        y[outputs - 1] = float(won)
    return y


def judge_mix(y: list, game: dict, world: dict, share: float, heart_share: float) -> tuple[list, list]:
    """N2 step b: map_targets' y with each played fight's target share * P(win) + (1 - share) * its result, P(win) the
    fight judge's at the fight's start (game["judge"]: [act, floor, p, room] per fight, in order; the Heart with
    heart_share). An act's map slots without a fight (counted as won), outputs without a target and fights without a
    forecast stay as they are. Also (output, P(win), result) of every target with a forecast, mixed or not (a share of 0
    too), for the judge's calibration in the log.
    The Heart is act 4's boss room, not a floor: a full game numbers it 56 after act 3's second boss (the act 4 elite is
    55), the small game 55. A game that died at the act 4 elite has no Heart forecast, so its Heart target stays 0, and
    fights logged without a room (before 2026-11-12) give the Heart none."""
    from stsbot.strategy.builder import BOSS_FLOOR, MAP, SECOND, fight_order
    fights = game.get("judge")
    if not fights:
        return y, []
    below, boss, heart = {}, {}, None  # act: forecasts of its fights below the boss in order; (act, floor): a boss floor's
    for f in fights:
        act, floor, p = f[:3]
        if act >= 4:
            if len(f) > 3 and f[3] == "boss":
                heart = p
            continue
        if floor < BOSS_FLOOR.get(act, 99):
            below.setdefault(act, []).append(p)
        else:
            boss[(act, floor)] = p
    out, used = list(y), []
    keys = fight_order(world)
    for i in range(len(out)):
        if math.isnan(out[i]):
            continue
        w = share
        if i == len(out) - 1:  # the Heart
            p, w = heart, heart_share
        elif i >= len(keys):
            continue
        elif MAP < keys[i] < MAP + 100:
            a, k = (keys[i] - MAP) // 20, (keys[i] - MAP) % 20
            ps = below.get(a, [])
            p = ps[k - 1] if k <= len(ps) else None
        else:
            a = 3 if keys[i] == SECOND else keys[i]
            p = boss.get((a, BOSS_FLOOR[a] + (keys[i] == SECOND)))
        if p is not None:
            used.append((i, float(p), out[i]))
            if w > 0:
                out[i] = w * float(p) + (1 - w) * out[i]
    return out, used


def sure_targets(game: dict, world: dict, outputs: int) -> tuple[list, list]:
    """S3 arm D (real_builder --judge-win): the targets of a game whose fights all ended won (fights=judge_win): each
    fight's the judge's P(win) at its start (game["judge"]), an act's unused map slots won, as map_targets has them,
    and the Heart's only if the game reached it (a game without the keys ends after act 3). A game that died outside a
    fight keeps map_targets' targets, with the forecasts in place of the won fights' 1s. Also each output's log P(win)
    (0 for a target without a forecast), for reach_weights."""
    ended = game["outcome"] in ("heart", "act3")
    y = map_targets({**game, "outcome": "heart"} if ended else game, world, outputs)
    if game["outcome"] == "act3":
        y[outputs - 1] = math.nan
    y, used = judge_mix(y, game, world, 1.0, 1.0)
    lp = [0.0] * outputs
    for i, p, _ in used:
        lp[i] = math.log(max(p, 1e-6))
    return y, lp


def reach_weights(lp, stage):
    """S3 arm D: per sample and output k at or after its stage m (the first fight ahead of the decision), the chance of
    reaching fight k from the decision, the product of P(win) of outputs m..k-1: exp(sum of lp[m:k]). lp: [batch,
    outputs] log P(win) per output (0 rows for samples without them, which get weight 1); stage: [batch] (float)."""
    import torch
    before = torch.cumsum(lp, 1) - lp  # sum of lp[:k]
    m = stage.long().clamp(0, lp.shape[1] - 1).unsqueeze(1)
    return torch.exp(torch.clamp(before - before.gather(1, m), max=0.0))


def game_line(games: list) -> dict:
    n = max(1, len(games))
    return {"games": len(games), "hearts": sum(g["outcome"] == "heart" for g in games), "floor": sum(g["floor"] for g in games) / n,
            **{f"act{a}": sum(g["act"] >= a for g in games) / n for a in (2, 3, 4)},
            "no_card": sum(g["no_card"] for g in games) / max(1, sum(g["decisions"] for g in games)),
            "errors": sum(g["error"] is not None for g in games)}


def tau_line(records: list, tau: float) -> str:
    """The mean chance that softmax at tau (--temperature) takes the best option of these recorded decisions ((seed,
    record) pairs), in all and per kind: N3 aims at about 70-80% (PLAN.md 14.2)."""
    from stsbot.strategy.deck_net import best_chance, choice_values
    per: dict = {}
    for _, r in records:
        v, groups = choice_values(r)
        c = best_chance(v, tau, groups)
        if c is not None:
            per.setdefault(r["kind"], []).append(c)
    every = [c for cs in per.values() for c in cs]
    if not every:
        return "none of the recorded decisions (no choice in them)"
    return f"{np.mean(every) * 100:.0f}% of {len(every)} decisions (" + ", ".join(
        f"{k} {np.mean(cs) * 100:.0f}% of {len(cs)}" for k, cs in sorted(per.items())) + ")"


def show_line(s: dict) -> str:
    return (f"Heart {s['hearts']}/{s['games']}, floor {s['floor']:.1f}, reach act 2 {s['act2']:.3f}, act 3 {s['act3']:.3f}, "
            f"act 4 {s['act4']:.3f}, no card {s['no_card']:.2f}, errors {s['errors']}")


# ---------------------------------------------------------------------- training
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", help="a builder checkpoint with an output per fight (--set boss_acts=12)")
    ap.add_argument("--resume", action="store_true", help="go on with this run (after a crash or a restart of the machine): "
                    "its builder.pt with the optimizer, its buffer.pkl, and its game counter from the last evaluation")
    ap.add_argument("--ziegler", help="models\\heart1.pt: his network outside the fights (without it: our rules and the engine's heuristic)")
    ap.add_argument("--ziegler-kinds", default="", help="with --ziegler and --eval-only: his network makes only these kinds "
                    "of decision (stsbot.strategy.ziegler.KINDS, comma separated), our rules, network and route the rest; "
                    "where heart1 is ahead of our bot, decision kind by kind (heart1 measures, never learns)")
    ap.add_argument("--ziegler-acts", default="", help="with --ziegler-kinds: his network makes those decisions only in "
                    "these acts (\"1\" or \"3,4\"), our network in the others")
    ap.add_argument("--kinds", default="cards", help="the network's decisions (deck_net.KINDS), comma separated")
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--act3-policy", default="", help="with --eval-only: act 3's decisions by learnt values, as scripts/act3_play.py's (\"b3=..;w4=..;v3=..\", stsbot.strategy.act3_policy), before the network: the same games up to act 3, then the act 3 policy")
    ap.add_argument("--act2-policy", default="", help="with --eval-only: act 2's decisions by learnt values, as scripts/act2_play.py's (\"b2=..;w3=..[;v2=..]\", stsbot.strategy.act2_policy), before the network: the same games up to act 2, then the act 2 policy")
    ap.add_argument("--value-policy", default="", help="with --eval-only: act 4's decisions by learnt values (\"shop=..;elite=..;heart=..\", stsbot.strategy.value_policy), before the network")
    ap.add_argument("--tm", default="", help="fight kinds tm plays (1-elite,1-boss,...,4-boss; stsbot.battle.DEEP_NAMES) "
                    "instead of the search with --sims simulations, as in the strongest bot's evaluations")
    ap.add_argument("--cost-fights", default="", help="a strategy name (stsbot.battle.DEEP_NAMES, e.g. tm) for the fights with a thief or Writhing Mass (stsbot.strategy.play.COST_MONSTERS) the bot would play otherwise (\"\": as their kind)")
    ap.add_argument("--danger-fights", default="", help="hallway fights that start below an HP share of max HP by a strategy (stsbot.battle.DEEP_NAMES), \"tm@0.5\" in every act or \"tm@2=0.5,3=0.6\" per act (stsbot.strategy.play.danger_fight; \"\": off)")
    ap.add_argument("--tm-name", default="tm", help="the version of tm those fights play (stsbot.battle.DEEP_NAMES; tm_nostop: tm before its strict halving stop, for pairs with batches played before 2026-11-23 15:47)")
    ap.add_argument("--rest-rule", nargs="?", const="0.5,0.8", help="without --ziegler: rest below this share of max HP at "
                    "campfires, the second share at the last row before a boss and in act 4, else smith (default 0.5,0.8)")
    ap.add_argument("--judge", help="without --ziegler: a battle checkpoint whose deck judge picks the card to upgrade (--judge-kinds)")
    ap.add_argument("--judge-kinds", default="upgrade", help="with --judge: upgrade, or card_select (also the card to remove)")
    ap.add_argument("--init-opt", action="store_true", help="the optimizer's state from --init too (to go on with a run)")
    ap.add_argument("--init-buffer", help="a buffer.pkl of an earlier run (data\\builder\\<run>\\buffer.pkl): its samples "
                    "and held-out decisions, to go on with its data")
    ap.add_argument("--fill", type=int, default=0, help="games played with the starting weights into the buffer before the "
                    "first learning step (when there is no saved buffer)")
    ap.add_argument("--promise", action="store_true", help="a map world's path picked at an act's start binds until the act's end "
                    "(its world gets promise=1, so its evaluations and game_eval walk the same way)")
    ap.add_argument("--no-promise", action="store_true", help="a map world's path is picked anew at every node (its world gets "
                    "promise=0): a network taught with --promise walks freely (PLAN.md 14.2, \"Rozwidlenia ścieżki\")")
    ap.add_argument("--stop-at", default="", choices=("", "act2", "act3"), help="with --eval-only: the games stop at "
                    "this act's start, and its states go to <run>/starts.jsonl as scripts/act2_play.py --states records "
                    "(our bot's own starts; the frame of the same seed has the same map and bosses)")
    ap.add_argument("--eval-only", action="store_true", help="play the evaluation's games once with the --init weights, learn "
                    "nothing and stop; evals.jsonl then pairs up, seed by seed, with that of the run the weights come from")
    ap.add_argument("--ascension-off", help="with --eval-only: these levels' modifiers are off in every game (comma "
                    "separated, e.g. 2,3,4,6,7,8,9,10,13,14,16,20), the rest of A20's stay; the network does not see them "
                    "(PLAN.md 14.2, N4a)")
    ap.add_argument("--ascension-mix", type=float, default=0.0, help="N4 (PLAN.md 14.2): in that share of the learning "
                    "games each group of --ascension-groups has its modifiers off with --ascension-group-share's chance; "
                    "the network sees which (make_net asc, a new input starting at zero), the evaluations stay on full A20")
    ap.add_argument("--ascension-groups", default="2,7 3,8 4,9 6,10,14 13,16 20", help="with --ascension-mix: the groups "
                    "of levels whose modifiers go off together, space separated (normal enemies, elites, bosses, the "
                    "start, the economy, the double boss)")
    ap.add_argument("--ascension-group-share", type=float, default=0.5)
    ap.add_argument("--fight-judge", help="N2 step b (PLAN.md 14.2): a fight judge's weights (data\\judge\\j1\\judge.pt); "
                    "a played fight's target is mixed with its forecast at the fight's start (judge_mix)")
    ap.add_argument("--fight-judge-share", type=float, default=0.5, help="with --fight-judge: the forecast's share of the target")
    ap.add_argument("--fight-judge-heart", type=float, help="with --fight-judge: the share at the Heart (default: --fight-judge-share)")
    ap.add_argument("--judge-input", help="N2 step c (1) (PLAN.md 14.2): a fight judge's weights (data\\judge\\j1\\judge.pt) "
                    "whose forecasts of the fights ahead, for the deck after each option, become a new input of the network "
                    "(make_net judge_in, starting at zero); a network that has the input keeps its own judge")
    ap.add_argument("--tree-input", action="store_true", help="the user's decision 2026-11-12 (PLAN.md 14.2, "
                    "\"Trzecia analiza\"): the elites, shops and campfires still reachable on the act's map (from a path's "
                    "first room) as a new input of the network (make_net tree_in, starting at zero)")
    ap.add_argument("--potion-input", action="store_true", help="N5 version 2 (PLAN.md 14.2, \"Trzecia analiza\"): the potions "
                    "held, after each option, as a new input of the network (make_net potions, starting at zero; the world's "
                    "potions, so that DeckPolicy.inputs fills them in)")
    ap.add_argument("--detail", action=argparse.BooleanOptionalAction, default=True,
                    help="record every in-battle action of the games written for the dashboard (the steps table: the run "
                         "browser's move player, a star in its list; the user's wish of 2026-11-24: every game of every "
                         "evaluation); about 1500 rows a game; --no-detail: none")
    ap.add_argument("--fight-prices", action="store_true",
                    help="CR0 (PLAN.md 14.2, end of part 10): with --log-fights and the value policies of acts 2-4, each "
                    "fight's record gets \"cr0\": the networks' P(Heart) of the state after the fight on an HP grid and "
                    "with each potion, a Parasite, gold and max HP changed (stsbot.strategy.fight_prices); the games are "
                    "the same with or without it")
    ap.add_argument("--potion-price", default="",
                    help="<factor>@<acts or fight kinds>, e.g. 1.5@2,3 or 1.5@2-hallway,3-hallway: tm prices a potion held at a "
                    "fight's end factor times its usual 11 in those fights (acts 2-3 when none is given; a kind is "
                    "<act>-hallway|elite|boss|event; several specs joined by '/', the first naming a fight wins, e.g. "
                    "2@2-boss,3-boss/1.5@2,3; the Heart's own weights stay; PLAN.md 14.2, end of part 10); off by "
                    "default, the games are then the same")
    ap.add_argument("--price-weights", default="",
                    help="CR1 (PLAN.md 14.2, end of part 10): with the value policies of acts 2-4, tm in each fight of acts "
                    "2-4 (not the Heart) gets its own weights from the networks' prices at the fight's start, the way "
                    "CR0(b) set them (stsbot.strategy.fight_prices.tm_weights); the parts, comma-separated: potions "
                    "(each kind's price), parasite, gold, act3boss (act 3's first boss with hp_weight 4); empty: off. "
                    "The cr1p arm: potions,parasite,gold,act3boss")
    ap.add_argument("--log-fights", nargs="?", const="all", choices=("all", "eval"), default=None,
                    help="S2 (checklists/siec-strategiczna.md): every played fight's start and result to the run's fights.jsonl, "
                    "as heart_builder logs them, for the fight judge's data (scripts/fight_judge.py build); fights drawn from "
                    "a model are left out; \"eval\": the evaluations' fights only (a run of played learning games logs about "
                    "140 MB an hour otherwise)")
    ap.add_argument("--fight-model", choices=("played", "judge"), default="played", help="judge: the --fight-judge draws "
                    "every fight from its forecast instead of the search playing it (N2 step e's gate, PLAN.md 14.2; "
                    "with --eval-only only)")
    ap.add_argument("--judge-win", action="store_true", help="S3 arm D: --judge-games' games never lose a fight (the judge "
                    "draws only the HP and the potions), each fight's target is the judge's P(win) at its start, and a "
                    "decision's loss on a later fight is weighted by the chance of reaching it (the product of the "
                    "forecasts between); such games are never held out")
    ap.add_argument("--judge-games", type=float, default=0.0, help="S3 arm B (checklists/siec-strategiczna.md): that share "
                    "of the learning games, drawn from each seed, has every fight drawn from --fight-judge's forecast "
                    "instead of played (the fast game, about 20 times cheaper a game); the evaluations stay played. With "
                    "--fight-judge-share 0 the targets stay the games' results")
    ap.add_argument("--judge-hp", choices=("dist", "mean"), default="dist", help="the fights the --fight-judge draws "
                    "(--judge-games, --fight-model judge): dist draws the HP after a win from the judge's HP head when it "
                    "has one (scripts/fight_judge.py hp-head; S2 of checklists/siec-strategiczna.md), mean ends every win "
                    "at the judge's mean (a judge without the head always does)")
    ap.add_argument("--judge-play", default="", help="the fights the --fight-judge would draw that are played instead, "
                    "as kinds act-room, comma-separated (4-elite: the judge never saw the act 4 elite; not with --judge-win, "
                    "whose games never lose a fight)")
    ap.add_argument("--save-minutes", type=float, default=10.0, help="save the state (builder.pt, buffer.pkl) after the "
                    "round that ends this many minutes after the last save, so a --resume after a crash or a kill loses "
                    "at most that much (0: only at evaluations); a file named stop in the run's directory makes it save "
                    "after the current round and end, for a planned restart")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--games", type=int, default=100_000)
    ap.add_argument("--round", type=int, default=128, help="games a round, then the network learns")
    ap.add_argument("--per-piece", type=int, default=2, help="games per piece of the pool")
    ap.add_argument("--cores", type=int, default=8, help="the pool's cores when its control.json does not exist yet")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=0.0, help="learning games draw the network's option by "
                    "softmax(log value / this) instead of --eps's uniform options (N3, PLAN.md 14.2; deck_net.soft_pick)")
    ap.add_argument("--record-options", type=int, default=0, help="this many decisions of each evaluation game, drawn "
                    "uniformly, keep all their options' inputs and values in options.jsonl (N6; deck_net.note_options)")
    ap.add_argument("--no-batches", action="store_true", help="evaluations write no panel batch (data/runs/<run>[-eval-<games>], "
                    "stsbot.train.builder_batch)")
    ap.add_argument("--judge-route", default="", help="a fight judge's weights (data\\judge\\j1e\\judge.pt): in evaluations its "
                    "route (stsbot.strategy.judge_route) takes the path decisions instead of the network or --path-weights")
    ap.add_argument("--elite-veto", default="", help="a fight judge's weights: at a map step an elite child whose chance by it "
                    "(the act's elite pool at the HP of now) is below --elite-veto-p is dropped when another child is left "
                    "(stsbot.strategy.judge_route.elite_veto; the burning elite stays while its key is missing)")
    ap.add_argument("--elite-veto-p", type=float, default=0.7)
    ap.add_argument("--judge-route-mode", choices=("full", "near"), default="full", help="with --judge-route: full, the judge "
                    "alone picks the path (version 1); near, the network's path value with this act's fights from the judge")
    ap.add_argument("--path-weights", help="a second network of the run's world decides the path in every game (the "
                    "frozen route test, PLAN.md 14.2, \"Trzecia analiza\"); the run's network walks its plan")
    ap.add_argument("--horizon", default="", help="act:last act pairs, comma-separated (1:1,2:2): in that act options "
                    "weigh only the fights up to that act's boss, in every game (U2's test); with --horizon-kinds only "
                    "those kinds, else the deck's kinds without the path")
    ap.add_argument("--horizon-kinds", default="", help="the kinds of decision --horizon is for, comma-separated (path, shop)")
    ap.add_argument("--explore-kinds", type=float, default=0.0, help="in learning games that share of campfires, boss relic "
                    "screens and shops takes the best option of a kind drawn uniformly (deck_net.explore_kind)")
    ap.add_argument("--fair-rest", type=float, help="campfires as game_eval --deck-net-fair-rest with this share (0.4), in the "
                    "learning games and the evaluations")
    ap.add_argument("--node-samples", action="store_true", help="with --promise, learning games: a sample of the plan's rest at "
                    "every node of the act's plan without another decision of the network (PLAN.md 14.2, \"`rp1` z nowym `tm`\", 2026-11-10 19:44)")
    ap.add_argument("--random-paths", type=float, default=0.0, help="learning games: that share of the acts' plans drawn uniformly "
                    "from all the act's room sequences")
    ap.add_argument("--eval-replan", action="store_true", help="the evaluations pick the path anew at every node (as game_eval "
                    "--deck-net-replan), though the learning games walk the act's plan (--promise)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema", type=float, default=0.0, help="a moving average of the weights with this decay a learning "
                    "step plays the games, is validated and saved (the trained weights go on in the checkpoints' "
                    "\"raw\"; 0: none; N1, PLAN.md 14.2)")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--reuse", type=float, default=2.0)
    ap.add_argument("--carry-steps", action="store_true", help="a round's fraction of a learning step goes on to the next "
                    "round (without it the steps are rounded down, so --reuse 2 takes 3 steps where it means 3.75; PLAN.md 14.2, N1)")
    ap.add_argument("--samples", type=int, default=8, help="random decisions per game for the buffer (0: all)")
    ap.add_argument("--buffer", type=int, default=400_000)
    ap.add_argument("--val-every", type=int, default=16, help="every n-th game is held out for the validation loss")
    ap.add_argument("--val-rounds", type=int, default=8, help="rounds between validation losses")
    ap.add_argument("--eval-every", type=int, default=2048, help="games between evaluations")
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--first-seed", type=int, default=1, help="of the evaluations, as game_eval's")
    ap.add_argument("--seeds-file", default="", help="a JSON list of the evaluation's game seeds instead of --first-seed "
                    "and --eval-games (e.g. a person's games, scripts/human_replay.py build)")
    ap.add_argument("--human", default="", help="a JSONL of a person's run files (scripts/human_replay.py build): every "
                    "game whose seed is a run's seed_played makes that person's out-of-combat decisions "
                    "(stsbot.strategy.human_replay); our bots play the fights, our policy any screen his file does not fit")
    ap.add_argument("--human-start", type=int, default=0, help="with --human: start at his state at this act's start "
                    "(2 or 3): the acts before it follow his decisions, their fights at full HP, then his HP, gold and "
                    "potions after each fight's floor from his file")
    ap.add_argument("--human-after", choices=("his", "ours"), default="his", help="with --human-start: who decides "
                    "from that act on")
    ap.add_argument("--human-potions", choices=("free", "his"), default="free", help="with --human: 'his' takes our "
                    "potions away for every fight on a floor where his file has no potion used (they come back after it)")
    ap.add_argument("--no-first-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ppo", action="store_true", help="S8 (PLAN.md 14.2, \"PPO\"): a policy head (make_net policy, its last "
                    "layer starting at zero) adds a bias to each option's logit log(value) / --temperature; learning games draw "
                    "by those logits and keep --ppo-record decisions each, and after each round's value steps PPO's clipped "
                    "steps move the head; the evaluations take the largest logit. Needs --temperature")
    ap.add_argument("--ppo-record", type=int, default=16, help="with --ppo: decisions a learning game keeps for PPO")
    ap.add_argument("--ppo-dump", action="store_true", help="V10 (checklists/siec-strategiczna.md, part V): each round's "
                    "PPO records with every option's critic value to ppo_decisions.jsonl, a line per learning game (with "
                    "--ppo-record above a game's decisions: all of them, in order; with --lr 0 --ppo-lr 0: fixed weights)")
    ap.add_argument("--ppo-lr", type=float, default=3e-4)
    ap.add_argument("--ppo-clip", type=float, default=0.2)
    ap.add_argument("--ppo-epochs", type=int, default=4, help="passes over a round's PPO samples")
    ap.add_argument("--ppo-batch", type=int, default=256, help="decisions a PPO step")
    ap.add_argument("--ppo-entropy", type=float, default=0.01, help="the entropy bonus's weight")
    ap.add_argument("--ppo-act-bonus", type=float, default=0.02, help="the reward of each of acts 1-3 passed (0: the Heart alone)")
    ap.add_argument("--ppo-judge", help="a fight judge (data\\judge\\j1e\\judge.pt): the Heart's part of the reward is its "
                    "P(win) at the Heart fight's start (0 without one; needs --log-fights), else 1 when it was killed")
    args = ap.parse_args(argv)
    if args.stop_at and not args.eval_only:
        raise SystemExit("--stop-at needs --eval-only")
    if (args.act2_policy or args.act3_policy or args.value_policy) and not args.eval_only:
        raise SystemExit("--act2-policy, --act3-policy and --value-policy are for --eval-only: learning games keep the network's decisions")
    ascension_flags = None
    if args.ascension_off:
        off = {int(v) for v in args.ascension_off.split(",") if v.strip()}
        if not args.eval_only:
            raise SystemExit("--ascension-off is for --eval-only: the network has no input for the modifiers yet")
        if not off <= set(range(1, 21)):
            raise SystemExit("--ascension-off: levels are 1..20")
        ascension_flags = sum(1 << (k - 1) for k in range(1, 21) if k not in off)

    groups = []
    if args.ascension_mix:
        from stsbot.strategy.builder import ASC_LEVELS
        if args.eval_only or args.ascension_off:
            raise SystemExit("--ascension-mix is for learning games (with --eval-only, --ascension-off)")
        groups = [[int(v) for v in g.split(",")] for g in args.ascension_groups.split()]
        if not {k for g in groups for k in g} <= set(ASC_LEVELS):
            raise SystemExit(f"--ascension-groups: levels of {ASC_LEVELS} only (the network's input)")

    import torch
    from stsbot import elastic
    from stsbot.progress import EVAL, Progress
    from stsbot.strategy.builder import PRE, batch, boss_acts, fight_name, fight_order, load_builder, make_net
    from stsbot.strategy.deck_net import KINDS
    from stsbot.train import real_builder as me  # the pool's workers import game_setup and game_work from here

    out = Path("data") / "builder" / args.name
    if args.resume:
        if args.init or args.init_buffer or args.eval_only or args.fill:
            raise SystemExit("--resume takes the run's own builder.pt and buffer.pkl: no --init, --init-buffer, --eval-only or --fill")
        args.init, args.init_opt = str(out / "builder.pt"), True
        if (out / "buffer.pkl").exists():
            args.init_buffer = str(out / "buffer.pkl")
    if not args.init:
        raise SystemExit("--init is needed (or --resume)")
    (out / "samples").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    ck = torch.load(args.init, map_location=device, weights_only=False)
    world = ck["heart"]
    acts = boss_acts(world)
    if not acts or world.get("act1_elite"):
        raise SystemExit("--init needs an output per boss (boss_acts) and no act 1 elite's")
    kinds = tuple(args.kinds.split(","))
    if (args.rest_rule or args.judge) and args.ziegler:
        raise SystemExit("--rest-rule and --judge are for games without --ziegler")
    if args.ziegler_kinds:
        from stsbot.strategy.ziegler import KINDS as ZIEGLER_KINDS
        bad = [k for k in args.ziegler_kinds.split(",") if k not in ZIEGLER_KINDS]
        if bad or not args.ziegler or not args.eval_only:
            raise SystemExit(f"--ziegler-kinds needs --ziegler and --eval-only, kinds from {', '.join(ZIEGLER_KINDS)}"
                             + (f" (not {', '.join(bad)})" if bad else ""))
    if args.ziegler_acts and (not args.ziegler_kinds
                              or any(a not in ("1", "2", "3", "4") for a in args.ziegler_acts.split(","))):
        raise SystemExit("--ziegler-acts needs --ziegler-kinds, acts from 1, 2, 3, 4 (\"1\" or \"3,4\")")
    rest_rule = None
    if args.rest_rule:
        hp, boss_hp = (float(v) for v in args.rest_rule.split(","))
        rest_rule = {"hp": hp, "boss_hp": boss_hp}
    if any(k not in KINDS for k in kinds):
        raise SystemExit(f"--kinds: kinds are {', '.join(KINDS)}")
    if args.promise:
        if not world.get("map"):
            raise SystemExit("--promise is for a map world's network")
        world = {**world, "promise": 1}
    if args.node_samples and not world.get("promise"):
        raise SystemExit("--node-samples is for a network walking the act's plan (--promise, or a world with promise)")
    if args.no_promise:
        if args.promise or not world.get("map"):
            raise SystemExit("--no-promise is for a map world's network, without --promise")
        world = {**world, "promise": 0}
    if world.get("map") and not {"path", "rest"} <= set(kinds):
        raise SystemExit("a map world's network needs path and rest among --kinds: its inputs are the planned path")
    heart_share = args.fight_judge_share if args.fight_judge_heart is None else args.fight_judge_heart
    if args.fight_judge:
        if not world.get("map"):
            raise SystemExit("--fight-judge is for a map world's network: an output per fight")
        if args.eval_only and args.fight_model != "judge":
            raise SystemExit("--fight-judge changes the learning targets only: no use with --eval-only (but --fight-model judge)")
        if not (0.0 <= args.fight_judge_share <= 1.0 and 0.0 <= heart_share <= 1.0):
            raise SystemExit("--fight-judge-share and --fight-judge-heart are shares, 0..1")
    if args.fight_model == "judge" and not (args.fight_judge and args.eval_only):
        raise SystemExit("--fight-model judge needs --fight-judge and --eval-only (the evaluations of a learning run stay played)")
    if args.judge_games and (not args.fight_judge or args.eval_only or not 0.0 < args.judge_games <= 1.0):
        raise SystemExit("--judge-games is a share (0..1] of the learning games, with --fight-judge and without --eval-only")
    if args.judge_win and not args.judge_games:
        raise SystemExit("--judge-win is for --judge-games' games")
    if args.judge_play:
        from stsbot.train.game_common import fight_kinds
        try:
            fight_kinds(args.judge_play)
        except ValueError as e:
            raise SystemExit(f"--judge-play: {e}")
        if args.judge_win or not (args.judge_games or args.fight_model == "judge"):
            raise SystemExit("--judge-play is for the fights the judge draws (--judge-games or --fight-model judge), "
                             "not with --judge-win")
    if args.judge_input:
        if not world.get("map"):
            raise SystemExit("--judge-input is for a map world's network")
        if world.get("judge_in") not in (None, args.judge_input):
            raise SystemExit(f"--judge-input: the network has its judge already, {world['judge_in']}")
        if not Path(args.judge_input).exists():
            raise SystemExit(f"--judge-input: no {args.judge_input}")
        world = {**world, "judge_in": args.judge_input}
    if args.potion_input:
        if not world.get("map"):
            raise SystemExit("--potion-input is for a map world's network")
        world = {**world, "potions": 1}
    if not args.resume:  # the run's own config stays; a resume is a line in log.jsonl
        (out / "config.json").write_text(json.dumps({"args": vars(args), "heart": world}, indent=1), encoding="utf-8")
    cfg = dict(ck["cfg"])
    widen = bool(args.ascension_mix) and not cfg.get("asc")
    if widen:  # N4: the modifiers off in a game are an input of the network, a new layer starting at zero
        cfg["asc"] = 1
    if args.judge_input and not cfg.get("judge_in"):  # N2 step c (1): the judge's forecasts, a new layer starting at zero
        cfg["judge_in"] = 1
        widen = True
    if args.tree_input and not cfg.get("tree_in"):  # the map ahead's elites, shops and campfires, a new layer starting at zero
        if not world.get("map"):
            raise SystemExit("--tree-input is for a map world's network")
        cfg["tree_in"] = 1
        widen = True
    if args.potion_input and not cfg.get("potions"):  # N5 v2: the potions held, a new layer starting at zero
        cfg["potions"] = 1
        widen = True
    if args.ppo:
        if not args.temperature:
            raise SystemExit("--ppo needs --temperature: the policy's logits are log(value) / it")
        if args.ppo_judge and not args.log_fights:
            raise SystemExit("--ppo-judge needs --log-fights: the Heart's start comes from the fight log")
        if not cfg.get("policy"):  # S8: a policy head, its last layer starting at zero
            cfg["policy"], cfg["policy_tau"] = 1, args.temperature
            widen = True
    net = make_net(**cfg).to(device)
    load_builder(net, {**ck, "state": ck["raw"]} if "raw" in ck and args.init_opt else ck)
    ema = None  # --ema: the moving average, which plays, is validated and saved as "state"
    if args.ema:
        ema = make_net(**cfg).to(device)
        load_builder(ema, ck)
        ema.eval()
    played = ema if ema is not None else net
    if ema is not None and net.pol is not None:  # the head that plays is the one PPO trains (not averaged)
        ema.pol.load_state_dict(net.pol.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    ppo_opt = ppo_judge = None
    if args.ppo:
        ppo_opt = torch.optim.Adam(net.pol.parameters(), lr=args.ppo_lr)
        if args.resume and "ppo_opt" in ck:
            ppo_opt.load_state_dict(ck["ppo_opt"])
        if args.ppo_judge:
            from stsbot.strategy import judge as J
            ppo_judge = J.load(args.ppo_judge, device)
        ppo_ends_ = ppo_ends(world)
        ppo_rng = random.Random(args.seed * 7919 + 0x990)  # its own: the value steps draw as without PPO
    if args.init_opt:
        state = ck["opt"]
        if widen:
            state = widened_opt_state(state, ck["cfg"], net)
        opt.load_state_dict(state)
        for g in opt.param_groups:
            g["lr"] = args.lr
    if world.get("map"):  # validation shows the bosses and the Heart, not each map slot
        fights_named = [fight_name(k) for k in fight_order(world)] + ["Heart"]
        shown = {i for i, k in enumerate(fight_order(world)) if k < 100} | {len(fights_named) - 1}
    else:
        fights_named = [f"act {a}" for a in acts] + ["Heart"]
        shown = set(range(len(fights_named)))
    stamp = time.strftime("%m%d%H%M%S")
    rng = random.Random(args.seed)

    def log(rec):
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def save(done, name, **extra):
        ck = {"state": played.state_dict(), "opt": opt.state_dict(), "cfg": net.cfg, "heart": world, "episodes": done, **extra}
        if ppo_opt is not None:
            ck["ppo_opt"] = ppo_opt.state_dict()
        if ema is not None:
            ck["raw"], ck["ema"] = net.state_dict(), args.ema
        torch.save(ck, out / name)

    calls = {"n": 0, "live": None}

    def game_flags(seed):
        """N4: a learning game's modifiers (None: full A20), drawn from its seed: in --ascension-mix's share of games each
        group off with --ascension-group-share's chance."""
        r = random.Random(seed * 1_000_003 + 0xA5C)
        if r.random() >= args.ascension_mix:
            return None
        off = {k for g in groups if r.random() < args.ascension_group_share for k in g}
        return sum(1 << (k - 1) for k in range(1, 21) if k not in off) if off else None

    def fast_game(seed):
        """S3 arm B: whether a learning game is a fast one (--judge-games' share), drawn from its seed."""
        return random.Random(seed * 1_000_033 + 0x5EED).random() < args.judge_games

    extra = {**({"horizon": [[int(x) for x in p.split(":")] for p in args.horizon.split(",") if p],
                 "horizon_kinds": [k for k in args.horizon_kinds.split(",") if k]} if args.horizon else {}),
             **({"stop_at": args.stop_at} if args.stop_at else {})}
    if args.path_weights:  # the frozen route test: that network in this run's world (--no-promise and the like), as live files are
        pk = torch.load(args.path_weights, map_location="cpu", weights_only=False)
        if pk["cfg"] != net.cfg:
            raise SystemExit(f"--path-weights: a network of another shape, {pk['cfg']} against the run's {net.cfg}")
        torch.save({"state": pk["state"], "cfg": pk["cfg"], "heart": world}, out / "path-net.pt")
        extra["path_weights"] = str(out / "path-net.pt")

    def play(seeds, eps, explore=0.0, learning=True, batch=None):
        """The games of these seeds in the pool, with the current weights (--ema's average); (summary, decisions) per
        game. eps and explore: the learning games' uniform options and exploration by kind; learning: node samples,
        random plans and --temperature (else the evaluation's replan and --record-options)."""
        calls["n"] += 1
        live = f"live-{calls['n']}.pt"
        torch.save({"state": played.state_dict(), "cfg": net.cfg, "heart": world}, out / live)
        mode = ({"node_samples": args.node_samples, "random_paths": args.random_paths,
                 **({"temperature": args.temperature} if args.temperature else {}),
                 **({"ppo": args.ppo_record} if args.ppo else {})} if learning
                else {"replan": args.eval_replan, **({"record": args.record_options} if args.record_options else {}),
                      **({"judge_route": args.judge_route, "judge_route_mode": args.judge_route_mode} if args.judge_route else {})})
        items = [{"key": f"{stamp}-{calls['n']}-{i}", "seeds": seeds[i:i + args.per_piece], "weights": str(out / live),
                  "eps": 0.0 if learning and args.temperature else eps, "explore": explore, "fair_rest": args.fair_rest,
                  **({"elite_veto": args.elite_veto, "elite_veto_p": args.elite_veto_p} if args.elite_veto else {}),
                  **mode, **extra, "dir": str(out / "samples"), **({"human": args.human, "human_start": args.human_start, "human_after": args.human_after,
                     "human_potions": args.human_potions} if args.human else {}),
                  **({"batch": batch[0], "batch_name": batch[1], "version": batch[2]} if batch else {})}
                 for i in range(0, len(seeds), args.per_piece)]
        if learning and args.ascension_mix:
            for it in items:
                it["flags"] = {str(s): f for s in it["seeds"] if (f := game_flags(s)) is not None}
        if learning and args.judge_games:
            for it in items:
                it["judge_seeds"] = [s for s in it["seeds"] if fast_game(s)]
                if args.judge_win:
                    it["fast_mode"] = "judge_win"
        res = elastic.run(out / "games", items, me.game_work, setup=me.game_setup, setup_args=(args.ziegler, args.sims, kinds, rest_rule, args.judge, args.judge_kinds, ascension_flags,
                                      args.fight_judge, args.fight_model, args.log_fights, args.judge_hp, args.judge_play, args.tm,
                                      args.ziegler_kinds, args.ziegler_acts, args.tm_name, args.act3_policy, args.value_policy,
                                      args.act2_policy, args.detail, args.cost_fights, args.danger_fights,
                                      args.fight_prices, args.price_weights, args.potion_price),
                          cores=args.cores, log_every=300, name=f"{args.name} games")
        games = []
        for it in items:
            path = out / "samples" / f"{it['key']}.json"
            if it["key"] in res and path.exists():
                games.extend(json.loads(path.read_text(encoding="utf-8")))
                path.unlink()
            else:
                print(time.strftime("%H:%M"), f"piece {it['key']} failed (errors.jsonl), its games are left out", flush=True)
        if calls["live"]:
            (out / calls["live"]).unlink(missing_ok=True)
        calls["live"] = live
        lines = [x for g in games for x in g.get("fight_log", ())]
        if lines and not (learning and args.log_fights == "eval"):  # --log-fights: the fight judge's data (fight_judge.py build)
            with open(out / "fights.jsonl", "a", encoding="utf-8") as f:
                for x in lines:
                    f.write(json.dumps({**x, "learning": learning}) + "\n")
        return games

    def eval_games(done):
        """The evaluation's games with the current weights, logged and in evals.jsonl."""
        t = time.time()
        seeds = (json.loads(Path(args.seeds_file).read_text(encoding="utf-8")) if args.seeds_file
                 else list(range(args.first_seed, args.first_seed + args.eval_games)))
        batch = None
        if not args.no_batches:  # the panel's batch of this evaluation (stsbot.train.builder_batch)
            from stsbot.train import builder_batch
            bname = args.name if args.eval_only else f"{args.name}-eval-{done}"
            agent = {"name": "real_builder", "run": args.name, "weights": str(args.init or out), "kinds": list(kinds),
                     **({"tm": args.tm} if args.tm else {}), **({"act2_policy": args.act2_policy} if args.act2_policy else {}), **({"act3_policy": args.act3_policy} if args.act3_policy else {}), **({"value_policy": args.value_policy} if args.value_policy else {}), **({"judge_route": args.judge_route, "judge_route_mode": args.judge_route_mode} if args.judge_route else {}),
                     **({"path_weights": args.path_weights} if args.path_weights else {}), "sims": args.sims}
            bdir = builder_batch.start(bname, agent, f"{args.name}@{done}", seeds, {"games_done": done})
            batch = (str(bdir), bname, f"{args.name}@{done}")
        games = play(seeds, 0.0, learning=False, batch=batch)
        if batch is not None:
            builder_batch.empty_tables(Path(batch[0]))
            builder_batch.finish(Path(batch[0]), games, time.time() - t)
        if args.stop_at:  # --stop-at: the games' states at that act's start, scripts/act2_play.py --states records
            starts = [g["start"] for g in games if g.get("start")]
            with open(out / "starts.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(x) + "\n" for x in starts)
            print(time.strftime("%H:%M"), f"{len(starts)} of {len(games)} games reached {args.stop_at}'s start -> "
                  f"{out / 'starts.jsonl'}", flush=True)
        s = game_line(games)
        print(time.strftime("%H:%M"), f"eval [{done}]:", show_line(s), f"{time.time() - t:.0f} s", flush=True)
        log({"kind": "eval", "games_done": done, **s})
        with open(out / "evals.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"games_done": done, "games": [{**{k: g[k] for k in ("seed", "floor", "act", "outcome")},
                                                             **({"human": g["human"]} if "human" in g else {})}
                                                            for g in games]}) + "\n")
        records = [(g["seed"], r) for g in games for r in g.get("options", [])]
        if records:
            with open(out / "options.jsonl", "a", encoding="utf-8") as f:
                for seed_, r in records:
                    f.write(json.dumps({"games_done": done, "seed": seed_, **r}) + "\n")
            for tau in sorted({args.temperature, 0.02, 0.05, 0.1} - {0.0}):
                print(time.strftime("%H:%M"), f"eval [{done}]: softmax at {tau:g} takes the best option in", tau_line(records, tau), flush=True)

    if args.eval_only:  # the games done of the weights, so that the line pairs up with their run's
        eval_games(int(ck.get("episodes", 0)))
        (out / calls["live"]).unlink(missing_ok=True)
        print(time.strftime("%H:%M"), "done", flush=True)
        return

    buf_x, buf_y, val_x, val_y, losses = [], [], [], [], []
    ppo_log = []  # S8: each round's PPO statistics
    buf_lp = []  # --judge-win (S3 arm D): per sample its game's log P(win) per output (sure_targets), None for others
    judged = {}  # --fight-judge: group -> [fights, sum of P(win), sum of results] since the last validation
    owed = {"steps": 0.0}  # --carry-steps: the fraction of a step a round leaves
    seen = {"games": 0}
    if args.init_buffer:
        with open(args.init_buffer, "rb") as f:
            b = pickle.load(f)
        buf_x[:], buf_y[:], val_x[:], val_y[:], seen["games"] = b["x"], b["y"], b["val_x"], b["val_y"], b["games"]
        buf_lp[:] = b.get("lp") or [None] * len(buf_x)
        cut = max(0, len(buf_x) - args.buffer)
        del buf_x[:cut], buf_y[:cut], buf_lp[:cut]
        print(time.strftime("%H:%M"), f"buffer from {args.init_buffer}: {len(buf_x)} samples, {len(val_x)} held out, "
              f"{seen['games']} games", flush=True)

    def save_buffer():
        from stsbot.fileio import replace_file
        tmp = out / "buffer.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"x": buf_x, "y": buf_y, "val_x": val_x, "val_y": val_y, "games": seen["games"],
                         **({"lp": buf_lp} if any(v is not None for v in buf_lp) else {})}, f, protocol=pickle.HIGHEST_PROTOCOL)
        replace_file(tmp, out / "buffer.pkl")

    def learn(games, steps=True):
        n_new = 0
        for g in games:
            if g["error"] is not None or not g["inputs"]:
                continue
            seen["games"] += 1
            y = map_targets(g, world, net.outputs) if world.get("map") else game_targets(g, acts, net.outputs)
            xs = [{**f, "scalars": np.array(f["scalars"], np.float32)} for f in g["inputs"]]
            if args.samples and len(xs) > args.samples:
                xs = rng.sample(xs, args.samples)
            if args.judge_win and g.get("fast"):  # S3 arm D: never held out, its targets are forecasts
                y, lp = sure_targets(g, world, net.outputs)
                buf_x.extend(xs)
                buf_y.extend([y] * len(xs))
                buf_lp.extend([lp] * len(xs))
                n_new += len(xs)
                continue
            if args.val_every and seen["games"] % args.val_every == 0:
                val_x.extend(xs)
                val_y.extend([y] * len(xs))  # the 0/1 targets also with --fight-judge: the validation compares
                continue
            if args.fight_judge:
                y, used = judge_mix(y, g, world, args.fight_judge_share, heart_share)
                if g.get("fast"):
                    used = []  # a drawn fight's result comes from the judge itself: its calibration shows in played games only
                for i, pj, r in used:
                    grp = "Heart" if i == net.outputs - 1 else "bosses 1-3" if fight_order(world)[i] < 100 else "map fights 1-3"
                    c = judged.setdefault(grp, [0, 0.0, 0.0])
                    c[0], c[1], c[2] = c[0] + 1, c[1] + pj, c[2] + r
            buf_x.extend(xs)
            buf_y.extend([y] * len(xs))
            buf_lp.extend([None] * len(xs))
            n_new += len(xs)
        if len(buf_x) > args.buffer:
            cut = len(buf_x) - args.buffer
            del buf_x[:cut], buf_y[:cut], buf_lp[:cut]
        if not steps:
            return
        net.train()
        if args.carry_steps:
            owed["steps"] += n_new * args.reuse / args.batch
            n_steps = int(owed["steps"])
            owed["steps"] -= n_steps
        else:
            n_steps = int(n_new * args.reuse / args.batch)
        for _ in range(n_steps):
            idx = [rng.randrange(len(buf_x)) for _ in range(args.batch)]
            b = batch([buf_x[i] for i in idx], device)
            y = torch.tensor([buf_y[i] for i in idx], dtype=torch.float32, device=device)
            known = (torch.arange(net.outputs, device=device) >= b[2][:, PRE:PRE + 1]) & ~torch.isnan(y)
            each = torch.nn.functional.binary_cross_entropy_with_logits(net.logits(*b), torch.nan_to_num(y), reduction="none")
            wt = known.float()
            lps = [buf_lp[i] for i in idx]
            if any(v is not None for v in lps):  # S3 arm D: a later fight weighs as the chance of reaching it
                zero = [0.0] * net.outputs
                lp = torch.tensor([zero if v is None else v for v in lps], dtype=torch.float32, device=device)
                wt = wt * reach_weights(lp, b[2][:, PRE])
            loss = (each * wt).sum() / wt.sum().clamp(min=1e-6)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            if ema is not None:
                with torch.no_grad():
                    for e, w in zip(ema.parameters(), net.parameters()):
                        e.mul_(args.ema).add_(w.detach(), alpha=1 - args.ema)
        if args.ppo:
            run_ppo(games)

    def run_ppo(games):
        """S8: PPO's steps on the round's recorded decisions; the head then plays as trained (not averaged)."""
        hearts = None
        if ppo_judge is not None:
            from stsbot.strategy import judge as J
            specs = [(g["seed"], g["ppo_heart"]) for g in games if g.get("ppo_heart")]
            specs += [(g["seed"], x) for g in games if "ppo_heart" not in g  # a game of a worker before ppo_heart_spec
                      for x in g.get("fight_log", ()) if x.get("encounter") == "THE_HEART"]
            hearts = {}
            if specs:
                rows = J.empty(len(specs))
                for i, (_, x) in enumerate(specs):
                    J.put_spec(rows, i, x)
                p, _ = J.predict(ppo_judge, rows, device)
                hearts = {sd: float(q) for (sd, _), q in zip(specs, p)}
        net.train()
        samples = ppo_samples(games, played, ppo_ends_, args.ppo_act_bonus, device, hearts)
        if args.ppo_dump:
            ppo_dump(out / "ppo_decisions.jsonl", samples, games, hearts)
        st = ppo_update(net, played, ppo_opt, samples, args.ppo_epochs, args.ppo_batch, args.ppo_clip, args.ppo_entropy,
                        ppo_rng, device)
        if ema is not None:
            ema.pol.load_state_dict(net.pol.state_dict())
        if samples:
            bias = np.concatenate([x["bias"] for x in samples])
            st.update(decisions=len(samples), reward=float(np.mean([x["reward"] for x in samples])),
                      adv=float(np.mean([x["adv"] for x in samples])), bias=float(np.abs(bias).mean()))
            ppo_log.append(st)

    def validate(done):
        """Per output, on the held-out games' decisions before its fight, the error against predicting the mean."""
        if not val_x:
            return
        y, stage = np.array(val_y), np.array([f["scalars"][PRE] for f in val_x])
        known = (np.arange(net.outputs)[None, :] >= stage[:, None]) & ~np.isnan(y)

        def predict(m):
            m.eval()
            with torch.no_grad():
                return torch.cat([torch.sigmoid(m.logits(*batch(val_x[i:i + 2048], device))) for i in range(0, len(val_x), 2048)]).float().cpu().numpy()

        def bce(p):
            # the training loss's own measure on the held-out decisions (binary cross entropy over the fights ahead), so
            # that the two lines compare and memorization shows (the per fight lines below are Brier scores)
            q = np.clip(p, 1e-6, 1 - 1e-6)
            each = -(np.nan_to_num(y) * np.log(q) + (1 - np.nan_to_num(y)) * np.log(1 - q))
            return float((each * known).sum() / max(1, known.sum()))

        for grp, (n, sp, sr) in sorted(judged.items()):  # the judge's calibration in this run's own learning games
            print(time.strftime("%H:%M"), f"judge [{done}] {grp}: forecast {sp / n:.3f}, won {sr / n:.3f}, {n} fights", flush=True)
            log({"kind": "judge", "games": done, "group": grp, "n": n, "forecast": sp / n, "won": sr / n})
        judged.clear()
        p = predict(played)
        train = float(np.mean(losses[-50:])) if losses else float("nan")
        held = bce(p)
        raw = bce(predict(net)) if ema is not None else None
        print(time.strftime("%H:%M"), f"val [{done}] all fights: held-out loss {held:.4f}, training loss {train:.4f} (both binary cross "
              f"entropy){'' if raw is None else f', trained weights without the average {raw:.4f}'}, {len(val_x)} decisions", flush=True)
        log({"kind": "val_all", "games": done, "bce": held, "train": train, "n": len(val_x), **({"raw": raw} if raw is not None else {})})
        for k, name in enumerate(fights_named):
            if k not in shown:
                continue
            at = (stage <= k) & ~np.isnan(y[:, k])
            if not at.any():
                continue
            loss, var = float(((p[at, k] - y[at, k]) ** 2).mean()), float(y[at, k].var())
            print(time.strftime("%H:%M"), f"val [{done}] {name}: loss {loss:.4f}, predicting the mean {var:.4f}, predicted {p[at, k].mean():.3f}, "
                  f"played {y[at, k].mean():.3f}, training loss {train:.4f}, {int(at.sum())} decisions", flush=True)
            log({"kind": "val", "games": done, "fight": name, "loss": loss, "var": var, "pred": float(p[at, k].mean()),
                 "played": float(y[at, k].mean()), "train": train, "n": int(at.sum())})

    def evaluate(done):
        eval_games(done)
        save(done, f"builder-{done}.pt")
        save(done, "builder.pt")
        save_buffer()

    done, next_eval, rounds, seed, t0 = 0, args.eval_every if args.no_first_eval else 0, 0, args.seed * 10**7, time.time()
    if args.resume:  # the evaluation at the saved count is already in evals.jsonl; the seeds go on where they were
        done = int(ck.get("episodes", 0))
        # a save between evaluations (--save-minutes, a stop request) keeps the next evaluation's count and the steps owed
        next_eval, seed = int(ck.get("next_eval", done + args.eval_every)), args.seed * 10**7 + done
        owed["steps"] = float(ck.get("owed", owed["steps"]))
        print(time.strftime("%H:%M"), f"resumed at {done} games, buffer {len(buf_x)} samples", flush=True)
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": "resume", "games_done": done, "buffer": len(buf_x), "time": time.time()}) + "\n")
    fill = args.fill  # its games come before the first learning step and do not count in done
    prog = Progress(out / "games", fill + args.games, unit="games", done=done, name=args.name, eval_every=args.eval_every,
                    first_eval=fill + next_eval, final_eval=True)
    filled = 0
    while filled < fill:
        seeds = list(range(seed, seed + min(args.round, fill - filled)))
        seed += len(seeds)
        games = play(seeds, args.eps, args.explore_kinds)
        filled += len(seeds)
        learn(games, steps=False)
        print(time.strftime("%H:%M"), f"filled [{filled}/{fill}]:", show_line(game_line(games)), f"buffer {len(buf_x)} samples", flush=True)
        log({"kind": "fill", "games_filled": filled, "buffer": len(buf_x)})
        prog.step(len(seeds))
    last_save = time.time()

    def save_between(why):
        """The state as an evaluation saves it (builder.pt, buffer.pkl) between evaluations, so that --resume loses no
        game: weights, optimizer, buffer, the game count, the next evaluation's count and the steps owed."""
        save(done, "builder.pt", next_eval=next_eval, owed=owed["steps"])
        save_buffer()
        log({"kind": "saved", "games_done": done, "why": why})
        print(time.strftime("%H:%M"), f"saved at {done} games ({why}); --resume goes on from here", flush=True)

    stop_file = out / "stop"
    while done < args.games:
        if done >= next_eval:
            with prog.evaluating():
                evaluate(done)
            next_eval += args.eval_every
            prog.mark(EVAL, fill + next_eval)
        seeds = list(range(seed, seed + args.round))
        seed += args.round
        games = play(seeds, args.eps, args.explore_kinds)
        done += len(games)
        learn(games)
        rounds += 1
        s = game_line(games)
        print(time.strftime("%H:%M"), f"played [{done}/{args.games}]:", show_line(s), f"loss {np.mean(losses[-50:]) if losses else float('nan'):.4f}, "
              f"{done / max(1e-9, time.time() - t0) * 3600:.0f} games/h with evaluations", flush=True)
        log({"kind": "played", "games_done": done, **s, "loss": float(np.mean(losses[-50:])) if losses else None})
        if args.ppo and ppo_log:
            st = ppo_log[-1]
            print(time.strftime("%H:%M"), f"ppo [{done}]: {st.get('decisions', 0)} decisions, reward {st.get('reward', 0):.4f}, "
                  f"advantage {st.get('adv', 0):+.4f}, clipped {st.get('clipped', 0):.3f}, KL {st.get('kl', 0):+.5f}, "
                  f"entropy {st.get('entropy', 0):.3f}, |bias| {st.get('bias', 0):.4f}", flush=True)
            log({"kind": "ppo", "games_done": done, **st})
        if args.judge_games:
            real = [g for g in games if not g.get("fast")]
            print(time.strftime("%H:%M"), f"played [{done}] with played fights ({len(real)} games):",
                  show_line(game_line(real)) if real else "none", flush=True)
            if real:
                log({"kind": "played_real", "games_done": done, **game_line(real)})
        if args.ascension_mix:
            a20 = [g for g in games if g.get("flags") is None]
            print(time.strftime("%H:%M"), f"played [{done}] full A20 ({len(a20)} games):", show_line(game_line(a20)) if a20 else "none", flush=True)
            if a20:
                log({"kind": "played_a20", "games_done": done, "games": len(a20), **game_line(a20)})
        if rounds % args.val_rounds == 0:
            validate(done)
        prog.step(len(games))
        if stop_file.exists():  # a planned stop: save, then end; --resume goes on with the next round
            save_between("stop requested")
            stop_file.unlink()
            prog.finish()
            print(time.strftime("%H:%M"), f"stopped on request at {done} games", flush=True)
            return
        if args.save_minutes and time.time() - last_save >= 60 * args.save_minutes and done < next_eval:
            save_between(f"every {args.save_minutes:g} minutes")
            last_save = time.time()
    with prog.evaluating():
        evaluate(done)
    validate(done)
    prog.finish()
    print(time.strftime("%H:%M"), "done", flush=True)


if __name__ == "__main__":
    main()
