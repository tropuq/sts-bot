"""Train the deck builder for the Heart alone (stsbot.strategy.builder.HeartEpisode; PLAN.md 14.2,
"Budowniczy talii pod samego Hearta").

    python -u -m stsbot.train.heart_builder --battle runs\\joint6\\checkpoints\\ckpt-00005338.pt --name hb1 --device cuda

Two phases, the same value network and replay buffer as stsbot.train.deck_builder:

  - warm-up (`--warmup` episodes): the Heart judged by the battle network's forecast, in this process,
    `--concurrent` episodes in lockstep; cheap, but the builder learns to fool the forecast at the Heart
    (the learned builder db1: forecast 0.05, played 0.01), so it only gives a start;
  - played (`--episodes` episodes, the buffer emptied at the switch): every deck's Heart fight played by
    the battle network with the planner of its run, in an elastic pool of worker processes
    (stsbot/elastic.py; output data/builder/<name>/fights/, its control.json sets the cores), `--round`
    episodes a round, `--group` fights played together per piece.

Evaluations play the same `--eval-episodes` seeds greedily (with `--eval-fights` fights per deck): once
at random and with every warm-up evaluation's network by the forecast only, in the played phase played
(and the forecast beside it, to see how far the builder fools it). Progress lines carry the time; files
go to data/builder/<name>/ (config.json, log.jsonl, builder.pt, decks.jsonl: every played evaluation's
decks, for tests with other bots).

`--init data\\builder\\<run>\\builder.pt` continues a finished run's builder (network and, when saved, the
optimizer); with it the warm-up and the random policy's evaluation are skipped, so the first evaluation
is the loaded builder's (`--no-first-eval` skips it too, for weights already evaluated). Give a new `--seed`, or the run
learns on the same seeds again. A run continued so counts its decks from 0: give it a new `--name`.

Since hb3 (PLAN.md 14.2, "Budowniczy pod Hearta: analiza `hb2` i `hb3`"): the network learned whole episodes
by heart, since all of a deck's decisions share one noisy target. `--samples` keeps only that many random
decisions per deck, `--val-every` holds out every n-th deck and logs the error on them against predicting
their mean, and builder-best.pt keeps the weights with the best such ratio. `--judge mcts` has the fights
played by Ziegler's search without a network (`--mcts-sims`, fair copies, only the processor) instead of the
battle network, and `--eval-other` also plays every evaluation's decks with the other bot. Every evaluation
saves its weights as builder-<episodes>.pt.

`--set checkpoint=2` (needs `--init`, `--judge mcts` or the battle network alike) adds the act-2 boss's fight
to the episode (PLAN.md 14.2, "Walka z bossem aktu 2 w połowie odcinka"), with `dealt` and `hp_bonus` at 0.
`--samples` then takes 2/3 of a deck's decisions from before the fight and the rest from after it, so that a
deck stopped by a lost fight does not weigh more. The reward in the logs is (boss won) * (Heart won).
`--eval-shadow N` has the first N decks of each evaluation also play the bosses of acts 1 and 3 and the act-2
ones at 70% of max HP; none of it reaches the learning. With it `--eval-other` plays only those decks.

`--set boss_acts=12` (from zero, `dealt` and `hp_bonus` at 0) has the deck meet the bosses of acts 1 and 2 as well,
with an output of the network per fight (PLAN.md 14.2, "Budowniczy od zera z bossami aktów 1 i 2 oraz Heartem"). Every
deck plays all its fights. Each output learns from its fight's result, in the warm-up from the forecast of that fight,
so the warm-up does not teach a plan for the Heart alone; a decision is taken by the product of the outputs of the
fights still ahead. The reward in the logs is the product of all the fights' wins. `--set act1_elite=1` plays act 1's
first elite too (a checkpoint with one output fewer gets it as a copy of the next fight's), and `--set entry_hp=1` starts
the fights at the share of max HP heart1's games enter them with. `--warmup-samples 0 --warmup-reuse 2`
give the warm-up, which has no reason to fear memorized decks, the steps that `--samples` and `--reuse` take away.

`--set hallways=6 --set act_elites=1 --set act3_second=1 --set hp_chain=1` with `--set boss_acts=123 --set act1_elite=1 --set
elite_rewards=4 --judge mcts`: act 1's hallway fights, the first elite of acts 2 and 3, act 3's second boss, each with an output, and
HP carried from fight to fight as in heart1's games (PLAN.md 14.2, "Od zera w świecie z korytarzami aktu 1"). `--init` of a run with
fewer fights gives the new ones copies of the closest outputs (stsbot.strategy.builder.load_wider).

`--look-rollouts N --look-depth 2-5` has the evaluations choose among a card reward's options by a lookahead over the next
card rewards of the act (HeartEpisode.looked_values); learning stays as it is. With `--episodes 0` that is a test of ready
weights: one evaluation, in pairs with the run that made them (the same seeds). `--log-fights` appends every played fight to
fights.jsonl: its spec and result, the data for a model of the fights (PLAN.md 14.2, "Droga do realistycznego świata").

`--random-start 3-10` has the evaluations take the first 3 to 10 decisions of a deck at random, from the world's real offers, and go on
greedily; decks.jsonl then also has the deck there and the network's chance per fight (start_deck, start_stage, start_pred). With
`--episodes 0` that tests ready weights: which cards does the network underrate (PLAN.md 14.2, "Losowy początek talii")?

`--force-card FEED,CARNAGE` tests rare cards that test hardly sees: every evaluation plays its seeds once per card, each deck takes
that card instead of its first card reward's choice (no extra card) and goes on greedily. decks.jsonl then has `forced` and the same
start_deck, start_stage and start_pred. With `--episodes 0` and the weights of an evaluation, the pairs are that evaluation's decks.
`--heart1-cards models\\heart1.pt` has Ziegler's network choose at the evaluations' card rewards, the builder's the rest, as in the full
games the other way round: how does the small game rank heart1's cards? With `--episodes 0` the pairs are the weights' evaluation decks.
`--plan-noise S` gives `--plan-share` of the learning decks (default 0.3) a plan of their own: a bias with spread S for each card and relic on the log of the values, drawn once per deck, so that its choices all lean one other way; evaluation plays without it.
`--force-share 0.2` does that in learning: that share of the learning decks takes a random rare card instead of its first card reward's
choice, so the network sees decks with cards it rarely gets offered (PLAN.md 14.2, "Test z wymuszoną rzadką kartą"). Evaluations stay as they are.

`--joint` (a world with an output per fight) adds an output that learns the chance of winning every fight still ahead from the
played results, because one deck's results go together and the product of the outputs misses that (PLAN.md 14.2, "Czy mocniej
nagradzać Hearta"). From `--joint-from` decks of the played phase on the decisions take product^(1-w) * joint^w, w =
`--joint-weight`; before that the product alone, while the new output learns. Checkpoints keep w, and stsbot.strategy.deck_net
decides with it in full games. `--init` of a network without it keeps the optimizer's state of the other weights.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

RARE_CARDS = ("BARRICADE", "BERSERK", "BLUDGEON", "BRUTALITY", "CORRUPTION", "DEMON_FORM", "DOUBLE_TAP", "EXHUME", "FEED", "FIEND_FIRE",
              "IMMOLATE", "IMPERVIOUS", "JUGGERNAUT", "LIMIT_BREAK", "OFFERING", "REAPER")  # the Ironclad's rare cards (--force-share)


# ---------------------------------------------------------------------- the elastic pool's pieces
def setup(run_name: str, step: int, device: str):
    import torch
    from stsbot.battle import LAYOUT, NetEvaluator
    from stsbot.nn.battle_net import load_checkpoint
    from stsbot.train.common import Run, camp_device
    run = Run(run_name)
    ck = run.checkpoint(step)
    device = camp_device(device)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.07)
    net, _ = load_checkpoint(ck["path"], LAYOUT, device)
    return {"ev": NetEvaluator(net, device, beta=float(ck.get("beta", 0.0))), "planner": run.config.get("planner")}


def fight_seed(base: int, k: int) -> int:
    return (base * 1000003 + k) % (2**61 - 1) + 1


def work(ctx, item):
    """[(won, share of the Heart's HP taken, share of max HP kept if won), ...] per deck of the piece,
    means over its fights."""
    from stsbot.battle import NetBattle, play_many
    from stsbot.scenarios import Scenario
    todo = []
    for j, s in enumerate(item["specs"]):
        for k in range(s["n"]):
            todo.append((j, Scenario(id=f"{item['key']}:{j}:{k}", seed=fight_seed(s["seed"], s.get("k0", 0) + k), act=s.get("act", 4), kind=s.get("kind", "boss"),
                                     floor=s.get("floor", 55), encounter=s.get("encounter", "THE_HEART"), deck=s["deck"],
                                     relics=s["relics"], potions=s.get("potions", []), max_hp=s["max_hp"], hp=s.get("hp", s["max_hp"]),
                                     bottled=s.get("bottled", {}))))
    out = [[] for _ in item["specs"]]
    it = iter(todo)

    def next_fight():
        for j, sc in it:
            try:
                gc, bc = sc.build()
            except Exception as e:
                print(f"{sc.id}: {type(e).__name__}: {e}", flush=True)
                out[j].append((0.0, 0.0, 0.0))
                continue
            return (j, bc, gc), bc, gc
        return None

    def on_done(key, rec):
        j, bc, _ = key
        if rec.won:
            out[j].append((1.0, 1.0, rec.hp_end / max(1, rec.max_hp)))
        else:
            ms = [bc.monsters[i] for i in range(len(bc.monsters))]
            hp, mx = sum(max(0, m.curHp) for m in ms), sum(m.maxHp for m in ms)
            out[j].append((0.0, 1.0 - hp / max(1, mx), 0.0))

    def on_error(key, e):
        print(f"fight of deck {key[0]}: {type(e).__name__}: {e}", flush=True)
        out[key[0]].append((0.0, 0.0, 0.0))

    battles = [NetBattle(ctx["ev"], planner=ctx["planner"], temperature=0.0, seed=0) for _ in range(min(16, len(todo)))]
    play_many(battles, ctx["ev"], next_fight, on_done, on_error)
    return [[float(np.mean([x[i] for x in r])) for i in range(3)] for r in out]


def quiet_engine():
    """What the engine prints from C++ goes nowhere, Python's prints stay: Monster::attackPlayerHelper writes a line per attack over 30
    hits, and a search's long fights with Book of Stabbing write tens of thousands of them."""
    import os
    import sys
    sys.stdout.flush()
    sys.stdout = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)
    os.close(nowhere)


def mcts_setup(sims: int, tune: bool = False):
    """Ziegler's search without a network, on fair copies of the fight: what scripts/builder_probe.py plays. With tune
    its rollouts play by a card table tuned for the deck at each fight's start (the fight bot `tm`'s search, stsbot.battle)."""
    import slaythespire as sts
    quiet_engine()
    agent = sts.Agent()
    agent.simulation_count_base = sims
    agent.verbosity_level = 0
    agent.rollout_reseed = True
    agent.early_stop = True
    return {"agent": agent, "sims": sims, "tune": tune}


def mcts_deck(ctx, key, s):
    """(won, share of the enemies' HP taken, share of max HP kept if won, turns, seconds) per fight of a deck;
    the Heart unless the spec names its act, floor and encounter."""
    import slaythespire as sts
    from stsbot.battle import reseeded_copy, single_move
    from stsbot.scenarios import Scenario
    out = []
    for k in range(s["n"]):
        t0 = time.perf_counter()
        sc = Scenario(id=f"{key}:{k}", seed=fight_seed(s["seed"], s.get("k0", 0) + k), act=s.get("act", 4), kind=s.get("kind", "boss"),
                      floor=s.get("floor", 55), encounter=s.get("encounter", "THE_HEART"), deck=s["deck"],
                      relics=s["relics"], potions=s.get("potions", []), max_hp=s["max_hp"], hp=s.get("hp", s["max_hp"]),
                      bottled=s.get("bottled", {}))
        gc, bc = sc.build()
        if s.get("burning"):  # the map's burning elite: the engine buffs the elite of that node (BattleContext::init)
            seed, act, x, y = s["burning"]
            gc.map = sts.SpireMap(seed, 20, act, True)
            gc.cur_map_node_x, gc.cur_map_node_y = x, y
            bc = sts.bot.battle_for_encounter(gc, getattr(sts.MonsterEncounter, sc.encounter))
        n = 0
        if ctx.get("tune"):  # as stsbot.battle's tuned search: once a fight, from what the player sees
            from stsbot.battle import visible_seed
            from stsbot.deck_tuning import deck_cards, table_of, tune
            from stsbot.battle import ROLLOUT_DEFAULTS as r
            ids, base = deck_cards(bc, sts.bot), sts.bot.play_priorities()
            x, _ = tune(sts, bc.copy(), ids, base, np.random.default_rng(visible_seed(bc)), r["pop"], r["elite"], r["gens"], r["tune_k"], r["sigma"])
            sts.bot.set_play_policy(table_of(x[:-1], ids, base), int(round(x[-1])))
        try:
            while bc.outcome == sts.BattleOutcome.UNDECIDED and n < 4000:
                b = reseeded_copy(bc)
                searcher = single_move(b)  # a root with one move: the same move without the search
                if searcher is None:
                    searcher = sts.BattleSearcher(b)
                    searcher.search(ctx["agent"].configure_searcher(searcher, b))
                if not searcher.get_root_edges():
                    break
                searcher.get_best_action().execute(bc)
                n += 1
        finally:
            if ctx.get("tune"):
                sts.bot.set_play_policy(None)
        won = bc.outcome == sts.BattleOutcome.PLAYER_VICTORY
        ms = [bc.monsters[i] for i in range(len(bc.monsters))]
        hp, mx = sum(max(0, m.curHp) for m in ms), sum(m.maxHp for m in ms)
        left = [p.name for p in bc.potion_slots if p not in (sts.Potion.EMPTY_POTION_SLOT, sts.Potion.INVALID)]
        out.append((float(won), 1.0 if won else 1.0 - hp / max(1, mx), bc.player.curHp / max(1, bc.player.maxHp) if won else 0.0,
                    float(bc.turn), time.perf_counter() - t0, float(bc.player.maxHp - s["max_hp"]), left))
    return out


def mcts_work(ctx, item):
    """The means over the fights of the piece's one deck, as mcts_deck's, and the sims (scripts/builder_probe.py)."""
    out = mcts_deck(ctx, item["key"], item["spec"])
    return [float(np.mean([x[i] for x in out])) for i in range(5)] + [ctx["sims"]]


def mcts_many(ctx, item, fields: int = 3):
    """[(won, share of the Heart's HP taken, share of max HP kept if won), ...] per deck of the piece, as work."""
    res = []
    for j, s in enumerate(item["specs"]):
        out = mcts_deck(ctx, f"{item['key']}:{j}", s)
        res.append([float(np.mean([x[i] for x in out])) for i in range(fields)])
    return res


def mcts_max_hp(ctx, item):
    """As mcts_many, with what the fights did to max HP as the fourth number (stsbot.strategy.builder's hp_chain)."""
    res = []
    for j, s in enumerate(item["specs"]):
        out = mcts_deck(ctx, f"{item['key']}:{j}", s)
        res.append([float(np.mean([x[i] for x in out])) for i in (0, 1, 2, 5)])
    return res


def segment_weights(lib, y, ahead):
    """Per decision and fight the weight of that fight's result in learning with segments: the product of the wins
    (fractions of the fight's plays) of the fights between the decision and it, 0 for the fights behind the decision. A
    fight after a lost one then teaches only the decisions after that loss, as a real game that would have ended there:
    the outputs learn the chance of winning a fight once the game has lived to it, whose product is the chance of
    winning them all (PLAN.md 14.2, "Dwie propozycje użytkownika"). lib: torch or numpy."""
    z = lib.where(ahead, y, 1.0 if lib is np else lib.ones_like(y))
    if lib is np:
        cp = np.cumprod(z, axis=1)
        before = np.concatenate([np.ones_like(cp[:, :1]), cp[:, :-1]], axis=1)
        return before * ahead
    cp = lib.cumprod(z, dim=1)
    before = lib.cat([lib.ones_like(cp[:, :1]), cp[:, :-1]], dim=1)
    return before * ahead.float()


def mcts_carry(ctx, item):
    """As mcts_max_hp, with the potions left as the fifth: those of the first won fight of a deck, else of its first
    (stsbot.strategy.builder's potions)."""
    res = []
    for j, s in enumerate(item["specs"]):
        out = mcts_deck(ctx, f"{item['key']}:{j}", s)
        left = next((x[6] for x in out if x[0] > 0), out[0][6])
        res.append([float(np.mean([x[i] for x in out])) for i in (0, 1, 2, 5)] + [left])
    return res


def mcts_timed(ctx, item):
    """As mcts_many, with the turns and the seconds too (scripts/builder_probe.py)."""
    return mcts_many(ctx, item, 5)


# ---------------------------------------------------------------------- training
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battle", required=True, help="the battle network checkpoint, runs/<run>/checkpoints/ckpt-<step>.pt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--warmup", type=int, default=30_000, help="episodes judged by the forecast")
    ap.add_argument("--episodes", type=int, default=60_000, help="episodes with played fights")
    ap.add_argument("--concurrent", type=int, default=256, help="warm-up episodes in lockstep")
    ap.add_argument("--round", type=int, default=512, help="played episodes per round")
    ap.add_argument("--group", type=int, default=16, help="fights played together per piece of the pool")
    ap.add_argument("--cores", type=int, default=8, help="the pool's cores when its control.json does not exist yet")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval-every-warmup", type=int, default=10_000)
    ap.add_argument("--eval-every", type=int, default=5_000)
    ap.add_argument("--eval-episodes", type=int, default=256)
    ap.add_argument("--eval-fights", type=int, default=2)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--reuse", type=float, default=2.0)
    ap.add_argument("--buffer", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", help="a builder.pt to continue from (skips the warm-up)")
    ap.add_argument("--resume", action="store_true", help="go on with this run in its played phase (after a crash or a restart of the machine): its "
                    "builder.pt with the optimizer and its deck counter from the last evaluation; the buffer starts empty (it is not "
                    "saved) and builder-best.pt stays as it was")
    ap.add_argument("--samples", type=int, default=0, help="random decisions per deck for the buffer (0: all)")
    ap.add_argument("--warmup-samples", type=int, help="--samples of the warm-up (default: --samples)")
    ap.add_argument("--warmup-reuse", type=float, help="--reuse of the warm-up (default: --reuse)")
    ap.add_argument("--random-episodes", type=int, default=0, help="decks of the random policy's evaluation (0: --eval-episodes)")
    ap.add_argument("--val-every", type=int, default=0, help="every n-th deck is held out for the validation loss (0: none)")
    ap.add_argument("--val-cap", type=int, default=40_000, help="held-out decisions kept")
    ap.add_argument("--val-rounds", type=int, default=10, help="rounds between validation losses")
    ap.add_argument("--judge", choices=["net", "mcts", "tm"], default="net",
                    help="who plays the fights of the played phase (tm: the search with a card table tuned per fight, the fight bot tm's)")
    ap.add_argument("--mcts-sims", type=int, default=1000)
    ap.add_argument("--eval-other", action="store_true", help="evaluations also play their decks with the other bot")
    ap.add_argument("--eval-shadow", type=int, default=0, help="decks of each evaluation that also play fights outside the reward")
    ap.add_argument("--look-rollouts", type=int, default=0, help="evaluations choose card rewards by a lookahead of this many draws")
    ap.add_argument("--look-depth", default="1", metavar="LOW[-HIGH]", help="how many next card rewards of the act it draws")
    ap.add_argument("--log-fights", action="store_true", help="append every played fight to fights.jsonl")
    ap.add_argument("--random-start", metavar="LOW[-HIGH]", help="evaluations take this many first decisions at random")
    ap.add_argument("--heart1-cards", metavar="CKPT", help="evaluations: Ziegler's network chooses at card rewards (only to compare, never in learning)")
    ap.add_argument("--plan-noise", type=float, default=0.0, help="the spread of a learning deck's own plan: a bias for each card and relic on the log of the values, the same for its whole episode")
    ap.add_argument("--plan-share", type=float, default=0.3, help="the share of the learning decks with such a plan")
    ap.add_argument("--force-share", type=float, default=0.0, help="this share of the learning decks takes a random rare card as its first card reward's choice")
    ap.add_argument("--force-card", metavar="CARD[,CARD]", help="evaluations play their seeds once per card, forced as the first card reward's choice")
    ap.add_argument("--no-first-eval", action="store_true", help="no evaluation at the played phase's start (a run continued "
                    "with --init from weights already evaluated)")
    ap.add_argument("--joint", action="store_true", help="an output for the chance of winning every fight ahead")
    ap.add_argument("--joint-weight", type=float, default=1.0, help="its weight in the decisions' value (product^(1-w) * joint^w)")
    ap.add_argument("--joint-from", type=int, default=2048, help="played decks before the decisions use it")
    ap.add_argument("--joint-loss", type=float, default=1.0, help="its loss's weight beside the per fight outputs'")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="a setting of HEART_DEFAULTS")
    args = ap.parse_args(argv)

    import slaythespire as sts
    import torch
    from stsbot import elastic
    from stsbot.progress import EVAL, Progress
    from stsbot.train import heart_builder as me  # the pool's workers import setup and work from here
    from stsbot.strategy.builder import (BOSSES, ELITE, FIRST_ELITES, HALL, HALL_FLOORS, HEART_DEFAULTS, PRE, HeartEpisode, adopt_timed_relics, batch,
                                         boss_acts, boss_specs, fight_name, fight_order, load_builder, load_optimizer, load_wider, make_net,
                                         run_episodes)
    from stsbot.strategy.runner import BattleEvaluator
    from stsbot.train.game_common import load_battle

    bpath = Path(args.battle)
    run_name, step = bpath.parts[-3], int(bpath.stem.split("-")[1])
    cfg = dict(HEART_DEFAULTS)
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = float(v)
    check = int(cfg["checkpoint"])
    if check and (not args.init or cfg["dealt"] or cfg["hp_bonus"]):
        raise SystemExit("checkpoint needs --init, and dealt and hp_bonus at 0: no partial rewards (PLAN.md 14.2)")
    acts = boss_acts(cfg)
    if acts and (check or cfg["dealt"] or cfg["hp_bonus"]):
        raise SystemExit("boss_acts needs no checkpoint, and dealt and hp_bonus at 0: no partial rewards (PLAN.md 14.2)")
    if cfg["relic_costs"] and not cfg["relics_timed"]:
        raise SystemExit("relic_costs needs relics_timed: its costs come in the acts after the relic")
    if (cfg["act1_elite"] or cfg["entry_hp"]) and not acts:
        raise SystemExit("act1_elite and entry_hp need boss_acts")
    if cfg["hallways"] and not (cfg["act1_elite"] and 1 <= cfg["elite_rewards"] <= cfg["hallways"] <= min(len(HALL_FLOORS), int(cfg["rewards"]))):
        raise SystemExit("hallways needs act1_elite, its elite among them (elite_rewards) and that many card rewards")
    if cfg["see_boss"] and not acts:
        raise SystemExit("see_boss needs boss_acts")
    if cfg["late_hallways"] and not (3 <= cfg["late_hallways"] <= 5 and cfg["act_elites"] and cfg["hp_chain"] and cfg["hallways"]):
        raise SystemExit("late_hallways takes 3 to 5, and needs act_elites, hp_chain and hallways")
    if cfg["act1_elites"] >= 2 and not (cfg["hallways"] >= 5 and cfg["elite_rewards"] <= 4 and cfg["hp_chain"]):
        raise SystemExit("act1_elites=2 needs hallways of at least 5, elite_rewards of at most 4 and hp_chain")
    if (cfg["act_elites"] and not acts) or (cfg["act3_second"] and 3 not in acts):
        raise SystemExit("act_elites needs boss_acts, and act3_second act 3's boss in it")
    if cfg["world_relics"] and not (cfg["relics_timed"] and cfg["relic_costs"] and cfg["hp_chain"]):
        raise SystemExit("world_relics needs relics_timed, relic_costs and hp_chain")
    if cfg["map"] and not (str(int(cfg["boss_acts"])) == "123" and cfg["relics_timed"] and cfg["hp_chain"] and cfg["hp_input"]
                           and cfg["gold_carry"] and cfg["shops"]):
        raise SystemExit("map needs boss_acts=123, relics_timed, hp_chain, hp_input, gold_carry and shops")
    if cfg["map"] and (cfg["hallways"] or cfg["late_hallways"] or cfg["act_elites"] or cfg["act1_elite"] or cfg["checkpoint"]):
        raise SystemExit("map has its own fights: no hallways, late_hallways, act_elites, act1_elite or checkpoint")
    if (cfg["segments"] or cfg["promise"] or cfg["keys"] or cfg["potions"]) and not cfg["map"]:
        raise SystemExit("segments, promise, keys and potions are for a map world")
    if cfg["potions"] and cfg["fight_potions"]:
        raise SystemExit("potions carries the potions: no fight_potions beside it")
    if cfg["shop_colorless"] and not cfg["shops"]:
        raise SystemExit("shop_colorless needs shops")
    if (cfg["forecast_state"] or cfg["relic_skip"] or cfg["explore_kinds"] or cfg["fair_smith"]) and not cfg["map"]:
        raise SystemExit("forecast_state, relic_skip, explore_kinds and fair_smith are for a map world")
    if not (0.0 <= cfg["explore_kinds"] <= 1.0 and 0.0 <= cfg["fair_smith"] <= 1.0):
        raise SystemExit("explore_kinds and fair_smith take 0 to 1")
    if cfg["hp_chain"] and (cfg["hp_carry"] or args.judge not in ("mcts", "tm")):
        raise SystemExit("hp_chain takes the place of hp_carry, and needs what --judge mcts tells of max HP")
    order = fight_order(cfg)
    extra = [k for k in order if k != ELITE and k not in acts and k <= HALL]  # shown one by one, the hallways together
    halls = [k for k in order if k > HALL]
    fights_named = [fight_name(k) for k in order] + ["Heart"]
    out = Path("data") / "builder" / args.name
    out.mkdir(parents=True, exist_ok=True)
    first_warmup = args.warmup  # the played phase's seeds come after the warm-up's
    if args.resume:
        if args.init:
            raise SystemExit("--resume takes the run's own builder.pt: no --init")
        args.init = str(out / "builder.pt")
    else:  # the run's own config stays; a resume is a line in log.jsonl
        (out / "config.json").write_text(json.dumps({"args": vars(args), "heart": cfg}, indent=1), encoding="utf-8")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    judge = BattleEvaluator(load_battle(args.battle, args.device), args.device)

    def judge_fn(x):  # with forecast_state the warm-up also asks what potions the fight leaves
        return judge.outcomes(x, keep=bool(cfg["forecast_state"]))
    assert not args.joint or acts, "--joint needs an output per fight (boss_acts)"
    net = make_net(stages=2 if check else 1, outputs=len(fights_named) if acts else 1, joint=int(args.joint), boss=int(cfg["see_boss"]),
                   gold=int(cfg["gold_carry"]), hp=int(cfg["hp_input"]), path=int(cfg["map"]), keys=int(cfg["keys"]),
                   potions=int(cfg["potions"])).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    if args.init:
        ck = torch.load(args.init, map_location=device)
        same = ("stages", "outputs", "joint", "boss", "gold", "hp") if cfg["act1_elite"] else ("stages", "joint", "boss", "gold", "hp")  # load_builder adds the elite's output, the joint one and the boss's input
        assert {k: v for k, v in ck["cfg"].items() if k not in same} == {k: v for k, v in net.cfg.items() if k not in same}, (ck["cfg"], net.cfg)
        if net.outputs > ck["cfg"].get("outputs", 1) + 1:
            load_wider(net, ck, cfg)
            fresh = True
        else:
            fresh = load_builder(net, ck)
        if cfg["relics_timed"]:
            adopt_timed_relics(net, ck)
        if "opt" in ck and not fresh:
            load_optimizer(opt, ck["opt"])
            for g in opt.param_groups:
                g["lr"] = args.lr
        print(time.strftime("%H:%M"), f"builder from {args.init} ({ck.get('episodes')} episodes)", flush=True)
        args.warmup = 0
    stamp = time.strftime("%m%d%H%M%S")
    calls = {"n": 0}

    def value_fn(feats):
        net.eval()
        with torch.no_grad():
            return np.concatenate([net(*batch(feats[i:i + 8192], device)).float().cpu().numpy() for i in range(0, len(feats), 8192)])

    def fight_fn(specs, who=None):
        """Play every spec's fights in the elastic pool; [(won, dealt, kept), ...] in the specs' order."""
        calls["n"] += 1
        work, setup, setup_args = (((me.mcts_carry if cfg["potions"] else me.mcts_max_hp if cfg["hp_chain"] else me.mcts_many), me.mcts_setup, (args.mcts_sims, (who or args.judge) == "tm")) if (who or args.judge) in ("mcts", "tm")
                                   else (me.work, me.setup, (run_name, step, args.device)))
        per = max(1, args.group // max(1, specs[0]["n"]))
        items = [{"key": f"{stamp}-c{calls['n']}-{i}", "specs": specs[i:i + per]} for i in range(0, len(specs), per)]
        res = elastic.run(out / "fights", items, work, setup=setup, setup_args=setup_args,
                          cores=args.cores, log_every=300, name=f"{args.name} fights")
        missing = [it["key"] for it in items if it["key"] not in res]
        if missing:
            print(time.strftime("%H:%M"), f"{len(missing)} pieces failed (errors.jsonl), counted as lost", flush=True)
        got = [tuple(r) for it in items for r in res.get(it["key"], [[0.0, 0.0, 0.0]] * len(it["specs"]))]
        if args.log_fights:
            with open(out / "fights.jsonl", "a", encoding="utf-8") as f:
                for spec, r in zip(specs, got):
                    f.write(json.dumps({**spec, "bot": who or args.judge, "won": r[0], "dealt": r[1], "kept": r[2]}) + "\n")
        return got

    forced = []  # with --force-card: each evaluation deck's card

    def play(seeds, mode, judge_kind, eps=0.0, fights=None):
        c = dict(cfg, fights=fights or cfg["fights"])
        episodes = [HeartEpisode(sts.GameContext(sts.CharacterClass.IRONCLAD, s, 20), s, c, mode, eps, judge_kind) for s in seeds]
        if mode == "greedy" and args.look_rollouts:
            low, _, high = args.look_depth.partition("-")
            for e in episodes:
                e.look = {"rollouts": args.look_rollouts, "depth": (int(low), int(high or low))}
        if mode == "greedy" and args.random_start:
            low, _, high = args.random_start.partition("-")
            for s, e in zip(seeds, episodes):
                e.random_start = random.Random(s).randint(int(low), int(high or low))
        if mode == "greedy" and forced:
            for k, e in enumerate(episodes):
                e.force_card = getattr(sts.CardId, forced[k])
        if mode == "greedy" and args.heart1_cards:
            from stsbot.strategy.ziegler import policy
            for e in episodes:
                e.card_picker = policy(args.heart1_cards).pick_card
        if mode == "learn" and args.plan_noise:
            for s, e in zip(seeds, episodes):
                r = random.Random(s + 2)
                if r.random() < args.plan_share:
                    e.plan = {"sigma": args.plan_noise, "rng": r, "bias": {}}
        if mode == "learn" and args.force_share:
            for s, e in zip(seeds, episodes):
                r = random.Random(s + 1)
                if r.random() < args.force_share:
                    e.force_card = getattr(sts.CardId, r.choice(RARE_CARDS))
        return run_episodes([e.play() for e in episodes], value_fn, judge_fn, fight_fn)

    def summary(res):
        st = [r[1] for r in res]
        s = {"reward": float(np.mean([x["reward"] for x in st])),
             "forecast": float(np.mean([x["forecast"] for x in st])),
             "skips": float(np.mean([x["skips"] / max(1, x["decisions"]) for x in st])),
             "deck": float(np.mean([x["deck_size"] for x in st])),
             "powers": float(np.mean([x["powers"] for x in st])),
             "upgraded": float(np.mean([x["upgraded"] for x in st]))}
        if "won" in st[0]:
            s["won"] = float(np.mean([x["won"] for x in st]))
            s["dealt"] = float(np.mean([x["dealt"] for x in st]))
            s["kept"] = float(np.mean([x["kept"] for x in st]))
            if "acts_won" in st[0]:  # as a full game counts: only what got through the fights before it reaches the Heart
                reach = np.array([np.prod(list(x["acts_won"].values())) for x in st])
                s["reach"] = float(reach.mean())
                s["heart_reached"] = float((reach * [x["won"] for x in st]).sum() / max(1e-9, reach.sum()))
        if "boss_won" in st[0]:
            s["boss_won"] = float(np.mean([x["boss_won"] for x in st]))
            for enc in BOSSES[check]:
                won = [x["boss_won"] for x in st if x["boss"] == enc.name]
                s[f"boss_{enc.name}"] = float(np.mean(won)) if won else float("nan")
        if cfg.get("shops"):
            for k in ("cards", "relics", "removals"):
                s[f"shop_{k}"] = float(np.mean([x["shop"][k] for x in st]))
        if cfg["act1_elite"]:
            s["elite_won"] = float(np.mean([x["acts_won"][ELITE] for x in st]))
            for name in FIRST_ELITES:
                won = [x["acts_won"][ELITE] for x in st if x["act_boss"][ELITE] == name]
                s[f"boss_{name}"] = float(np.mean(won)) if won else float("nan")
        if halls:
            s["halls_won"] = float(np.mean([np.prod([x["acts_won"][k] for k in halls]) for x in st]))
        for k in extra:
            s[f"fight{k}_won"] = float(np.mean([x["acts_won"][k] for x in st]))
            for name in {x["act_boss"][k] for x in st}:
                s[f"boss_{name}"] = float(np.mean([x["acts_won"][k] for x in st if x["act_boss"][k] == name]))
        for a in acts:
            s[f"act{a}_won"] = float(np.mean([x["acts_won"][a] for x in st]))
            for enc in BOSSES[a]:
                won = [x["acts_won"][a] for x in st if x["act_boss"][a] == enc.name]
                s[f"boss_{enc.name}"] = float(np.mean(won)) if won else float("nan")
        if cfg.get("map"):  # per deck: how the walk went, and with keys and potions what they did
            for k in ("map_followed", "map_broken", "map_kept", "map_changed", "burning_fights", "potions_found", "keys"):
                s[k] = float(np.mean([x.get(k, 0) for x in st]))
            for k in ("ruby_act", "emerald_act", "sapphire_act"):
                acts_at = [x[k] for x in st if k in x]
                s[k] = float(np.mean(acts_at)) if acts_at else float("nan")
            if cfg.get("potions"):
                s["shop_potions"] = float(np.mean([x["shop"].get("potions", 0) for x in st]))
        return s

    def show(tag, s):
        played = (f"Heart won {s['won']:.3f}, HP taken {s['dealt']:.3f}, HP kept {s['kept']:.3f}, "
                  if "won" in s else "")
        if "boss_won" in s:
            played = f"boss won {s['boss_won']:.3f}, " + played
        played = "".join(f"act {a} boss won {s[f'act{a}_won']:.3f}, " for a in acts) + "".join(f"{fight_name(k)} won {s[f'fight{k}_won']:.3f}, " for k in extra) + played
        if "halls_won" in s:
            played = f"all hallways won {s['halls_won']:.3f}, " + played
        if "elite_won" in s:
            played = f"act 1 elite won {s['elite_won']:.3f}, " + played
        if "won_other" in s:
            played += f"other bot won {s['won_other']:.3f}, "
        if "reach" in s:
            played += f"reached the Heart {s['reach']:.3f}, won of those {s['heart_reached']:.3f}, "
        return (f"{tag} reward {s['reward']:.3f} ({played}forecast {s['forecast']:.3f}; skips {s['skips']:.2f}, "
                f"deck {s['deck']:.1f}, powers {s['powers']:.1f}, upgraded {s['upgraded']:.2f}"
                + (f", shop {s['shop_cards']:.2f} cards {s['shop_relics']:.2f} relics {s['shop_removals']:.2f} removals" if "shop_cards" in s else "")
                + (f", plan followed {s['map_followed']:.1f} broken {s['map_broken']:.2f}, free walk kept {s['map_kept']:.1f} changed {s['map_changed']:.1f}"
                   if "map_followed" in s else "")
                + (f", keys {s['keys']:.2f} (ruby act {s['ruby_act']:.2f}, emerald {s['emerald_act']:.2f}, sapphire {s['sapphire_act']:.2f}), "
                   f"burning elites {s['burning_fights']:.2f}" if cfg.get("keys") else "")
                + (f", potions found {s['potions_found']:.2f} bought {s['shop_potions']:.2f}" if cfg.get("potions") else "") + ")")

    def log(rec):
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def save(done, name="builder.pt"):
        torch.save({"state": net.state_dict(), "opt": opt.state_dict(), "cfg": net.cfg, "heart": cfg, "episodes": done,
                    **({"joint_weight": net.joint_weight} if net.joint is not None else {})}, out / name)

    buf_x, buf_y = [], []
    val_x, val_y = [], []
    rng = random.Random(args.seed)
    losses = []
    decks = 0
    best_val = float("inf")

    def validate_outputs(done):
        """Per fight the error on the held-out decks' decisions before it against predicting their mean, in all and
        by the decision's stage; keeps the weights with the best mean ratio."""
        nonlocal best_val
        net.eval()
        with torch.no_grad():
            p = torch.cat([torch.sigmoid(net.logits(*batch(val_x[i:i + 2048], device)))
                           for i in range(0, len(val_x), 2048)]).float().cpu().numpy()
        y, stage = np.array(val_y), np.array([f["scalars"][PRE] for f in val_x])
        train = float(np.mean(losses[-200:])) if losses else float("nan")
        ratios = []
        # with segments a fight counts for a decision only as far as the fights between them were won (its weight)
        wts = segment_weights(np, y, np.arange(net.outputs)[None] >= stage[:, None]) if cfg["segments"] else np.ones_like(y)
        for k, name in enumerate(fights_named):
            at = (stage <= k) & (wts[:, k] > 0)
            if not at.any():
                continue
            loss, var = float(((p[at, k] - y[at, k]) ** 2).mean()), float(y[at, k].var())
            ratios.append(loss / var if var > 1e-4 else 1.0)  # a fight nearly always won says nothing here
            by = [float(((p[q, k] - y[q, k]) ** 2).mean() / max(y[q, k].var(), 1e-9)) if q.any() else float("nan")
                  for q in ((stage == s) & (wts[:, k] > 0) for s in range(k + 1))]
            corr = float(np.corrcoef(p[at, k], y[at, k])[0, 1])
            print(time.strftime("%H:%M"), f"val [{done}] {name}: loss {loss:.4f}, predicting the mean {var:.4f}, by stage "
                  + " ".join(f"{r:.3f}" for r in by) + f", predicted {p[at, k].mean():.3f}, played {y[at, k].mean():.3f}, "
                  f"corr {corr:.3f}, training loss {train:.4f}, {int(at.sum())} decisions", flush=True)
            log({"kind": "val_output", "episodes": done, "fight": name, "loss": loss, "var": var, "by_stage": by, "train": train,
                 "pred": float(p[at, k].mean()), "played": float(y[at, k].mean()), "corr": corr, "n": int(at.sum())})
        if net.joint is not None:
            with torch.no_grad():
                j = torch.cat([torch.sigmoid(net.heads(*batch(val_x[i:i + 2048], device))[1])
                               for i in range(0, len(val_x), 2048)]).float().cpu().numpy()
            ahead = np.arange(net.outputs)[None] >= stage[:, None]
            all_won = np.where(ahead, y, 1.0).prod(1)
            prod = np.where(ahead, p, 1.0).prod(1)
            loss, var = float(((j - all_won) ** 2).mean()), float(all_won.var())
            by = [float(((j[stage == s] - all_won[stage == s]) ** 2).mean() / max(all_won[stage == s].var(), 1e-9)) for s in range(net.outputs)
                  if (stage == s).any()]
            corr, corr_prod = float(np.corrcoef(j, all_won)[0, 1]), float(np.corrcoef(prod, all_won)[0, 1])
            print(time.strftime("%H:%M"), f"val [{done}] joint: loss {loss:.4f}, predicting the mean {var:.4f}, by stage "
                  + " ".join(f"{r:.3f}" for r in by) + f", predicted {j.mean():.3f}, product {prod.mean():.3f}, played {all_won.mean():.3f}, "
                  f"corr {corr:.3f} (product {corr_prod:.3f}), weight {net.joint_weight:.2f}, {len(j)} decisions", flush=True)
            log({"kind": "val_joint", "episodes": done, "loss": loss, "var": var, "by_stage": by, "pred": float(j.mean()),
                 "product": float(prod.mean()), "played": float(all_won.mean()), "corr": corr, "corr_product": corr_prod,
                 "weight": net.joint_weight, "n": len(j)})
        if np.mean(ratios) < best_val:
            best_val = float(np.mean(ratios))
            save(done, "builder-best.pt")

    def validate(done):
        """The error on the held-out decks' decisions against predicting their mean; keeps the best weights."""
        nonlocal best_val
        if len(val_x) < args.batch:
            return
        if acts:
            return validate_outputs(done)
        y = np.array(val_y)
        pred = np.concatenate([value_fn(val_x[i:i + 2048]) for i in range(0, len(val_x), 2048)])
        loss, var = float(((pred - y) ** 2).mean()), float(y.var())
        train = float(np.mean(losses[-200:])) if losses else float("nan")
        print(time.strftime("%H:%M"), f"val [{done}]: loss {loss:.4f}, predicting the mean {var:.4f}, training loss {train:.4f}, "
              f"predicted {pred.mean():.3f}, played {y.mean():.3f}, corr {np.corrcoef(pred, y)[0, 1]:.3f}, {len(y)} decisions", flush=True)
        log({"kind": "val", "episodes": done, "loss": loss, "var": var, "train": train, "pred": float(pred.mean()),
             "played": float(y.mean()), "corr": float(np.corrcoef(pred, y)[0, 1]), "n": len(y)})
        if check:
            pre = np.array([f["scalars"][PRE] > 0 for f in val_x])
            print(time.strftime("%H:%M"), f"val [{done}] before the boss: loss {((pred[pre] - y[pre]) ** 2).mean():.4f}, predicting the mean "
                  f"{y[pre].var():.4f}, played {y[pre].mean():.3f}; after it: loss {((pred[~pre] - y[~pre]) ** 2).mean():.4f}, predicting "
                  f"the mean {y[~pre].var():.4f}, played {y[~pre].mean():.3f}", flush=True)
            log({"kind": "val_stages", "episodes": done, "pre_loss": float(((pred[pre] - y[pre]) ** 2).mean()), "pre_var": float(y[pre].var()),
                 "post_loss": float(((pred[~pre] - y[~pre]) ** 2).mean()), "post_var": float(y[~pre].var())})
        if loss / var < best_val:
            best_val = loss / var
            save(done, "builder-best.pt")

    def pick(samples, want):
        """`want` random decisions of a deck, with the checkpoint per stage (a lost fight's deck has no later ones)."""
        if not check:
            return rng.sample(samples, want) if len(samples) > want else samples
        pre = [x for x in samples if x[0]["scalars"][PRE] > 0]
        post = [x for x in samples if x[0]["scalars"][PRE] == 0]
        n = round(want * 2 / 3)
        return rng.sample(pre, min(n, len(pre))) + rng.sample(post, min(want - n, len(post)))

    def learn(res, want, reuse):
        nonlocal decks
        n_new = 0
        for samples, _ in res:
            decks += 1
            if want:
                samples = pick(samples, want)
            if args.val_every and decks % args.val_every == 0:
                val_x.extend(f for f, _ in samples)
                val_y.extend(g for _, g in samples)
                continue
            for f, g in samples:
                buf_x.append(f)
                buf_y.append(g)
                n_new += 1
        if len(val_x) > args.val_cap:
            del val_x[:len(val_x) - args.val_cap]
            del val_y[:len(val_y) - args.val_cap]
        if len(buf_x) > args.buffer:
            del buf_x[:len(buf_x) - args.buffer]
            del buf_y[:len(buf_y) - args.buffer]
        net.train()
        for _ in range(max(1, int(n_new * reuse / args.batch))):
            idx = [rng.randrange(len(buf_x)) for _ in range(args.batch)]
            b = batch([buf_x[i] for i in idx], device)
            y = torch.tensor([buf_y[i] for i in idx], dtype=torch.float32, device=device)
            if acts:  # only the fights still ahead of the decision
                ahead = torch.arange(net.outputs, device=device) >= b[2][:, PRE:PRE + 1]
                per, joint = net.heads(*b)  # with map: b has each row's head, the half of its episode
                w = segment_weights(torch, y, ahead) if cfg["segments"] else ahead.float()
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(per, y, reduction="none") * w).sum() / w.sum().clamp(min=1e-6)
                if joint is not None:  # all of them won
                    loss = loss + args.joint_loss * torch.nn.functional.binary_cross_entropy_with_logits(joint, torch.where(ahead, y, 1.0).prod(1))
            else:
                loss = torch.nn.functional.mse_loss(net(*b), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))

    def shadow(res, done):
        """Fights outside the reward, to see what the reward leaves out; one line per fight in the log."""
        def bosses(name, act, share=1.0, who=None):
            specs = [s for i, (_, st) in enumerate(res) for s in boss_specs(st["before_boss"][act], eval_seeds[i], act, share)]
            won = np.array([r[0] for r in fight_fn(specs, who)]).reshape(len(res), -1)
            rec = {"fight": name, "won": float(won.mean()), **{e.name: float(won[:, k].mean()) for k, e in enumerate(BOSSES[act])}}
            print(time.strftime("%H:%M"), f"shadow [{done}] {name}: won {rec['won']:.3f} (" +
                  ", ".join(f"{e.name} {rec[e.name]:.3f}" for e in BOSSES[act]) + f"), {len(res)} decks", flush=True)
            log({"kind": "shadow", "episodes": done, "decks": len(res), **rec})
        bosses("act1", 1)
        bosses("act2_hp70", check or 2, 0.7)
        bosses("act3", 3)
        if args.eval_other:
            who = "net" if args.judge in ("mcts", "tm") else "mcts"
            bosses(f"act{check or 2}_other", check or 2, 1.0, who)
            won = float(np.mean([r[0] for r in fight_fn([st["final"] for _, st in res], who)]))
            print(time.strftime("%H:%M"), f"shadow [{done}] Heart with the other bot: won {won:.3f}, the same decks", flush=True)
            log({"kind": "shadow", "episodes": done, "decks": len(res), "fight": "heart_other", "won": won})

    def evaluate(phase, done, t_phase, total):
        played = phase == "played"
        res = play(eval_seeds, "greedy", "played" if played else "forecast", fights=args.eval_fights if played else None)
        s = summary(res)
        other = None
        if played and args.eval_other and not args.eval_shadow:
            other = fight_fn([st["final"] for _, st in res], "net" if args.judge in ("mcts", "tm") else "mcts")
            s["won_other"] = float(np.mean([o[0] for o in other]))
        el = time.time() - t_phase
        eta = (total - done) / max(1e-9, done / el) if done else 0
        print(time.strftime("%H:%M"), f"{phase} [{done}/{total}]", show("greedy:", s),
              f"loss {np.mean(losses[-200:]) if losses else float('nan'):.4f},",
              f"{done / max(1e-9, el):.1f} episodes/s, phase ends in {eta / 3600:.1f} h", flush=True)
        log({"kind": "greedy", "phase": phase, "episodes": done, "loss": float(np.mean(losses[-200:])) if losses else None, **s})
        if played and args.eval_shadow:
            shadow(res[:args.eval_shadow], done)
        if played:
            starts = {}
            if args.random_start or forced:
                net.eval()
                inputs = [st["start"]["input"] for _, st in res]
                with torch.no_grad():
                    p = torch.cat([torch.sigmoid(net.logits(*batch(inputs[i:i + 1024], device))) for i in range(0, len(inputs), 1024)]).float().cpu().numpy()
                starts = {k: {"start_deck": st["start"]["deck"], "start_stage": int(inputs[k]["scalars"][PRE]), "start_pred": [round(float(x), 4) for x in p[k]]}
                          for k, (_, st) in enumerate(res)}
            with open(out / "decks.jsonl", "a", encoding="utf-8") as f:
                for k, (seed, (_, st)) in enumerate(zip(eval_seeds, res)):
                    at_boss = {"boss_won": st["boss_won"], "boss": st["boss"], "before_boss": st["before_boss"][check]} if check else {}
                    if acts:
                        at_boss = {"acts_won": st["acts_won"], "act_boss": st["act_boss"], "before_boss": {a: st["before_boss"][a] for a in (*[ELITE] * bool(cfg["act1_elite"]), *acts)}}
                    f.write(json.dumps({"episodes": done, "seed": seed, "won": st["won"], "forecast": st["forecast"],
                                        **({"forced": forced[k]} if forced else {}), **({"won_other": other[k][0]} if other else {}),
                                        **starts.get(k, {}), **at_boss, **st["final"]}) + "\n")
            save(done, f"builder-{done}.pt")
        save(done)

    eval_seeds = list(range(10**6, 10**6 + args.eval_episodes))
    if args.force_card:
        names = args.force_card.split(",")
        forced[:] = [n for n in names for _ in eval_seeds]
        eval_seeds = eval_seeds * len(names)
    prog = None
    if args.warmup:
        prog = Progress(out / "fights", args.warmup, unit="episodes", name=f"{args.name} warm-up", phase="warm-up, the played phase comes after it",
                        eval_every=args.eval_every_warmup, first_eval=0)
    if not args.init:
        t0 = time.time()
        base = summary(play(eval_seeds[:args.random_episodes or None], "random", "played", fights=args.eval_fights))
        print(time.strftime("%H:%M"), show("random policy:", base), f"{time.time() - t0:.0f} s", flush=True)
        log({"kind": "random", **base})

    seed = args.seed * 10**7
    done, next_eval, t1 = 0, 0, time.time()
    while done < args.warmup:
        if done >= next_eval:
            with prog.evaluating():
                evaluate("warm-up", done, t1, args.warmup)
            next_eval += args.eval_every_warmup
            prog.mark(EVAL, next_eval)
        seeds = list(range(seed, seed + args.concurrent))
        seed += args.concurrent
        res = play(seeds, "learn", "forecast", args.eps)
        done += len(res)
        learn(res, args.samples if args.warmup_samples is None else args.warmup_samples,
              args.reuse if args.warmup_reuse is None else args.warmup_reuse)
        prog.step(len(res))

    buf_x.clear()
    buf_y.clear()
    val_x.clear()  # their targets were forecasts
    val_y.clear()
    first = args.eval_every if args.no_first_eval else 0
    done, next_eval, t2, rounds = 0, first, time.time(), 0
    if args.resume:  # the evaluation at the saved count is already done; the seeds go on where they were
        done = int(ck.get("episodes", 0))
        first = next_eval = done + args.eval_every
        seed = args.seed * 10**7 + -(-first_warmup // args.concurrent) * args.concurrent + done
        best_val = float("-inf")  # builder-best.pt stays: the best ratio so far is not saved
        print(time.strftime("%H:%M"), f"resumed at {done} decks (the buffer starts empty)", flush=True)
        log({"kind": "resume", "done": done, "time": time.time()})
    prog = Progress(out / "fights", args.episodes, unit="decks", done=done, name=args.name, eval_every=args.eval_every, first_eval=first, final_eval=True)
    while done < args.episodes:
        if net.joint is not None:
            net.joint_weight = args.joint_weight if done >= args.joint_from else 0.0
        if done >= next_eval:
            with prog.evaluating():
                evaluate("played", done, t2, args.episodes)
            next_eval += args.eval_every
            prog.mark(EVAL, next_eval)
        seeds = list(range(seed, seed + args.round))
        seed += args.round
        res = play(seeds, "learn", "played", args.eps)
        done += len(res)
        learn(res, args.samples, args.reuse)
        rounds += 1
        if args.val_every and rounds % args.val_rounds == 0:
            validate(done)
        prog.step(len(res))
    with prog.evaluating():
        evaluate("played", done, t2, args.episodes)
    validate(done)
    prog.finish()
    print(time.strftime("%H:%M"), "done", flush=True)


if __name__ == "__main__":
    main()
