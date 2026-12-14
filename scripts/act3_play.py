"""Learning from the end, act 3's start: playouts from act 3's start to the game's end, for W_3 and V_3 (the sketch of
W_3 and V_3, the user's decision of 2026-11-18 17:47; PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11).

Each start is people's state at act 3's start (--states: scripts/human_act3.py sample --point start) put on a frame: a
generator game at act 3's start (boundary "act3", the frame's seed from the start, a retry adds 10 000 000), whose deck,
relics, HP, max HP and gold become the start's (human_act4.transplant; the frame's potions stay), whose ruby and
sapphire keys become the run's (keys_run) and whose emerald key stays the frame's, so that its act 3 map has a burning
elite exactly when the key is missing. Our bot's own starts (real_builder --eval-only --stop-at act3, a record with "potions") keep their potions, all three keys, the act 3 map rebuilt from their seed and emerald key and their boss (own_start). With --seeds the generator's own games at act 3's start are the starts. Variants:
the start itself and --kind-twins twins with one change each (hp: the share of max HP drawn from --hp-range; upgrade:
one card upgraded; add: a card of the reward pools by rarity; remove: a card, a basic or curse more often; ruby,
sapphire, emerald: that key already held, only for a start that lacks it, the emerald twin's map rebuilt without the
burning elite and played only for our own starts, whose map seed is known: no_burning), with --twin-pick N only N of
those kinds per start, drawn at random; every variant on the same playout seeds (differences between variants are
paired).

Option sets (the user's decision of 2026-11-18 20:14; PLAN.md 14.2, part 11, "Jak rozróżniać stany różniące się jedną
zmianą"): in a --branch-share of the playouts the act 3 policy keeps the state before one of the rows' decisions
(--branch-kinds, drawn uniformly among the playout's), and in a --branch-camp share the state before the last
campfire's choice. After the playout every option there plays the rest of the game once more on one shared seed (with
--branch-seeds n on n seeds shared by the options, the first the same as with one; "outs" keeps each seed's result) (the
campfire's options as act3_rest.py's: rest, recall, lift, toke, dig, smith once per card, --branch-smiths of them), so
that the states after every option get a real outcome: data free of the choice's bias, and tests of choices. Each
option keeps its line's first act 3 places after the option's node (points, as a playout's: the next node entered or
boss fight begun, and one more), V_3's rows for the option's state (from 2026-11-19 07:00; earlier sets have none).

A playout is three segments, each from an honest copy with a seed of its own, recorded, so that when the policy after a
cut point improves only the suffix from that point is played again, on the same seeds (PLAN.md 14.2, part 11, "Jak
ulepszenia idą w dół"):
1. act 3's rows, from the start to the rest site in act 3's last row (boundary act3-boss);
2. that campfire, act 3's bosses and their rewards, to act 4's start (boundary act4);
3. act 4.
In segments 1 and 2 every decision is the act 3 policy's (--act3-policy, stsbot.strategy.act3_policy: iteration 0 by B_3
and W_4; with a "v3=..." part, iteration 1 and on, by V_3 at the next place; at --act3-tau), every fight is played for real by --bot (tm since 2026-11-29, before tm_ufast; the user's question of 2026-11-18 17:41: one
bot for all the data; the user's decision of 2026-11-29 00:06: full tm in all of it). Act 4 is played as act 4's data plays it (scripts/human_act4.py): its decisions by the act 4
value policy (--value-policy, at --value-tau), its elite and Heart by --bot.

    python scripts/act3_play.py play --name h35a --states h35a --cores 12 --per-piece 1 --kind-twins hp=1,upgrade=1 --hp-range 0.3-1 --playouts 1 --act3-policy "b3=b3w1,b3w2,b3w3,b3w4;w4=w4hh1,w4hh2,w4hh3,w4hh4" --value-policy "shop=vs2a,vs2b;elite=ve2a,ve2b;heart=vh2a,vh2b" --act4-judge data\\judge\\j4d\\judge.pt
    python scripts/act3_play.py report --name h35a

With --sim-judge (docs/todo.md 40; PLAN.md 2.2, 2026-12-04 09:45 and 11:50) act 3's fights are drawn from the fight
outcome model (scripts/fight_outcome.py, Game._outcome_fight) instead of played, those inside events still played by
--bot (sim_fights): a simulated act 3 that sets up act 4's starts, its lines stopping at act 4's start (--sim-stop act4;
a playout's "sim" and "sim_stop" mark them). --starts-of plays only the starts another run played (e.g. a test part).

Output: data/act3/<name>/parts/<piece>.jsonl, a line per variant: seed, v, kind (base, human, twin), ops, made, state (act
3's start after the variant's changes), playouts: one dict each with seeds (the three segments'), out ([reached the last
campfire, reached act 4, beat the Heart]), camp (the state at the last campfire, before its choice), act4 (the state at
act 4's start), points (the act 3 policy's states on entering each act 3 node: x, y, room, state, ahead), bosses (act 3's
boss fights: [kind, won, HP lost]), a4 ([beat the Heart, elite, Heart] as act4_data.act4_fights gives them), trace (act
4's value policy points) and miss (decisions no value policy made); then seconds, policy and, for people's starts, human.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import act4_data as D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "act3"
PLAY_ALL = "3-hallway,3-elite,3-boss,3-event,4-elite,4-boss"  # every fight from act 3's start, by --bot
try:
    import slaythespire as _sts
    RAT = _sts.GameAction.RewardsActionType if hasattr(_sts.GameAction, "RewardsActionType") else _sts.RewardsActionType
except ImportError:  # the engine is only needed to play
    RAT = None


def setup(judge_path, bot, act4_judge, judge_device, tm_name, value_policy, value_tau, act3_policy, act3_tau,
          cost_fights="", danger_fights="", price_weights=""):
    """act4_data's worker setup with every fight of acts 3 and 4 played by the bot, act 4's value policy and the act 3
    policy."""
    from stsbot.strategy import act3_policy as P
    ctx = D.setup(judge_path, False, bot, act4_judge, judge_device, "", value_policy, value_tau, tm_name, play=PLAY_ALL,
                  cost_fights=cost_fights, danger_fights=danger_fights, price_weights=price_weights)
    ctx["act3_policy"] = P.Act3Policy(P.load_nets(act3_policy, judge_device), judge_device, act3_tau)
    ctx["act3_spec"] = act3_policy
    return ctx


def clone_worker(shared: dict) -> dict:
    """A helper's context (stsbot/spread.py): its own slot and policies, the networks shared."""
    from stsbot import spread
    ctx = D.clone_worker(shared)
    ctx["act3_policy"] = spread.twin(shared["act3_policy"])
    return ctx


def option_seconds(line: dict) -> float:
    """Core seconds of a variant's option sets."""
    return sum(o.get("seconds") or 0.0 for p in line["playouts"] for b in ("branch", "camp_branch") if p.get(b)
               for o in p[b]["options"])


def _frame(slot, ctx, seed0: int, tries: int = 12, floor: int | None = None):
    """A generator game at act 3's start (or after act 3 floor `floor` when given; seed: seed0, retry +10M), or None."""
    stop = f"act3-floor{int(floor)}" if floor is not None else "act3"
    for t in range(tries):
        fseed = seed0 + t * 10_000_000
        res = D.play_games(slot, ctx, [(fseed, None)], f"a3s:{fseed}", stop_at={stop})[0]
        if res is not None and not res.error and res.stopped == stop and res.stop_gc is not None:
            return res.stop_gc
    return None


def own_start(base, rec: dict, act: int) -> dict:
    """Our bot's own start (real_builder --stop-at: a record with "potions") on its frame: its potions, its emerald key,
    and (when at the act's start, y < 0) the act's map and boss as its game had them. People's records unchanged."""
    import slaythespire as sts
    if rec.get("potions") is None:
        return rec
    for i, p in enumerate(base.potion_slots):
        if p != sts.Potion.EMPTY_POTION_SLOT:
            base.discard_potion(i)
    for name in rec["potions"]:
        base.obtain_potion(getattr(sts.Potion, name))
    green = bool((rec.get("keys_run") or {}).get("green"))
    out = {**rec, "boss_match": base.boss.name == rec.get("boss")}
    base.green_key = green
    if int(base.cur_map_node_y) < 0:
        base.map = sts.SpireMap(int(rec["frame_seed"]), 1, act, not green)  # A1+: the act's elites as at A20
    if rec.get("boss"):
        base.boss = getattr(sts.MonsterEncounter, rec["boss"])
    return out


def no_burning(gc, rec: dict | None, act: int) -> bool:
    """An emerald key twin of our own start (variants' ("key", "green")): the act's map rebuilt from the start's seed as
    the engine builds it for a run that holds the key, so without the burning elite (own_start's map, the same nodes).
    False for a start whose map seed is not known (people's and the generator's): such a twin is not played."""
    import slaythespire as sts
    if rec is None or rec.get("potions") is None or rec.get("frame_seed") is None:
        return False
    gc.map = sts.SpireMap(int(rec["frame_seed"]), 1, act, False)
    return True


def variants(s0: dict, rng: random.Random, item: dict) -> list:
    """[(kind, ops)]: the start, then the --kind-twins twins (with --twin-pick only that many of the kinds, drawn at
    random), each change different within its kind."""
    from stsbot.strategy import variants as V
    base_ops = []
    forced = [r for r in (item.get("add_relic") or []) if r not in (s0.get("relics") or [])]
    if forced:  # --add-relic: the start itself gets one of these relics it lacks (a fresh counter), the same in every arm
        base_ops = [("relic", forced[rng.randrange(len(forced))])]
    specs = [("base", base_ops)]
    hp_range = item.get("hp_range")
    kinds = dict(item.get("kind_twins") or {})
    pick = int(item.get("twin_pick") or 0)
    if 0 < pick < len(kinds):
        kept = set(rng.sample(sorted(kinds), pick))
        kinds = {k: n for k, n in kinds.items() if k in kept}
    shared = None  # map twins: one depth, HP share and node for all of a start's map twins (variants.MAP_TWINS)
    for kind, n in kinds.items():
        seen = []
        for _ in range(n):
            ops = []
            for _ in range(10):
                if kind in V.MAP_TWINS:
                    if shared is None:
                        lo, hi = item.get("map_depth") or (2, 6)
                        shared = (rng.randint(int(lo), int(hi)), round(rng.uniform(*(hp_range or (0.3, 0.7))), 3),
                                  round(rng.random(), 6))
                    ops = [("map", kind, *shared)]
                else:
                    ops = ([("hp", round(rng.uniform(*hp_range), 3))] if kind == "hp" and hp_range
                           else V.twin(s0, rng, 1, {kind: 1.0}))
                if ops and ops not in seen:
                    break
            if ops and ops not in seen:
                seen.append(ops)
                specs.append(("twin", ops))
    return specs


def boss_fights(res) -> list:
    return [[str(f[0]), int(bool(f[1])), int(f[2])] for f in res.fights if f[0] == "3-boss"]


_PLACE = False  # --place-seeds (work() sets it from the job's item)


def place(c, seed: int) -> None:
    """With --place-seeds, give a playout's or an option branch's game seeds by place (the engine's place_seed, PLAN.md
    14.2 part 11): the hidden state on entering a map node then comes from (this seed, act, node), shared by every game
    of the measurement with the same seed (a start and its twins, the options of a set), so that they meet the same
    event, shop, fights and rewards at the same node. The bot's own honest copies clear it."""
    if _PLACE:
        from stsbot.strategy.options import mix
        c.place_seed = (int(mix(seed, 0xB3F5)) & 0xFFFFFFFFFFFFFFFF) or 1


@contextlib.contextmanager
def sim_fights(slot, ctx, act: int):
    """Under --sim-judge, with this act among ctx["sim"]'s acts: the act's fights drawn from the fight outcome model
    (GameConfig.fights "judge", Game._outcome_fight) instead of played, except the fights inside events (fight_kind
    "<act>-event": Colosseum, Masked Bandits, Mind Bloom, Mysterious Sphere and the like), which the model never saw
    and the bot plays (PLAN.md 2.2, 2026-12-04 11:50). The slot's settings come back afterwards; a no-op otherwise."""
    sim = ctx.get("sim")
    if sim is None or act not in sim["acts"]:
        yield
        return
    saved = (slot.cfg.fights, slot.cfg.judge_play, slot.fight_judge)
    slot.cfg.fights, slot.cfg.judge_play, slot.fight_judge = "judge", (f"{act}-event",), sim["judge"]
    try:
        yield
    finally:
        slot.cfg.fights, slot.cfg.judge_play, slot.fight_judge = saved


def load_sim(ctx, item: dict, acts: tuple):
    """ctx["sim"] for a piece with --sim-judge (the fight outcome model, loaded once a worker; the simulated acts; the
    boundary the line stops at), or none."""
    if not item.get("sim_judge"):
        ctx.pop("sim", None)
        return
    if ctx.get("sim_path") != item["sim_judge"]:
        from stsbot.strategy import judge as J
        ctx["sim_net"], ctx["sim_path"] = J.load(item["sim_judge"]), item["sim_judge"]
    ctx["sim"] = {"judge": ctx["sim_net"], "stop": item.get("sim_stop") or "",
                  "acts": tuple(item.get("sim_acts") or acts)}


def _segment(slot, ctx, gc, seed: int, tag: str, stop: str | None, act3: bool):
    """One segment from an honest copy of gc with this seed, to the boundary stop (None: the game's end)."""
    import slaythespire as sts

    from stsbot.strategy import act3_policy as P
    from stsbot.train.game_common import fight_kinds
    start = sts.bot.resampled_copy(gc, seed)
    place(start, seed)
    if act3:
        if stop == "act3-boss":
            ctx["act3_policy"].reset()  # a new playout: its nodes are noted from the start
        slot.cfg.win_play = fight_kinds(PLAY_ALL)
        slot.fight_judge = ctx["gen_judge"]
        slot.value_policy = P.Chain(ctx["act3_policy"], ctx["value_policy"])
    else:
        slot.cfg.win_play = fight_kinds(D.PLAY)
        slot.fight_judge = ctx["act4_judge"]
        slot.value_policy = ctx["value_policy"]
        # a new game: no card-select point left from the previous playout's act 4 (ValuePolicy._point; every other
        # policy of a playout is reset or new; Gemini 4 Neon's audit of 2026-12-01, 4.1, shared slot state)
        getattr(slot.value_policy, "reset", lambda: None)()
    kw = {"stop_at": {stop}} if stop else {}
    with sim_fights(slot, ctx, 3 if act3 else 4):
        return D.play_games(slot, ctx, [(seed, start)], tag, **kw)[0]


SUFFIX_POINTS = 2  # an option's first act 3 places after its node, kept for V_3 (the next node or boss fight, and one more);
# a path option keeps its own node too (suffix own=True)


def suffix(slot, ctx, gc, seed: int, tag: str, points: list | None = None, own: bool = False) -> list:
    """The rest of the game from gc (a live copy, the option already taken) to its end, as one game with the act 3 and
    act 4 policies and every fight by the bot: [reached the last campfire, reached act 4, beat the Heart] (None when
    the game failed). points: filled with the first SUFFIX_POINTS act 3 places the rest of the game enters after the
    option's own node (as a playout's points: the state on entering a node, or at an act 3 boss fight's start), the
    rows V_3 learns the option's state from. The policy's node notes start afresh for this line; they only record
    (no decision reads them while act 3's rows last), so the game is the same as without them. own (a path option,
    since 2026-11-26): the option's own node too, first, so that a line that dies in it still gives the row the policy
    valued, with its 0."""
    from stsbot.strategy import act3_policy as P
    from stsbot.train.game_common import fight_kinds
    seen = set()
    slot.cfg.win_play = fight_kinds(PLAY_ALL)
    slot.fight_judge = ctx["gen_judge"]
    slot.value_policy = P.Chain(ctx["act3_policy"], ctx["value_policy"])
    y0 = int(gc.cur_map_node_y)
    if points is not None:
        ctx["act3_policy"].reset()
    r = D.play_games(slot, ctx, [(seed, gc)], tag, on_boundary=lambda name, g: seen.add(name))[0]
    if r is None or r.error:
        return None
    if points is not None:
        try:
            pts = [p for p in (r.points or {}).get("act3", []) if p.get("room") == "BOSS" or int(p.get("y", -1)) > y0
                   or (own and int(p.get("y", -1)) == y0)]
            points.extend(pts[:SUFFIX_POINTS + int(own)])
        except Exception:  # noqa: BLE001 (notes only: never fail the option's playout over them)
            pass
    camp = int("act3-boss" in seen or "act4" in seen or int(gc.cur_map_node_y) >= 14)
    return [camp, int("act4" in seen or r.won), int(bool(r.won))]


def take_free(c):
    """Take a rewards screen's gold, relics and keys (the emerald key: a card reward's sapphire key never comes with a
    relic choice) one at a time, so that a card set's options differ only in the card: the screen's skip leaves it."""
    import slaythespire as sts
    for _ in range(12):
        nxt = next((a for a in sts.GameAction.getAllActionsInState(c)
                    if a.rewards_action_type in (RAT.GOLD, RAT.RELIC, RAT.KEY) and a.isValidAction(c)), None)
        if nxt is None:
            return
        nxt.execute(c)


def _game(team, gc, seed: int, tag: str, gust, state: dict, own: bool = False):
    """One option's game on one seed as a task of the piece's team (stsbot/spread.py): suffix's result and its points.
    state: the option's state, part of the kept result's name (a replay that came to another decision does not take it)."""
    from stsbot import spread

    def play(ctx):
        pts = []
        ctx["slot"].cfg.gust = gust
        res = suffix(ctx["slot"], ctx, gc, seed, tag, pts, own=own)
        return [res, pts]
    return team.submit(f"{tag}|{spread.digest(state, seed)}", play, cache=True)


def capped(acts: list, chosen: int, cap: int, seed: int) -> list:
    """(index, action) of at most cap options: the policy's choice and others drawn on a generator of the decision's own
    (as act2_play.branches2); the indexes stay those of the whole list."""
    keyed = list(enumerate(acts))
    cap = max(2, cap)
    if len(keyed) <= cap:
        return keyed
    mine = [x for x in keyed if x[0] == chosen]
    return mine + random.Random(seed).sample([x for x in keyed if x[0] != chosen], cap - len(mine))


def branches(slot, ctx, snaps: dict, seed: int, v: int, k: int, smiths: int, nseeds: int = 1, team=None,
             cap: int = 8) -> dict:
    """Every option of the kept decisions played to the game's end on nseeds seeds shared by the decision's options (the
    first seed as before --branch-seeds, so one seed plays exactly as it did): "out" and "points" are the first seed's,
    "outs" every seed's result (only with nseeds > 1). A path option also notes the room type of the node it enters.
    cap: at most this many options of a row decision (until 2026-12-02 22:40 all: the matching cards event has 66, a
    pair of 12 cards, so one such set took up to 6 hours of one core; "n": how many there were)."""
    import slaythespire as sts

    import act3_rest as R3
    from stsbot import spread
    from stsbot.strategy import boundary as B
    from stsbot.strategy.options import mix
    team, gust = team or spread.alone(), slot.cfg.gust
    out = {}
    row = snaps.get("row")
    if row is not None:
        g, sb = row["gc"], mix(mix(seed, 0xB3A), v * 1000 + k)
        seeds_b = [sb] + [mix(sb, 1000 + i) for i in range(1, nseeds)]
        acts = list(sts.GameAction.getAllActionsInState(g))
        cards = row["kind"] == "cards"
        if cards:  # a card reward: each card or none, every option after the reward's gold, relics and keys
            acts = [a for a in acts if a.rewards_action_type in (RAT.CARD, RAT.SKIP)]
        opts, sets = [], []
        for j, a in capped(acts, int(row["chosen"]), cap, seeds_b[0]):
            live, st, ok = [], None, True
            for i, s_ in enumerate(seeds_b):
                c = sts.bot.resampled_copy(g, s_)
                place(c, s_)
                if cards:
                    take_free(c)
                if not a.isValidAction(c):
                    ok = False
                    break
                a.execute(c)
                if i == 0:
                    st = B.state(c)
                live.append(c)
            if not ok:
                continue
            sets.append((j, a, st, [_game(team, c, s_, f"a3b:{seed}:{v}:{k}:{j}" + (f":{i}" if i else ""), gust, st,
                                          own=row["kind"] == "path") for i, (s_, c) in enumerate(zip(seeds_b, live))]))
        for j, a, st, its in sets:
            got = [team.get(t, ctx) for t in its]
            res_all, pts0 = [x[0] for x in got], got[0][1]
            rat = str(a.rewards_action_type).split(".")[-1] if g.screen_state == sts.ScreenState.REWARDS else None
            o = {"j": j, "idx": [int(a.idx1), int(a.idx2)], "rat": rat, "state": st, "out": res_all[0],
                 "points": pts0, "seconds": round(sum(t.seconds for t in its), 1)}
            if nseeds > 1:
                o["outs"] = res_all
            if row["kind"] == "path":
                try:
                    o["room"] = str(g.map.get_room_type(int(a.idx1), int(g.cur_map_node_y) + 1)).split(".")[-1]
                except Exception:  # noqa: BLE001 (a note only)
                    pass
            opts.append(o)
        out["branch"] = {"kind": row["kind"], "y": row["y"], "chosen": row["chosen"], "seed": sb,
                         "state": B.state(g), "options": opts, **({"seeds": seeds_b} if nseeds > 1 else {}),
                         **({"n": len(acts)} if len(acts) > max(2, cap) else {})}
    camp = snaps.get("camp")
    if camp is not None:
        g, sc = camp["gc"], mix(mix(seed, 0xB3B), v * 1000 + k)
        seeds_c = [sc] + [mix(sc, 1000 + i) for i in range(1, nseeds)]
        opts, sets = [], []
        for name, card, acts in R3.options(g, mix(sc, 1), smiths, random.Random(mix(sc, 2))):
            live, st = [], None
            for i, s_ in enumerate(seeds_c):
                c = sts.bot.resampled_copy(g, s_)
                place(c, s_)
                for a in acts:
                    a.execute(c)
                if i == 0:
                    st = B.state(c, "act3-boss")
                    st["point"] = "boss"
                live.append(c)
            sets.append((name, card, st, [_game(team, c, s_, f"a3c:{seed}:{v}:{k}:{name}:{card}" + (f":{i}" if i else ""),
                                                gust, st) for i, (s_, c) in enumerate(zip(seeds_c, live))]))
        for name, card, st, its in sets:
            got = [team.get(t, ctx) for t in its]
            res_all, pts0 = [x[0] for x in got], got[0][1]
            o = {"option": [name, card], "state": st, "out": res_all[0], "points": pts0,
                 "seconds": round(sum(t.seconds for t in its), 1)}
            if nseeds > 1:
                o["outs"] = res_all
            opts.append(o)
        out["camp_branch"] = {"seed": sc, "state": B.state(g, "act3-boss"), "options": opts,
                              **({"seeds": seeds_c} if nseeds > 1 else {})}
    return out


def playout(slot, ctx, vgc, seed: int, v: int, k: int, item: dict | None = None, team=None) -> dict:
    """The three segments of one playout of a variant (vgc), on seeds shared by the variants of the start; then the
    option sets kept on the way (--branch-share, --branch-camp)."""
    from stsbot.strategy import boundary as B
    from stsbot.strategy.options import mix
    item = item or {}
    seeds = [mix(mix(seed, 0xB31), k), mix(mix(seed, 0xB32), k), mix(mix(seed, 0xB33), k)]
    out = {"seeds": seeds, "out": [0, 0, 0], "camp": None, "act4": None, "points": [], "bosses": [], "a4": None,
           "trace": None, "miss": 0}
    brng = random.Random(mix(mix(seed, 0xB39), v * 1000 + k))  # whether this playout keeps option sets
    row, camp = brng.random() < item.get("branch_share", 0.0), brng.random() < item.get("branch_camp", 0.0)
    policy = ctx["act3_policy"]
    if row or camp:
        policy.start_capture(row, camp, mix(mix(seed, 0xB3C), v * 1000 + k), item.get("branch_kinds") or
                             ("cards", "shop", "card_select", "event", "rest"),
                             path_elite=bool(item.get("branch_path_elite")), path_hp_below=item.get("branch_path_hp_below"),
                             rest_no_ruby=bool(item.get("branch_rest_no_ruby")),
                             mode=item.get("branch_mode", "uniform"))
    try:
        main = _main_line(slot, ctx, vgc, seed, v, k, seeds, out)
    finally:
        snaps = policy.stop_capture() if (row or camp) else {}
    if snaps:
        out.update(branches(slot, ctx, snaps, seed, v, k, int(item.get("branch_smiths", 4)), int(item.get("branch_seeds", 1)), team,
                            int(item.get("branch_max", 8))))
    return main


def _main_line(slot, ctx, vgc, seed: int, v: int, k: int, seeds: list, out: dict) -> dict:
    from stsbot.strategy import boundary as B
    sim = ctx.get("sim")
    if sim is not None:
        out["sim"] = list(sim["acts"])
    r1 = _segment(slot, ctx, vgc, seeds[0], f"a3s1:{seed}:{v}:{k}", "act3-boss", True)
    if r1 is None or r1.error:
        out["error"] = f"segment 1: {'no result' if r1 is None else str(r1.error)[-400:]}"
        return out
    y0 = int(vgc.cur_map_node_y)
    pts3 = list(r1.points.get("act3", []))
    out["points"] = ([p for p in pts3 if p.get("room") == "BOSS" or int(p.get("y", -1)) > y0] if y0 >= 0 else pts3)
    out["miss"] += r1.decisions.get("value_miss", 0)
    if r1.stopped != "act3-boss" or r1.stop_gc is None:
        return out  # died (or the run ended) before act 3's last campfire
    out["out"][0] = 1
    out["camp"] = B.state(r1.stop_gc, "act3-boss")
    r2 = _segment(slot, ctx, r1.stop_gc, seeds[1], f"a3s2:{seed}:{v}:{k}", "act4", True)
    if r2 is None or r2.error:
        out["error"] = f"segment 2: {'no result' if r2 is None else str(r2.error)[-400:]}"
        return out
    last_xy = (out["points"][-1].get("x"), out["points"][-1].get("y")) if out["points"] else None
    out["points"] += [p for p in r2.points.get("act3", [])
                      if p.get("room") == "BOSS" or (p.get("x"), p.get("y")) != last_xy]
    out["bosses"] = boss_fights(r2)
    out["miss"] += r2.decisions.get("value_miss", 0)
    if r2.stopped != "act4" or r2.stop_gc is None:
        return out  # died at act 3's bosses, or no act 4 without the three keys
    out["out"][1] = 1
    out["act4"] = B.state(r2.stop_gc, "act4")
    if sim is not None and sim["stop"] == "act4":  # --sim-stop act4: the (simulated) act 4 start alone, no act 4 game
        out["sim_stop"] = "act4"
        return out
    r3 = _segment(slot, ctx, r2.stop_gc, seeds[2], f"a3s3:{seed}:{v}:{k}", None, False)
    if r3 is None or r3.error:
        out["error"] = f"segment 3: {'no result' if r3 is None else str(r3.error)[-400:]}"
        return out
    elite, heart = D.act4_fights(r3, ctx["act4_judge"])
    out["a4"] = [1 if r3.won else 0, elite, heart]
    out["out"][2] = int(bool(r3.won))
    out["trace"] = r3.points
    out["miss"] += r3.decisions.get("value_miss", 0)
    return out


def _variant(ctx, team, base, rec, seed: int, v: int, kind: str, ops: list, item: dict):
    """One variant of a start: its playouts with their option sets; None when the variant cannot be made."""
    import slaythespire as sts

    from stsbot.strategy import boundary as B
    from stsbot.strategy import variants as V
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    vgc = sts.bot.resampled_copy(base, mix(mix(seed, 0xB37), v))
    made = V.apply(vgc, ops)
    if ("key", "green") in [tuple(o) for o in ops] and not no_burning(vgc, rec, 3):
        return None
    slot.cfg.gust = item["gust"]
    plays = [playout(slot, ctx, vgc, seed, v, k, item, team) for k in range(item["playouts"])]
    human = None if rec is None else {key: rec.get(key) for key in (
        "id", "split", "cat", "asc", "reached_boss", "reached_act4", "won_heart", "keys_run", "boss_run")}
    return {"seed": seed, "v": v, "kind": "human" if rec is not None and not v else kind,
            "ops": [list(o) for o in ops], "made": made, "state": B.state(vgc, "act3"),
            "playouts": plays, "seconds": 0.0, "policy": ctx["act3_spec"],
            "act4_policy": ctx["value_spec"], **({"human": human} if human is not None else {})}


def work(ctx, item):
    global _PLACE
    import slaythespire as sts

    import human_act4 as HA
    from stsbot import spread
    from stsbot.strategy import boundary as B
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    gen_judge = ctx["gen_judge"]
    load_sim(ctx, item, (3,))  # --sim-judge: act 3's fights drawn from the fight outcome model (sim_fights)
    saved = (slot.fight_judge, slot.cfg.gust, slot.cfg.win_play, slot.value_policy)
    lines = []
    _PLACE = bool(item.get("place_seeds"))
    try:
        starts = []  # (seed, live game at act 3's start, human record or None)
        for seed in item.get("seeds", []):  # the generator's games
            slot.fight_judge, slot.value_policy = gen_judge, None
            slot.cfg.gust, slot.cfg.win_play = item["gust"], ()
            gc = _frame(slot, ctx, seed, tries=1)
            if gc is not None:
                starts.append((seed, gc, None))
        for rec in item.get("records", []):  # people's starts (scripts/human_act3.py sample --point start)
            if len(rec["relics"]) > HA.MAX_PLAY_RELICS:
                continue
            slot.fight_judge, slot.value_policy = gen_judge, None
            slot.cfg.gust, slot.cfg.win_play = item["gust"], ()
            frame = _frame(slot, ctx, rec["frame_seed"], floor=rec.get("floor_done"))
            if frame is None:
                continue
            seed = rec["frame_seed"]
            base = sts.bot.resampled_copy(frame, mix(mix(seed, 0xB36), 0))
            HA.transplant(base, rec, random.Random(mix(seed, 0xC3)), keep_potions=True)
            keys = rec.get("keys_run") or {}
            base.red_key, base.blue_key = bool(keys.get("red")), bool(keys.get("blue"))
            rec = own_start(base, rec, 3)
            starts.append((seed, base, rec))
        todo = []
        for seed, base, rec in starts:
            rng = random.Random(mix(seed, 0xB3))
            s0 = B.state(base, "act3")
            for v, (kind, ops) in enumerate(variants(s0, rng, item)):
                if item.get("only_variant") in (None, v):  # --per-variant: one variant a piece
                    todo.append((base, rec, seed, v, kind, ops))
        guard = spread.digest({k: x for k, x in item.items() if k != "parts"}, ctx["act3_spec"], ctx["value_spec"],
                              ctx.get("bot"), ctx.get("tm_name"))
        with spread.Team(ctx, clone_worker, key=item["key"], guard=guard) as team:
            tasks = [team.submit(f"variant:{x[2]}:{x[3]}", lambda c, x=x: _variant(c, team, *x, item), cache=True) for x in todo]
            for t in tasks:
                line = team.get(t, ctx)
                if line is not None:
                    line["seconds"] = round(t.seconds + option_seconds(line), 1)
                    lines.append(line)
    finally:
        slot.fight_judge, slot.cfg.gust, slot.cfg.win_play, slot.value_policy = saved
    D._write(Path(item["parts"]) / f"{item['key']}.jsonl", lines)
    plays = [p for x in lines for p in x["playouts"]]
    sets = [p[b] for p in plays for b in ("branch", "camp_branch") if p.get(b)]
    return {"sets": len(sets), "set_playouts": sum(len(s["options"]) for s in sets),
            "starts": len({x["seed"] for x in lines}), "variants": len(lines), "playouts": len(plays),
            "camp": sum(p["out"][0] for p in plays), "act4": sum(p["out"][1] for p in plays),
            "hearts": sum(p["out"][2] for p in plays), "miss": sum(p["miss"] for p in plays),
            "errors": sum(1 for p in plays if p.get("error")), "seconds": sum(x["seconds"] for x in lines)}


def cmd_play(a):
    from stsbot import elastic
    out = OUT / a.name
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    if not a.value_policy or not a.act3_policy:
        raise SystemExit("--act3-policy and --value-policy are needed (decisions by learnt values, never by rules)")
    gust = json.loads(a.gust) if a.gust else D.GEN_GUST
    kind_twins = ({} if a.kind_twins in ("", "none")
                  else {k: int(n) for k, n in (x.split("=") for x in a.kind_twins.split(",") if x)})
    VV = __import__("stsbot.strategy.variants", fromlist=["TWIN_KINDS"])
    unknown = (set(kind_twins) - set(VV.TWIN_KINDS) - set(VV.KEY_TWINS) - set(VV.MAP_TWINS)
               - set(VV.POTION_TWINS) - set(VV.COUNTER_TWINS) - set(VV.EXTRA_TWINS))
    if unknown:
        raise SystemExit(f"--kind-twins: unknown kinds {sorted(unknown)}")
    if a.sim_judge and (a.branch_share or a.branch_camp):
        raise SystemExit("--sim-judge keeps no option sets (their lines would be played, not simulated)")
    common = {"parts": str(parts), "gust": gust, "playouts": a.playouts, "kind_twins": kind_twins,
              **({"add_relic": [x for x in a.add_relic.split(",") if x]} if a.add_relic else {}),
              "twin_pick": a.twin_pick, "branch_share": a.branch_share, "branch_camp": a.branch_camp,
              "branch_max": a.branch_max,
              "branch_kinds": [x for x in a.branch_kinds.split(",") if x], "branch_smiths": a.branch_smiths,
              **({"branch_seeds": a.branch_seeds} if a.branch_seeds > 1 else {}),
              **({"branch_path_elite": True} if a.branch_path_elite else {}),
              **({"branch_path_hp_below": a.branch_path_hp_below} if a.branch_path_hp_below is not None else {}),
              **({"branch_rest_no_ruby": True} if a.branch_rest_no_ruby else {}),
              **({"branch_mode": a.branch_mode} if a.branch_mode != "uniform" else {}),
              **({"place_seeds": True} if a.place_seeds else {}),
              **({"sim_judge": a.sim_judge, "sim_stop": a.sim_stop, "sim_acts": [3]} if a.sim_judge else {}),
              **({"map_depth": [int(x) for x in a.map_depth.split("-")]} if any(k in kind_twins for k in VV.MAP_TWINS) else {}),
              **({"hp_range": [float(x) for x in a.hp_range.split("-")]} if a.hp_range else {})}
    if a.states:
        from stsbot import bad_data
        st_path = Path(a.states) if a.states.endswith(".jsonl") else (OUT / a.states / "states.jsonl")
        if not a.states.endswith(".jsonl"):
            bad_data.refuse(OUT / a.states, states=True)
        recs = [json.loads(x) for x in open(st_path, encoding="utf-8") if x.strip()]
        recs = recs[:a.limit] if a.limit else recs
        spans = ([tuple(int(x) for x in r.split("-")) for r in a.range.split(",") if r]
                 if a.range else [(0, len(recs))])
        if a.starts_of:  # the starts another run of these states played (its part files h<index>[v<variant>].jsonl)
            if a.per_piece != 1:
                raise SystemExit("--starts-of needs --per-piece 1")
            idx = sorted({int(m.group(1)) for f in (OUT / a.starts_of / "parts").glob("h*.jsonl")
                          if (m := re.match(r"h(\d+)", f.stem))})
            if not idx:
                raise SystemExit(f"--starts-of: no h<index>.jsonl in data/act3/{a.starts_of}/parts")
            spans = [(i, i + 1) for i in idx]
        # piece keys are the starts' places in the file: parts of one sample played on several machines merge
        items = [{"key": f"h{i:05d}", "records": recs[i:min(i + a.per_piece, min(hi, len(recs)))], **common}
                 for lo, hi in spans for i in range(lo, min(hi, len(recs)), a.per_piece)]
    else:
        lo, hi = (int(x) for x in a.seeds.split("-"))
        seeds = list(range(lo, hi + 1))
        items = [{"key": f"s{seeds[i]}", "seeds": seeds[i:i + a.per_piece], **common}
                 for i in range(0, len(seeds), a.per_piece)]
    if a.per_variant:
        if a.per_piece != 1:
            raise SystemExit("--per-variant needs --per-piece 1")
        from stsbot import pieces
        items = pieces.per_variant(items, kind_twins, a.twin_pick)
    (out / "config.json").write_text(json.dumps({**{k: v for k, v in vars(a).items() if k != "func"}, "gust": gust},
                                                indent=1), encoding="utf-8")

    def summary(res):
        res = list(res.values()) if isinstance(res, dict) else list(res)
        n = sum(r["playouts"] for r in res)
        sec = sum(r["seconds"] for r in res)
        return (f"{sum(r['starts'] for r in res)} starts, {sum(r['variants'] for r in res)} variants, {n} playouts: "
                f"{sum(r['camp'] for r in res)} reached the last campfire, {sum(r['act4'] for r in res)} act 4, "
                f"{sum(r['hearts'] for r in res)} Hearts beaten; {sum(r['miss'] for r in res)} decisions missed, "
                f"{sum(r['errors'] for r in res)} errors, {sec / max(n, 1):.1f} s a playout with its option sets; "
                f"{sum(r.get('sets', 0) for r in res)} option sets, {sum(r.get('set_playouts', 0) for r in res)} "
                f"option playouts")

    elastic.run(out / "games", items, work, setup=setup,
                setup_args=(a.judge, a.bot, a.act4_judge, a.judge_device, a.tm_name, a.value_policy, a.value_tau,
                            a.act3_policy, a.act3_tau, a.cost_fights, a.danger_fights, a.price_weights),
                cores=a.cores, summary=summary, log_every=120, name=f"{a.name} act 3 start")
    print(time.strftime("%H:%M"), f"done -> {parts}", flush=True)


def load(names: list) -> list:
    rows = []
    for name in names:
        for p in sorted((OUT / name / "parts").glob("*.jsonl")):
            with open(p, encoding="utf-8") as f:
                rows += [json.loads(x) for x in f if x.strip()]
    return rows


def cmd_ours(a):
    """Our own act 3 starts as play's states (step G3 of the plan from act 4 back, PLAN.md 14.2 part 11): the act 3 start of
    every line of act2_play.py a3data's sets (data/act3/<data>/parts: act 3 of our act 2 playouts) as a record of our own
    start (own_start: its potions, emerald key, boss, and the act's map from frame_seed = the line's map_seed, so a replay
    enters the map the playout entered). The training part goes to data/act3/<name>/states.jsonl, the held-out part
    (--test-share of the starts, by a hash of the start's act 2 seed: the variants of one act 2 start stay together) to
    data/act3/<test-name>/states.jsonl."""
    import hashlib

    import human_act4 as HA
    from stsbot import human_decks as H
    from stsbot import pieces
    train, test = [], []
    for name in a.data.split(","):
        for part in sorted((OUT / name / "parts").glob("*.jsonl")):
            with open(part, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    x = json.loads(line)
                    st = x.get("state")
                    if (not st or x.get("map_seed") is None or st.get("potions") is None or not st.get("boss")
                            or len(st["relics"]) > HA.MAX_PLAY_RELICS):
                        continue
                    h = int(hashlib.sha1(f"{name}:{x['seed']}".encode()).hexdigest()[:12], 16) % 10000
                    q = (x.get("playouts") or [{}])[0]
                    out = q.get("out") or [0, 0, 0]
                    rec = {"id": f"{name}:{pieces.start_of(part.stem)}:{x['seed']}:{x['v']}", "split": "test" if h < a.test_share * 10000
                           else "train", "frame_seed": int(x["map_seed"]), "deck": st["deck"], "relics": st["relics"],
                           # the counters the line recorded (boundary.state from 2026-11-30 on; Gemini's audit, item
                           # 4): before, every replay started with fresh ones (a spent Lizard Tail ready again)
                           "relic_values": dict(st.get("relic_values") or {}),
                           "bottled": {r: None for r in st["relics"] if r in H.BOTTLES},
                           "max_hp": int(st["max_hp"]), "hp": int(st["hp"]), "gold": int(st["gold"]),
                           "potions": list(st["potions"]), "keys_run": dict(st.get("keys") or {}), "boss": st["boss"],
                           "reached_boss": int(bool(out[0])), "reached_act4": int(bool(out[1])),
                           "won_heart": int(bool(out[2])), "cat": "ours", "asc": 20, "source": name}
                    (test if rec["split"] == "test" else train).append(rec)
    for out_name, recs in ((a.name, train), (a.test_name, test)):
        if not out_name:
            continue
        d = OUT / out_name
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "states.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    print(f"{len(train)} starts -> {a.name}, {len(test)} held out -> {a.test_name or '(not written)'}", flush=True)


def cmd_b3data(a):
    """B_3's test lines from act 3 playouts (act2_play.py b2data's act 3 twin): every playout that began act 3's first
    boss fight gives the state at that fight's start (after the last campfire's choice; point boss) and whether it went
    on to beat the Heart (0 after a death at a boss), as a scripts/act3_rest.py option line with one playout [1, None,
    [], [beat the Heart]], so that scripts/act3_value.py eval scores B_3 on the states our own bot reaches. Takes
    act3_play.py's data and act2_play.py a3data's. A failed playout is left out."""
    lines = []
    for name in a.data.split(","):
        for path in sorted((OUT / name / "parts").glob("*.jsonl")):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    x = json.loads(line)
                    for k, q in enumerate(x["playouts"]):
                        if not isinstance(q, dict) or q.get("error") or q.get("out") is None:
                            continue
                        boss = [pt for pt in q.get("points") or [] if pt.get("room") == "BOSS"]
                        if not boss:
                            continue
                        st = dict(boss[0]["state"])
                        st["point"] = "boss"
                        lines.append({"seed": x["seed"], "v": int(x["v"]) * 100 + k, "kind": x.get("kind"),
                                      "option": ["boss", None], "state": st,
                                      "playouts": [[1, None, [], [int(bool(q["out"][2]))]]], "source": name,
                                      **({"human": x["human"]} if x.get("human") else {})})
    out = OUT / a.name / "parts"
    out.mkdir(parents=True, exist_ok=True)
    D._write(out / "all.jsonl", lines)
    won = sum(x["playouts"][0][3][0] for x in lines)
    print(f"{len(lines)} first boss fight starts from {a.data} -> {out}; Hearts beaten after them {won} "
          f"({won / max(len(lines), 1):.4f})", flush=True)


def cmd_report(a):
    import numpy as np
    rows = load(a.name.split(","))
    plays = [p for x in rows for p in x["playouts"]]
    if not plays:
        raise SystemExit("no playouts")
    out = np.array([p["out"] for p in plays], float)
    print(f"{a.name}: {len({x['seed'] for x in rows})} starts, {len(rows)} variants, {len(plays)} playouts; "
          f"reached the last campfire {out[:, 0].mean():.3f}, act 4 {out[:, 1].mean():.3f}, beat the Heart "
          f"{out[:, 2].mean():.4f}; decisions missed {sum(p['miss'] for p in plays)}, errors "
          f"{sum(1 for p in plays if p.get('error'))}; {sum(x['seconds'] for x in rows) / len(plays):.1f} s a playout")
    for kind in sorted({x["kind"] for x in rows}):
        sel = [p for x in rows if x["kind"] == kind for p in x["playouts"]]
        o = np.array([p["out"] for p in sel], float)
        print(f"  {kind:6s} {len(sel):6d} playouts: campfire {o[:, 0].mean():.3f}, act 4 {o[:, 1].mean():.3f}, "
              f"Heart {o[:, 2].mean():.4f}")
    keys = [x["state"]["keys"] for x in rows]
    print("  keys at the start (green, red, blue): "
          + ", ".join(f"{k} {sum(1 for z in keys if (z['green'], z['red'], z['blue']) == k)}"
                      for k in sorted({(z["green"], z["red"], z["blue"]) for z in keys})))
    rows_pts = [len(p["points"]) for p in plays]
    print(f"  act 3 points a playout: mean {np.mean(rows_pts):.1f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--name", required=True)
    p.add_argument("--seeds", default="", help="the generator's game seeds, lo-hi (or --states)")
    p.add_argument("--states", default="", help="people's act 3 starts: data/act3/<name>/states.jsonl "
                                                  "(scripts/human_act3.py sample --point start)")
    p.add_argument("--limit", type=int, default=0, help="--states: only the first N starts")
    p.add_argument("--range", default="", help="--states: only starts lo..hi-1 (\"lo-hi\", or several: "
                                                 "\"lo-hi,lo-hi\"), the same piece keys as a full run, so a "
                                                 "sample split over machines merges")
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--per-piece", type=int, default=1)
    p.add_argument("--per-variant", action="store_true", help="a piece is one variant of a start (the start or one twin) "
                   "instead of the start with all of them: the same games in smaller pieces (stsbot/pieces.py)")
    p.add_argument("--kind-twins", default="hp=1,upgrade=1", help="twins with one change of a kind: kind=n,...")
    p.add_argument("--add-relic", default="", help="relic names, comma-separated: each start gets one it lacks (drawn "
                   "from its own seed, so every arm the same; a fresh counter), e.g. the counter relics "
                   "LIZARD_TAIL,OMAMORI,MAW_BANK,GIRYA,WING_BOOTS (the counter-term test, 2026-12-09)")
    p.add_argument("--hp-range", default="0.3-1", help="the HP twins' share of max HP")
    p.add_argument("--twin-pick", type=int, default=0, help="only this many of --kind-twins' kinds per start (0: all)")
    p.add_argument("--branch-share", type=float, default=0.0,
                   help="the share of playouts with an option set at one of act 3's row decisions")
    p.add_argument("--branch-camp", type=float, default=0.0,
                   help="the share of playouts with an option set at the last campfire")
    p.add_argument("--branch-kinds", default="cards,shop,card_select,event,rest",
                   help="the row decisions an option set may be at (stsbot.strategy.ziegler.decision_kind)")
    p.add_argument("--branch-smiths", type=int, default=4, help="the campfire set's smith options (cards drawn at random)")
    p.add_argument("--branch-max", type=int, default=8, help="at most this many options of a row decision")
    p.add_argument("--branch-path-elite", action="store_true",
                   help="path decisions count only with an elite among the next nodes (act3_options.py rows: by HP band)")
    p.add_argument("--branch-path-hp-below", type=float, default=None,
                   help="path decisions count only below this share of max HP (e.g. 0.7)")
    p.add_argument("--branch-mode", default="uniform", choices=("uniform", "margin", "uncertainty"),
                   help="decision selection for option sets: uniform (default), margin, or uncertainty")
    p.add_argument("--map-depth", default="2-6", help="map twins (--kind-twins mwall=1,ewall=1,eone=1): the depth range, "
                   "in rows ahead, of the row they change")
    p.add_argument("--place-seeds", action="store_true",
                   help="seeds by place (engine place_seed): a start and its twins, and an option set's options, meet the "
                        "same hidden draws at the same map node (needs an engine with place_seed)")
    p.add_argument("--branch-rest-no-ruby", action="store_true",
                   help="row campfires count only without the ruby key (when to recall: act3_options.py rows)")
    p.add_argument("--branch-seeds", type=int, default=1, help="seeds an option set's options share (the first as with "
                   "one seed; with 2 or more act3_options.py gives the cross-fitted regret)")
    p.add_argument("--playouts", type=int, default=1)
    p.add_argument("--gust", default="", help="the generator's taste ranges for the frames (JSON); default act4_data's")
    p.add_argument("--judge", default=str(ROOT / "data" / "judge" / "j1g" / "judge.pt"))
    p.add_argument("--act4-judge", default="", help="act 4's judge (act4_data.act4_fights' forecasts)")
    p.add_argument("--judge-device", default="cpu")
    p.add_argument("--bot", default="tm", choices=("mcts1000", "tm", "tm_fast", "tm_ufast", "game"),
                   help="every fight's bot; game: as the full games, tm (--tm-name) at elites and bosses, MCTS 1000 elsewhere")
    p.add_argument("--tm-name", default="tm")
    p.add_argument("--cost-fights", default="", help="a strategy name (stsbot.battle.DEEP_NAMES, e.g. tm) for the fights with a thief or Writhing Mass (stsbot.strategy.play.COST_MONSTERS) the bot would play otherwise (\"\": as their kind)")
    p.add_argument("--price-weights", default="", help="CR1/CRt: real_builder --price-weights (e.g. potlogit34)")
    p.add_argument("--danger-fights", default="", help="hallway fights that start below an HP share of max HP by a strategy (stsbot.battle.DEEP_NAMES), \"tm@0.5\" in every act or \"tm@2=0.5,3=0.6\" per act (stsbot.strategy.play.danger_fight; \"\": off)")
    p.add_argument("--act3-policy", default="", help="act 3's networks: \"b3=..;w4=..\" (stsbot.strategy.act3_policy)")
    p.add_argument("--act3-tau", type=float, default=0.0, help="the act 3 policy's temperature (0: the best option)")
    p.add_argument("--value-policy", default="",
                   help="act 4's decisions by learnt values (\"shop=..;elite=..;heart=..\", stsbot.strategy.value_policy)")
    p.add_argument("--value-tau", type=float, default=0.0, help="act 4's value policy's temperature")
    p.add_argument("--sim-judge", default="", help="a fight outcome model (scripts/fight_outcome.py): act 3's fights drawn "
                   "from it instead of played, those inside events still played (a simulated act 3 that sets up act 4's "
                   "starts; docs/todo.md 40)")
    p.add_argument("--sim-stop", default="act4", choices=("act4", "none"),
                   help="with --sim-judge: act4 keeps the simulated act 4 start alone (no act 4 game), none plays act 4 on")
    p.add_argument("--starts-of", default="", help="--states: only the starts another act 3 run of these states played "
                   "(its part files' indices, --per-piece 1), e.g. h35xt")
    p.set_defaults(func=cmd_play)
    r = sub.add_parser("report")
    r.add_argument("--name", required=True)
    r.set_defaults(func=cmd_report)
    o = sub.add_parser("ours", help="our own act 3 starts (act2_play.py a3data's lines) as play's states")
    o.add_argument("--data", required=True, help="sets in data/act3, comma-separated (e.g. h25oa3)")
    o.add_argument("--name", required=True, help="the training part's set")
    o.add_argument("--test-name", default="", help="the held-out part's set (empty: not written)")
    o.add_argument("--test-share", type=float, default=0.1)
    o.set_defaults(func=cmd_ours)
    b = sub.add_parser("b3data")
    b.add_argument("--data", required=True, help="act 3 data (names in data/act3), e.g. h35otg,h25oa3")
    b.add_argument("--name", required=True, help="the output: data/act3/<name>/parts/all.jsonl")
    b.set_defaults(func=cmd_b3data)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
