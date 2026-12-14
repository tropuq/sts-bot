"""Learning from the end, act 2's start: playouts from act 2's start to the game's end, for W_2 and V_2 (the user's
decision of 2026-11-21 09:15, "kod teraz": act 2 after act 3; PLAN.md 14.2, "Nauka sieci strategicznej od końca", part
11).

Each start is people's state at act 2's start (--states: scripts/human_act3.py sample --point start2, data/act2/<name>;
or our bot's own, real_builder --eval-only --stop-at act2's starts.jsonl copied there as states.jsonl, with its potions
and all three keys, on the frame of its own seed, the act 2 map rebuilt from that seed and its emerald key and its act 2
boss: act3_play.own_start; until 2026-11-22 20:15 the map stayed the frame's, built with the frame's emerald key)
put on a frame: a generator game at act 2's start (boundary "act2", the frame's seed from the start, a retry adds
10 000 000), whose deck, relics, HP, max HP and gold become the start's (human_act4.transplant; the frame's potions
stay), whose ruby and sapphire keys become the run's (keys_run) and whose emerald key stays the frame's. With --seeds
the generator's own games at act 2's start are the starts. Variants: the start and --kind-twins twins with one change
each, as scripts/act3_play.py's, every variant on the same playout seeds.

A playout is act 2 (from the start to act 3's start, boundary act3, its own seed), then act 3's playout exactly as
scripts/act3_play.py plays it (its three segments: act 3's rows, the last campfire and act 3's bosses, act 4; each from
an honest copy with a seed of its own). In act 2 every decision is the act 2 policy's (--act2-policy,
stsbot.strategy.act2_policy: iteration 0 by W_3 at act 3's start), in act 3 the act 3 policy's (--act3-policy), in act
4 the act 4 value policy's (--value-policy); every fight from act 2's start is played for real by --bot.

Option sets (step A2.3, AFK decision of 2026-11-23 19:10; PLAN.md 14.2, part 11): in a --branch-share of the playouts
the act 2 policy keeps the state before one of act 2's row decisions (--branch-kinds, drawn uniformly among the
playout's; the path among them; with --branch-path-elite only path decisions with an elite among the next nodes, with
--branch-path-hp-below only below that share of max HP), and in a --branch-camp share the state before act 2's last
campfire's choice (B_2's).
After the playout every option there plays the rest of the game (the rest of act 2, act 3 and act 4, as one game with
the three policies) on each of --branch-seeds seeds shared by the decision's options: a card reward's cards and skip
(after its gold, relics and keys), a shop's purchases and leaving, every other screen's actions, at most --branch-max
options (the policy's choice always among them); at the last campfire rest, lift, toke, dig, recall and smith on the
card the policy smithed plus --branch-smiths others. Each option records the policy's own value of it (v), its state,
its results per seed ([reached act 3, act 3's last campfire, act 4, beat the Heart]) and its line's first act 2 places
after the decision's node (points, V_2's rows for the option's state). scripts/act2_options.py report: what the
policy's choice loses at each kind of decision. Without --branch-share and --branch-camp games are as before.

    python scripts/act2_play.py play --name h25a --states h25a --cores 12 --per-piece 1 --kind-twins hp=1,upgrade=1,add=1,remove=1 --twin-pick 2 --hp-range 0.3-1 --playouts 1 --act2-policy "w3=w3x1,w3x2,w3x3,w3x4" --act3-policy "b3=b3w1,b3w2,b3w3,b3w4;w4=w4hh1,w4hh2,w4hh3,w4hh4;v3=v3x1,v3x2,v3x3,v3x4" --value-policy "shop=vs2a,vs2b;elite=ve2a,ve2b;heart=vh2a,vh2b" --act4-judge data\\judge\\j4d\\judge.pt
    python scripts/act2_play.py report --name h25a

Output: data/act2/<name>/parts/<piece>.jsonl, a line per variant: seed, v, kind (base, human, twin), ops, made, state (act
2's start after the variant's changes), playouts: one dict each with seeds (act 2's, then act 3's three), out ([reached
act 3, reached act 3's last campfire, reached act 4, beat the Heart]), a3 (the state at act 3's start), points (the act 2
policy's states on entering each act 2 node and at act 2's boss fight: x, y, room, state, ahead), bosses2 (act 2's boss
fight: [kind, won, HP lost]), act3 (act 3's playout as act3_play.py records it: out, camp, act4, points, bosses, a4,
trace, miss), and with option sets branch and camp_branch (kind, y, chosen, state before, seeds, options: label, best,
idx, rat, v, state, out and points per seed, seconds); then seconds, policies and, for people's starts, human.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import act3_play as A3  # noqa: E402
import act4_data as D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "act2"
PLAY_ALL = "2-hallway,2-elite,2-boss,2-event," + A3.PLAY_ALL  # every fight from act 2's start, by --bot


def setup(judge_path, bot, act4_judge, judge_device, tm_name, value_policy, value_tau, act3_policy, act3_tau,
          act2_policy, act2_tau, cost_fights="", danger_fights="", tm_kinds="", price_weights="", branch_judge=""):
    """act4_data's worker setup with every fight from act 2's start played by the bot, act 4's value policy and the act 3
    and act 2 policies (tm_kinds: --tm-kinds; price_weights: --price-weights, real_builder's CR1 and CRt parts)."""
    from stsbot.strategy import act2_policy as P2
    from stsbot.strategy import act3_policy as P3
    ctx = D.setup(judge_path, False, bot, act4_judge, judge_device, "", value_policy, value_tau, tm_name, play=PLAY_ALL,
                  cost_fights=cost_fights, danger_fights=danger_fights, tm_kinds=tm_kinds, price_weights=price_weights)
    ctx["act3_policy"] = P3.Act3Policy(P3.load_nets(act3_policy, judge_device), judge_device, act3_tau)
    ctx["act3_spec"] = act3_policy
    ctx["act2_policy"] = P2.Act2Policy(P2.load_nets(act2_policy, judge_device), judge_device, act2_tau)
    ctx["act2_spec"] = act2_policy
    if branch_judge:  # --branch-mode disagree: the act 2 policy whose path choices the option sets are kept against
        ctx["act2_judge"] = P2.Act2Policy(P2.load_nets(branch_judge, judge_device), judge_device, 0.0)
    return ctx


def clone_worker(shared: dict) -> dict:
    """Lightweight per-thread worker context sharing PyTorch models and networks with `shared`."""
    from stsbot import spread
    ctx = D.clone_worker(shared)
    # whole copies: until 2026-12-02 each setting was copied by name here and transform_split was forgotten
    ctx["act3_policy"], ctx["act2_policy"] = spread.twin(shared["act3_policy"]), spread.twin(shared["act2_policy"])
    if shared.get("act2_judge") is not None:
        ctx["act2_judge"] = spread.twin(shared["act2_judge"])
    return ctx


def _frame(slot, ctx, seed0: int, tries: int = 12, floor: int | None = None):
    """A generator game at act 2's start (or after act 2 floor `floor` when given; seed: seed0, retry +10M), or None."""
    stop = f"act2-floor{int(floor)}" if floor is not None else "act2"
    for t in range(tries):
        fseed = seed0 + t * 10_000_000
        res = D.play_games(slot, ctx, [(fseed, None)], f"a2s:{fseed}", stop_at={stop})[0]
        if res is not None and not res.error and res.stopped == stop and res.stop_gc is not None:
            return res.stop_gc
    return None


def boss_fights(res) -> list:
    return [[str(f[0]), int(bool(f[1])), int(f[2])] for f in res.fights if f[0] == "2-boss"]


def _act2(slot, ctx, gc, seed: int, tag: str):
    """Act 2 from an honest copy of gc with this seed, to act 3's start. With --sim-judge and act 2 among --sim-acts
    (ctx["sim"], act3_play.sim_fights) act 2's fights are drawn from the fight outcome model (GameConfig.fights "judge",
    Game._outcome_fight) instead of played, those inside events still played: a simulated act 2 that only sets up act
    3's start (PLAN.md 2.2, 2026-12-04 09:45 and 11:50; docs/todo.md 40)."""
    import slaythespire as sts

    from stsbot.strategy import act3_policy as P3
    from stsbot.train.game_common import fight_kinds
    start = sts.bot.resampled_copy(gc, seed)
    A3.place(start, seed)
    ctx["act2_policy"].reset()
    slot.cfg.win_play = fight_kinds(PLAY_ALL)
    slot.fight_judge = ctx["gen_judge"]
    slot.value_policy = P3.Chain(ctx["act2_policy"], ctx["act3_policy"], ctx["value_policy"])
    with A3.sim_fights(slot, ctx, 2):
        return D.play_games(slot, ctx, [(seed, start)], tag, stop_at={"act3"})[0]


def act2_seed(seed: int, k: int) -> int:
    """The seed of playout k's honest copy at act 2's start (_act2), shared by the start's variants. The copy's run seed
    comes from it (bot::resampleHidden), and the engine builds act 3's map from that run seed on entering act 3, so
    act 3's map of an act 2 playout is not the start's own (scripts/act3_maps.py: map_seed)."""
    from stsbot.strategy.options import mix
    return mix(mix(seed, 0xB21), k)


def map_seed(dummy, seed: int, k: int) -> int:
    """The run seed from which playout k of this start built act 3's map (dummy: any GameContext: a copy's run seed
    comes from the copy's seed alone)."""
    import slaythespire as sts
    return int(sts.bot.resampled_copy(dummy, act2_seed(seed, k)).seed)


def playout(slot, ctx, vgc, seed: int, v: int, k: int, item: dict | None = None, team=None) -> dict:
    """Act 2, then act 3's playout (act3_play._main_line), on seeds shared by the variants of the start; then the option
    sets kept on the way (--branch-share, --branch-camp)."""
    from stsbot.strategy import act2_policy as P2
    from stsbot.strategy.options import mix
    item = item or {}
    brng = random.Random(mix(mix(seed, 0xB29), v * 1000 + k))  # whether this playout keeps option sets
    row, camp = brng.random() < item.get("branch_share", 0.0), brng.random() < item.get("branch_camp", 0.0)
    policy = ctx["act2_policy"]
    if row or camp:
        policy.start_capture(row, camp, mix(mix(seed, 0xB2C), v * 1000 + k),
                             item.get("branch_kinds") or P2.CAPTURE_KINDS, path_elite=bool(item.get("branch_path_elite")),
                             path_hp_below=item.get("branch_path_hp_below"),
                             mode=item.get("branch_mode", "uniform"), judge=ctx.get("act2_judge"))
    try:
        out = _main2(slot, ctx, vgc, seed, v, k)
    finally:
        snaps = policy.stop_capture() if (row or camp) else {}
    stats = snaps.pop("stats", None)
    if stats is not None:  # --branch-mode disagree: the playout's kept-kind decisions the judge agreed and disagreed on
        out["judge_stats"] = stats
    if snaps:
        out.update(branches2(slot, ctx, snaps, seed, v, k, item, team))
    return out


SUFFIX_POINTS = 2  # an option's first act 2 places after its node, kept for V_2 (the next node or boss fight, one more);
# a path option keeps its own node too (suffix2 own=True)


def suffix2(slot, ctx, gc, seed: int, tag: str, points: list | None = None, own: bool = False) -> list | None:
    """The rest of the game from gc (a live copy, the option already taken): the rest of act 2, act 3 and act 4 as one
    game with the three policies and every fight by the bot: [reached act 3, reached act 3's last campfire, reached act
    4, beat the Heart] (None when the game failed). points: filled with the first SUFFIX_POINTS act 2 places the line
    enters after the option's own node (as a playout's points), the rows V_2 learns the option's state from. own (a path
    option, since 2026-11-26): the option's own node too, first (the state on entering it, before its room), so that a
    line that dies in it (an elite at low HP) still gives the row the policy valued, with its 0; before, a path option's
    node gave no row and a death there none at all."""
    from stsbot.strategy import act3_policy as P3
    from stsbot.train.game_common import fight_kinds
    seen = set()
    slot.cfg.win_play = fight_kinds(PLAY_ALL)
    slot.fight_judge = ctx["gen_judge"]
    ctx["act2_policy"].reset()
    ctx["act3_policy"].reset()
    slot.value_policy = P3.Chain(ctx["act2_policy"], ctx["act3_policy"], ctx["value_policy"])
    y0 = int(gc.cur_map_node_y)
    r = D.play_games(slot, ctx, [(seed, gc)], tag, on_boundary=lambda name, g: seen.add(name))[0]
    if r is None or r.error:
        return None
    if points is not None:
        try:
            pts = [p for p in (r.points or {}).get("act2", []) if p.get("room") == "BOSS" or int(p.get("y", -1)) > y0
                   or (own and int(p.get("y", -1)) == y0)]
            points.extend(pts[:SUFFIX_POINTS + int(own)])
        except Exception:  # noqa: BLE001 (notes only: never fail the option's playout over them)
            pass
    won = int(bool(r.won))
    a4 = int("act4" in seen or won)
    camp = int("act3-boss" in seen or a4)
    return [int("act3" in seen or camp), camp, a4, won]


def _label(g, a) -> str:
    """A row option's short label: the campfire's option name, the node a path step enters, a card reward's pick or
    skip, else the screen and the action's indexes."""
    import slaythespire as sts

    import act3_rest as R3
    from stsbot.strategy.act3_policy import room_name
    from stsbot.strategy.options import map_entering
    screen = g.screen_state
    if screen == sts.ScreenState.REST_ROOM:
        return R3.OPTION_NAMES[a.idx1] if 0 <= a.idx1 < len(R3.OPTION_NAMES) else f"campfire {a.idx1}"
    if screen == sts.ScreenState.MAP_SCREEN:
        x, y = map_entering(g, a)
        return f"node {x},{y} {room_name(g.map, x, y).lower()}"
    if screen == sts.ScreenState.REWARDS:
        return "skip" if a.rewards_action_type == A3.RAT.SKIP else f"card {a.idx1},{a.idx2}"
    return f"{str(screen).split('.')[-1].lower()} {a.idx1},{a.idx2}"


def g_is_rest(g) -> bool:
    import slaythespire as sts
    return g.screen_state == sts.ScreenState.REST_ROOM


def _key(a) -> tuple:
    return int(a.idx1), int(a.idx2), str(a.rewards_action_type).split(".")[-1]


def _take_free(c, free: list) -> None:
    """On copy c of a card reward's screen, take its other rewards first (gold, relics, keys, potions: act2_policy's
    _keep lists them in "free"), each while the copy lets it: a card reward's options then differ only in the card, as
    the policy's own line, which takes those rewards on later screens."""
    import slaythespire as sts
    for _ in range(len(free)):
        a = next((b for b in sts.GameAction.getAllActionsInState(c)
                  if _key(b)[2] not in ("CARD", "SKIP") and b.isValidAction(c)), None)
        if a is None:
            return
        a.execute(c)


def _card_label(before: dict, c) -> str:
    """A card reward option's label from the state it leaves (before: the state at the reward, boundary.state's form):
    the card it adds, "bowl" for Singing Bowl's 2 max HP instead of a card, else "skip"."""
    from collections import Counter
    from stsbot.strategy import boundary as B
    after = B.state(c)
    added = Counter(tuple(x) for x in after["deck"]) - Counter(tuple(x) for x in before["deck"])
    if added:
        return " ".join(f"card {n}{'+' * u}" for (n, u) in added)
    return "bowl" if after["max_hp"] > before["max_hp"] else "skip"


def _v2_worth(pol, copies: list) -> list:
    """The act 2 policy's value of each copy as its decide values an option within a node: V_2 at the best of the
    places the map lets it enter next (the boss fight's start from the last row)."""
    from stsbot.strategy import boundary as B
    items, idx = [], []
    for c in copies:
        st, rows = B.state(c), []
        for place, room, ahead in pol._next_places(c):
            rows.append(len(items))
            items.append((st, place, room, ahead))
        idx.append(rows)
    v = pol.values_v2(items) if items else []
    return [max((float(v[r]) for r in rows), default=None) for rows in idx]


def _v2_halves(pol, copies: list) -> list:
    """Per copy the V_2 values of the places the map lets it enter next by each half of V_2's ensemble, [[a, b], ...]
    (stsbot.strategy.estimate): what the single and the double estimator of a campfire's smith need."""
    from stsbot.strategy import boundary as B
    items, idx = [], []
    for c in copies:
        st, rows = B.state(c), []
        for place, room, ahead in pol._next_places(c):
            rows.append(len(items))
            items.append((st, place, room, ahead))
        idx.append(rows)
    va, vb = pol.values_v2_halves(items) if items else ([], [])
    return [[[round(float(va[r]), 6), round(float(vb[r]), 6)] for r in rows] for rows in idx]


def _campfire_options(slot, ctx, g, seeds: list, tag: str, item: dict, value_fn, pick: tuple, halves_fn=None,
                      extra: dict | None = None, team=None, game=None) -> list:
    """A campfire's options played to the game's end on the seeds: rest, lift, dig, recall, and smith and toke on the
    card the policy picks (pick, the card select's indexes; without it the card of the largest value) plus
    --branch-smiths others drawn on a generator of the set's own; each with the policy's value (value_fn on the copies
    after the options, None without it), "best" on the policy's card of each card option. halves_fn (copies -> per
    copy [[a, b] per next place], the values of each half of the ensemble): each option and each card candidate keeps
    them ("pv"; the branch's "cands" list every candidate, played or not), and the card each half picks (the best of
    its own values over the card's places) is played too ("a_pick", "b_pick"), so that the single and the double
    estimator (stsbot.strategy.estimate) compare on the same seeds; extra (a dict) gets "cands". game: the function
    that makes an option's game on one seed (default _game, act 2's; scripts/act1_play.py passes act 1's)."""
    import slaythespire as sts

    import act3_rest as R3
    from stsbot.strategy import boundary as B
    from stsbot.strategy.options import mix
    game = game or _game
    rng = random.Random(mix(seeds[0], 3))
    smiths = int(item.get("branch_smiths", 3))
    groups = []  # (name, [(card or None, [actions])])
    c0 = sts.bot.resampled_copy(g, seeds[0])
    for a in sts.GameAction.getAllActionsInState(c0):
        name = R3.OPTION_NAMES[a.idx1] if 0 <= a.idx1 < len(R3.OPTION_NAMES) else f"campfire {a.idx1}"
        c = sts.bot.resampled_copy(g, seeds[0])
        if not a.isValidAction(c):
            continue
        a.execute(c)
        if c.screen_state == sts.ScreenState.CARD_SELECT:
            groups.append((name, [(R3.changed_card(c, p, seeds[0]), [a, p], (int(p.idx1), int(p.idx2)))
                                  for p in sts.GameAction.getAllActionsInState(c)]))
        else:
            groups.append((name, [(None, [a], None)]))
    flat = [(name, card, acts, key) for name, opts in groups for card, acts, key in opts]
    copies = []
    for _, _, acts, _ in flat:
        c = sts.bot.resampled_copy(g, seeds[0])
        for a in acts:
            a.execute(c)
        copies.append(c)
    vals = value_fn(copies) if value_fn is not None and copies else [None] * len(flat)
    pv = halves_fn(copies) if halves_fn is not None and copies else None
    keep, best, picks = [], {}, {}
    for name, opts in groups:  # every option without a card; per card option the policy's card and some others
        ids = [i for i, (n, _, _, _) in enumerate(flat) if n == name]
        if flat[ids[0]][1] is None:
            keep += ids
            continue
        if pick and any(flat[i][3] == pick for i in ids):
            top = next(i for i in ids if flat[i][3] == pick)
        else:
            known = [i for i in ids if vals[i] is not None]
            top = max(known, key=lambda i: vals[i]) if known else ids[0]
        best[name] = top
        halves = []  # the card each half of the ensemble picks
        if pv is not None:
            for h in (0, 1):
                known = [i for i in ids if pv[i]]
                if known:
                    halves.append(max(known, key=lambda i: max(x[h] for x in pv[i])))
            picks[name] = halves
        others = [i for i in ids if i != top and i not in halves]
        if smiths and len(others) > smiths:
            others = rng.sample(others, smiths)
        keep += [top] + [i for i in dict.fromkeys(halves) if i != top] + others
    opts, games = [], []
    for i in keep:
        games.append([])
        for s, sb in enumerate(seeds):
            c = sts.bot.resampled_copy(g, sb)
            A3.place(c, sb)
            for a in flat[i][2]:
                a.execute(c)
            games[-1].append(game(team, c, sb, f"{tag}:{i}:{s}", item, B.state(copies[i])))
    for i, its in zip(keep, games):
        name, card, acts, key = flat[i]
        res, pts = map(list, zip(*(team.get(t, ctx) for t in its)))
        label = name if card is None else f"{name} {card[0]}{'+' * int(card[1])}"
        opts.append({"label": label, "best": card is None or best.get(name) == i, "own": card is not None and best.get(name) == i,
                     "option": [name, card], "v": vals[i], "state": B.state(copies[i]), "out": res, "points": pts,
                     "seconds": round(sum(t.seconds for t in its), 1)})
        if pv is not None:
            hp = picks.get(name) or []
            opts[-1].update({"pv": pv[i], "a_pick": card is None or (len(hp) > 0 and hp[0] == i),
                             "b_pick": card is None or (len(hp) > 1 and hp[1] == i)})
    if pv is not None and extra is not None:
        extra["cands"] = [[name, None if card is None else f"{card[0]}{'+' * int(card[1])}", vals[i], pv[i]]
                                   for i, (name, card, _, _) in enumerate(flat)]
    return opts


def _game(team, gc, seed: int, tag: str, item: dict, state: dict, own: bool = False):
    """One option's game on one seed as a task of the piece's team (stsbot/spread.py): its result is suffix2's and its
    points. state: the option's state, part of the kept result's name (a replay that came to another decision does not
    take it)."""
    from stsbot import spread

    def play(ctx):
        pts = []
        ctx["slot"].cfg.gust = item["gust"]
        res = suffix2(ctx["slot"], ctx, gc, seed, tag, pts, own=own)
        return [res, pts]
    return team.submit(f"{tag}|{spread.digest(state, seed)}", play, cache=True)


def branches2(slot, ctx, snaps: dict, seed: int, v: int, k: int, item: dict, team=None) -> dict:
    """Every option of the kept act 2 decisions played to the game's end, on --branch-seeds seeds shared by the
    decision's options (stsbot.strategy.act2_policy's start_capture kept them). Each game is a task of the team."""
    import slaythespire as sts

    from stsbot import spread
    from stsbot.strategy import boundary as B
    from stsbot.strategy.act2_policy import LAST_ROW
    from stsbot.strategy.options import mix
    nseeds = max(1, int(item.get("branch_seeds", 2)))
    team = team or spread.alone()
    out = {}
    row = snaps.get("row")
    if row is not None and row["kind"] == "rest" and g_is_rest(row["gc"]):  # a campfire in act 2's rows
        g = row["gc"]
        seeds = [mix(mix(seed, 0xB2A), (v * 1000 + k) * 16 + s) for s in range(nseeds)]
        pol = ctx["act2_policy"]
        extra = {}
        halves = ((lambda copies: _v2_halves(pol, copies)) if item.get("branch_halves") and len(pol.nets.get("v2") or ()) >= 2
                  else None)  # --branch-halves: the single and the double estimator on the same seeds
        opts = _campfire_options(slot, ctx, g, seeds, f"a2b:{seed}:{v}:{k}", item, lambda copies: _v2_worth(pol, copies), (),
                                 halves, extra, team)
        out["branch"] = {"kind": "rest", "y": row["y"], "chosen": list(row["chosen"]), "n": row["n"], "of": row.get("of", 1),
                         "state": B.state(g), "seeds": seeds, "options": opts, **extra}
        if item.get("branch_halves"):  # the rooms reachable past the campfire (an elite before the boss or not)
            from stsbot.strategy import act2_policy as P2
            x0, y0 = int(g.cur_map_node_x), int(g.cur_map_node_y)
            out["branch"]["ahead"] = P2.ahead_counts(g.map, P2.map_reach(g.map, x0, y0, {}) - {(x0, y0)}, bool(g.green_key))
        row = None
    if row is not None:
        g = row["gc"]
        seeds = [mix(mix(seed, 0xB2A), (v * 1000 + k) * 16 + s) for s in range(nseeds)]
        worth = {(i1, i2, rat): w for i1, i2, rat, w in row["worth"]}
        alt = {(i1, i2, rat): w for i1, i2, rat, w in row.get("worth_alt") or []}  # the other estimator (est=double)
        chosen = tuple(row["chosen"])
        keyed = [(a, (int(a.idx1), int(a.idx2), str(a.rewards_action_type).split(".")[-1]))
                 for a in sts.GameAction.getAllActionsInState(g)]
        keyed = [x for x in keyed if x[1] in worth]  # the options the policy weighed (valid ones)
        cap = max(2, int(item.get("branch_max", 8)))
        if len(keyed) > cap:  # the policy's choice and others drawn on a generator of the decision's own
            mine = [x for x in keyed if x[1] == chosen]
            keyed = mine + random.Random(seeds[0]).sample([x for x in keyed if x[1] != chosen], cap - len(mine))
        cards = row["kind"] == "cards"  # the screen's other rewards first, then the card or the skip (act2_policy._keep)
        opts, sets = [], []
        for j, (a, key) in enumerate(keyed):
            live, st, label, v2, base = [], None, None, None, None
            for s, sb in enumerate(seeds):
                c = sts.bot.resampled_copy(g, sb)
                A3.place(c, sb)
                b = a
                if cards:
                    _take_free(c, row.get("free") or [])
                    b = next((x for x in sts.GameAction.getAllActionsInState(c) if _key(x) == key), None)
                if b is None or not b.isValidAction(c):
                    live = None
                    break
                if label is None and not cards:
                    label = _label(c, b)
                if base is None and cards:
                    base = B.state(c)  # after the free rewards, before the card
                b.execute(c)
                if st is None:
                    st = B.state(c)
                    if cards:  # the policy's value of the line as it weighs an option within a node, gold included
                        label, v2 = _card_label(base, c), _v2_worth(ctx["act2_policy"], [c])[0]
                live.append(c)
            if live is None:
                continue
            sets.append((key, st, label, v2, [
                _game(team, c, sb, f"a2b:{seed}:{v}:{k}:{j}:{s}", item, st, own=row["kind"] == "path")
                for s, (sb, c) in enumerate(zip(seeds, live))]))
        for key, st, label, v2, its in sets:
            res, pts = map(list, zip(*(team.get(t, ctx) for t in its)))
            opt = {"label": label, "best": True, "idx": list(key[:2]), "rat": key[2], "v": worth.get(key),
                   "chosen": key == chosen, "state": st, "out": res, "points": pts, "seconds": round(sum(t.seconds for t in its), 1)}
            if cards:
                opt["v"], opt["v_policy"] = v2, worth.get(key)
            if key in alt:
                opt["v_alt"] = alt[key]
            opts.append(opt)
        out["branch"] = {"kind": row["kind"], "y": row["y"], "chosen": list(chosen), "n": row["n"],
                         "of": row.get("of", 1), "state": B.state(g), "seeds": seeds, "options": opts}
        if row.get("judge") is not None:  # --branch-mode disagree: the judge's node, the policy's values of all
            out["branch"].update(judge=list(row["judge"]), worth_all=row.get("worth_all"),
                                 disagree=row.get("disagree"), agree=row.get("agree"))
    camp = snaps.get("camp")
    if camp is not None:
        g = camp["gc"]
        seeds = [mix(mix(seed, 0xB2B), (v * 1000 + k) * 16 + s) for s in range(nseeds)]
        pol = ctx["act2_policy"]
        b2 = (lambda copies: [float(x) for x in pol.values([B.state(c) for c in copies], "b2")]) if pol.nets.get("b2") else None
        extra, halves = {}, None
        if item.get("branch_halves") and len(pol.nets.get("b2") or ()) >= 2:  # B_2 by each half: one "place" a copy
            def halves(copies):
                va, vb = pol.values_halves([B.state(c) for c in copies], "b2")
                return [[[round(float(a), 6), round(float(b), 6)]] for a, b in zip(va, vb)]
        opts = _campfire_options(slot, ctx, g, seeds, f"a2c:{seed}:{v}:{k}", item, b2, tuple(camp.get("pick") or ()),
                                 halves, extra, team)
        out["camp_branch"] = {"kind": "camp", "y": LAST_ROW, "chosen": camp["chosen"], "pick": list(camp.get("pick") or ()),
                              "state": B.state(g, "act2-boss"), "seeds": seeds, "options": opts, **extra}
    return out


def _main2(slot, ctx, vgc, seed: int, v: int, k: int) -> dict:
    """The playout's main line: act 2, then act 3's playout (act3_play._main_line)."""
    from stsbot.strategy import boundary as B
    from stsbot.strategy.options import mix
    s2 = act2_seed(seed, k)
    seeds3 = [mix(mix(seed, 0xB22), k), mix(mix(seed, 0xB23), k), mix(mix(seed, 0xB24), k)]
    out = {"seeds": [s2] + seeds3, "out": [0, 0, 0, 0], "a3": None, "points": [], "bosses2": [], "act3": None,
           "miss": 0}
    r = _act2(slot, ctx, vgc, s2, f"a2p:{seed}:{v}:{k}")
    if r is None or r.error:
        out["error"] = f"act 2: {'no result' if r is None else str(r.error)[-400:]}"
        return out
    y0 = int(vgc.cur_map_node_y)
    pts2 = list((r.points or {}).get("act2", []))
    out["points"] = ([p for p in pts2 if p.get("room") == "BOSS" or int(p.get("y", -1)) > y0] if y0 >= 0 else pts2)
    out["bosses2"] = boss_fights(r)
    out["miss"] += r.decisions.get("value_miss", 0)
    if r.stopped != "act3" or r.stop_gc is None:
        return out  # died in act 2
    out["out"][0] = 1
    out["a3"] = B.state(r.stop_gc, "act3")
    sim = ctx.get("sim")
    if sim is not None:
        out["sim"] = list(sim["acts"])
        if sim["stop"] == "act3":  # --sim-stop act3: the simulated act 3 start alone, no act 3 line
            out["sim_stop"] = "act3"
            return out
    o3 = {"seeds": seeds3, "out": [0, 0, 0], "camp": None, "act4": None, "points": [], "bosses": [], "a4": None,
          "trace": None, "miss": 0}
    A3._main_line(slot, ctx, r.stop_gc, seed, v, k, seeds3, o3)
    out["act3"] = o3
    if o3.get("sim_stop"):  # --sim-stop act4
        out["sim_stop"] = o3["sim_stop"]
    out["out"][1:] = o3["out"]
    out["miss"] += o3["miss"]
    if o3.get("error"):
        out["error"] = "act 3: " + o3["error"]
    return out


def whole(slot, ctx, vgc, seed: int, k: int, item: dict) -> dict:
    """--whole (the evaluation from people's act 2 starts since 2026-11-29, the user's decision 00:42): the rest of the
    run from act 2's start as one game, on one honest copy made at the start (the playout's act 2 seed, as _act2), with
    the three policies chained and every fight by the bot, as suffix2 plays an option's line. Its recorder rows (every
    decision and, with the detail, every move of its fights) ride along in "rows" (pickle, gzip, base64), and
    scripts/start_eval.py panel turns them into a panel batch. The playout's fields are _main2's, so start_eval.py report
    reads it as before; the games differ from _main2's, whose acts 3 and 4 start from honest copies of their own."""
    import base64
    import gzip
    import pickle

    import slaythespire as sts

    from stsbot.strategy import act3_policy as P3
    from stsbot.strategy import boundary as B
    from stsbot.strategy.runner import run_games
    from stsbot.train.game_common import fight_kinds
    s2 = act2_seed(seed, k)
    start = sts.bot.resampled_copy(vgc, s2)
    A3.place(start, s2)
    ctx["act2_policy"].reset()
    ctx["act3_policy"].reset()
    slot.cfg.win_play = fight_kinds(PLAY_ALL)
    slot.fight_judge = ctx["gen_judge"]
    slot.value_policy = P3.Chain(ctx["act2_policy"], ctx["act3_policy"], ctx["value_policy"])
    from stsbot.train.real_builder import start_record
    states, recs = {}, {}
    name = item["name"]
    info = {"seed": seed, "source": "act2_play", "batch": name, "agent": "act2_play", "agent_version": name,
            "seed_set": item.get("states") or "people-act2", "ascension": 20, "sims": 0}
    got = []

    def on_boundary(b, g):
        if b not in states:
            states[b] = B.state(g, b)
            if b in ("act3", "act4"):
                recs[b] = start_record(g, int(g.seed))

    def next_game():
        if got:
            return None
        got.append(None)
        return 0, s2, f"{name}:{seed}", info, {"start": start, "on_boundary": on_boundary}

    def on_done(key, res):
        got[0] = res

    detail = slot.cfg.detail
    slot.cfg.detail = True
    try:
        run_games([slot], ctx["strategic"], ctx["battle"], next_game, on_done, cpu_threads=1)
    finally:
        slot.cfg.detail = detail
    r = got[0] if got else None
    out = {"seeds": [s2], "out": [0, 0, 0, 0], "a3": None, "points": [], "bosses2": [], "act3": None, "miss": 0,
           "whole": 1}
    if r is None or r.error:
        out["error"] = f"whole: {'no result' if r is None else str(r.error)[-400:]}"
        return out
    won = int(bool(r.won))
    a4 = int("act4" in states or won)
    camp = int("act3-boss" in states or a4)
    a3 = int("act3" in states or camp)
    pts = r.points or {}
    out["out"] = [a3, camp, a4, won]
    out["points"] = list(pts.get("act2", []))
    out["bosses2"] = boss_fights(r)
    out["miss"] = r.decisions.get("value_miss", 0)
    out["a3"] = states.get("act3")
    out["a3rec"] = recs.get("act3")
    out["a4rec"] = recs.get("act4")
    out["p4"] = {k: p for k, p in pts.items() if k not in ("act1", "act2", "act3")}
    if a3:
        o3 = {"seeds": [], "out": [camp, a4, won], "camp": states.get("act3-boss"), "act4": states.get("act4"),
              "points": list(pts.get("act3", [])), "bosses": A3.boss_fights(r), "a4": None,
              "trace": None, "miss": 0}
        if a4:
            elite, heart = D.act4_fights(r, ctx["act4_judge"])
            o3["a4"] = [won, elite, heart]
        out["act3"] = o3
    rows = getattr(r, "rows", None) or {}
    out["rows"] = base64.b64encode(gzip.compress(pickle.dumps(rows, protocol=4), 6)).decode("ascii")
    return out


def _variant(ctx, team, base, rec, seed: int, v: int, kind: str, ops: list, item: dict):
    """One variant of a start: its playouts with their option sets; None when the variant cannot be made."""
    import slaythespire as sts

    from stsbot.strategy import boundary as B
    from stsbot.strategy import variants as V
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    vgc = sts.bot.resampled_copy(base, mix(mix(seed, 0xB27), v))
    made = V.apply(vgc, ops)
    if ("key", "green") in [tuple(o) for o in ops] and not A3.no_burning(vgc, rec, 2):
        return None
    slot.cfg.gust = item["gust"]
    plays = [whole(slot, ctx, vgc, seed, k, item) if item.get("whole") else
             playout(slot, ctx, vgc, seed, v, k, item, team) for k in range(item["playouts"])]
    human = None if rec is None else {key: rec.get(key) for key in (
        "id", "split", "cat", "asc", "reached_boss", "reached_act4", "won_heart", "keys_run", "boss_run")}
    if human is not None and "boss_match" in rec:
        human["boss_match"] = rec["boss_match"]
    return {"seed": seed, "v": v, "kind": "human" if rec is not None and not v else kind,
            "ops": [list(o) for o in ops], "made": made, "state": B.state(vgc, "act2"),
            "playouts": plays, "seconds": 0.0, "policy": ctx["act2_spec"],
            "act3_policy": ctx["act3_spec"], "act4_policy": ctx["value_spec"],
            **({"human": human} if human is not None else {})}


def work(ctx, item):
    import slaythespire as sts

    import human_act4 as HA
    from stsbot import spread
    from stsbot.strategy import boundary as B
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    gen_judge = ctx["gen_judge"]
    A3.load_sim(ctx, item, (2,))  # --sim-judge: the simulated acts' fights drawn from the fight outcome model
    saved = (slot.fight_judge, slot.cfg.gust, slot.cfg.win_play, slot.value_policy)
    lines = []
    A3._PLACE = bool(item.get("place_seeds"))  # --place-seeds: act3_play.place on every playout and branch game
    try:
        starts = []  # (seed, live game at act 2's start, human record or None)
        for seed in item.get("seeds", []):  # the generator's games
            slot.fight_judge, slot.value_policy = gen_judge, None
            slot.cfg.gust, slot.cfg.win_play = item["gust"], ()
            gc = _frame(slot, ctx, seed, tries=1)
            if gc is not None:
                starts.append((seed, gc, None))
        for rec in item.get("records", []):  # people's starts (scripts/human_act3.py sample --point start2)
            if len(rec["relics"]) > HA.MAX_PLAY_RELICS:
                continue
            slot.fight_judge, slot.value_policy = gen_judge, None
            slot.cfg.gust, slot.cfg.win_play = item["gust"], ()
            frame = _frame(slot, ctx, rec["frame_seed"], floor=rec.get("floor_done"))
            if frame is None:
                continue
            seed = rec["frame_seed"]
            base = sts.bot.resampled_copy(frame, mix(mix(seed, 0xB26), 0))
            HA.transplant(base, rec, random.Random(mix(seed, 0xC2)), keep_potions=True)
            keys = rec.get("keys_run") or {}
            base.red_key, base.blue_key = bool(keys.get("red")), bool(keys.get("blue"))
            # our bot's own starts (real_builder --stop-at): its potions, emerald key, act 2 map and boss. Until
            # 2026-11-22 20:15 (h25ot, h25otg) the map stayed the frame's, built with the frame's emerald key
            rec = A3.own_start(base, rec, 2)
            starts.append((seed, base, rec))
        todo = []
        for seed, base, rec in starts:
            # --twin-salt: another draw of the twins on the same starts (0: the draw of every run before 2026-11-24 08:10)
            salt = int(item.get("twin_salt") or 0)
            rng = random.Random(mix(mix(seed, 0xB2), salt) if salt else mix(seed, 0xB2))
            s0 = B.state(base, "act2")
            for v, (kind, ops) in enumerate(A3.variants(s0, rng, item)):
                if item.get("only_variant") in (None, v):  # --per-variant: one variant a piece
                    todo.append((base, rec, seed, v, kind, ops))
        guard = spread.digest({k: x for k, x in item.items() if k != "parts"}, ctx["act2_spec"], ctx["act3_spec"],
                              ctx["value_spec"], ctx.get("bot"), ctx.get("tm_name"))
        with spread.Team(ctx, clone_worker, key=item["key"], guard=guard) as team:
            tasks = [team.submit(f"variant:{x[2]}:{x[3]}", lambda c, x=x: _variant(c, team, *x, item), cache=True) for x in todo]
            for t in tasks:
                line = team.get(t, ctx)
                if line is not None:
                    line["seconds"] = round(t.seconds + A3.option_seconds(line), 1)
                    lines.append(line)
    finally:
        slot.fight_judge, slot.cfg.gust, slot.cfg.win_play, slot.value_policy = saved
    D._write(Path(item["parts"]) / f"{item['key']}.jsonl", lines)
    plays = [p for x in lines for p in x["playouts"]]
    return {"starts": len({x["seed"] for x in lines}), "variants": len(lines), "playouts": len(plays),
            "act3": sum(p["out"][0] for p in plays), "camp": sum(p["out"][1] for p in plays),
            "act4": sum(p["out"][2] for p in plays), "hearts": sum(p["out"][3] for p in plays),
            "miss": sum(p["miss"] for p in plays), "errors": sum(1 for p in plays if p.get("error")),
            "seconds": sum(x["seconds"] for x in lines)}


def cmd_play(a):
    from stsbot import elastic
    out = OUT / a.name
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    if not a.value_policy or not a.act3_policy or not a.act2_policy:
        raise SystemExit("--act2-policy, --act3-policy and --value-policy are needed (decisions by learnt values, "
                         "never by rules)")
    gust = json.loads(a.gust) if a.gust else D.GEN_GUST
    kind_twins = ({} if a.kind_twins == "none" else  # none: the starts alone (scripts/start_eval.py)
                  {k: int(n) for k, n in (x.split("=") for x in a.kind_twins.split(",") if x)})
    VV = __import__("stsbot.strategy.variants", fromlist=["TWIN_KINDS"])
    unknown = (set(kind_twins) - set(VV.TWIN_KINDS) - set(VV.KEY_TWINS) - set(VV.MAP_TWINS)
               - set(VV.POTION_TWINS) - set(VV.COUNTER_TWINS) - set(VV.EXTRA_TWINS))
    if unknown:
        raise SystemExit(f"--kind-twins: unknown kinds {sorted(unknown)}")
    if a.whole and (kind_twins or a.branch_share or a.branch_camp or not a.states):
        raise SystemExit("--whole plays people's starts alone: --states, --kind-twins none, no --branch-*")
    if (a.branch_mode == "disagree") != bool(a.branch_judge):
        raise SystemExit("--branch-mode disagree and --branch-judge go together")
    sim_acts = sorted({int(x) for x in a.sim_acts.split(",") if x})
    if a.sim_judge:
        if not sim_acts or set(sim_acts) - {2, 3}:
            raise SystemExit("--sim-acts: acts 2 and 3 only")
        if a.sim_stop == "act3" and 3 in sim_acts:
            raise SystemExit("--sim-stop act3 never reaches a simulated act 3")
        if a.whole or a.branch_share or a.branch_camp:
            raise SystemExit("--sim-judge plays act-by-act lines without option sets (no --whole, no --branch-*)")
    common = {"parts": str(parts), "gust": gust, "playouts": a.playouts, "kind_twins": kind_twins,
              "twin_pick": a.twin_pick, **({"twin_salt": a.twin_salt} if a.twin_salt else {}), **({"hp_range": [float(x) for x in a.hp_range.split("-")]} if a.hp_range else {}),
              **({"branch_share": a.branch_share, "branch_camp": a.branch_camp, "branch_seeds": a.branch_seeds,
                  "branch_max": a.branch_max, "branch_smiths": a.branch_smiths,
                  **({"branch_halves": True} if a.branch_halves else {}),
                  **({"branch_kinds": [x for x in a.branch_kinds.split(",") if x]} if a.branch_kinds else {}),
                  **({"branch_path_elite": True} if a.branch_path_elite else {}),
                  **({"branch_path_hp_below": a.branch_path_hp_below} if a.branch_path_hp_below is not None else {}),
                  **({"branch_mode": a.branch_mode} if a.branch_mode != "uniform" else {})}
                 if a.branch_share or a.branch_camp else {}),
              **({"place_seeds": True} if a.place_seeds else {}),
              **({"sim_judge": a.sim_judge, "sim_stop": a.sim_stop, "sim_acts": sim_acts} if a.sim_judge else {}),
              **({"whole": True, "name": a.name, "states": a.states} if a.whole else {}),
              **({"map_depth": [int(x) for x in a.map_depth.split("-")]} if any(k in kind_twins for k in VV.MAP_TWINS) else {})}
    if a.states:
        from stsbot import bad_data
        st_path = Path(a.states) if a.states.endswith(".jsonl") else (OUT / a.states / "states.jsonl")
        if not a.states.endswith(".jsonl"):
            bad_data.refuse(OUT / a.states, states=True)
        recs = [json.loads(x) for x in open(st_path, encoding="utf-8") if x.strip()]
        recs = recs[:a.limit] if a.limit else recs
        spans = ([tuple(int(x) for x in r.split("-")) for r in a.range.split(",") if r]
                 if a.range else [(0, len(recs))])
        if a.starts_of:  # the starts another run of these states played (its piece files h<index>.jsonl)
            if a.per_piece != 1:
                raise SystemExit("--starts-of needs --per-piece 1")
            idx = sorted(int(f.stem[1:]) for f in (OUT / a.starts_of / "parts").glob("h*.jsonl"))
            if not idx:
                raise SystemExit(f"--starts-of: no h<index>.jsonl in data/act2/{a.starts_of}/parts")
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
                f"{sum(r['act3'] for r in res)} reached act 3, {sum(r['camp'] for r in res)} act 3's last campfire, "
                f"{sum(r['act4'] for r in res)} act 4, {sum(r['hearts'] for r in res)} Hearts beaten; "
                f"{sum(r['miss'] for r in res)} decisions missed, {sum(r['errors'] for r in res)} errors, "
                f"{sec / max(n, 1):.1f} s a playout")

    # Single-process --threaded hits Python GIL contention on 56-core hosts (~21/56 CPU);
    # keep --threaded for <=24-core machines where RAM is tighter and use processes on large hosts.
    # Only with mcts1000 (its test: about 55 MB a thread): with the tm bots a thread holds about as much as a process
    # (2026-12-01: h25pe11 1.9 GB a thread, o3r 2.1 GB a process), and the process keeps every thread's RAM until it
    # ends, also paused (4.7 of 7.8 GB with one thread left on an 8 GB machine). The games are the same either way.
    use_threads = bool(a.threaded) and (os.cpu_count() or 1) <= 24 and a.bot == "mcts1000"
    if a.threaded and not use_threads:
        print(f"--threaded ignored ({a.bot} on {os.cpu_count()} cores): one process per worker", flush=True)
    elastic.run(out / "games", items, work, setup=setup,
                setup_args=(a.judge, a.bot, a.act4_judge, a.judge_device, a.tm_name, a.value_policy, a.value_tau,
                            a.act3_policy, a.act3_tau, a.act2_policy, a.act2_tau, a.cost_fights, a.danger_fights,
                            a.tm_kinds, a.price_weights, a.branch_judge),
                cores=a.cores, summary=summary, log_every=120, name=f"{a.name} act 2 start",
                threaded=use_threads, thread_setup=clone_worker if use_threads else None)
    print(time.strftime("%H:%M"), f"done -> {parts}", flush=True)


def load(names: list) -> list:
    rows = []
    for name in names:
        for p in sorted((OUT / name / "parts").glob("*.jsonl")):
            with open(p, encoding="utf-8") as f:
                rows += [json.loads(x) for x in f if x.strip()]
    return rows


def cmd_report(a):
    import numpy as np
    rows = load(a.name.split(","))
    plays = [p for x in rows for p in x["playouts"]]
    if not plays:
        raise SystemExit("no playouts")
    out = np.array([p["out"] for p in plays], float)
    print(f"{a.name}: {len({x['seed'] for x in rows})} starts, {len(rows)} variants, {len(plays)} playouts; "
          f"reached act 3 {out[:, 0].mean():.3f}, act 3's last campfire {out[:, 1].mean():.3f}, act 4 "
          f"{out[:, 2].mean():.3f}, beat the Heart {out[:, 3].mean():.4f}; decisions missed "
          f"{sum(p['miss'] for p in plays)}, errors {sum(1 for p in plays if p.get('error'))}; "
          f"{sum(x['seconds'] for x in rows) / len(plays):.1f} s a playout")
    for kind in sorted({x["kind"] for x in rows}):
        sel = [p for x in rows if x["kind"] == kind for p in x["playouts"]]
        o = np.array([p["out"] for p in sel], float)
        print(f"  {kind:6s} {len(sel):6d} playouts: act 3 {o[:, 0].mean():.3f}, campfire {o[:, 1].mean():.3f}, "
              f"act 4 {o[:, 2].mean():.3f}, Heart {o[:, 3].mean():.4f}")
    b2 = [b for p in plays for b in p.get("bosses2") or []]
    if b2:
        print(f"  act 2's boss: {len(b2)} fights, won {np.mean([b[1] for b in b2]):.3f}")
    print(f"  act 2 points a playout: mean {np.mean([len(p['points']) for p in plays]):.1f}")


def cmd_b2data(a):
    """B_2's data from act 2 playouts (PLAN.md 14.2, part 11, "B_2"): every playout that began act 2's boss fight gives
    the state at that fight's start (after the last campfire's choice; point boss) and its real outcome, whether the
    playout went on to beat the Heart (0 after a death at the boss; the user's rule of 2026-11-17 17:55 and 2026-11-18
    17:14: targets are real playout results to the game's end, never the next network's forecast), as an option line of
    scripts/act3_rest.py (one playout: [reached act 3, the state there, act 2's boss fight, [beat the Heart, W_3]]; W_3
    at act 3's start only for comparison, with --w3), so that scripts/act3_value.py train learns B_2 from it (--data
    ../act2/<name>). A playout that failed after the boss is left out. The value of the state at the fight's start
    depends only on the fight and on the rest of the game, not on how act 2 got there, so playouts of any act 2 policy
    serve."""
    lines, a3 = [], []
    for x in load(a.data.split(",")):
        for k, p in enumerate(x["playouts"]):
            boss = [q for q in p.get("points") or [] if q.get("room") == "BOSS"]
            if not boss or p.get("error"):
                continue
            st = dict(boss[0]["state"])
            st["point"] = "boss"
            won = bool(p["out"][0]) and p.get("a3") is not None
            play = [int(won), p.get("a3") if won else None, p.get("bosses2") or []]
            if won:
                play.append([int(bool(p["out"][3]))])
                a3.append((play, p["a3"]))
            lines.append({"seed": x["seed"], "v": x["v"] * 100 + k, "kind": x["kind"], "option": ["boss", None],
                          "state": st, "playouts": [play], "source": a.data,
                          **({"human": x["human"]} if x.get("human") else {})})
    if a.w3 and a3:
        from stsbot.strategy import act2_policy as P2
        nets = P2.load_nets("w3=" + a.w3, a.device)["w3"]
        for (play, _), v in zip(a3, P2.w3_values(nets, [s3 for _, s3 in a3], a.device)):
            play[3].append(round(float(v), 7))
    out = OUT / a.name / "parts"
    out.mkdir(parents=True, exist_ok=True)
    D._write(out / "all.jsonl", lines)
    hearts = sum(play[3][0] for play, _ in a3)
    print(f"{len(lines)} boss fight starts ({len(a3)} won, {len(lines) - len(a3)} lost) -> {out}; Hearts beaten after "
          f"them {hearts} ({hearts / max(len(lines), 1):.4f} of all)"
          + (f"; mean W_3 after a win {sum(play[3][1] for play, _ in a3) / max(len(a3), 1):.4f}" if a.w3 and a3 else ""),
          flush=True)


def cmd_a3data(a):
    """Act 3's data from act 2 playouts (PLAN.md 14.2, part 11, "Dane z gier aktu 2 dla aktu 3"): every playout that
    reached act 3 holds a whole act 3 playout played as scripts/act3_play.py plays it (the act 3 policy of the data,
    its rows, bosses and act 4, real results to the game's end), from an act 3 start that our own act 2 policy made.
    Written as act3_play.py lines (seed: the act 2 start's frame seed, the game's seed; map_seed: the run seed that
    built the playout's act 3 map, see act2_seed; state: act 3's start; one playout) to data/act3/<name>/parts, so that
    scripts/act3_value.py v3 learns V_3 and W_3 from them beside the act 3 data (and scripts/act3_maps.py rebuilds their
    act 3 maps from map_seed). A playout that failed is left out."""
    import collections

    import slaythespire as sts

    from stsbot import pieces
    dummy = sts.GameContext(sts.CharacterClass.IRONCLAD, 1, 20)
    by_piece = collections.defaultdict(list)
    n = 0
    for name in a.data.split(","):
        for path in sorted((OUT / name / "parts").glob("*.jsonl")):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    x = json.loads(line)
                    for k, p in enumerate(x["playouts"]):
                        q = p.get("act3")
                        if not p["out"][0] or p.get("a3") is None or q is None or p.get("error") or q.get("error"):
                            continue
                        by_piece[f"{name}-{pieces.start_of(path.stem)}"].append(
                            {"seed": x["seed"], "map_seed": map_seed(dummy, int(x["seed"]), k), "v": x["v"] * 100 + k,
                             "kind": x["kind"], "ops": x.get("ops", []),
                             "made": x.get("made"), "state": p["a3"], "playouts": [q], "policy": x.get("act3_policy"),
                             "act4_policy": x.get("act4_policy"), "act2_policy": x.get("policy"), "source": name,
                             **({"human": x["human"]} if x.get("human") else {})})
                        n += 1
    out = ROOT / "data" / "act3" / a.name / "parts"
    out.mkdir(parents=True, exist_ok=True)
    for piece, lines in by_piece.items():
        D._write(out / f"{piece}.jsonl", lines)
    from stsbot import bad_data
    sims = sorted({f"{name}: {why}" for name in a.data.split(",") if (why := bad_data.simulated(OUT / name))}
                  | {f"act 3 lines simulated ({x['source']})" for ls in by_piece.values() for x in ls
                     for q in x["playouts"] if 3 in (q.get("sim") or [])})
    if sims:  # their act 3 is no data for act 3's networks; act3_value.py act4 still takes their real act 4
        (out.parent / bad_data.SIM_NAME).write_text("\n".join(sims) + "\n", encoding="utf-8")
    print(f"{n} act 3 playouts from {a.data} -> {out}" + (f" (simulated: {'; '.join(sims)})" if sims else ""), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--name", required=True)
    p.add_argument("--seeds", default="", help="the generator's game seeds, lo-hi (or --states)")
    p.add_argument("--states", default="", help="people's act 2 starts: data/act2/<name>/states.jsonl "
                                                  "(scripts/human_act3.py sample --point start2)")
    p.add_argument("--limit", type=int, default=0, help="--states: only the first N starts")
    p.add_argument("--range", default="", help="--states: only starts lo..hi-1 (\"lo-hi\", or several: "
                                                 "\"lo-hi,lo-hi\"), the same piece keys as a full run, so a "
                                                 "sample split over machines merges")
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--per-piece", type=int, default=1)
    p.add_argument("--per-variant", action="store_true", help="a piece is one variant of a start (the start or one twin) "
                   "instead of the start with all of them: the same games in smaller pieces (stsbot/pieces.py)")
    p.add_argument("--kind-twins", default="hp=1,upgrade=1", help="twins with one change of a kind: kind=n,... "
                   "(none: the starts alone)")
    p.add_argument("--hp-range", default="0.3-1", help="the HP twins' share of max HP")
    p.add_argument("--twin-pick", type=int, default=0, help="only this many of --kind-twins' kinds per start (0: all)")
    p.add_argument("--twin-salt", type=int, default=0, help="another draw of the twins on the same starts (fresh twins "
                   "for a clean test of networks that learnt an earlier run's; 0: the draw of every earlier run)")
    p.add_argument("--playouts", type=int, default=1)
    p.add_argument("--gust", default="", help="the generator's taste ranges for the frames (JSON); default act4_data's")
    p.add_argument("--judge", default=str(ROOT / "data" / "judge" / "j1g" / "judge.pt"))
    p.add_argument("--act4-judge", default="", help="act 4's judge (act4_data.act4_fights' forecasts)")
    p.add_argument("--judge-device", default="cpu")
    p.add_argument("--bot", default="tm", choices=("mcts1000", "tm", "tm_fast", "tm_ufast", "game"),
                   help="every fight's bot; game: as the full games, tm (--tm-name) at elites and bosses, MCTS 1000 elsewhere")
    p.add_argument("--tm-name", default="tm")
    p.add_argument("--tm-kinds", default="", help="the fight kinds tm (--tm-name) plays, as a benchmark's real_builder "
                   "--tm, e.g. 2-elite,2-boss,2-event,3-elite,3-boss,3-event,4-elite,4-boss (\"\": by --bot)")
    p.add_argument("--cost-fights", default="", help="a strategy name (stsbot.battle.DEEP_NAMES, e.g. tm) for the fights with a thief or Writhing Mass (stsbot.strategy.play.COST_MONSTERS) the bot would play otherwise (\"\": as their kind)")
    p.add_argument("--price-weights", default="", help="real_builder --price-weights: parts of each fight's tm weights "
                   "from the value policies (potions,parasite,gold,act3boss: CR1; table: CRt, the networks' win table; "
                   "\"\": off)")
    p.add_argument("--danger-fights", default="", help="hallway fights that start below an HP share of max HP by a strategy (stsbot.battle.DEEP_NAMES), \"tm@0.5\" in every act or \"tm@2=0.5,3=0.6\" per act (stsbot.strategy.play.danger_fight; \"\": off)")
    p.add_argument("--act2-policy", default="", help="act 2's networks: \"w3=..\" (stsbot.strategy.act2_policy)")
    p.add_argument("--act2-tau", type=float, default=0.0, help="the act 2 policy's temperature (0: the best option)")
    p.add_argument("--act3-policy", default="", help="act 3's networks: \"b3=..;w4=..;v3=..\" (stsbot.strategy.act3_policy)")
    p.add_argument("--act3-tau", type=float, default=0.0, help="the act 3 policy's temperature (0: the best option)")
    p.add_argument("--value-policy", default="",
                   help="act 4's decisions by learnt values (\"shop=..;elite=..;heart=..\", stsbot.strategy.value_policy)")
    p.add_argument("--value-tau", type=float, default=0.0, help="act 4's value policy's temperature")
    p.add_argument("--branch-share", type=float, default=0.0,
                   help="option sets: the share of playouts that keep one act 2 row decision (every option played)")
    p.add_argument("--branch-camp", type=float, default=0.0,
                   help="option sets: the share of playouts that keep act 2's last campfire (B_2's decision)")
    p.add_argument("--branch-kinds", default="", help="the row decisions kept (default stsbot.strategy.act2_policy."
                                                      "CAPTURE_KINDS: path,cards,shop,card_select,event,rest)")
    p.add_argument("--map-depth", default="2-6", help="map twins (--kind-twins mwall=1,ewall=1,eone=1): the depth range, "
                   "in rows ahead, of the row they change")
    p.add_argument("--place-seeds", action="store_true",
                   help="seeds by place (engine place_seed): a start and its twins, and an option set's options, meet the "
                        "same hidden draws at the same map node (needs an engine with place_seed)")
    p.add_argument("--branch-path-elite", action="store_true",
                   help="path decisions count only with an elite among the next nodes (the price of an elite against "
                        "another room, scripts/act2_options.py report's elite part; the user's question 2026-11-25 12:17)")
    p.add_argument("--branch-path-hp-below", type=float, default=None,
                   help="path decisions count only below this share of max HP (e.g. 0.7)")
    p.add_argument("--branch-mode", default="uniform", choices=("uniform", "margin", "uncertainty", "disagree"),
                   help="decision selection for option sets: uniform (default), margin, uncertainty, or disagree (only "
                        "decisions of --branch-kinds where --branch-judge's V_2 picks another option; only those two "
                        "options are played)")
    p.add_argument("--branch-judge", default="",
                   help="with --branch-mode disagree: an act 2 policy spec (as --act2-policy) whose choices the "
                        "option sets are kept against")
    p.add_argument("--branch-seeds", type=int, default=2, help="seeds per option set, shared by its options")
    p.add_argument("--branch-max", type=int, default=8, help="at most this many options of a row decision")
    p.add_argument("--branch-smiths", type=int, default=3, help="smith options at the last campfire besides the policy's")
    p.add_argument("--branch-halves", action="store_true",
                   help="campfire option sets keep every card's value by each half of the ensemble and play the card "
                        "each half picks, so that the single and the double estimator (stsbot.strategy.estimate) "
                        "compare on the same seeds (scripts/act2_options.py report)")
    p.add_argument("--whole", action="store_true",
                   help="the evaluation from people's starts (scripts/start_eval.py): the rest of the run as one game "
                        "from one honest copy at act 2's start, its recorder rows kept for a panel batch "
                        "(start_eval.py panel); without it acts 3 and 4 start from honest copies of their own")
    p.add_argument("--sim-judge", default="", help="a fight outcome model (scripts/fight_outcome.py): the --sim-acts acts' "
                   "fights drawn from it instead of played, those inside events still played (simulated acts that set up "
                   "a later act's starts; docs/todo.md 40)")
    p.add_argument("--sim-acts", default="2", help="with --sim-judge: the simulated acts, 2 or 2,3")
    p.add_argument("--sim-stop", default="act3", choices=("act3", "act4", "none"),
                   help="with --sim-judge: act3 keeps the simulated act 3 start alone (no act 3 line), act4 the act 4 start "
                        "(no act 4 game), none plays on to the end")
    p.add_argument("--starts-of", default="", help="--states: only the starts that this act 2 run played (its part files' "
                   "indices, --per-piece 1), e.g. h25pe12at")
    p.add_argument("--threaded", action="store_true",
                   help="run elastic workers as threads in one process, sharing PyTorch and network weights across cores "
                        "(only with --bot mcts1000 on up to 24 cores; ignored otherwise)")
    p.set_defaults(func=cmd_play)
    b = sub.add_parser("b2data")
    b.add_argument("--data", required=True, help="act 2 data (names in data/act2)")
    b.add_argument("--name", required=True, help="the output: data/act2/<name>/parts/all.jsonl")
    b.add_argument("--w3", default="", help="W_3 networks (data/act3/models) for comparison only, e.g. w3x1,w3x2")
    b.add_argument("--device", default="cpu")
    b.set_defaults(func=cmd_b2data)
    c = sub.add_parser("a3data")
    c.add_argument("--data", required=True, help="act 2 data (names in data/act2)")
    c.add_argument("--name", required=True, help="the output: data/act3/<name>/parts")
    c.set_defaults(func=cmd_a3data)
    r = sub.add_parser("report")
    r.add_argument("--name", required=True)
    r.set_defaults(func=cmd_report)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
