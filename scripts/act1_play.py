"""Learning from the end, act 1: whole games from act 1 for V_1 (and B_1), and act 2's starts of our own games (the
user's decisions of 2026-12-04 16:17: until Tuesday only games from act 1's start, replays of later acts where the
networks misjudge new decks, and learning; 16:33: starts from the middle of act 1, twins and option sets, as act 2 had
them; PLAN.md 2.2, act 1; handoffs/2026-11-09-1530-az-strategia.md, "Plan do wtorku 2026-12-08").

Starts (--start):
- neow: a new A20 Ironclad game from its seed (--seeds lo-hi), from Neow on: act 1's start is always the same deck, so
  its seeds (map, Neow's offers, encounters) are all that differs.
- human: people's states in the middle of act 1 (--states: scripts/human_act3.py sample --point mid1, data/act1/<name>),
  each on act 1's map after floor F's room ("floor_done"), put on a frame: a generator game stopped there
  (stop_at "act1-floor<F>", stsbot.strategy.play), whose deck, relics, HP, max HP and gold become the start's
  (human_act4.transplant; the frame's potions stay), whose ruby and sapphire keys become the run's and whose act 1 boss
  becomes the run's when the run reached it.
- gen: the generator's own games stopped on act 1's map after floor F (F drawn per seed from --floors lo-hi), with the
  generator's taste drawn per game (--gust): better and worse decks than ours, the generator's own (the "generator"
  part of the data mix, as g2g30 in act 2).
- own: our own games stopped there the same way: every decision from Neow on by the act 1 policy (--act1-policy), the
  fights judged as the frames' are (fast): our own decks in the middle of act 1, the ground for twins of the decks we
  really build (the user's question 2026-12-04 16:59; useful from iteration 1, when V_1 picks the path).

Variants: the start and --kind-twins twins with one change each (stsbot.strategy.variants; e.g. hp=1,upgrade=1,add=1,
remove=1 --twin-pick 2 as h25pe12), every variant on the same playout seeds.

A playout is the rest of the game from the variant (an honest copy with a seed of its own) as one game: act 1 by the act
1 policy (--act1-policy, stsbot.strategy.act1_policy: iteration 0 with B_1 alone, "b1=...;w2=...": every option valued by
B_1 as if at act 1's boss fight's start, the path drawn uniformly; from iteration 1 with V_1, "...;v1=...": V_1 at the
place an option leads to), act 2 by --act2-policy, act 3 by --act3-policy, act 4 by --value-policy, every fight by
--bot (full tm with --price-weights). Neow's offer is act 1's first decision, the act 1 policy's.

Option sets (as scripts/act2_play.py's): in a --branch-share of the playouts the act 1 policy keeps the state before one
of act 1's row decisions (Neow, path, card rewards, shops, events, campfires in the rows; --branch-kinds), and in a
--branch-camp share the state before act 1's last campfire's choice (B_1's); every option there then plays the rest of
the game on --branch-seeds seeds shared by the decision's options, with its first act 1 places after the decision's node
(V_1's rows for the option's state; a path option's own node first).

    python scripts/act1_play.py play --name a1i0 --start neow --seeds 1000000-1003999 --branch-share 0.3 --branch-camp 0.15 --branch-path-elite --act1-policy "b1=b1a1,b1a2,b1a3,b1a4;w2=w2a1,w2a2,w2a3,w2a4" --act2-policy ... --act3-policy ... --value-policy ... --act4-judge data/judge/j4d/judge.pt --price-weights potlogit34f,ib --cores 12
    python scripts/act1_play.py play --name a1m0 --start human --states m1a --kind-twins hp=1,upgrade=1,add=1,remove=1 --twin-pick 2 ...
    python scripts/act1_play.py play --name a1o1 --start own --seeds 5100000-5100999 --kind-twins hp=1,upgrade=1,add=1,remove=1 --twin-pick 2 ...
    python scripts/act1_play.py play --name a1g0 --start gen --seeds 3000000-3000499 --floors 2-13 --kind-twins hp=1,upgrade=1,add=1,remove=1 --twin-pick 2 ...
    python scripts/act1_play.py report --name a1i0
    python scripts/act1_play.py a2starts --name a1i0 --out a2own0      (act 2's starts of these games -> data/act2/a2own0)
    python scripts/act1_play.py w2check --name a1n0t,a1h0t,a1g0t       (W_2 on those starts against the lines' Hearts)
    python -u scripts/act3_value.py v3 --act 1 --data a1i0,a1m0,a1g0 --name v1a1 --init b1a1 --places rows,boss1

Output: data/act1/<name>/parts/<piece>.jsonl, a line per variant in scripts/act2_play.py's form, so that
act3_value.py v3 --act 1 reads it as v3 --act 2 reads act 2's: seed, v, kind (base, human, twin), start (neow, human,
gen), ops, made, state (the start after the variant's changes), playouts: one dict each with seeds, out ([reached act 2,
act 3, act 3's last campfire, act 4, beat the Heart]), points (the act 1 policy's states on entering each act 1 node
after the start's and at act 1's boss fight: x, y, room, state, ahead, burning), points2 (act 2's, the same), a2 (the
state at act 2's start), a2rec (that start as an act2_play.py --states record, its map seed included), a3, a4, p4,
bosses, miss, seconds, and with option sets branch and camp_branch (kind, y, chosen, state, seeds, options: label, v,
state, out and points per seed); then seconds, policies and, for people's starts, human.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import act1_rest as R1  # noqa: E402
import act2_play as A2  # noqa: E402
import act3_play as A3  # noqa: E402
import act4_data as D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "act1"
PLAY_ALL = R1.PLAY_ALL  # every fight from act 1 on, by --bot
SUFFIX_POINTS = A2.SUFFIX_POINTS  # an option's first act 1 places after its node (V_1's rows of the option's state)
CAPTURE_KINDS = ("neow", "path", "cards", "shop", "card_select", "event", "rest")  # act 1's row decisions kept by default
FLOORS = (2, 13)  # --start gen: the floors F after which a start is taken (human_act3.MID1_FLOORS)

setup = R1.setup
clone_worker = R1.clone_worker


def _frame_mid(slot, ctx, seed0: int, floor: int, tries: int = 12):
    """A generator game on act 1's map after floor `floor`'s room (seed: seed0, a retry adds 10 000 000), or None."""
    for t in range(tries):
        fseed = seed0 + t * 10_000_000
        res = D.play_games(slot, ctx, [(fseed, None)], f"a1m:{fseed}", stop_at={f"act1-floor{floor}"})[0]
        if res is not None and not res.error and res.stopped == f"act1-floor{floor}" and res.stop_gc is not None:
            return res.stop_gc
    return None


def gen_floor(seed: int, floors: tuple) -> int:
    """--start gen: the floor after which this seed's start is taken, drawn from the seed alone."""
    from stsbot.strategy.options import mix
    lo, hi = int(floors[0]), int(floors[1])
    return lo + int(mix(seed, 0xA1D)) % (hi - lo + 1)


def neow_start(ctx, seed: int):
    """A new game at Neow from this seed (A20 Ironclad, the slot's ascension and flags)."""
    import slaythespire as sts
    cfg = ctx["slot"].cfg
    return sts.GameContext(sts.CharacterClass.IRONCLAD, int(seed), cfg.ascension, ascension_flags=cfg.ascension_flags)


def human_start(ctx, rec: dict, gust: dict):
    """A person's state in the middle of act 1 on its frame (see the module docstring), or None."""
    import slaythespire as sts

    import human_act4 as HA
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    slot.fight_judge, slot.value_policy = ctx["gen_judge"], None
    slot.cfg.gust, slot.cfg.win_play = gust, ()
    frame = _frame_mid(slot, ctx, rec["frame_seed"], int(rec["floor_done"]))
    if frame is None:
        return None
    seed = rec["frame_seed"]
    base = sts.bot.resampled_copy(frame, mix(mix(seed, 0xA1E), 0))
    has_pots = rec.get("potions") is not None
    HA.transplant(base, rec, random.Random(mix(seed, 0xC3)), keep_potions=not has_pots)
    HA.own_potions(base, rec)
    keys = rec.get("keys_run") or {}
    base.red_key, base.blue_key = bool(keys.get("red")), bool(keys.get("blue"))
    if rec.get("boss"):
        base.boss = getattr(sts.MonsterEncounter, rec["boss"])
    return base


def gen_start(ctx, seed: int, floor: int, gust: dict, own: bool = False):
    """The generator's own game from this seed on act 1's map after floor `floor`, or None (one try: the seed is the
    start's name). own (--start own): the game's decisions from Neow on are the act 1 policy's (our own decks in the
    middle of act 1, the twins' ground), its fights judged as the frames' are."""
    import slaythespire as sts

    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    slot.fight_judge, slot.value_policy = ctx["gen_judge"], (R1.chain(ctx) if own else None)
    slot.cfg.gust, slot.cfg.win_play = gust, ()
    frame = _frame_mid(slot, ctx, seed, floor, tries=1)
    return None if frame is None else sts.bot.resampled_copy(frame, mix(mix(seed, 0xA1F), 0))


def _keep_points(points: list, y0: int, own: bool = False) -> list:
    """The act 1 places after a start or an option at row y0 (and the option's own node with own), act 1's boss fight
    always: a start in the middle of act 1 stands on a node whose room is done, so that node gives no row."""
    return [p for p in points or () if p.get("room") == "BOSS" or int(p.get("y", -1)) > y0
            or (own and int(p.get("y", -1)) == y0)]


def rest_of_game(slot, ctx, gc, seed: int, tag: str, *, record_rows: bool = False, batch_name: str = "",
                 search: str = "") -> dict:
    """The rest of the game from gc (a live copy) as one game with the four policies and every fight by the bot: out
    ([reached act 2, act 3, act 3's last campfire, act 4, beat the Heart]), the act 1 and act 2 policies' points, the
    states at the acts' starts (a2rec: act 2's as a start record with its map seed), act 4's points, the bosses.
    With record_rows=True (--panel-rows), also records full RunRecorder tables (runs, rooms, battles, decisions,
    offers, steps) in 'rows' (pickle/gzip/base64) for scripts/act1_panel.py. With search (--search), acts 1-3's decisions
    of this game also consult judged rollouts (stsbot.strategy.rollout_search), and the result gets "search" (the searched
    decisions) and "search_counts"."""
    from stsbot.strategy import boundary as B
    from stsbot.train.game_common import fight_kinds
    from stsbot.train.real_builder import start_record
    states, recs = {}, {}

    def on_boundary(name, g):
        if name not in states:
            states[name] = B.state(g, name)
            if name in ("act2", "act3", "act4"):
                recs[name] = start_record(g, int(g.seed))
    slot.cfg.win_play = fight_kinds(PLAY_ALL)
    slot.fight_judge, slot.value_policy = ctx["gen_judge"], R1.chain(ctx)
    searcher = None
    if search:
        from stsbot.strategy import rollout_search as RS
        slot.value_policy = RS.wrap(ctx, slot.value_policy, search)
        searcher = slot.value_policy.searcher
    t = time.time()
    if record_rows:
        import base64
        import gzip
        import pickle
        from stsbot.strategy.runner import run_games
        bname = batch_name or tag
        info = {"seed": seed, "source": "act1_play", "batch": bname, "agent": "act1_play", "agent_version": bname,
                "seed_set": "neow", "ascension": 20, "sims": 10000}
        got = []

        def next_game():
            if got:
                return None
            got.append(None)
            return 0, seed, f"{bname}:{seed}", info, {"start": gc, "on_boundary": on_boundary}

        def on_done(key, res):
            got[0] = res

        detail = slot.cfg.detail
        slot.cfg.detail = True
        try:
            run_games([slot], ctx["strategic"], ctx["battle"], next_game, on_done, cpu_threads=1)
        finally:
            slot.cfg.detail = detail
        r = got[0] if got else None
    else:
        r = D.play_games(slot, ctx, [(seed, gc)], tag, on_boundary=on_boundary)[0]
    if r is None or r.error:
        return {"error": "no result" if r is None else str(r.error)[-400:], "s": round(time.time() - t, 1)}
    won = int(bool(r.won))
    a4 = int("act4" in states or won)
    camp = int("act3-boss" in states or a4)
    a3 = int("act3" in states or camp)
    pts = r.points or {}
    res_dict = {"out": [int("act2" in states or a3), a3, camp, a4, won], "points": list(pts.get("act1", [])),
                "points2": list(pts.get("act2", [])), "points3": list(pts.get("act3", [])),
                "a2": states.get("act2"), "a2rec": recs.get("act2"),
                "a3": states.get("act3"), "a3rec": recs.get("act3"),
                "a4": states.get("act4"), "a4rec": recs.get("act4"),
                "p4": {k: p for k, p in pts.items() if k not in ("act1", "act2", "act3")},
                "bosses": [[str(f[0]), int(bool(f[1])), int(f[2])] for f in r.fights if str(f[0]).endswith("-boss")],
                "miss": r.decisions.get("value_miss", 0), "value": r.decisions.get("act1_value", 0),
                "s": round(time.time() - t, 1)}
    if searcher is not None:
        res_dict["search"], res_dict["search_counts"] = list(searcher.log), dict(searcher.counts)
        res_dict["search_rollouts"] = searcher.used
    if record_rows:
        rows = getattr(r, "rows", None) or {}
        res_dict["rows"] = base64.b64encode(gzip.compress(pickle.dumps(rows, protocol=4), 6)).decode("ascii")
    return res_dict


def suffix1(slot, ctx, gc, seed: int, tag: str, points: list | None = None, own: bool = False) -> list | None:
    """An option's rest of the game from gc (the option already taken): [reached act 2, act 3, act 3's last campfire,
    act 4, beat the Heart] (None when the game failed); points gets the line's first SUFFIX_POINTS act 1 places after the
    option's node (with own, a path option's, its own node first), as act2_play.suffix2 for act 2."""
    y0 = int(gc.cur_map_node_y)
    r = rest_of_game(slot, ctx, gc, seed, tag)
    if r.get("error"):
        return None
    if points is not None:
        points.extend(_keep_points(r["points"], y0, own)[:SUFFIX_POINTS + int(own)])
    return r["out"]


def _game1(team, gc, seed: int, tag: str, item: dict, state: dict, own: bool = False):
    """One option's game on one seed as a task of the piece's team (act2_play._game's, act 1's suffix)."""
    from stsbot import spread

    def play(ctx):
        pts = []
        ctx["slot"].cfg.gust = item["gust"]
        res = suffix1(ctx["slot"], ctx, gc, seed, tag, pts, own=own)
        return [res, pts]
    return team.submit(f"{tag}|{spread.digest(state, seed)}", play, cache=True)


def _values(pol, copies: list) -> list:
    """The act 1 policy's value of each copy as its decide() values an option: V_1 at the best next place (iteration 1
    and on), else B_1 as at act 1's boss fight's start (iteration 0), else W_2."""
    from stsbot.strategy import boundary as B
    if pol.nets.get("v2"):
        return A2._v2_worth(pol, copies)
    kind = "b2" if pol.nets.get("b2") else "w3"
    return [float(x) for x in pol.values([B.state(c) for c in copies], kind)]


def branches1(slot, ctx, snaps: dict, seed: int, v: int, k: int, item: dict, team) -> dict:
    """Every option of the kept act 1 decisions played to the game's end on --branch-seeds seeds shared by the
    decision's options (act2_play.branches2's, with the act 1 policy and act 1's suffix)."""
    import slaythespire as sts

    from stsbot.strategy import boundary as B
    from stsbot.strategy.act2_policy import LAST_ROW
    from stsbot.strategy.options import mix
    nseeds = max(1, int(item.get("branch_seeds", 2)))
    pol = ctx["act1_policy"]
    out = {}
    row = snaps.get("row")
    if row is not None and row["kind"] == "rest" and A2.g_is_rest(row["gc"]):  # a campfire in act 1's rows
        g = row["gc"]
        seeds = [mix(mix(seed, 0xA1A), (v * 1000 + k) * 16 + s) for s in range(nseeds)]
        opts = A2._campfire_options(slot, ctx, g, seeds, f"a1b:{seed}:{v}:{k}", item, lambda copies: _values(pol, copies),
                                    (), None, None, team, game=_game1)
        out["branch"] = {"kind": "rest", "y": row["y"], "chosen": list(row["chosen"]), "n": row["n"], "of": row.get("of", 1),
                         "state": B.state(g), "seeds": seeds, "options": opts}
        row = None
    if row is not None:
        g = row["gc"]
        seeds = [mix(mix(seed, 0xA1A), (v * 1000 + k) * 16 + s) for s in range(nseeds)]
        worth = {(i1, i2, rat): w for i1, i2, rat, w in row["worth"]}
        alt = {(i1, i2, rat): w for i1, i2, rat, w in row.get("worth_alt") or []}
        chosen = tuple(row["chosen"])
        keyed = [(a, A2._key(a)) for a in sts.GameAction.getAllActionsInState(g)]
        keyed = [x for x in keyed if x[1] in worth]
        cap = max(2, int(item.get("branch_max", 8)))
        if len(keyed) > cap:
            mine = [x for x in keyed if x[1] == chosen]
            keyed = mine + random.Random(seeds[0]).sample([x for x in keyed if x[1] != chosen], cap - len(mine))
        cards = row["kind"] == "cards"
        sets = []
        for j, (a, key) in enumerate(keyed):
            live, st, label, val, base = [], None, None, None, None
            for s, sb in enumerate(seeds):
                c = sts.bot.resampled_copy(g, sb)
                A3.place(c, sb)
                b = a
                if cards:
                    A2._take_free(c, row.get("free") or [])
                    b = next((x for x in sts.GameAction.getAllActionsInState(c) if A2._key(x) == key), None)
                if b is None or not b.isValidAction(c):
                    live = None
                    break
                if label is None and not cards:
                    label = A2._label(c, b)
                if base is None and cards:
                    base = B.state(c)
                b.execute(c)
                if st is None:
                    st = B.state(c)
                    if cards:
                        label, val = A2._card_label(base, c), _values(pol, [c])[0]
                live.append(c)
            if live is None:
                continue
            sets.append((key, st, label, val, [
                _game1(team, c, sb, f"a1b:{seed}:{v}:{k}:{j}:{s}", item, st, own=row["kind"] == "path")
                for s, (sb, c) in enumerate(zip(seeds, live))]))
        opts = []
        for key, st, label, val, its in sets:
            res, pts = map(list, zip(*(team.get(t, ctx) for t in its)))
            opt = {"label": label, "best": True, "idx": list(key[:2]), "rat": key[2], "v": worth.get(key),
                   "chosen": key == chosen, "state": st, "out": res, "points": pts,
                   "seconds": round(sum(t.seconds for t in its), 1)}
            if cards:
                opt["v"], opt["v_policy"] = val, worth.get(key)
            if key in alt:
                opt["v_alt"] = alt[key]
            opts.append(opt)
        out["branch"] = {"kind": row["kind"], "y": row["y"], "chosen": list(chosen), "n": row["n"],
                         "of": row.get("of", 1), "state": B.state(g), "seeds": seeds, "options": opts}
    camp = snaps.get("camp")
    if camp is not None:
        g = camp["gc"]
        seeds = [mix(mix(seed, 0xA1B), (v * 1000 + k) * 16 + s) for s in range(nseeds)]
        b1 = ((lambda copies: [float(x) for x in pol.values([B.state(c) for c in copies], "b2")])
              if pol.nets.get("b2") else None)
        opts = A2._campfire_options(slot, ctx, g, seeds, f"a1c:{seed}:{v}:{k}", item, b1, tuple(camp.get("pick") or ()),
                                    None, None, team, game=_game1)
        out["camp_branch"] = {"kind": "camp", "y": LAST_ROW, "chosen": camp["chosen"], "pick": list(camp.get("pick") or ()),
                              "state": B.state(g, "act1-boss"), "seeds": seeds, "options": opts}
    return out


def playout(slot, ctx, vgc, seed: int, v: int, k: int, item: dict, team) -> dict:
    """One playout of a variant: the rest of the game from an honest copy (seed shared by the start's variants), then
    the option sets kept on the way."""
    from stsbot.strategy.options import mix
    brng = random.Random(mix(mix(seed, 0xA19), v * 1000 + k))  # whether this playout keeps option sets
    row, camp = brng.random() < item.get("branch_share", 0.0), brng.random() < item.get("branch_camp", 0.0)
    pol = ctx["act1_policy"]
    plain_neow_panel = bool(item.get("panel_rows")) and item.get("start") == "neow" and v == 0 and k == 0
    if plain_neow_panel:
        # Plain Neow evaluation for the dashboard: keep the original seed across all 4 acts so
        # dashboard _act_maps(seed) matches Acts 1, 2, 3, and 4 identically.
        s = seed
        g = __import__("slaythespire").GameContext(__import__("slaythespire").CharacterClass.IRONCLAD, seed, 20)
    else:
        s = mix(mix(seed, 0xA11), k)
        g = __import__("slaythespire").bot.resampled_copy(vgc, s)
        A3.place(g, s)
    y0 = int(vgc.cur_map_node_y)
    if row or camp:
        pol.start_capture(row, camp, mix(mix(seed, 0xA1C), v * 1000 + k), item.get("branch_kinds") or CAPTURE_KINDS,
                          path_elite=bool(item.get("branch_path_elite")),
                          path_hp_below=item.get("branch_path_hp_below"),
                          mode=item.get("branch_mode", "uniform"))
    try:
        r = rest_of_game(slot, ctx, g, s, f"a1p:{seed}:{v}:{k}",
                         record_rows=bool(item.get("panel_rows")) and v == 0 and k == 0,
                         batch_name=item.get("name", ""), search=item.get("search", ""))
    finally:
        snaps = pol.stop_capture() if (row or camp) else {}
    out = {"seeds": [s], **r}
    if "points" in out:
        out["points"] = _keep_points(out["points"], y0)
    if snaps and not r.get("error"):
        out.update(branches1(slot, ctx, snaps, seed, v, k, item, team))
    return out


def _variant(ctx, team, base, rec, seed: int, v: int, kind: str, ops: list, item: dict):
    """One variant of a start: its playouts with their option sets."""
    import slaythespire as sts

    from stsbot.strategy import boundary as B
    from stsbot.strategy import variants as V
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    vgc = sts.bot.resampled_copy(base, mix(mix(seed, 0xA17), v))
    made = V.apply(vgc, ops)
    slot.cfg.gust = item["gust"]
    plays = [playout(slot, ctx, vgc, seed, v, k, item, team) for k in range(item["playouts"])]
    human = None if rec is None else {key: rec.get(key) for key in (
        "id", "split", "cat", "asc", "floor_done", "floor_reached", "won_boss", "died_act1", "reached_act4", "won_heart",
        "keys_run", "boss_run")}
    return {"seed": seed, "v": v, "kind": "human" if rec is not None and not v else kind, "start": item["start"],
            "floor": int(vgc.floor_num), "ops": [list(o) for o in ops], "made": made, "state": B.state(vgc),
            "playouts": plays, "seconds": 0.0, "policy": ctx["act1_spec"], "act2_policy": ctx["act2_spec"],
            "act3_policy": ctx["act3_spec"], "act4_policy": ctx["value_spec"],
            **({"human": human} if human is not None else {})}


def work(ctx, item):
    import human_act4 as HA
    from stsbot import spread
    from stsbot.strategy import boundary as B
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    saved = (slot.fight_judge, slot.cfg.gust, slot.cfg.win_play, slot.value_policy)
    A3._PLACE = bool(item.get("place_seeds"))
    lines = []
    try:
        starts = []  # (seed, live game, human record or None)
        for seed in item.get("seeds", []):
            if item["start"] == "neow":
                starts.append((seed, neow_start(ctx, seed), None))
            else:
                gc = gen_start(ctx, seed, gen_floor(seed, item["floors"]), item["gust"], own=item["start"] == "own")
                if gc is not None:
                    starts.append((seed, gc, None))
        for rec in item.get("records", []):
            if len(rec["relics"]) > HA.MAX_PLAY_RELICS:
                continue
            base = human_start(ctx, rec, item["gust"])
            if base is not None:
                starts.append((rec["frame_seed"], base, rec))
        todo = []
        for seed, base, rec in starts:
            rng = random.Random(mix(seed, 0xA12))
            for v, (kind, ops) in enumerate(A3.variants(B.state(base), rng, item)):
                todo.append((base, rec, seed, v, kind, ops))
        guard = spread.digest({k: x for k, x in item.items() if k != "parts"}, ctx["act1_spec"], ctx["act2_spec"],
                              ctx["act3_spec"], ctx["value_spec"], ctx.get("bot"), ctx.get("tm_name"))
        with spread.Team(ctx, clone_worker, key=item["key"], guard=guard) as team:
            tasks = [team.submit(f"variant:{x[2]}:{x[3]}", lambda c, x=x: _variant(c, team, *x, item), cache=True)
                     for x in todo]
            for t in tasks:
                line = team.get(t, ctx)
                if line is not None:
                    line["seconds"] = round(t.seconds + A3.option_seconds(line), 1)
                    lines.append(line)
    finally:
        slot.fight_judge, slot.cfg.gust, slot.cfg.win_play, slot.value_policy = saved
    D._write(Path(item["parts"]) / f"{item['key']}.jsonl", lines)
    plays = [p for x in lines for p in x["playouts"]]
    good = [p for p in plays if not p.get("error")]
    return {"starts": len({x["seed"] for x in lines}), "variants": len(lines), "playouts": len(plays),
            "reached": [sum(p["out"][j] for p in good) for j in range(5)],
            "options": sum(len((p.get(b) or {}).get("options") or ()) for p in plays for b in ("branch", "camp_branch")),
            "miss": sum(p.get("miss", 0) for p in good), "errors": len(plays) - len(good),
            "seconds": sum(x["seconds"] for x in lines)}


def _span(text: str) -> tuple:
    lo, hi = (int(x) for x in text.split("-"))
    return lo, hi


def cmd_play(a):
    from stsbot import elastic
    from stsbot.strategy import variants as VV
    out = OUT / a.name
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    if not (a.value_policy and a.act3_policy and a.act2_policy and a.act1_policy):
        raise SystemExit("--act1-policy, --act2-policy, --act3-policy and --value-policy are needed (decisions by learnt "
                         "values, never by rules)")
    if "b1=" not in a.act1_policy and "v1=" not in a.act1_policy:
        raise SystemExit("--act1-policy needs b1 (iteration 0) or v1: with w2 alone every act 1 option is valued by W_2, "
                         "which prices no act 1 fight")
    if a.search:
        from stsbot.strategy import rollout_search as RS
        RS.parse(a.search)  # fail early on a bad spec
        if a.branch_share or a.branch_camp:
            raise SystemExit("--search plays without option sets (no --branch-*)")
    gust = json.loads(a.gust) if a.gust else D.GEN_GUST
    kind_twins = {} if a.kind_twins == "none" else {k: int(n) for k, n in (x.split("=") for x in a.kind_twins.split(",") if x)}
    allowed = set(VV.TWIN_KINDS) | set(VV.POTION_TWINS) | set(VV.COUNTER_TWINS) | set(VV.EXTRA_TWINS)
    unknown = set(kind_twins) - allowed
    if unknown:
        raise SystemExit(f"--kind-twins: unknown kinds {sorted(unknown)} (act 1: {sorted(allowed)})")
    common = {"parts": str(parts), "gust": gust, "playouts": a.playouts, "kind_twins": kind_twins, "start": a.start,
              "twin_pick": a.twin_pick, "hp_range": [float(x) for x in a.hp_range.split("-")],
              "floors": list(_span(a.floors)),
              **({"search": a.search} if a.search else {}),
              **({"branch_share": a.branch_share, "branch_camp": a.branch_camp, "branch_seeds": a.branch_seeds,
                  "branch_max": a.branch_max, "branch_smiths": a.branch_smiths,
                  **({"branch_kinds": [x for x in a.branch_kinds.split(",") if x]} if a.branch_kinds else {}),
                  **({"branch_path_elite": True} if a.branch_path_elite else {}),
                  **({"branch_path_hp_below": a.branch_path_hp_below} if a.branch_path_hp_below is not None else {}),
                  **({"branch_mode": a.branch_mode} if a.branch_mode != "uniform" else {})}
                 if a.branch_share or a.branch_camp else {}),
              **({"place_seeds": True} if a.place_seeds else {}),
              **({"panel_rows": True, "name": a.name} if a.panel_rows else {})}
    if a.start == "human":
        if not a.states:
            raise SystemExit("--start human needs --states (scripts/human_act3.py sample --point mid1)")
        st_path = Path(a.states) if a.states.endswith(".jsonl") else (OUT / a.states / "states.jsonl")
        recs = [json.loads(x) for x in open(st_path, encoding="utf-8") if x.strip()]
        if recs and "floor_done" not in recs[0]:
            raise SystemExit(f"data/act1/{a.states}: not a set of starts from the middle of act 1 (no floor_done; "
                             "human_act3.py sample --point mid1)")
        recs = recs[:a.limit] if a.limit else recs
        lo, hi = _span(a.range) if a.range else (0, len(recs))
        items = [{"key": f"h{i:05d}", "records": recs[i:min(i + a.per_piece, min(hi, len(recs)))], **common}
                 for i in range(lo, min(hi, len(recs)), a.per_piece)]
    else:
        if a.states:
            raise SystemExit(f"--start {a.start} takes --seeds, not --states")
        lo, hi = _span(a.seeds)
        seeds = list(range(lo, hi + 1))
        items = [{"key": f"s{seeds[i]}", "seeds": seeds[i:i + a.per_piece], **common}
                 for i in range(0, len(seeds), a.per_piece)]
    (out / "config.json").write_text(json.dumps({**{k: v for k, v in vars(a).items() if k != "func"}, "gust": gust},
                                                indent=1), encoding="utf-8")

    def summary(res):
        res = list(res.values()) if isinstance(res, dict) else list(res)
        n = sum(r["playouts"] for r in res)
        got = [sum(r["reached"][j] for r in res) for j in range(5)]
        return (f"{sum(r['starts'] for r in res)} starts, {sum(r['variants'] for r in res)} variants, {n} playouts: "
                f"{got[0]} beat act 1, {got[1]} reached act 3, {got[3]} act 4, {got[4]} Hearts beaten; "
                f"{sum(r['options'] for r in res)} options of option sets; {sum(r['miss'] for r in res)} decisions "
                f"missed, {sum(r['errors'] for r in res)} errors, {sum(r['seconds'] for r in res) / max(n, 1):.1f} s a playout")

    elastic.run(out / "games", items, work, setup=setup,
                setup_args=(a.judge, a.bot, a.act4_judge, a.judge_device, a.tm_name, a.value_policy, a.act3_policy,
                            a.act2_policy, a.act1_policy, a.price_weights),
                cores=a.cores, summary=summary, log_every=120, name=f"{a.name} act 1 ({a.start})")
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
    plays = [(x, p) for x in rows for p in x["playouts"]]
    good = [(x, p) for x, p in plays if not p.get("error") and p.get("out") is not None]
    if not good:
        raise SystemExit("no playouts")
    head = ("act 1", "act 3", "act 3's campfire", "act 4", "Heart")
    outs = np.array([p["out"] for _, p in good], float)
    sec = sum(x["seconds"] for x in rows)
    print(f"{a.name}: {len({x['seed'] for x in rows})} starts, {len(rows)} variants, {len(plays)} playouts "
          f"({len(plays) - len(good)} failed); " + ", ".join(f"{h} {m:.3f}" for h, m in zip(head, outs.mean(0)))
          + f"; missed {sum(p.get('miss', 0) for _, p in good)}; {sec / max(len(plays), 1):.0f} core s a playout "
          f"(option sets included); act 1 rows {sum(len(p.get('points') or ()) for _, p in good)}")

    def table(title, key, sel=good):
        print(title)
        groups = {}
        for x, p in sel:
            groups.setdefault(key(x, p), []).append(p["out"])
        for k in sorted(groups, key=str):
            o = np.array(groups[k], float).mean(0)
            print(f"  {str(k):22s} {len(groups[k]):6d}: " + ", ".join(f"{h} {m:.3f}" for h, m in zip(head, o)))

    table("by start", lambda x, p: f"{x['start']} {x['kind']}")
    table("by the start's floor", lambda x, p: x.get("floor"))
    table("by act 1's boss", lambda x, p: (x["state"].get("boss") or "?"))
    table("by the twin's change", lambda x, p: (x["ops"][0][0] if x["ops"] else "-"))
    table("by HP at the start", lambda x, p: f"{min(4, int(5 * x['state']['hp'] / max(1, x['state']['max_hp']))) * 20}%+")
    sets = [(p.get(b) or {}) for _, p in good for b in ("branch", "camp_branch") if p.get(b)]
    if sets:
        from collections import Counter
        kinds = Counter(s["kind"] for s in sets)
        n_opt = sum(len(s.get("options") or ()) for s in sets)
        print(f"option sets: {len(sets)} ({dict(kinds)}), {n_opt} options")
        for kind in sorted(kinds):
            loss = []
            for s in sets:
                if s["kind"] != kind:
                    continue
                o = [o_ for o_ in s.get("options") or () if o_.get("out") and all(r is not None for r in o_["out"])]
                if len(o) < 2:
                    continue
                means = [float(np.mean([r[-1] for r in o_["out"]])) for o_ in o]
                mine = next((m for o_, m in zip(o, means) if o_.get("chosen") or (kind in ("rest", "camp") and o_.get("own"))), None)
                if mine is not None:
                    loss.append(max(means) - mine)
            if loss:
                print(f"  {kind:10s} {len(loss):5d} sets: the policy's choice below the best option in hindsight by "
                      f"{np.mean(loss) * 100:.1f} Heart points (noisy: {len(sets[0].get('seeds') or ())} seeds an option)")


def cmd_a2starts(a):
    """Act 2's starts of these games (the main lines' a2rec, the games that beat act 1's boss) -> data/act2/<out>/
    states.jsonl, as act2_play.py --states records (our own starts: their potions, keys, act 2 map seed and boss), each
    with its own line's result to the game's end ("own_out"), for the check of W_2 and V_2 on our decks and for replays
    of act 2 from them (scripts/act2_play.py play --states <out>)."""
    rows = load(a.name.split(","))
    dest = ROOT / "data" / "act2" / a.out
    if dest.exists() and any(dest.iterdir()) and not a.force:
        raise SystemExit(f"{dest} exists and is not empty (--force)")
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(dest / "states.jsonl", "w", encoding="utf-8") as f:
        for x in rows:
            for k, p in enumerate(x["playouts"]):
                rec = p.get("a2rec")
                if p.get("error") or rec is None:
                    continue
                f.write(json.dumps({**rec, "id": f"own1:{a.name}:{x['seed']}:{x['v']}:{k}", "split": "own1",
                                    "own_out": p["out"][1:], "act1_start": x["start"]}) + "\n")
                n += 1
    print(f"{n} act 2 starts -> {dest / 'states.jsonl'}")


def cmd_w2check(a):
    """W_2 on act 2's starts of these games against each line's real Heart (the main lines only: a plain game each):
    whether our own act 1 decks are ones W_2 misjudges, i.e. whether act 2 needs replays from them (the user's decision
    of 2026-12-04 16:17). Level, Brier and log loss, deciles, and the level by the start's kind, the deck's size and the
    act 1 boss; a group of 30+ starts off by more than 3 points (and 2 standard errors) is flagged."""
    import numpy as np

    from stsbot.strategy import v3net as V
    rows_ = load(a.name.split(","))
    states, ys, tags = [], [], []
    for x in rows_:
        for p in x["playouts"]:
            if p.get("error") or not p.get("a2") or not p.get("out"):
                continue
            states.append(p["a2"])
            ys.append(float(p["out"][-1]))
            st = p["a2"]
            tags.append({"start": f"{x['start']} {x['kind']}", "deck": f"{min(len(st['deck']) // 5 * 5, 30)}+ cards",
                         "boss1": (x["state"].get("boss") or "?"),
                         "sozu": "SOZU" in st.get("relics", [])})
    if not states:
        raise SystemExit("no act 2 starts")
    nets = [V.load(ROOT / "data" / "act3" / "models" / n.strip() / "net.pt")[0] for n in a.w2.split(",") if n.strip()]
    r = V.Rows(len(states))
    for i, st in enumerate(states):
        r.put(i, st, V.START, st.get("keys") or {}, None, False, False)
    pred = V.predict(nets, r, "cpu")
    y = np.array(ys)
    eps = 1e-6
    ll = -np.mean(y * np.log(np.clip(pred, eps, 1)) + (1 - y) * np.log(np.clip(1 - pred, eps, 1)))
    print(f"{a.name}: {len(y)} act 2 starts of our games; W_2 {a.w2}: predicted {pred.mean():.3f}, real {y.mean():.3f} "
          f"(+-{y.std() / max(1, len(y)) ** 0.5:.3f}); Brier {np.mean((pred - y) ** 2):.4f} (constant "
          f"{np.mean((y.mean() - y) ** 2):.4f}); log loss {ll:.4f}")
    order = np.argsort(pred)
    print("deciles [lo, hi] predicted / real (starts):")
    for part in np.array_split(order, 10):
        if len(part):
            print(f"  [{pred[part].min():.3f}, {pred[part].max():.3f}] {pred[part].mean():.3f} / {y[part].mean():.3f} ({len(part)})")
    for key in ("start", "deck", "boss1", "sozu"):
        print(f"by {key}:")
        groups = {}
        for i, t in enumerate(tags):
            groups.setdefault(str(t[key]), []).append(i)
        for k in sorted(groups):
            idx = np.array(groups[k])
            d = pred[idx].mean() - y[idx].mean()
            se = y[idx].std() / max(1, len(idx)) ** 0.5
            flag = "  <- off by more than 3 points" if len(idx) >= 30 and abs(d) > 0.03 and abs(d) > 2 * se else ""
            print(f"  {k:20s} {len(idx):6d}: predicted {pred[idx].mean():.3f}, real {y[idx].mean():.3f} (+-{se:.3f}){flag}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--name", required=True)
    p.add_argument("--start", required=True, choices=("neow", "human", "gen", "own"))
    p.add_argument("--seeds", default="", help="neow, gen: the games' seeds lo-hi (inclusive)")
    p.add_argument("--floors", default=f"{FLOORS[0]}-{FLOORS[1]}", help="gen, own: the floors F after which starts are taken")
    p.add_argument("--states", default="", help="human: data/act1/<name>/states.jsonl (human_act3.py sample --point mid1)")
    p.add_argument("--limit", type=int, default=0, help="human: only the first N starts")
    p.add_argument("--range", default="", help="human: only starts lo..hi-1, with the same piece keys as a full run")
    p.add_argument("--per-piece", type=int, default=1, help="starts a piece")
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--playouts", type=int, default=1)
    p.add_argument("--kind-twins", default="none", help="twins with one change of a kind: kind=n,... (variants.TWIN_KINDS)")
    p.add_argument("--twin-pick", type=int, default=0, help="only this many of --kind-twins' kinds per start (0: all)")
    p.add_argument("--hp-range", default="0.3-1", help="the HP twins' share of max HP")
    p.add_argument("--search", default="", help="judged rollouts at acts 1-3's decisions of every playout "
                   "(stsbot.strategy.rollout_search; e.g. judge=data/judge/fo2a/judge.pt;top=3;margin=0.03;seeds=8-32)")
    p.add_argument("--branch-share", type=float, default=0.0, help="the playouts that keep one act 1 row decision's options")
    p.add_argument("--branch-camp", type=float, default=0.0, help="the playouts that keep act 1's last campfire's options")
    p.add_argument("--branch-kinds", default="", help="the row decisions kept (default CAPTURE_KINDS: Neow too)")
    p.add_argument("--branch-path-elite", action="store_true", help="path decisions only with an elite among the next nodes")
    p.add_argument("--branch-mode", default="uniform", choices=("uniform", "margin", "uncertainty"),
                   help="decision selection for option sets: uniform (default), margin, or uncertainty")
    p.add_argument("--branch-path-hp-below", type=float, default=None)
    p.add_argument("--branch-seeds", type=int, default=2)
    p.add_argument("--branch-max", type=int, default=8)
    p.add_argument("--branch-smiths", type=int, default=3)
    p.add_argument("--place-seeds", action="store_true")
    p.add_argument("--panel-rows", action="store_true",
                   help="record full RunRecorder tables (runs/rooms/battles/decisions/offers/steps) for dashboard export")
    p.add_argument("--gust", default="", help="the generator's taste ranges for frames and gen starts (JSON); act4_data's")
    p.add_argument("--judge", default=str(ROOT / "data" / "judge" / "j1g" / "judge.pt"))
    p.add_argument("--act4-judge", default="")
    p.add_argument("--judge-device", default="cpu")
    p.add_argument("--bot", default="tm", choices=("mcts1000", "tm", "tm_fast", "tm_ufast"))
    p.add_argument("--tm-name", default="tm")
    p.add_argument("--act1-policy", default="", help="\"b1=...;w2=...\" (iteration 0) or \"b1=...;w2=...;v1=...\"")
    p.add_argument("--act2-policy", default="")
    p.add_argument("--act3-policy", default="")
    p.add_argument("--value-policy", default="")
    p.add_argument("--price-weights", default="", help="the bot's fight prices (potlogit34f,ib since 2026-12-04 12:50)")
    p.set_defaults(func=cmd_play)
    r = sub.add_parser("report")
    r.add_argument("--name", required=True)
    r.set_defaults(func=cmd_report)
    s = sub.add_parser("a2starts")
    s.add_argument("--name", required=True, help="act1_play runs, comma-separated")
    s.add_argument("--out", required=True, help="-> data/act2/<out>/states.jsonl")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_a2starts)
    w = sub.add_parser("w2check")
    w.add_argument("--name", required=True, help="act1_play runs, comma-separated (their main lines)")
    w.add_argument("--w2", default="w2a1,w2a2,w2a3,w2a4", help="W_2's networks (data/act3/models)")
    w.set_defaults(func=cmd_w2check)
    a = ap.parse_args(argv)
    if a.cmd == "play" and a.start != "human" and not a.seeds:
        raise SystemExit(f"--start {a.start} needs --seeds lo-hi")
    a.func(a)


if __name__ == "__main__":
    main()
