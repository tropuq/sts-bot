"""Learning from the end, act 1's last campfire: B_1's data (a rough working act 1 network, the user's decisions of
2026-12-02 16:50 and 16:56: B_1 first, then V_1 from its weights, no games of the old network; PLAN.md 2.2).

Each start is people's state at act 1's last campfire (--states: scripts/human_act3.py sample --point rest1,
data/act1/<name>) put on a frame: a generator game at that campfire (boundary "act1-boss", the frame's seed from the
start, a retry adds 10 000 000), whose deck, relics, HP, max HP and gold become the start's (human_act4.transplant; the
frame's potions stay), whose act 1 boss becomes the run's, whose ruby and sapphire keys become the run's and whose
emerald key stays the frame's. The person's own choice and results go under "human".

Variants: the start and --kind-twins twins with one change each (stsbot.strategy.variants). For each variant every
option of the campfire is taken on an honest copy (scripts/act3_rest.py's options: rest, recall, lift, toke, dig; smith
and toke once per card, or --smiths cards drawn at random) and the rest of the game is played --playouts times, on
seeds shared by all options of the start, as one game: act 1's boss and every later fight by --bot (full tm), the
choices after act 1's boss by W_2 (--act1-policy, stsbot.strategy.act1_policy), acts 2 to 4 by the base's policies. The
target is the real result at the game's end (a death anywhere: 0).

    python scripts/act1_rest.py play --name r1a --states r1a --cores 12 --smiths 3 --act1-policy "w2=w2a1,w2a2,w2a3,w2a4" --act2-policy ... --act3-policy ... --value-policy ... --act4-judge data/judge/j4d/judge.pt
    python scripts/act1_rest.py report --name r1a
    python -u scripts/act3_value.py train --data ../act1/r1a --name b1a1 --init b2p1 --device cuda    (B_1)

Output: data/act1/<name>/parts/<piece>.jsonl, a line per (variant, option) in the form of scripts/act3_rest.py's, so
that act3_value.py train and eval read it: seed, v, kind (human, twin), ops, made, option [kind, card], state (after
the option: the boss fight's start, act judge point "boss"), playouts ([reached act 2, act 2's start state or None,
boss fights [kind, won, HP lost], [beat the Heart]]; a game that failed is left out), and per playout outs ([reached
act 2, act 3, act 3's last campfire, act 4, beat the Heart]), a3 and a4 (the states at act 3's and act 4's start) and
p4 (act 4's value policy points: its shop, elite and Heart); then seconds, policies, human.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import act2_play as A2  # noqa: E402
import act3_play as A3  # noqa: E402
import act4_data as D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "act1"
PLAY_ALL = "1-hallway,1-elite,1-boss,1-event," + A2.PLAY_ALL  # every fight from act 1 on, by --bot


def setup(judge_path, bot, act4_judge, judge_device, tm_name, value_policy, act3_policy, act2_policy, act1_policy,
          price_weights=""):
    from stsbot.strategy import act1_policy as P1
    from stsbot.strategy import act2_policy as P2
    from stsbot.strategy import act3_policy as P3
    ctx = D.setup(judge_path, False, bot, act4_judge, judge_device, "", value_policy, 0.0, tm_name, play=PLAY_ALL,
                  price_weights=price_weights)
    ctx["act3_policy"] = P3.Act3Policy(P3.load_nets(act3_policy, judge_device), judge_device, 0.0)
    ctx["act2_policy"] = P2.Act2Policy(P2.load_nets(act2_policy, judge_device), judge_device, 0.0)
    ctx["act1_policy"] = P1.Act1Policy(P1.load_nets(act1_policy, judge_device), judge_device, 0.0)
    ctx.update(act3_spec=act3_policy, act2_spec=act2_policy, act1_spec=act1_policy)
    return ctx


def clone_worker(shared: dict) -> dict:
    from stsbot import spread
    ctx = A2.clone_worker(shared)
    ctx["act1_policy"] = spread.twin(shared["act1_policy"])
    return ctx


def chain(ctx):
    from stsbot.strategy import act3_policy as P3
    for k in ("act1_policy", "act2_policy", "act3_policy"):
        ctx[k].reset()
    return P3.Chain(ctx["act1_policy"], ctx["act2_policy"], ctx["act3_policy"], ctx["value_policy"])


def rest_of_run(ctx, gc, seed: int, tag: str, gust: dict) -> dict | None:
    """The rest of the run from gc (a live copy) as one game with the four policies and every fight by the bot; None
    when it failed."""
    from stsbot.strategy import boundary as B
    from stsbot.train.game_common import fight_kinds
    slot, states = ctx["slot"], {}
    slot.cfg.gust, slot.cfg.win_play = gust, fight_kinds(PLAY_ALL)
    slot.fight_judge, slot.value_policy = ctx["gen_judge"], chain(ctx)
    t = time.time()
    r = D.play_games(slot, ctx, [(seed, gc)], tag, on_boundary=lambda b, g: states.setdefault(b, B.state(g, b)))[0]
    if r is None or r.error:
        return None
    won = int(bool(r.won))
    a4 = int("act4" in states or won)
    camp = int("act3-boss" in states or a4)
    a3 = int("act3" in states or camp)
    return {"out": [int("act2" in states or a3), a3, camp, a4, won], "a2": states.get("act2"), "a3": states.get("act3"),
            "a4": states.get("act4"), "p4": {k: p for k, p in (r.points or {}).items() if k not in ("act1", "act2", "act3")},
            "bosses": [[str(f[0]), int(bool(f[1])), int(f[2])] for f in r.fights if str(f[0]).endswith("-boss")],
            "miss": r.decisions.get("value_miss", 0), "s": round(time.time() - t, 1)}


def _frame(slot, ctx, seed0: int, tries: int = 12):
    """A generator game at act 1's last campfire (seed: seed0, a retry adds 10 000 000), or None."""
    for t in range(tries):
        fseed = seed0 + t * 10_000_000
        res = D.play_games(slot, ctx, [(fseed, None)], f"a1f:{fseed}", stop_at={"act1-boss"})[0]
        if res is not None and not res.error and res.stopped == "act1-boss" and res.stop_gc is not None:
            return res.stop_gc
    return None


def start_of(ctx, rec: dict, gust: dict):
    """The live game at the start's campfire, or None."""
    import slaythespire as sts

    import human_act4 as HA
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    slot.fight_judge, slot.value_policy = ctx["gen_judge"], None
    slot.cfg.gust, slot.cfg.win_play = gust, ()
    frame = _frame(slot, ctx, rec["frame_seed"])
    if frame is None:
        return None
    seed = rec["frame_seed"]
    base = sts.bot.resampled_copy(frame, mix(mix(seed, 0xB16), 0))
    has_pots = rec.get("potions") is not None
    HA.transplant(base, rec, random.Random(mix(seed, 0xC1)), keep_potions=not has_pots)
    HA.own_potions(base, rec)
    keys = rec.get("keys_run") or {}
    base.red_key, base.blue_key = bool(keys.get("red")), bool(keys.get("blue"))
    base.boss = getattr(sts.MonsterEncounter, rec["boss"])
    return base


def work(ctx, item):
    import slaythespire as sts

    import act3_rest as R3
    import human_act4 as HA
    from stsbot import spread
    from stsbot.strategy import boundary as B
    from stsbot.strategy import variants as V
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    saved = (slot.fight_judge, slot.cfg.gust, slot.cfg.win_play, slot.value_policy)
    lines = []
    guard = spread.digest({k: x for k, x in item.items() if k != "parts"}, ctx["act1_spec"], ctx["act2_spec"],
                          ctx["act3_spec"], ctx["value_spec"], ctx.get("bot"), ctx.get("tm_name"))
    try:
        todo = []
        for rec in item["records"]:
            if len(rec["relics"]) > HA.MAX_PLAY_RELICS:
                continue
            base = start_of(ctx, rec, item["gust"])
            if base is None or base.screen_state != sts.ScreenState.REST_ROOM:
                continue
            seed = rec["frame_seed"]
            human = {k: rec.get(k) for k in ("id", "split", "cat", "asc", "choice", "won_boss", "reached_act4",
                                             "won_heart", "keys_run", "boss")}
            rng = random.Random(mix(seed, 0xB1))
            for v, (kind, ops) in enumerate(A3.variants(B.state(base, "act1-boss"), rng, item)):
                vgc = sts.bot.resampled_copy(base, mix(mix(seed, 0xB11), 0))
                made = V.apply(vgc, ops)
                if vgc.screen_state != sts.ScreenState.REST_ROOM:
                    continue
                for i, (name, card, acts) in enumerate(R3.options(vgc, mix(seed, 0xB12), item["smiths"],
                                                                  random.Random(mix(seed, 0xB19)))):
                    after = sts.bot.resampled_copy(vgc, mix(seed, 0xB13))
                    for a in acts:
                        a.execute(after)
                    state = B.state(after, "act1-boss")
                    state["point"] = "boss"
                    seeds = [mix(mix(seed, 0xB14), k) for k in range(item["playouts"])]
                    todo.append((seed, v, kind, ops, made, vgc, i, name, card, acts, state, human, seeds))

        def game(c, x, k):
            s = x[12][k]
            g = sts.bot.resampled_copy(x[5], s)
            for a in x[9]:
                a.execute(g)
            return rest_of_run(c, g, s, f"a1c:{x[0]}:{x[1]}:{x[6]}:{k}", item["gust"])

        with spread.Team(ctx, clone_worker, key=item["key"], guard=guard) as team:
            tasks = [[team.submit(f"{x[0]}:{x[1]}:{x[6]}:{k}|{spread.digest(x[10], x[12][k])}",
                                  lambda c, x=x, k=k: game(c, x, k), cache=True) for k in range(item["playouts"])] for x in todo]
            for x, ts in zip(todo, tasks):
                res = [team.get(t, ctx) for t in ts]
                res = [r for r in res if r is not None]
                lines.append({"seed": x[0], "v": x[1], "kind": "human" if x[1] == 0 else x[2],
                              "ops": [list(o) for o in x[3]], "made": x[4], "option": [x[7], x[8]], "state": x[10],
                              "playouts": [[r["out"][0], r["a2"], r["bosses"]] + ([[r["out"][4]]] if r["out"][0] else [])
                                           for r in res],
                              "outs": [r["out"] for r in res], "a3": [r["a3"] for r in res], "a4": [r["a4"] for r in res],
                              "p4": [r["p4"] for r in res], "miss": sum(r["miss"] for r in res), "lost": len(ts) - len(res),
                              "seconds": round(sum(t.seconds for t in ts), 1), "policy": ctx["act1_spec"],
                              "act2_policy": ctx["act2_spec"], "act3_policy": ctx["act3_spec"],
                              "act4_policy": ctx["value_spec"], "human": x[11]})
    finally:
        slot.fight_judge, slot.cfg.gust, slot.cfg.win_play, slot.value_policy = saved
    D._write(Path(item["parts"]) / f"{item['key']}.jsonl", lines)
    outs = [o for x in lines for o in x["outs"]]
    return {"starts": len({x["seed"] for x in lines}), "options": len(lines), "playouts": len(outs),
            "reached": [sum(o[j] for o in outs) for j in range(5)], "miss": sum(x["miss"] for x in lines),
            "errors": sum(x["lost"] for x in lines), "seconds": sum(x["seconds"] for x in lines)}


def cmd_play(a):
    from stsbot import elastic
    from stsbot.strategy import variants as V
    out = OUT / a.name
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    if not (a.value_policy and a.act3_policy and a.act2_policy and a.act1_policy):
        raise SystemExit("--act1-policy, --act2-policy, --act3-policy and --value-policy are needed (decisions by learnt "
                         "values, never by rules)")
    gust = json.loads(a.gust) if a.gust else D.GEN_GUST
    kind_twins = {} if a.kind_twins == "none" else {k: int(n) for k, n in (x.split("=") for x in a.kind_twins.split(",") if x)}
    unknown = set(kind_twins) - set(V.TWIN_KINDS)
    if unknown:
        raise SystemExit(f"--kind-twins: unknown kinds {sorted(unknown)}")
    common = {"parts": str(parts), "gust": gust, "smiths": a.smiths, "playouts": a.playouts, "kind_twins": kind_twins,
              "twin_pick": a.twin_pick, "hp_range": [float(x) for x in a.hp_range.split("-")]}
    recs = [json.loads(x) for x in open(OUT / a.states / "states.jsonl", encoding="utf-8") if x.strip()]
    recs = recs[:a.limit] if a.limit else recs
    lo, hi = (int(x) for x in a.range.split("-")) if a.range else (0, len(recs))
    items = [{"key": f"h{i:05d}", "records": recs[i:i + 1], **common} for i in range(lo, min(hi, len(recs)))]
    (out / "config.json").write_text(json.dumps({**{k: v for k, v in vars(a).items() if k != "func"}, "gust": gust},
                                                indent=1), encoding="utf-8")

    def summary(res):
        res = list(res.values()) if isinstance(res, dict) else list(res)
        n = sum(r["playouts"] for r in res)
        got = [sum(r["reached"][j] for r in res) for j in range(5)]
        return (f"{sum(r['starts'] for r in res)} starts, {sum(r['options'] for r in res)} options, {n} playouts: {got[0]} "
                f"beat act 1's boss, {got[1]} reached act 3, {got[3]} act 4, {got[4]} Hearts beaten; "
                f"{sum(r['miss'] for r in res)} decisions missed, {sum(r['errors'] for r in res)} errors, "
                f"{sum(r['seconds'] for r in res) / max(n, 1):.1f} s a playout")

    elastic.run(out / "games", items, work, setup=setup,
                setup_args=(a.judge, a.bot, a.act4_judge, a.judge_device, a.tm_name, a.value_policy, a.act3_policy,
                            a.act2_policy, a.act1_policy, a.price_weights),
                cores=a.cores, summary=summary, log_every=120, name=f"{a.name} act 1 campfire")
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
    outs = np.array([o for x in rows for o in x["outs"]], float)
    if not len(outs):
        raise SystemExit("no playouts")
    head = ("act 1's boss", "act 3", "act 3's campfire", "act 4", "Heart")
    print(f"{a.name}: {len({x['seed'] for x in rows})} starts, {len(rows)} options, {len(outs)} playouts; "
          + ", ".join(f"{h} {m:.3f}" for h, m in zip(head, outs.mean(0)))
          + f"; missed {sum(x['miss'] for x in rows)}, lost {sum(x['lost'] for x in rows)}; "
          f"{sum(x['seconds'] for x in rows) / len(outs):.1f} s a playout")

    def table(title, key):
        print(title)
        groups = {}
        for x in rows:
            groups.setdefault(key(x), []).extend(x["outs"])
        for k in sorted(groups, key=str):
            o = np.array(groups[k], float).mean(0)
            print(f"  {str(k):16s} {len(groups[k]):6d}: " + ", ".join(f"{h} {m:.3f}" for h, m in zip(head, o)))

    table("by option", lambda x: x["option"][0])
    table("by boss", lambda x: x["state"]["boss"])
    table("by HP before the fight", lambda x: f"{min(4, int(5 * x['state']['hp'] / max(1, x['state']['max_hp']))) * 20}%+")
    table("by where the person's run ended", lambda x: x["human"]["cat"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--name", required=True)
    p.add_argument("--states", required=True, help="data/act1/<name>/states.jsonl (human_act3.py sample --point rest1)")
    p.add_argument("--limit", type=int, default=0, help="only the first N starts")
    p.add_argument("--range", default="", help="only starts lo..hi-1, with the same piece keys as a full run")
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--smiths", type=int, default=3, help="smith (and toke) options a variant, drawn at random (0: every card)")
    p.add_argument("--playouts", type=int, default=1)
    p.add_argument("--kind-twins", default="none", help="twins with one change of a kind: kind=n,...")
    p.add_argument("--twin-pick", type=int, default=0, help="only this many of --kind-twins' kinds per start (0: all)")
    p.add_argument("--hp-range", default="0.3-1", help="the HP twins' share of max HP")
    p.add_argument("--gust", default="", help="the generator's taste ranges for the frames (JSON); default act4_data's")
    p.add_argument("--judge", default=str(ROOT / "data" / "judge" / "j1g" / "judge.pt"))
    p.add_argument("--act4-judge", default="")
    p.add_argument("--judge-device", default="cpu")
    p.add_argument("--bot", default="tm", choices=("mcts1000", "tm", "tm_fast", "tm_ufast"))
    p.add_argument("--tm-name", default="tm")
    p.add_argument("--act1-policy", default="", help="\"w2=..\" (stsbot.strategy.act1_policy)")
    p.add_argument("--act2-policy", default="")
    p.add_argument("--act3-policy", default="")
    p.add_argument("--value-policy", default="")
    p.add_argument("--price-weights", default="", help="the bot's fight prices in every fight (real_builder --price-weights, "
                   "e.g. potlogit34f,ib: the present bot since 2026-12-04 12:50)")
    p.set_defaults(func=cmd_play)
    r = sub.add_parser("report")
    r.add_argument("--name", required=True)
    r.set_defaults(func=cmd_report)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
