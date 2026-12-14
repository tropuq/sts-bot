"""Learning from the end, act 3's last campfire (the user's task of 2026-11-17 00:51: "akt 3 ognisko" at very high
accuracy, once act 4 passes its gate; PLAN.md 14.2, "Nauka sieci strategicznej od końca", part 11).

Each game of --seeds is the wide generator's (stsbot.strategy.gust with --gust's ranges, every fight drawn as won by the
fight judge), played to the rest site in act 3's last row before the boss (stsbot.strategy.boundary "act3-boss"). Its
state there gives variants: the state itself ("base") and --twins twins (stsbot.strategy.variants: one to four random
changes a run could make). For each variant every option of the campfire is taken on an honest copy: rest, and recall,
lift, toke and dig when the game offers them; smith (and toke) once per card, or --smiths cards drawn at random when
there are more. From each option the game goes on --playouts times, on playout seeds shared by all options of the
variant (so differences between options are paired): act 3's bosses fought for real by --bot (tm by default since 2026-11-29:
the user's decision of 2026-11-29 00:06, full tm in all the learning data; before, tm_ufast), the rewards after them by the generator's taste, up
to act 4's start (boundary "act4"). Its state there is saved, so that any W_4 network gives the option's value later
(the mean over playouts of W_4 at act 4's start, 0 for a death), as each better W_4 comes. With --act4 play (the
default; the user's decision of 2026-11-17 17:55, PLAN.md 14.2, part 11, "Wynik pilota cp1t") act 4 is then played for
real from each reached start, like act 4's data (scripts/human_act4.py): its elite and Heart by --bot, its decisions by
the learnt value policy (--value-policy, required, at --value-tau), on act 4 seeds shared by the variant's options. The
option's value is then the share of playouts that beat the Heart, free of W_4's errors: W_4 misjudges small changes
(the pilot cp1t: it sees differences between single upgrades of about 2.4 points that do not hold), and the campfire
picks the best of such options. --act4 stop keeps the old stop at act 4's start.

    python scripts/act3_rest.py play --name r3a --seeds 9000001-9002000 --cores 12 --per-piece 2 --twins 1 --smiths 4 --playouts 1 --value-policy "shop=vs2a,vs2b;elite=ve2a,ve2b;heart=vh2a,vh2b"
    python scripts/act3_rest.py play --name h73a --states h73a --cores 12 --per-piece 1 --twins 1 --smiths 4 --playouts 1 --value-policy "shop=vs2a,vs2b;elite=ve2a,ve2b;heart=vh2a,vh2b"

--states takes people's starts at that campfire instead (scripts/human_act3.py sample): each is put on a frame, a
generator game at the same campfire with the same act 3 boss (seed: the start's frame seed, a retry adds 10 000 000),
whose deck, relics, HP, max HP and gold become the start's (human_act4.transplant; the frame's potions stay, the run
files keep none) and which gets all three keys, so that every option can reach act 4; the person's own choice and
results go under "human".

Output: data/act3/<name>/parts/<piece>.jsonl, a line per (variant, option): seed, v, kind (base, twin), ops (the
variant's changes), option ([kind, card]: kind rest, smith, recall, lift, toke, dig; card [name, upgrades] for smith
and toke), state (after the option: the boss's start, act judge point "boss"), playouts ([reached act 4, act 4's
state or None, [[boss, won, HP lost], ...]], and with act 4 played a fourth element: [beat the Heart, elite, Heart] as
act4_data.act4_fights gives them, or None when act 4 was not reached or failed), w4c (the computed W_4 of each reached
act 4 start, a quick look), seconds, act4 (play or stop) and, with act 4 played, trace (each playout's value policy
points, None where act 4 was not played), policy and value_miss.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import act4_data as D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "act3"
PLAY3 = "3-boss"
OPTION_NAMES = ("rest", "smith", "recall", "lift", "toke", "dig", "skip")


def setup(judge_path, log_fights, bot, act4_judge, judge_device, tm_name, value_policy="", value_tau=0.0, act4="stop",
          cost_fights="", danger_fights="", price_weights=""):
    """act4_data's worker setup with act 3's bosses as the fights the bot plays; with act 4 played (act4 "play") also act
    4's elite and Heart, and act 4's decisions by the learnt value policy."""
    if act4 == "play":
        return D.setup(judge_path, log_fights, bot, act4_judge, judge_device, "", value_policy, value_tau, tm_name,
                       play=f"{PLAY3},{D.PLAY}", cost_fights=cost_fights, danger_fights=danger_fights,
                       price_weights=price_weights)
    return D.setup(judge_path, log_fights, bot, act4_judge, judge_device, "", "", 0.3, tm_name, play=PLAY3,
                   cost_fights=cost_fights, danger_fights=danger_fights, price_weights=price_weights)


def options(gc, seed: int, smiths: int, rng: random.Random) -> list:
    """The campfire's options at a rest site: [(name, card or None, [actions])], each action list to run on an honest
    copy; smith and toke once per card (--smiths of them drawn at random when there are more)."""
    import slaythespire as sts
    out = []
    c0 = sts.bot.resampled_copy(gc, seed)
    for a in sts.GameAction.getAllActionsInState(c0):
        name = OPTION_NAMES[a.idx1] if 0 <= a.idx1 < len(OPTION_NAMES) else str(a.idx1)
        c = sts.bot.resampled_copy(gc, seed)
        a.execute(c)
        if c.screen_state == sts.ScreenState.CARD_SELECT:
            picks = list(sts.GameAction.getAllActionsInState(c))
            if smiths and len(picks) > smiths:
                picks = rng.sample(picks, smiths)
            for p in picks:
                out.append((name, changed_card(c, p, seed), [a, p]))
        else:
            out.append((name, None, [a]))
    return out


def changed_card(c, pick, seed: int):
    """The card a card select's pick changes ([name, upgrades] before the change), read from the deck before and after
    the pick on an honest copy: the select screen's index counts only the cards it shows (before 2026-11-18 20:30 the
    labels took it for a place in the deck, so smith labels of older data are wrong; their states are right)."""
    import slaythespire as sts
    from collections import Counter
    before = Counter((x.id.name, int(x.upgrade_count)) for x in c.deck)
    d = sts.bot.resampled_copy(c, seed)
    pick.execute(d)
    after = Counter((x.id.name, int(x.upgrade_count)) for x in d.deck)
    lost = before - after
    if lost:
        n, u = next(iter(lost))
        return [n, u]
    return None


def boss_fights(res) -> list:
    """[boss, won, HP lost] of the act 3 boss fights a playout played."""
    out = []
    for f in res.fights:
        kind, won, lost = f[0], f[1], f[2]
        if kind == "3-boss":
            out.append([str(kind), int(bool(won)), int(lost)])
    return out


def _act4(ctx, slot, seed: int, v: int, name: str, stops: list, shared_v: bool = False) -> dict:
    """Act 4 played for real from each reached act 4 start (k: the playout's number, its game there), as act 4's data
    plays it (scripts/human_act4.py): the elite and the Heart by the bot, the decisions by the learnt value policy, on an
    honest copy whose seed depends on the variant and the playout's number only (or playout number alone when shared_v),
    so that the options' (and paired kind-twins') act 4 playouts are paired too.
    {k: ([beat the Heart, elite, Heart], the value policy's points, its misses)}."""
    import slaythespire as sts

    from stsbot.strategy.options import mix
    from stsbot.train.game_common import fight_kinds
    judge = ctx["act4_judge"]
    saved = (slot.fight_judge, slot.cfg.gust, slot.cfg.win_play, slot.value_policy)
    slot.fight_judge, slot.cfg.gust, slot.cfg.win_play = judge, D.ACT4_TASTE, fight_kinds(D.PLAY)
    slot.value_policy = ctx["value_policy"]
    out = {}
    sv = 0 if shared_v else v
    try:
        starts = [(mix(seed, 0xA37), sts.bot.resampled_copy(gc, mix(mix(seed, 0xA38), sv * 1000 + k))) for k, gc in stops]
        for (k, _), r in zip(stops, D.play_games(slot, ctx, starts, f"a3q:{seed}:{v}:{name}")):
            if r is None or r.error:
                continue
            elite, heart = D.act4_fights(r, judge)
            out[k] = ([1 if r.won else 0, elite, heart], r.points, r.decisions.get("value_miss", 0))
    finally:
        slot.fight_judge, slot.cfg.gust, slot.cfg.win_play, slot.value_policy = saved
    return out


def _campfire(ctx, slot, item, seed, base, lines, human=None):
    """Every option of the campfire of each variant of a state at act 3's last campfire (base: the live game there),
    with --playouts playouts each on seeds shared by the variant's options, as lines of the output."""
    import slaythespire as sts

    from stsbot.strategy import boss_step
    from stsbot.strategy import boundary as B
    from stsbot.strategy import variants as V
    from stsbot.strategy.options import mix
    from stsbot.train.game_common import fight_kinds
    judge = ctx.get("act4_judge") or ctx.get("gen_judge") or slot.fight_judge
    rng = random.Random(mix(seed, 0xA3))
    s0 = B.state(base, "act3-boss")
    specs = [("base", [])] + [("twin", V.twin(s0, rng, rng.randint(1, 4))) for _ in range(item["twins"])]
    kind_twins = item.get("kind_twins") or {}
    for kkind, n in kind_twins.items():
        seen = []
        for _ in range(n):
            ops = []
            for _ in range(10):
                ops = V.twin(s0, rng, 1, {kkind: 1.0})
                if ops not in seen:
                    break
            if ops and ops not in seen:
                seen.append(ops)
                specs.append(("twin", ops))
    shared_v = bool(kind_twins)
    slot.cfg.win_play = fight_kinds(PLAY3)  # act 3's bosses fought for real, every other fight drawn as won
    if slot.price_weights and ctx.get("value_policy") is not None:
        slot.value_policy = ctx["value_policy"]  # CRt at act 3's second boss uses act 4's ValuePolicy (shop)
    for v, (kind, ops) in enumerate(specs):
        sv = 0 if shared_v else v
        vgc = sts.bot.resampled_copy(base, mix(mix(seed, 0xA31), sv))
        made = V.apply(vgc, ops)
        if vgc.screen_state != sts.ScreenState.REST_ROOM:
            continue  # a change that left the rest site (none should)
        opt_rng = random.Random(mix(mix(seed, 0xA39), sv)) if shared_v else rng
        opts = options(vgc, mix(mix(seed, 0xA32), sv), item["smiths"], opt_rng)
        for name, card, acts in opts:
            t = time.time()
            after = sts.bot.resampled_copy(vgc, mix(mix(seed, 0xA33), sv))
            for a in acts:
                a.execute(after)
            state = B.state(after, "act3-boss")
            state["point"] = "boss"
            playouts, w4c = [], []
            # the same playout seeds for every option of a variant (and across kind-twins): differences are paired
            starts = []
            for k in range(item["playouts"]):
                c = sts.bot.resampled_copy(vgc, mix(mix(seed, 0xA34), sv * 1000 + k))
                for a in acts:
                    a.execute(c)
                starts.append((mix(seed, 0xA35), c))
            play4 = item.get("act4", "stop") == "play"
            stops, at = [], {}  # (playout number, game at act 4's start); playout number -> its entry
            for k, r in enumerate(D.play_games(slot, ctx, starts, f"a3p:{seed}:{v}:{name}", stop_at={"act4"})):
                if r is None or r.error:
                    continue
                reached = r.stopped == "act4" and r.stop_gc is not None
                s4 = B.state(r.stop_gc, "act4") if reached else None
                playouts.append([int(reached), s4, boss_fights(r)])
                if reached:
                    w4c.append(round(float(boss_step.values_w4(judge, [s4])[0]), 7))
                    if play4:
                        stops.append((k, r.stop_gc))
                        at[k] = len(playouts) - 1
            extra = {"act4": "play" if play4 else "stop"}
            if play4:
                trace, misses = [None] * len(playouts), 0
                for k, (res4, points, miss) in (_act4(ctx, slot, seed, v, name, stops, shared_v=shared_v) if stops else {}).items():
                    playouts[at[k]].append(res4)
                    trace[at[k]] = points
                    misses += miss
                for p in playouts:
                    if len(p) < 4:
                        p.append(None)  # act 4 not reached, or its playout failed
                extra.update(trace=trace, policy=ctx["value_spec"], value_miss=misses)
            lines.append({"seed": seed, "v": v, "kind": kind if human is None or v else "human",
                          "ops": [list(o) for o in ops], "made": made, "option": [name, card], "state": state,
                          "playouts": playouts, "w4c": w4c, "seconds": round(time.time() - t, 1), **extra,
                          **({"human": human} if human is not None else {})})


def _frame(slot, ctx, rec: dict, tries: int = 12):
    """A generator game at act 3's last campfire whose act 3 boss is the start's (seed: the start's frame seed, a
    retry adds 10 000 000), or None."""
    for t in range(tries):
        fseed = rec["frame_seed"] + t * 10_000_000
        res = D.play_games(slot, ctx, [(fseed, None)], f"a3f:{fseed}", stop_at={"act3-boss"})[0]
        if (res is not None and not res.error and res.stopped == "act3-boss" and res.stop_gc is not None
                and res.stop_gc.boss.name == rec["boss"]):
            return res.stop_gc
    return None


def work(ctx, item):
    import slaythespire as sts

    import human_act4 as HA
    from stsbot.strategy.options import mix
    slot = ctx["slot"]
    gen_judge = ctx.get("gen_judge") or slot.fight_judge
    slot.value_policy = None  # acts 1-3 never see act 4's value policy (_act4 sets it for act 4 only)
    lines = []
    try:
        for seed in item.get("seeds", []):  # the generator's games
            slot.fight_judge = gen_judge
            slot.cfg.gust, slot.cfg.win_play = item["gust"], ()
            res = D.play_games(slot, ctx, [(seed, None)], f"a3g:{seed}", stop_at={"act3-boss"})[0]
            if res is None or res.error or res.stopped != "act3-boss" or res.stop_gc is None:
                continue
            base = res.stop_gc
            if not (base.green_key and base.blue_key):
                continue  # no act 4 whatever the campfire: every option is worth 0 (the ruby key's recall stays an option)
            _campfire(ctx, slot, item, seed, base, lines)
        for rec in item.get("records", []):  # people's starts (scripts/human_act3.py)
            if len(rec["relics"]) > HA.MAX_PLAY_RELICS:
                continue
            slot.fight_judge = gen_judge
            slot.cfg.gust, slot.cfg.win_play = item["gust"], ()
            frame = _frame(slot, ctx, rec)
            if frame is None:
                continue
            seed = rec["frame_seed"]
            base = sts.bot.resampled_copy(frame, mix(mix(seed, 0xA36), 0))
            has_pots = rec.get("potions") is not None
            HA.transplant(base, rec, random.Random(mix(seed, 0xC3)), keep_potions=not has_pots)
            if has_pots:
                HA.own_potions(base, rec)
            base.green_key, base.blue_key, base.red_key = True, True, True  # every option can reach act 4
            human = {k: rec.get(k) for k in ("id", "split", "cat", "asc", "choice", "won_boss", "reached_act4",
                                             "won_heart", "keys_run", "boss")}
            _campfire(ctx, slot, item, seed, base, lines, human)
    finally:
        slot.fight_judge, slot.value_policy = gen_judge, None
    D._write(Path(item["parts"]) / f"{item['key']}.jsonl", lines)
    reached = [p[0] for x in lines for p in x["playouts"]]
    act4 = [p[3] for x in lines for p in x["playouts"] if len(p) > 3 and p[3] is not None]
    return {"games": len({x["seed"] for x in lines}), "options": len(lines), "playouts": len(reached),
            "reached": sum(reached), "w4c": round(sum(sum(x["w4c"]) for x in lines), 3),
            "act4_played": len(act4), "hearts": sum(r[0] for r in act4)}


def cmd_play(a):
    from stsbot import elastic
    out = OUT / a.name
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    gust = json.loads(a.gust) if a.gust else D.GEN_GUST
    if a.plan > 0:
        gust = {**gust, "plan": [a.plan - 0.5, a.plan + 0.5]}
    if a.act4 == "play" and not a.value_policy:
        raise SystemExit("--act4 play needs --value-policy (act 4's decisions by learnt values, never by rules)")
    kind_twins = {}
    if a.kind_twins and a.kind_twins != "none":
        kind_twins = {k: int(n) for k, n in (x.split("=") for x in a.kind_twins.split(",") if x)}
        VV = __import__("stsbot.strategy.variants", fromlist=["TWIN_KINDS"])
        unknown = set(kind_twins) - set(VV.TWIN_KINDS) - set(VV.POTION_TWINS)
        if unknown:
            raise SystemExit(f"--kind-twins: unknown kinds {sorted(unknown)}")
    common = {"parts": str(parts), "gust": gust, "twins": a.twins, "kind_twins": kind_twins,
              "smiths": a.smiths, "playouts": a.playouts, "act4": a.act4}
    if a.states:  # people's starts at act 3's last campfire (scripts/human_act3.py sample)
        from stsbot import bad_data
        bad_data.refuse(OUT / a.states, states=True)
        recs = [json.loads(x) for x in open(OUT / a.states / "states.jsonl", encoding="utf-8") if x.strip()]
        recs = recs[:a.limit] if a.limit else recs
        lo, hi = (int(x) for x in a.range.split("-")) if a.range else (0, len(recs))
        hi = min(hi, len(recs))
        # piece keys are the starts' places in the file, so parts of one sample played on several machines (--range)
        # merge without clashes
        items = [{"key": f"h{i:05d}", "records": recs[i:min(i + a.per_piece, hi)], **common}
                 for i in range(lo, hi, a.per_piece)]
    else:
        lo, hi = (int(x) for x in a.seeds.split("-"))
        seeds = list(range(lo, hi + 1))
        items = [{"key": f"s{seeds[i]}", "seeds": seeds[i:i + a.per_piece], **common}
                 for i in range(0, len(seeds), a.per_piece)]
    (out / "config.json").write_text(json.dumps({**{k: v for k, v in vars(a).items() if k != "func"}, "gust": gust},
                                                indent=1), encoding="utf-8")

    def summary(res):
        res = list(res.values()) if isinstance(res, dict) else list(res)
        n = sum(r["playouts"] for r in res)
        played = sum(r.get("act4_played", 0) for r in res)
        return (f"{sum(r['games'] for r in res)} games, {sum(r['options'] for r in res)} options, {n} playouts: "
                f"{sum(r['reached'] for r in res)} reached act 4, the computed W_4 there summing to "
                f"{sum(r['w4c'] for r in res):.1f}"
                + (f"; act 4 played {played} times, {sum(r.get('hearts', 0) for r in res)} Hearts beaten" if played else ""))

    elastic.run(out / "games", items, work, setup=setup,
                setup_args=(a.judge, False, a.bot, a.act4_judge, a.judge_device, a.tm_name, a.value_policy,
                            a.value_tau, a.act4, a.cost_fights, a.danger_fights, a.price_weights),
                cores=a.cores, summary=summary, log_every=120, name=f"{a.name} act 3 campfire")
    print(time.strftime("%H:%M"), f"done -> {parts}", flush=True)


def load(names: list) -> list:
    rows = []
    for name in names:
        for p in sorted((OUT / name / "parts").glob("*.jsonl")):
            with open(p, encoding="utf-8") as f:
                rows += [json.loads(x) for x in f if x.strip()]
    return rows


def _values(x: dict) -> tuple:
    """An option line's (W_4 value, real value or None, playouts counted): the mean over playouts of the computed W_4 at
    act 4's start (0 for a death) and, with act 4 played, the share of playouts that beat the Heart, both over the same
    playouts (those whose act 4 failed left out)."""
    it, play = iter(x["w4c"]), x.get("act4") == "play"
    w = r = 0.0
    n = 0
    for p in x["playouts"]:
        w4 = next(it) if p[0] else 0.0
        if play and p[0] and (len(p) < 4 or p[3] is None):
            continue
        w, n = w + w4, n + 1
        if play:
            r += p[3][0] if p[0] else 0
    return (w / n if n else 0.0), ((r / n if n else 0.0) if play else None), n


def cmd_report(a):
    """Per option kind: options, playouts, the share reaching act 4, the computed W_4's mean value and, where act 4 was
    played, the real share that beat the Heart on the same playouts; per variant the spread between the best and the
    worst option (the stakes of the decision), by W_4 and for real."""
    rows = load(a.name.split(","))
    by = {}
    for x in rows:
        v = [p[0] for p in x["playouts"]]
        w, r, n = _values(x)
        by.setdefault(x["option"][0], []).append((np.mean(v) if v else 0.0, w, np.nan if r is None else r, n))
    print(f"{len(rows)} options from {len({x['seed'] for x in rows})} games")
    for k, xs in sorted(by.items()):
        ra, w, r, n = np.array(xs, float).T
        real = f"  real (beat the Heart) {np.nanmean(r):.4f}  W_4 - real {np.nanmean(w - r):+.4f}" if np.isfinite(r).any() else ""
        print(f"  {k:7s} {len(xs):6d} options {int(n.sum()):7d} playouts  reached act 4 {ra.mean():.3f}  value (computed W_4) {w.mean():.4f}{real}")
    spread = {}
    for x in rows:
        if x["playouts"]:
            spread.setdefault((x["seed"], x["v"]), []).append(_values(x)[:2])
    d = [max(w for w, _ in s) - min(w for w, _ in s) for s in spread.values() if len(s) > 1]
    if d:
        print(f"best minus worst option per variant by W_4: mean {np.mean(d):.4f}, median {np.median(d):.4f} ({len(d)} variants)")
    d = [max(r for _, r in s) - min(r for _, r in s) for s in spread.values() if len(s) > 1 and all(r is not None for _, r in s)]
    if d:
        print(f"best minus worst option per variant for real: mean {np.mean(d):.4f}, median {np.median(d):.4f} ({len(d)} variants)")


def _clustered(diffs: list) -> tuple:
    """(mean, standard error, starts) of paired differences [(start, d)], each start's pairs averaged first."""
    by = {}
    for s, d in diffs:
        by.setdefault(s, []).append(d)
    m = np.array([np.mean(v) for v in by.values()], float)
    if len(m) == 0:
        return float("nan"), float("nan"), 0
    return float(m.mean()), (float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else float("nan")), len(m)


def cmd_twins(a):
    """Kind twins at act 3's last campfire (--kind-twins, e.g. p3c's unpotion=1,potion=1) against V_3: for each twin
    and its base on the same option (the same playout seeds), the real difference in beating the Heart and V_3's (the
    mean of --v3's networks at the state after the option, place BOSS1: the value the policy's campfire choice uses).
    Points of the Heart; standard errors by start (each start's pairs averaged first). unpotion is shown as the price
    of keeping the potion (base minus twin), potion as the price of adding one to a free slot (twin minus base)."""
    from stsbot.strategy import v3net as V
    rows = load(a.name.split(","))
    nets = [V.load(ROOT / "data" / "act3" / "models" / n / "net.pt", a.device)[0]
            for n in (f"{a.v3}{i}" for i in range(1, 5))]
    vr = V.Rows(len(rows))
    for i, x in enumerate(rows):
        st = x["state"]
        vr.put(i, st, V.BOSS1, st.get("keys") or {}, {}, True, True, None)
    net = {id(x): float(v) for x, v in zip(rows, V.predict(nets, vr, a.device))}

    def start(x):
        return x["seed"], str((x.get("human") or {}).get("id"))

    base = {(start(x), json.dumps(x["option"])): x for x in rows if x["v"] == 0}
    real_all, net_all = [], []
    groups = {}
    for x in rows:
        _, r, n = _values(x)
        if r is not None and n:
            real_all.append(r)
            net_all.append(net[id(x)])
        if x["v"] == 0 or not x.get("ops") or not x.get("made"):
            continue
        b = base.get((start(x), json.dumps(x["option"])))
        if b is None:
            continue
        _, rb, nb = _values(b)
        if r is None or rb is None or not n or not nb:
            continue
        kind, sub = x["ops"][0][0], x["ops"][0][1]
        sign = -1.0 if kind == "unpotion" else 1.0
        label = "keep" if kind == "unpotion" else "add" if kind == "potion" else kind
        d = (sign * 100 * (r - rb), sign * 100 * (net[id(x)] - net[id(b)]))
        for key in ((label, "all"), (label, str(sub)), (label, f"option {x['option'][0]}")):
            groups.setdefault(key, []).append((start(x), d))
    print(f"{len(rows)} option lines, {len(base)} base options; V_3 {a.v3}1-4 at place BOSS1")
    if real_all:
        print(f"level on every line with a result: V_3 {100 * np.mean(net_all):.2f}, real {100 * np.mean(real_all):.2f} "
              f"points of the Heart ({len(real_all)} lines)")
    print("kind     group                     pairs starts   real (± SE)        V_3     V_3 - real")
    for (label, sub), xs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] != "all", -len(kv[1]))):
        if sub != "all" and len(xs) < a.min_pairs:
            continue
        rm, rse, ns = _clustered([(s, d[0]) for s, d in xs])
        nm, _, _ = _clustered([(s, d[1]) for s, d in xs])
        print(f"{label:8s} {sub:25s} {len(xs):6d} {ns:6d}  {rm:+7.2f} ± {rse:5.2f}  {nm:+7.2f}  {nm - rm:+7.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--name", required=True)
    p.add_argument("--seeds", default="", help="the generator's game seeds, lo-hi (or --states)")
    p.add_argument("--states", default="", help="people's starts: data/act3/<name>/states.jsonl (scripts/human_act3.py)")
    p.add_argument("--limit", type=int, default=0, help="--states: only the first N starts")
    p.add_argument("--range", default="", help="--states: only starts lo..hi-1 (\"lo-hi\"), the same piece keys as a "
                                                 "full run, so a sample split over machines merges")
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--per-piece", type=int, default=2)
    p.add_argument("--twins", type=int, default=1)
    p.add_argument("--kind-twins", default="", help="one-change twins of specific kinds (e.g. unpotion=1,potion=1; shares variant playout seeds)")
    p.add_argument("--smiths", type=int, default=4, help="smith (and toke) options drawn at random a variant; 0: all")
    p.add_argument("--playouts", type=int, default=1)
    p.add_argument("--gust", default="", help="the generator's taste ranges (JSON); default act4_data's")
    p.add_argument("--plan", type=float, default=0.0, help="the generator's deck plan share (act4_data --plan)")
    p.add_argument("--judge", default=str(ROOT / "data" / "judge" / "j1g" / "judge.pt"))
    p.add_argument("--act4-judge", default="", help="the judge of the computed W_4 at act 4's start (a quick look)")
    p.add_argument("--judge-device", default="cpu")
    p.add_argument("--bot", default="tm", choices=("mcts1000", "tm", "tm_fast", "tm_ufast"))
    p.add_argument("--tm-name", default="tm")
    p.add_argument("--cost-fights", default="", help="a strategy name (stsbot.battle.DEEP_NAMES, e.g. tm) for the fights with a thief or Writhing Mass (stsbot.strategy.play.COST_MONSTERS) the bot would play otherwise (\"\": as their kind)")
    p.add_argument("--danger-fights", default="", help="hallway fights that start below an HP share of max HP by a strategy (stsbot.battle.DEEP_NAMES), \"tm@0.5\" in every act or \"tm@2=0.5,3=0.6\" per act (stsbot.strategy.play.danger_fight; \"\": off)")
    p.add_argument("--act4", default="play", choices=("play", "stop"),
                   help="play: act 4 played for real from each reached start (needs --value-policy); stop: the old stop "
                        "at act 4's start, valued by W_4 only")
    p.add_argument("--value-policy", default="",
                   help="act 4's decisions by learnt values (\"shop=..;elite=..;heart=..\", stsbot.strategy.value_policy)")
    p.add_argument("--value-tau", type=float, default=0.0, help="the value policy's temperature (0: the best option)")
    p.add_argument("--price-weights", default="", help="CR1/CRt: real_builder --price-weights (e.g. table:boss3b)")
    p.set_defaults(func=cmd_play)
    r = sub.add_parser("report")
    r.add_argument("--name", required=True)
    r.set_defaults(func=cmd_report)
    t = sub.add_parser("twins", help="kind twins (unpotion, potion) against V_3's price")
    t.add_argument("--name", required=True)
    t.add_argument("--v3", default="v3za", help="V_3's networks: data/act3/models/<name>1-4")
    t.add_argument("--device", default="cpu")
    t.add_argument("--min-pairs", type=int, default=30, help="show a potion kind or option only with this many pairs")
    t.set_defaults(func=cmd_twins)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
