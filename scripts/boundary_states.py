"""Learning from the end's wide generator, pass 0 (PLAN.md 14.2, "Nauka sieci strategicznej od końca", 4.1 and part 11):
full games without networks in the fast game without deaths (fights drawn by the fight judge, every one of them won:
GameConfig.fights "judge_win"; Neow, events and shops by the rules and the engine's heuristic), each with its own taste
(stsbot.strategy.gust: card and relic preferences, appetite for elites, rest sites, shops and the burning elite, the
campfire's HP thresholds, all fixed for the run). At every boundary a game passes (stsbot.strategy.boundary: the start
of acts 2-4, the rest site before the boss of acts 1-3) the game's state; and per game its fights with the judge's
P(win) at each. From them pack makes the act judge's rows with soft labels under this policy: the stretch's chance
(the product of the P(win)s to the next act), the value (P(Heart): the game reaches the Heart, times the product of the
P(win)s from the boundary to the Heart inclusive), the value given the pass, and reaching act 4.

    python -u scripts/boundary_states.py play --name g0 --seeds 1000000-1009999 --cores 12 [--per-piece 50]
    python -u scripts/boundary_states.py pack --name g0 [--sources g0,g0w]
    python -u scripts/boundary_states.py play --name g0c4 --seeds 1000000-1005999 --cores 11 --play 4-elite,4-boss
    python -u scripts/boundary_states.py calib --name g0c4 [--base g0]

play: data/boundary/<name>/parts/<piece>.jsonl, one line per game ({seed, outcome, floor, heart (reached), boundaries:
[{name, floor, state}], fights: [[act, room, floor, P(win)]]}); one elastic piece per --per-piece seeds. pack:
data/boundary/<name>/samples.npz (stsbot.strategy.act_judge's rows: cards, relics, pots, info; y: the stretch's chance,
the value given the pass, the value, act 4; seed, boundary index; next: the row of the game's next boundary, -1 none;
stretch: the product of the P(win)s to it) for scripts/boundary_judges.py.

--play (GameConfig.win_play): these kinds of fight are played for real by the fight bot (MCTS 1000, the bot the fight
judge forecasts), and a lost one ends the game: real playouts in the same games (the same seeds give the same games up
to the first fight played), the calibration of the judge and of the boundary judges on them (learning from the end's
step 3). Such a fight's line is [act, room, floor, the judge's P(win) at its start, won (1/0), the judge's E[share of
max HP kept], the share kept]; labels count it by its result. calib: per kind of fight played, the judge's P(win)
against the wins by bins, the Brier of the judge and of a constant, the HP kept after a win (data/boundary/<name>/
calib.txt); --base: how many boundary states of the base run's games the playouts reach unchanged. --log-fights keeps
each played fight's start with its result as fights.jsonl's lines (real_builder --log-fights' format) in
data/boundary/<name>/fights/<piece>.jsonl: the fight judge's data on decks other than our networks'.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

OUT = ROOT / "data" / "boundary"
RULE_KINDS = ("bandits", "portal", "bloom")  # N5 version 3's rules that need no network (play.py)


def play_setup(judge_path, gust, play="", log_fights=False):
    import torch
    torch.set_num_threads(1)
    from stsbot.train.game_common import fight_kinds
    from stsbot.train.real_builder import game_setup
    ctx = game_setup(None, 1000, RULE_KINDS, fight_judge=judge_path, fight_model="judge")
    slot = ctx["slot"]
    slot.cfg.fights = "judge_win"
    slot.cfg.gust = gust or {}
    slot.cfg.win_play = fight_kinds(play) if play else ()
    slot.log_fights = bool(log_fights)  # each played fight's start for the fight judge's data (fights.jsonl's format)
    ctx["fights0"] = "judge_win"
    return ctx


def fight_lines(res, judge) -> list:
    """A game's fights for its line: [act, room, floor, P(win)] of the ones the judge drew; [act, room, floor, the
    judge's P(win) at its start, won, the judge's E[share kept], the share kept] of the ones played (the judge's rows of
    all fights are res.judge_fights, in order, when the game has a fight judge)."""
    from stsbot.strategy import judge as J
    from stsbot.strategy.judge import kind_room
    judged = getattr(res, "judge_fights", None) or []
    played = [i for i, f in enumerate(res.fights) if f[6] != "judge"]
    pred = {}
    if played and len(judged) == len(res.fights):
        p, kept = J.predict(judge, J.concat([judged[i][2] for i in played]))
        pred = {i: (float(p[k]), float(kept[k])) for k, i in enumerate(played)}
    out = []
    for i, f in enumerate(res.fights):
        k = f[0]
        act, room = (int(k.split("-")[0]), kind_room(k)) if k[0].isdigit() else (0, "hallway")
        if f[6] == "judge":
            out.append([act, room, int(f[5]), round(float(f[7]), 5)])
        else:
            q, kept = pred.get(i, (float("nan"), float("nan")))
            out.append([act, room, int(f[5]), round(q, 5), 1 if f[1] else 0, round(kept, 5),
                        round((f[9] - f[2]) / max(f[10], 1), 4)])
    return out


def play_piece(ctx, item):
    from stsbot.strategy import boundary as B
    from stsbot.strategy.runner import run_games
    slot = ctx["slot"]
    todo = iter(item["seeds"])
    lines, cur, logged = [], {}, []

    def next_game():
        s = next(todo, None)
        if s is None:
            return None
        cur[s] = []

        def on_boundary(name, gc, s=s):
            cur[s].append({"name": name, "floor": int(gc.floor_num), "state": B.state(gc, name)})
        return s, s, f"{item['key']}:{s}", {"seed": s, "source": "boundary_states"}, {"on_boundary": on_boundary}

    def on_done(seed, res):
        if slot.log_fights:
            from stsbot.train.real_builder import fight_log_lines
            logged.extend(fight_log_lines(res, seed, slot.cfg.mcts))
        fights = fight_lines(res, slot.fight_judge)
        heart = any(f[0] == 4 and f[1] == "boss" for f in fights)
        lines.append({"seed": seed, "outcome": res.outcome, "floor": res.floor, "error": res.error, "heart": heart,
                      "gust": res.decisions.get("gust", 0), "boundaries": cur.pop(seed, []), "fights": fights})

    run_games([slot], ctx["strategic"], ctx["battle"], next_game, on_done, cpu_threads=1)
    out = Path(item["parts"]) / f"{item['key']}.jsonl"
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
    tmp.replace(out)
    if item.get("fights"):  # --log-fights: the played fights' starts with their results
        fo = Path(item["fights"]) / f"{item['key']}.jsonl"
        fo.parent.mkdir(parents=True, exist_ok=True)
        tmp = fo.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for x in logged:
                f.write(json.dumps(x) + "\n")
        tmp.replace(fo)
    real = [f for x in lines for f in x["fights"] if len(f) > 4]
    return {"games": len(lines), "errors": sum(1 for x in lines if x["error"]), "hearts": sum(1 for x in lines if x["heart"]),
            "boundaries": sum(len(x["boundaries"]) for x in lines), "played": len(real),
            "played_won": sum(f[4] for f in real), "played_p": round(sum(f[3] for f in real if f[3] == f[3]), 4)}


def cmd_play(a):
    from stsbot import elastic
    out = OUT / a.name
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    items = [{"key": f"s{seeds[i]}", "seeds": seeds[i:i + a.per_piece], "parts": str(parts),
              **({"fights": str(out / "fights")} if a.log_fights else {})} for i in range(0, len(seeds), a.per_piece)]
    gust = json.loads(a.gust) if a.gust else {}
    (out / "config.json").write_text(json.dumps({**vars(a), "func": None, "gust": gust}, indent=1), encoding="utf-8")

    def summary(res):
        res = list(res.values()) if isinstance(res, dict) else list(res)
        g = sum(r["games"] for r in res)
        n = sum(r.get("played", 0) for r in res)
        played = (f"; {n} fights played: {sum(r.get('played_won', 0) for r in res)} won, the judge expected "
                  f"{sum(r.get('played_p', 0) for r in res):.1f}") if n else ""
        return (f"{g} games, {sum(r['boundaries'] for r in res)} boundary states, {sum(r['hearts'] for r in res)} reach the "
                f"Heart, {sum(r['errors'] for r in res)} errors{played}")

    elastic.run(out / "games", items, play_piece, setup=play_setup, setup_args=(a.judge, gust, a.play, a.log_fights), cores=a.cores,
                summary=summary, log_every=120, name=f"{a.name} games")
    print(time.strftime("%H:%M"), f"done -> {parts}", flush=True)


def game_labels(g: dict):
    """[(boundary, state, labels, next, stretch)] of one game: labels (the stretch's chance, the value given the pass,
    the value, act 4 reached) under its policy, the stretch of "act<k>" being act k and of "act<k>-boss" its boss
    fight(s); next: the place of the game's next boundary in this list (-1: none, the game ends there: act 4's Heart,
    or no act 4 without the keys), stretch: the product of the P(win)s from this boundary to the next one, or to the
    Heart from act 4's start (the chain's labels: scripts/boundary_judges.py). A fight played for real (--play) counts
    by its result, one the judge drew by its P(win)."""
    fights = [f[:3] + [float(f[4]) if len(f) > 4 else f[3]] for f in g["fights"]]
    heart = 1.0 if g["heart"] else 0.0
    act4 = 1.0 if any(f[0] == 4 for f in fights) else 0.0
    bs = g["boundaries"]
    out = []
    for i, b in enumerate(bs):
        name, floor = b["name"], b["floor"]
        k = int(name[3])
        after = [f for f in fights if f[2] > floor]
        value = heart * float(np.prod([f[3] for f in after])) if after else 0.0
        if name.endswith("-boss"):
            stretch = [f for f in after if f[0] == k and f[1] == "boss"]
        else:
            stretch = [f for f in after if f[0] == k]
        # passing: the stretch's fights won and the game on in the next act (act 3: the keys, act 4)
        nxt = any(f[0] > k for f in fights) or (k == 4 and heart)
        p = float(np.prod([f[3] for f in stretch])) * (1.0 if nxt else 0.0) if stretch or nxt else 0.0
        given = min(1.0, value / p) if p > 1e-9 else 0.0
        j = i + 1 if i + 1 < len(bs) else -1
        upto = bs[j]["floor"] if j >= 0 else 10 ** 6
        seg = [f[3] for f in after if f[2] <= upto]
        chance = float(np.prod(seg)) if seg else 1.0
        if j < 0:  # the game ends here: act 4's start leads to the Heart; otherwise nothing more
            chance = chance * heart if name == "act4" else 0.0
        out.append((name, b["state"], (p, given, value, act4), j, chance))
    return out


def cmd_pack(a):
    from stsbot.strategy import act_judge as A
    from stsbot.strategy.boundary import BOUNDARIES
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    items = []
    sources = [OUT / x for x in (a.sources.split(",") if a.sources else [a.name])]
    for path in sorted(p for src in sources for p in (src / "parts").glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            g = json.loads(line)
            if g.get("error"):
                continue
            first = len(items)
            for name, s, y, j, chance in game_labels(g):
                items.append((g["seed"], BOUNDARIES.index(name), s, y, first + j if j >= 0 else -1, chance))
    n = len(items)
    rows = A.empty(n)
    y = np.zeros((n, 4), np.float32)
    seed = np.zeros(n, np.int64)
    bidx = np.zeros(n, np.int8)
    nxt = np.zeros(n, np.int64)
    stretch = np.zeros(n, np.float32)
    for i, (sd, bi, s, lab, j, ch) in enumerate(items):
        A.put_state(rows, i, s)
        y[i], seed[i], bidx[i], nxt[i], stretch[i] = lab, sd, bi, j, ch
    np.savez(out / "samples.npz", cards=rows.cards, relics=rows.relics, pots=rows.pots, info=rows.info, y=y, seed=seed,
             boundary=bidx, next=nxt, stretch=stretch)
    print(time.strftime("%H:%M"), f"{n} boundary states -> {out / 'samples.npz'}; mean value by boundary: " +
          ", ".join(f"{b} {float(y[bidx == i, 2].mean()):.4f} ({int((bidx == i).sum())})" for i, b in enumerate(BOUNDARIES)
                    if (bidx == i).any()), flush=True)


def cmd_calib(a):
    """The fight judge against the fights a --play run played for real, per kind (calib.txt beside the parts)."""
    games = [json.loads(line) for path in sorted((OUT / a.name / "parts").glob("*.jsonl"))
             for line in open(path, encoding="utf-8")]
    played = {}
    for g in games:
        for f in g["fights"]:
            if len(f) > 4 and f[3] == f[3]:
                played.setdefault((f[0], f[1]), []).append(f[3:7])
    lines = [f"calib {a.name}: {len(games)} games, {sum(len(v) for v in played.values())} fights played for real"]
    bins = (0.0, 0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 0.9, 1.0001)
    for (act, room), v in sorted(played.items()):
        x = np.array(v, np.float64)
        p, w = x[:, 0], x[:, 1]
        bj, b0 = float(np.mean((p - w) ** 2)), float(np.mean((w.mean() - w) ** 2))
        lines.append(f"{act}-{room}: {len(x)} fights, the judge's mean P(win) {p.mean():.4f}, won {w.mean():.4f} "
                     f"({int(w.sum())}); Brier: judge {bj:.4f}, constant {b0:.4f}")
        for lo, hi in zip(bins, bins[1:]):
            m = (p >= lo) & (p < hi)
            if m.any():
                lines.append(f"    P(win) {lo:.2f}-{min(hi, 1.0):.2f}: {int(m.sum()):5d} fights, predicted {p[m].mean():.3f}, "
                             f"won {w[m].mean():.3f}")
        won = w > 0
        if won.any():  # the judge's E[share kept | win] = E[share kept] / P(win), against the share a win kept
            exp = np.minimum(x[won, 2] / np.maximum(x[won, 0], 1e-6), 1.0)
            lines.append(f"    after a win, share of max HP kept: the judge {exp.mean():.3f}, real {x[won, 3].mean():.3f}")
    if a.base:  # the same seeds give the same games up to the first fight played: the boundary states should agree
        base = {}
        for path in sorted((OUT / a.base / "parts").glob("*.jsonl")):
            for line in open(path, encoding="utf-8"):
                g = json.loads(line)
                base[g["seed"]] = {b["name"]: b["state"] for b in g["boundaries"]}
        same = n = 0
        for g in games:
            if g["seed"] in base:
                for b in g["boundaries"]:
                    if b["name"] in base[g["seed"]]:
                        n += 1
                        same += b["state"] == base[g["seed"]][b["name"]]
        lines.append(f"boundary states as in {a.base}: {same} of {n}")
    (OUT / a.name / "calib.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("play")
    p.add_argument("--name", required=True)
    p.add_argument("--seeds", required=True, help="first-last, inclusive")
    p.add_argument("--per-piece", type=int, default=50)
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--judge", default=str(ROOT / "data" / "judge" / "j1g" / "judge.pt"), help="the fight judge")
    p.add_argument("--gust", default="", help="JSON of the taste's ranges (stsbot.strategy.gust.DEFAULTS)")
    p.add_argument("--play", default="", help="kinds of fight played for real, a lost one ending the game (4-elite,4-boss)")
    p.add_argument("--log-fights", action="store_true", help="the played fights' starts and results, as fights.jsonl's lines, "
                   "in data/boundary/<name>/fights/ (the fight judge's data: scripts/fight_judge.py build)")
    p.set_defaults(func=cmd_play)
    k = sub.add_parser("pack")
    k.add_argument("--name", required=True)
    k.add_argument("--sources", default="", help="the runs whose parts go in (comma-separated; default: --name's own)")
    k.set_defaults(func=cmd_pack)
    c = sub.add_parser("calib")
    c.add_argument("--name", required=True)
    c.add_argument("--base", default="", help="the run whose games these replay up to the first fight played")
    c.set_defaults(func=cmd_calib)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
