"""Evaluation rounds of a joint run (PLAN.md 14.2) and one report per round, sent to Telegram.

    .venv\\Scripts\\python.exe -m stsbot.train.rounds --run joint5            # the launcher's "rounds" process
    .venv\\Scripts\\python.exe -m stsbot.train.rounds --run joint4 --report   # the newest results as a report
    .venv\\Scripts\\python.exe -m stsbot.train.rounds --run joint4 --report --send   # ... sent (a test message)
    .venv\\Scripts\\python.exe -m stsbot.train.rounds --run joint4 --follow   # a report per full-game evaluation
                                                                            # of a run without rounds

Every games.eval.round_minutes (90) the rounds process appends a round to runs/<run>/rounds.jsonl:
the newest battle and strategic checkpoints of that moment. The battle evaluator (evaluate --rounds)
plays the round's battle checkpoint on every test set, the full-game evaluator (game_eval --rounds)
the round's strategic checkpoint with that battle checkpoint, both at once. A round starts only when a
checkpoint is new, so a run that stopped learning gets no repeats. When both results are in (or after
games.eval.report_timeout_minutes, so one crashed evaluator cannot hold the report back), one message
goes to Telegram (stsbot.notify; without its settings the report is only printed) and a line to
runs/<run>/reports.jsonl. A camp (stsbot.train.camp) has no rounds: its evaluator follows its clock.
"""
from __future__ import annotations

import argparse
import html
import time
from datetime import datetime, timezone

from stsbot.train.common import DATA, Run, append_jsonl, extra_testsets, now_utc, read_jsonl

MCTS_BASELINE = "mcts500"
# Short names, so a row fits a phone's width.
SET_NAMES = {"act4-human-v1": "act4-human"}


def rounds_file(run: Run):
    return run.dir / "rounds.jsonl"


def reports_file(run: Run):
    return run.dir / "reports.jsonl"


def newest_round(run: Run) -> dict | None:
    """The newest round the evaluators should play, or None before the first."""
    lines = read_jsonl(rounds_file(run))
    return lines[-1] if lines else None


def _parse(t: str) -> datetime:
    d = datetime.fromisoformat(str(t))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _age_s(t, now: datetime | None = None) -> float:
    return ((now or now_utc()) - _parse(t)).total_seconds()


def next_round_s(run: Run, round_minutes: float) -> float | None:
    """Seconds to the next round (below zero: due, waiting for a new checkpoint); None without rounds."""
    last = newest_round(run)
    return 60.0 * round_minutes - _age_s(last["at"]) if last else None


# ---------------------------------------------------------------------------------- the results of a round
def battle_sets(cfg: dict) -> list[str]:
    main = cfg.get("evaluate", {}).get("testset", "camp-v1")
    return [main] + [t for t in extra_testsets(cfg) if t != main]


def battle_results(run: Run, cfg: dict, step: int) -> dict:
    """test set -> {"line": the results line of that battle step (None: not yet), "lines": all lines}."""
    main = battle_sets(cfg)[0]
    out = {}
    for t in battle_sets(cfg):
        lines = read_jsonl(run.evals_file(None if t == main else t))
        out[t] = {"line": next((x for x in lines if x["step"] == step), None), "lines": lines}
    return out


def mcts_baseline(testset: str) -> dict | None:
    """The MCTS 500 baseline's cells on a test set (data/testsets/<set>-baselines.jsonl), if played here."""
    lines = [x for x in read_jsonl(DATA.parent / "testsets" / f"{testset}-baselines.jsonl")
             if x.get("baseline") == MCTS_BASELINE]
    return lines[-1]["summary"] if lines else None


def game_results(run: Run, step: int) -> dict:
    from stsbot.train.game_common import StrategicRun
    lines = [x for x in read_jsonl(StrategicRun(run).evals) if not x.get("variant")]
    return {"line": next((x for x in lines if x["step"] == step), None), "lines": lines}


# ---------------------------------------------------------------------------------- the report
def _pct(p: float | None) -> str:
    if p is None:
        return "-"
    s = f"{100 * p:.1f}"
    return (s[:-2] if s.endswith(".0") else s) + "%"


def _rate(cells: dict | None) -> float | None:
    c = (cells or {}).get("all")
    return c["win_rate"] if c else None


def battle_block(sets: dict, mcts: dict) -> list[str]:
    """The battle network's lines, one per test set: now (won/n, %), the run's best % and MCTS 500's %."""
    rows = [("", "won/n", "%", "best", "MCTS")]
    for t, res in sets.items():
        line = res["line"]
        c = (line or {}).get("cells", {}).get("all")
        best = max((r for r in (_rate(x.get("cells")) for x in res["lines"]
                                if line is None or x["step"] <= line["step"]) if r is not None), default=None)
        rows.append((SET_NAMES.get(t, t), f"{c['won']}/{c['n']}" if c else "-", _pct(c["win_rate"]) if c else "-",
                     _pct(best), _pct(_rate(mcts.get(t)))))
    w = [max(len(r[i]) for r in rows) for i in range(5)]
    return [f"{r[0]:<{w[0]}} {r[1]:>{w[1]}} {r[2]:>{w[2]}} {r[3]:>{w[3]}} {r[4]:>{w[4]}}".rstrip() for r in rows]


def funnel_block(f: dict) -> list[str]:
    """The survival funnel by boss, as shares of all games."""
    from stsbot.funnel import BOSSES
    n = f["start"] or 1
    rows = [("Funnel", "reached", "beaten")] + [(name, _pct(f[a] / n), _pct(f[b] / n)) for name, a, b in BOSSES]
    w = [max(len(r[i]) for r in rows) for i in range(3)]
    return [f"{r[0]:<{w[0]}} {r[1]:>{w[1]}} {r[2]:>{w[2]}}" for r in rows]


def format_report(run_name: str, title: str, battle: dict | None, games: dict | None, funnel: dict | None,
                  mcts: dict, waited_min: float | None = None) -> str:
    """The Telegram message (HTML) of one round. battle: battle_results(), None when the run has no
    battle evaluator; games: game_results(), None when the round has no strategic checkpoint."""
    e = html.escape
    out = [f"<b>{e(run_name)}</b> · {e(title)}"]
    if battle is not None:
        lines = [r["line"] for r in battle.values() if r["line"]]
        label = lines[0]["checkpoint"] if lines else None
        out.append(f"<b>Battle</b> {e(label or '')}".rstrip())
        missing = [t for t, r in battle.items() if r["line"] is None]
        if len(missing) < len(battle):
            out.append("<pre>" + e("\n".join(battle_block(battle, mcts))) + "</pre>")
        if missing:
            out.append(e(f"not played yet: {', '.join(missing)}"
                         + (f" (after {waited_min:.0f} min)" if waited_min is not None else "")))
    if games is not None:
        x = games["line"]
        if x is None:
            out.append("<b>Full games</b>")
            out.append(e("not played yet" + (f" (after {waited_min:.0f} min)" if waited_min is not None else "")))
        else:
            s = x["summary"]
            best = max(y["summary"]["mean_floor"] for y in games["lines"] if y["step"] <= x["step"])
            out.append(f"<b>Full games</b> {e(x['checkpoint'])} · battle {e(str(x.get('battle_checkpoint', '-')))}")
            body = [f"mean floor {s['mean_floor']:.1f}  best {best:.1f}",
                    f"act 2 {_pct(s['reach_act2'])}  act 3 {_pct(s['reach_act3'])}  act 4 {_pct(s['reach_act4'])}",
                    f"Heart {s['hearts']}/{s['n'] - s.get('errors', 0)}"]
            if s.get("errors"):
                body.append(f"errors {s['errors']}")
            if funnel:
                body += [""] + funnel_block(funnel)
            out.append("<pre>" + e("\n".join(body)) + "</pre>")
    return "\n".join(out)


def round_report(run: Run, cfg: dict, rd: dict, waited_min: float | None = None) -> tuple[str, bool]:
    """(the report of a round, whether every part of it is in)."""
    from stsbot.funnel import batch_funnel
    from stsbot.train.game_common import StrategicRun, game_settings
    gs = game_settings(cfg)
    battle = None
    if gs.get("train_battle", True) and gs.get("battle_eval", True) and rd.get("battle"):
        battle = battle_results(run, cfg, rd["battle"]["step"])
    games = game_results(run, rd["strategic"]["step"]) if rd.get("strategic") else None
    funnel = None
    if games and games["line"]:
        try:
            funnel = batch_funnel(StrategicRun(run).eval_batch(games["line"]["step"]))
        except Exception as e:  # the report goes out without the funnel rather than not at all
            print(f"funnel not read: {type(e).__name__}: {e}", flush=True)
    complete = (battle is None or all(r["line"] for r in battle.values())) and (games is None or games["line"])
    hours = (rd.get("strategic") or rd.get("battle") or {}).get("hours")
    title = f"round {rd['round']}" + (f" · {hours:.1f} h" if hours is not None else "")
    mcts = {t: mcts_baseline(t) for t in (battle or {})}
    return format_report(run.name, title, battle, games, funnel, mcts, None if complete else waited_min), bool(complete)


def deliver(run: Run, round_no: int, text: str, send: bool = True) -> None:
    """Print the report, send it when Telegram is set up, and note it in reports.jsonl."""
    from stsbot.notify import send_telegram, telegram_settings
    print(text, flush=True)
    sent, error = False, None
    if not send:
        error = "not sent (--no-send)"
    elif telegram_settings() is None:
        error = "no Telegram settings"
    else:
        try:
            send_telegram(text, html=True)
            sent = True
        except RuntimeError as e:
            error = str(e)
    if error:
        print(f"round {round_no}: {error}", flush=True)
    append_jsonl(reports_file(run), {"round": round_no, "at": now_utc(), "sent": sent, "error": error, "text": text})


# ---------------------------------------------------------------------------------- the rounds process
def start_round(run: Run, cfg: dict, last: dict | None, now: datetime | None = None) -> dict | None:
    """The next round's line when a checkpoint is new since the last round, else None."""
    from stsbot.train.game_common import StrategicRun, battle_checkpoint
    battle = battle_checkpoint(run, cfg)
    strat = StrategicRun(run).latest()
    # Step 0 is the untrained strategic network (the workers play it with the heuristic).
    if battle is None or not strat or strat["step"] <= 0:
        return None
    if last and (last["battle"] or {}).get("step") == battle["step"] and last["strategic"]["step"] == strat["step"]:
        return None
    return {"round": (last["round"] + 1) if last else 1, "at": now or now_utc(), "battle": battle, "strategic": strat}


def tick(run: Run, cfg: dict, reported: set, send: bool, now: datetime | None = None) -> None:
    """One look of the rounds process: report the newest round when it is complete or timed out, and
    start the next one when it is due and a checkpoint is new."""
    from stsbot.train.game_common import game_settings
    ec = game_settings(cfg)["eval"]
    period, timeout = 60.0 * ec["round_minutes"], 60.0 * ec["report_timeout_minutes"]
    now = now or now_utc()
    last = newest_round(run)
    if last and last["round"] not in reported:
        waited = _age_s(last["at"], now)
        text, complete = round_report(run, cfg, last, waited / 60)
        if complete or waited >= timeout:
            deliver(run, last["round"], text, send)
            reported.add(last["round"])
    if last is None or _age_s(last["at"], now) >= period:
        rd = start_round(run, cfg, last, now)
        if rd:
            if last and last["round"] not in reported:  # never two rounds waiting
                deliver(run, last["round"], round_report(run, cfg, last, _age_s(last["at"], now) / 60)[0], send)
                reported.add(last["round"])
            append_jsonl(rounds_file(run), rd)
            print(f"round {rd['round']}: battle {rd['battle'].get('label') or rd['battle']['step']}, "
                  f"strategic {rd['strategic'].get('label') or rd['strategic']['step']}", flush=True)


def follow(run: Run, send: bool) -> None:
    """The rounds process: start rounds and report each one."""
    cfg = run.config
    reported = {x["round"] for x in read_jsonl(reports_file(run))}
    while not run.stop_requested():
        tick(run, cfg, reported, send)
        time.sleep(15)


def follow_evals(run: Run, send: bool) -> None:
    """For a run without rounds: a report after each plain full-game evaluation, with the newest
    battle evaluation played on every test set."""
    cfg = run.config
    seen = {x["step"] for x in game_results(run, -1)["lines"]}
    n = len(read_jsonl(reports_file(run)))
    while not run.stop_requested():
        lines = game_results(run, -1)["lines"]
        new = [x for x in lines if x["step"] not in seen]
        if new:
            n += 1
            deliver(run, n, newest_report(run, cfg, f"report {n}"), send)
            seen |= {x["step"] for x in new}
        time.sleep(60)


def newest_report(run: Run, cfg: dict, title: str) -> str:
    """The newest full-game evaluation and the newest battle step evaluated on every test set."""
    from stsbot.funnel import batch_funnel
    from stsbot.train.game_common import StrategicRun, game_settings
    gs = game_settings(cfg)
    battle = None
    if gs.get("train_battle", True) and gs.get("battle_eval", True):
        sets = battle_sets(cfg)
        main = sets[0]
        steps = [{x["step"] for x in read_jsonl(run.evals_file(None if t == main else t))} for t in sets]
        common = set.intersection(*steps) if steps else set()
        if common:
            battle = battle_results(run, cfg, max(common))
    glines = game_results(run, -1)["lines"]
    games = game_results(run, glines[-1]["step"]) if glines else None
    funnel = batch_funnel(StrategicRun(run).eval_batch(glines[-1]["step"])) if glines else None
    if glines and glines[-1].get("hours") is not None:
        title += f" · {glines[-1]['hours']:.1f} h"
    return format_report(run.name, title, battle, games, funnel, {t: mcts_baseline(t) for t in (battle or {})})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--report", action="store_true", help="print a report of the newest results and exit")
    ap.add_argument("--send", action="store_true", help="with --report: send it to Telegram too")
    ap.add_argument("--follow", action="store_true",
                    help="a run without rounds: report each new full-game evaluation (with the newest battle one)")
    ap.add_argument("--no-send", action="store_true", help="print and note the reports, send nothing")
    args = ap.parse_args(argv)
    run = Run(args.run)
    if not (run.dir / "config.json").exists():
        raise SystemExit(f"no run {args.run}")
    if args.report:
        text = newest_report(run, run.config, "newest results")
        print(text)
        if args.send:
            from stsbot.notify import send_telegram
            send_telegram(text, html=True)
            print("sent")
        return
    if args.follow:
        follow_evals(run, not args.no_send)
    else:
        follow(run, not args.no_send)


if __name__ == "__main__":
    main()
