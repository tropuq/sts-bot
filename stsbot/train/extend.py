"""Change the end of a running training run without stopping it.

The launcher reads `runs/<run>/control.json` every few seconds (only launchers started with this
code do). Examples:

    python -m stsbot.train.extend --run joint5 --until "2026-10-30 14:00"   # local time
    python -m stsbot.train.extend --run joint5 --add 3                      # 3 h later than now
    python -m stsbot.train.extend --run joint5 --hours 20                   # 20 h after the launcher start
    python -m stsbot.train.extend --run joint5 --no-limit
    python -m stsbot.train.extend --run joint5                              # only show the limit
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

from stsbot.train.common import RUNS, dump_json, read_json


def _show(t: datetime | None) -> str:
    return t.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z") if t else "no limit"


def _parse(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text) if text else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--until", help='end time in local time, e.g. "2026-10-30 14:00"')
    g.add_argument("--hours", type=float, help="hours after the launcher started")
    g.add_argument("--add", type=float, help="hours to add to the current end (negative shortens)")
    g.add_argument("--no-limit", action="store_true", help="remove the limit")
    args = ap.parse_args()

    run_dir = RUNS / args.run
    launcher = read_json(run_dir / "launcher.json")
    if launcher is None:
        raise SystemExit(f"no launcher.json in {run_dir}: is the run started?")
    old = _parse(launcher.get("ends_at"))
    if not (args.until or args.hours is not None or args.add is not None or args.no_limit):
        print(f"{args.run}: ends {_show(old)}")
        return
    if args.until:
        new = datetime.fromisoformat(args.until)
        if new.tzinfo is None:
            new = new.astimezone()  # naive means local time
        new = new.astimezone(timezone.utc)
        payload = {"ends_at": new.isoformat()}
    elif args.add is not None:
        if old is None:
            raise SystemExit("the run has no limit; use --until or --hours")
        new = old + timedelta(hours=args.add)
        payload = {"ends_at": new.isoformat()}
    elif args.hours is not None:
        if args.hours < 0:
            raise SystemExit("--hours must not be negative")
        new = None if args.hours == 0 else "from-start"
        payload = {"hours": args.hours}
    else:
        new = None
        payload = {"ends_at": None}
    if args.hours:
        print(f"{args.run}: ends {_show(old)} -> {args.hours:g} h after the launcher start")
    else:
        print(f"{args.run}: ends {_show(old)} -> {_show(new)}")
    if new is not None and new != "from-start" and new <= datetime.now(timezone.utc):
        print("warning: the new end is in the past, the run stops within seconds")
    dump_json(run_dir / "control.json", payload)
    print("written; the launcher picks it up within about 5 s and launcher.json shows the new end")


if __name__ == "__main__":
    main()
