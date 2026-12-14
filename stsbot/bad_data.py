"""Data that must not be used again: the directories of stsbot/bad_data.txt (act 2 starts of people's runs that still held
act 2's boss relic, and every game, act 3 and act 4 set made from them; docs/pitfalls.md, 2026-12-02; the user's order of
18:22) and any directory with BAD_STARTS.txt (scripts/clean_starts.py mark, on the machine that ran it). The list is in
the repo because the sets are on every machine. Scripts that play from a start set or learn from a data set call
refuse()."""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path

NAME = "BAD_STARTS.txt"
LIST = Path(__file__).with_name("bad_data.txt")


def listed(d, states: bool = False) -> bool:
    d = Path(os.path.normpath(d))
    key = f"{d.parent.name}/{d.name}"
    for line in LIST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        only_states = line.startswith("states:")
        if only_states and not states:
            continue
        if fnmatch.fnmatchcase(key, line.removeprefix("states:").strip()):
            return True
    return False


def refuse(*dirs, states: bool = False) -> None:
    """Stop when one of these data directories is marked, unless STS_ALLOW_BAD_STARTS is set (old comparisons only).
    states: the directories are start sets (BAD_STATES.txt marks only a directory's states.jsonl)."""
    if os.environ.get("STS_ALLOW_BAD_STARTS"):
        return
    bad = [str(d) for d in dirs if listed(d, states) or (Path(d) / NAME).exists()
           or states and (Path(d) / "BAD_STATES.txt").exists()]
    if bad:
        raise SystemExit(f"marked as made from wrong act 2 starts ({NAME}): {', '.join(bad)}. Use the corrected sets "
                         "(data/act2/<set>c, h25h, h25ht, h25ev3) or the clean copies (<name>k); STS_ALLOW_BAD_STARTS=1 "
                         "only to repeat an old comparison")


SIM_NAME = "SIMULATED.txt"


def simulated(d) -> str:
    """Why a data directory holds simulated acts, or "": act2_play.py and act3_play.py --sim-judge write the run's config
    with sim_judge (config.json), act2_play.py a3data marks its output with SIM_NAME. In a simulated act every fight's
    outcome came from the fight outcome model (docs/todo.md 40), so the act's decisions and their results are not the
    game's; only the real acts after it (act 4's games: act3_value.py act4) may learn."""
    d = Path(d)
    if (d / SIM_NAME).exists():
        return (d / SIM_NAME).read_text(encoding="utf-8").strip() or "simulated"
    cfg = d / "config.json"
    if cfg.exists():
        import json
        try:
            c = json.loads(cfg.read_text(encoding="utf-8"))
        except ValueError:
            return ""
        if c.get("sim_judge"):
            return f"acts {c.get('sim_acts') or '2'} simulated by {c['sim_judge']}"
    return ""


def refuse_simulated(*dirs) -> None:
    """Stop when one of these data directories holds simulated acts (simulated())."""
    bad = [f"{d} ({why})" for d in dirs if (why := simulated(d))]
    if bad:
        raise SystemExit(f"simulated acts, their results came from the fight outcome model: {', '.join(bad)}. Only act 4 "
                         "sets made from them (scripts/act3_value.py act4) may learn")
