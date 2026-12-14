"""How far a job is and when it ends: the estimate every test script gives the register and its log.

A script with more than one stage (rounds of a loop, several elastic.run calls, evaluations) makes one Progress
for its whole work and tells it each finished step. A script with one elastic.run call needs nothing: the pool
makes its own.

    from stsbot.progress import Progress

    p = Progress("data/tests/my-test", total=30_000, unit="decks", eval_every=5_000, final_eval=True)
    while done < total:
        if done >= next_eval:
            with p.evaluating():
                evaluate()
            next_eval += 5_000
            p.mark("evaluation", next_eval)
        done += play_round()
        p.step(round_size)
    p.finish()

The pace comes from the last few steps (WINDOW steps covering at least MIN_SPAN seconds), not from the start of
the script, because a machine can lose cores while a job runs. The time since the last step counts too, so a job
that stands still shows a falling pace. Evaluations do not count as steps: the pace leaves their time out, and
the time of the last one is added for each one still to come.

The estimate goes to <out_dir>/progress.json, which `resources.py` reads, and a line goes to stdout, at most once
in `log_every` seconds:

    [17:02:11] hb12: 10240/30000 decks, evaluation in 4760 (~17:40, ends ~17:55), end in 19760 (~22:10), 34.1 decks/min

mark(name, at) adds anything else that repeats and has a known place, for example a validation every N rounds.
A time that cannot be estimated yet is None in the file and "?" in the line. That should be rare: only before
the first step. set_total(n) moves the end when the work's size changes (a training's early stop).

A job of several scripts in a row (a .cmd that trains an ensemble net by net, then evaluates) gets one estimate for
the whole job when its command sets STS_JOB_DIR (the directory given to `resources.py submit --progress`),
STS_JOB_PARTS (the parts' output directories in order, comma-separated; each part's script makes its own Progress
there) and STS_JOB_AFTER (minutes after the last part: evaluations and reports with no estimate of their own). Every
Progress in the job then also writes $STS_JOB_DIR/progress.json, at most once in JOB_EVERY seconds (job_estimate).
"""
from __future__ import annotations

import json
import os
import socket
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from stsbot.fileio import replace_status_file

WINDOW = 8
MIN_SPAN = 120.0
FILE = "progress.json"
EVAL = "evaluation"
JOB_DIR, JOB_PARTS, JOB_AFTER = "STS_JOB_DIR", "STS_JOB_PARTS", "STS_JOB_AFTER"  # a job of several scripts in a row
JOB_FILE = "job.json"  # in the job's directory: when this run of the job began (its first part's start)
JOB_EVERY = 30.0  # seconds between the job file's updates from one Progress

current = None  # the script's own Progress: elastic.run leaves the job's estimate to it


def _when(t: float | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")  # with the offset: another machine reads it in another time zone too


def _clock(t: float | None) -> str:
    return "?" if t is None else datetime.fromtimestamp(t).strftime("%H:%M")


class Progress:
    def __init__(self, out_dir, total: int, unit: str = "steps", done: int = 0, name: str | None = None,
                 eval_every: int | None = None, first_eval: int | None = None, final_eval: bool = False,
                 phase: str | None = None, window: int = WINDOW, min_span: float = MIN_SPAN, log_every: float = 60.0,
                 clock=time.time, own: bool = True, whole_job: bool = True):
        """total: steps of the whole work, or of `phase` when the script has more phases after it.
        first_eval: where the next evaluation is (default: eval_every, when that is given).
        own=False: writes no file. whole_job=False: not the script's Progress (both for elastic.run's pace of one call)."""
        global current
        self.path = Path(out_dir) / FILE
        self.total, self.unit, self.done = total, unit, done
        self.name = name or Path(out_dir).name
        self.eval_every, self.final_eval, self.phase = eval_every, final_eval, phase
        self.window, self.min_span, self.log_every = window, min_span, log_every
        self.clock = clock
        self.own = own
        self.started = clock()
        self.events = [(self.started, done)]
        self.marks: dict[str, int] = {}
        if eval_every or first_eval is not None:
            self.marks[EVAL] = first_eval if first_eval is not None else eval_every
        self.eval_s: float | None = None
        self.eval_since: float | None = None
        self.status = "running"
        self.note: str | None = None  # why there is no estimate
        self.last_log = 0.0
        self.extra: dict = {}  # the script's own fields in the file (game_eval: outcomes for the dashboard)
        self._job_at: float | None = None  # when this Progress last wrote the whole job's estimate ($STS_JOB_DIR)
        if whole_job:
            current = self
        self.write()

    def per_min(self) -> float | None:
        """Steps a minute over the last few steps; None before the first one."""
        if len(self.events) < 2:
            return None
        now = self.eval_since or self.clock()
        last_n = self.events[-1][1]
        for steps, (t, n) in enumerate(reversed(self.events[:-1]), 1):
            start = (t, n)
            if steps >= self.window and now - t >= self.min_span:
                break
        span = now - start[0]
        return (last_n - start[1]) / span * 60 if span > 0 and last_n > start[1] else None

    def _evals_left(self) -> int:
        """Evaluations still to start; the one running now is not among them."""
        at = self.marks.get(EVAL)
        running = self.eval_since is not None
        n = 1 if self.final_eval and not (running and self.done >= self.total) else 0
        if at is not None and at < self.total:
            n += (self.total - at - 1) // self.eval_every + 1 if self.eval_every else 1
            n -= 1 if running and at <= self.done else 0
        return n

    def _eval_rest(self, now: float) -> float:
        """Seconds of the evaluation running now that are still to come."""
        if self.eval_since is None or self.eval_s is None:
            return 0.0
        return max(0.0, self.eval_since + self.eval_s - now)

    def eta(self) -> float | None:
        if self.note or self.status != "running":
            return None
        now = self.clock()
        left = max(0, self.total - self.done)
        if left == 0:
            return now + self._eval_rest(now) + (self.eval_s or 0.0) * self._evals_left()
        rate = self.per_min()
        if not rate:
            return None
        return now + self._eval_rest(now) + left / rate * 60 + (self.eval_s or 0.0) * self._evals_left()

    def _mark_times(self, name: str, at: int) -> tuple[float | None, float | None]:
        """When this mark starts and, for an evaluation of known length, ends."""
        now = self.clock()
        rate = self.per_min()
        start = now + self._eval_rest(now) + max(0, at - self.done) / rate * 60 if rate else None
        if at <= self.done and start is None:
            start = now
        return start, start + self.eval_s if start is not None and name == EVAL and self.eval_s is not None else None

    def state(self) -> dict:
        now = self.clock()
        marks = {}
        for name, at in self.marks.items():
            start, end = self._mark_times(name, at)
            marks[name] = {"at": at, "left": max(0, at - self.done), "start": _when(start), "end": _when(end)}
        rate = self.per_min()
        return {"name": self.name, "status": self.status, "unit": self.unit, "done": self.done, "total": self.total,
                "phase": self.phase, "per_min": round(rate, 3) if rate else None, "eta": _when(self.eta()), "marks": marks,
                "eval_running_since": _when(self.eval_since), "eval_end": _when(self.eval_since + self.eval_s if self.eval_since and self.eval_s else None),
                "eval_s": round(self.eval_s, 1) if self.eval_s is not None else None, "note": self.note,
                "started": _when(self.started), "heartbeat": _when(now), "pid": os.getpid(), "host": socket.gethostname(),
                **self.extra}

    def write(self, job: bool = False) -> None:
        """This Progress's file; and the whole job's, when the job's command set $STS_JOB_DIR (job=True: now, not
        only after JOB_EVERY seconds)."""
        if not self.own:
            return
        _write_json(self.path, self.state())
        self._job(force=job)

    def _job(self, force: bool = False) -> None:
        d = os.environ.get(JOB_DIR)
        parts = [x.strip() for x in os.environ.get(JOB_PARTS, "").split(",") if x.strip()]
        if not d or not parts:
            return
        now = self.clock()
        if not force and self._job_at is not None and now - self._job_at < JOB_EVERY:
            return
        starting = self._job_at is None  # this Progress's first write: its script has just started
        self._job_at = now
        try:
            write_job(d, parts, float(os.environ.get(JOB_AFTER) or 0), now,
                      starting=str(self.path.parent) if starting else None)
        except (OSError, ValueError) as e:  # the job's estimate never stops the work
            print(f"[{datetime.now():%H:%M:%S}] {self.name}: the job's estimate not written ({e})", flush=True)

    def set_total(self, total: int, phase: str | None = None) -> None:
        """The work's size changed, e.g. a training's early stop moved: it stops at the best held-out step plus the
        patience unless the held-out loss gets better again. phase says why (None: no phase)."""
        self.total, self.phase = total, phase
        self.write(job=True)

    def line(self) -> str:
        parts = [f"{self.done}/{self.total} {self.unit}" + (f" ({self.phase})" if self.phase else "")]
        if self.eval_since is not None:
            parts.append(f"evaluation running since {_clock(self.eval_since)}"
                         + (f" (ends ~{_clock(self.eval_since + self.eval_s)})" if self.eval_s else ""))
        for name, at in self.marks.items():
            if name == EVAL and self.eval_since is not None:
                continue
            start, end = self._mark_times(name, at)
            parts.append(f"{name} in {max(0, at - self.done)} (~{_clock(start)}" + (f", ends ~{_clock(end)}" if end else "") + ")")
        if self.status == "running":
            parts.append(f"end in {max(0, self.total - self.done)} (~{_clock(self.eta())})")
        rate = self.per_min()
        parts.append(f"{rate:.1f} {self.unit}/min" if rate else f"? {self.unit}/min")
        return ", ".join(parts)

    def log(self, force: bool = False) -> None:
        now = self.clock()
        if force or now - self.last_log >= self.log_every:
            self.last_log = now
            print(f"[{datetime.now():%H:%M:%S}] {self.name}: {self.line()}", flush=True)

    def step(self, n: int = 1) -> None:
        self.done += n
        self.events.append((self.clock(), self.done))
        if len(self.events) > 4 * self.window + 1000:
            del self.events[:-(4 * self.window + 500)]
        self.write()
        self.log()

    def mark(self, name: str, at: int) -> None:
        """The next time this repeating thing comes: at this many steps."""
        self.marks[name] = at
        self.write()

    @contextmanager
    def evaluating(self):
        """Around an evaluation: its time is left out of the pace and added to the estimates as its length."""
        self.eval_since = self.clock()
        self.write()
        self.log(force=True)
        try:
            yield
        finally:
            took = self.clock() - self.eval_since
            self.events = [(t + took, n) for t, n in self.events]
            self.eval_s = took
            self.eval_since = None
            self.write()

    def finish(self) -> None:
        self.status = "done"
        self.marks.clear()
        self.write(job=True)
        self.log(force=True)


def _ts(iso) -> float | None:
    """A time from a progress file (ISO text with its offset) as a timestamp; None when there is none."""
    try:
        return datetime.fromisoformat(str(iso)).timestamp() if iso else None
    except ValueError:
        return None


def _read_json(path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")  # extra may hold datetimes
    replace_status_file(tmp, path)


def _same_dir(a, b) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def job_estimate(parts: list, after_s: float, now: float, started: float) -> dict:
    """The whole job's estimate from its parts' progress files, in order (None: no file yet): {"eta", "done",
    "phase", "note"}.

    A part whose file started before the job did is from an earlier run: it has not started in this one. A running
    part that a later part followed has ended (it failed and the job went on). The running part ends at its own
    estimate; before its first steps (a training loads its data first) it takes as long as the finished parts did on
    average. Each part still to come takes as long as the finished ones on average, and while none has finished, as
    long as the running one will in all. after_s seconds follow the last part. done counts finished parts plus the
    running one's share."""
    seen, todo = [], 0
    for p in parts:
        t0 = _ts((p or {}).get("started"))
        if t0 is None or t0 < started - 1:
            todo += 1
        else:
            seen.append((t0, p))
    seen.sort(key=lambda x: x[0])
    run = seen[-1] if seen and seen[-1][1].get("status") == "running" else None
    fin = [(t0, _ts(p.get("heartbeat")) or t0) for t0, p in (seen[:-1] if run else seen)]
    took = [max(0.0, b - a) for a, b in fin]
    avg = sum(took) / len(took) if took else None
    after = f"{after_s / 60:.0f} min after the parts"
    if run is None and todo == 0:  # every part has ended: the evaluations after them
        last = max((b for _, b in fin), default=started)
        return {"eta": max(last + after_s, now + 60), "done": float(len(fin)), "phase": f"parts done, then {after}",
                "note": None}
    rem, each, phase = 0.0, avg, "between parts"
    if run is not None:
        t0, p = run
        eta = _ts(p.get("eta"))
        total, done = p.get("total") or 0, p.get("done") or 0
        if eta is not None:
            rem = max(0.0, eta - now)
            phase = f"{p.get('name')} {done}/{total} {p.get('unit')}" + (f" ({p['phase']})" if p.get("phase") else "")
        elif avg is not None:
            rem = max(0.0, avg - (now - t0))
            phase = f"{p.get('name')} before its first steps, counted as long as the finished parts"
        else:
            return {"eta": None, "done": 0.0, "phase": f"{p.get('name')} before its first steps",
                    "note": "the first part has no estimate yet"}
        if each is None:
            each = now - t0 + rem
    elif each is None:
        return {"eta": None, "done": 0.0, "phase": phase, "note": "no part has started yet"}
    share = min(1.0, run[1].get("done", 0) / run[1]["total"]) if run is not None and run[1].get("total") else 0.0
    if todo:
        phase += f"; then {todo} part(s) of ~{each / 60:.0f} min"
    return {"eta": now + rem + todo * each + after_s, "done": len(fin) + share, "phase": f"{phase}; {after}", "note": None}


def write_job(job_dir, parts: list, after_min: float, now: float, starting: str | None = None,
              files: list | None = None) -> dict:
    """Write the whole job's progress.json in job_dir from its parts' files (`files` instead, when given; a watcher of
    a job that sets no $STS_JOB_DIR can pass corrected ones). starting: the output directory of a Progress that has
    just started; the first part's start begins a new run of the job (job.json)."""
    d = Path(job_dir)
    meta = _read_json(d / JOB_FILE)
    if not meta or _ts(meta.get("started")) is None or (starting is not None and _same_dir(starting, parts[0])):
        meta = {"started": _when(now), "parts": list(parts), "after_min": after_min}
        _write_json(d / JOB_FILE, meta)
    if files is None:
        files = [_read_json(Path(x) / FILE) for x in parts]
    e = job_estimate(files, after_min * 60, now, _ts(meta["started"]))
    state = {"name": d.name, "status": "running", "unit": "parts", "done": round(e["done"], 2), "total": len(parts),
             "phase": e["phase"], "per_min": None, "eta": _when(e["eta"]), "marks": {}, "eval_running_since": None,
             "eval_end": None, "eval_s": None, "note": e["note"], "started": meta["started"], "heartbeat": _when(now),
             "pid": os.getpid(), "host": socket.gethostname(), "job": True}
    _write_json(d / FILE, state)
    return state
