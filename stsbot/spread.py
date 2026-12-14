"""One elastic piece played by several cores of its machine, task by task (a task: usually one game).

Why: a piece of a data round is one start with its twins and option sets, 2 to 60 games in a row on one core. The median
was 15 minutes, the longest over 5 hours (2026-12-02: g2a30), so every pool ended in a tail of a few pieces on one core
each while the machines' other cores had nothing to do. A piece cannot be split between machines (a replay of the same
start on another machine was the same game in about a third of the cases), but its games can be split between the cores
of one machine.

    from stsbot import spread

    def work(ctx, item):
        with spread.Team(ctx, clone, key=item["key"], guard=...) as team:
            tasks = [team.submit(f"game:{i}", lambda c, i=i: play(c, i)) for i in range(n)]
            return [team.get(t, ctx) for t in tasks]

- submit(tag, fn): queue fn(ctx); get(task, ctx): its result. The caller runs the task itself when nobody has started it,
  helps with other queued tasks while it waits, so without helpers the tasks run one by one in the order of the gets.
- Helpers are threads, each with a context of its own (clone(ctx)); the searches hold no GIL. Their number follows the
  grant stsbot/elastic.py gives this worker: the cores of its target that no piece could use (the pool's tail). A helper
  above the grant ends after its task.
- Tasks must not depend on what ran before them in the same context: seed everything from the task.
- cache: a JSON result of a task submitted with cache=True is kept in <partial dir>/<key>.jsonl until the piece ends, under
  its tag and the Team's guard (a text naming everything the result depends on: the piece, the policies; the host and the
  engine build are added here). A grant below zero (the job lost cores) raises Yield at the next task's end: elastic puts
  the piece back first in its line, the worker ends, and the piece later goes on from its kept results.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

PARTIAL = "partial"  # the directory of kept results, in the run's output directory
TICK = 1.0           # seconds between looks at the grant

_share = None        # (grant, want, busy, team) of this worker process, set by stsbot/elastic.py
_partial = None      # Path of the kept results
_spare: dict = {}    # id of a worker's context -> helper contexts an earlier piece left
_last = None         # (core seconds, most threads at once) of the last Team


class Yield(BaseException):
    """The job lost the core this piece ran on; the piece's finished tasks are kept."""


def attach(share, out_dir) -> None:
    """Called by an elastic worker process at its start."""
    global _share, _partial
    _share, _partial = share, (Path(out_dir) / PARTIAL if out_dir else None)


def take_last():
    """(core seconds, most threads at once) of the piece just computed, helpers included; None without a Team."""
    global _last
    x, _last = _last, None
    return x


def forget(out_dir, key: str) -> None:
    """Drop a piece's kept results (done here, or by another machine)."""
    try:
        (Path(out_dir) / PARTIAL / f"{key}.jsonl").unlink()
    except OSError:
        pass


def digest(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Task:
    def __init__(self, tag, fn, cache):
        self.tag, self.fn, self.cache = tag, fn, cache
        self.state, self.result, self.error = "queued", None, None
        self.seconds = 0.0  # core seconds of its own code (not of tasks it ran while waiting)


def alone() -> "Team":
    """A Team without helpers or kept results, for a caller outside an elastic piece."""
    return Team(None, None, share=False)


def twin(policy):
    """A helper's own copy of a decision policy: the same nets and settings, nothing noted from a game."""
    import copy
    if policy is None:
        return None
    p = copy.copy(policy)
    p.capture, p.snaps = None, {}
    p.reset()
    return p


class Team:
    def __init__(self, ctx, clone, key: str = "", guard: str = "", share=None, partial=None):
        self.ctx, self.clone = ctx, clone
        self.share = None if share is False else share if share is not None else _share
        self.partial = None if share is False else Path(partial) if partial else _partial
        self.cond = threading.Condition()
        self.queue: list[Task] = []
        self.helpers = 0        # helper threads alive
        self.busy = 1           # threads computing now (the main one is)
        self.ended = False
        self.yielding = False
        self.seconds = 0.0
        self.peak = 1
        self.local = threading.local()
        self.key = key
        self.kept: dict = {}
        self.file = None
        if key and self.partial is not None:
            from stsbot.elastic import runtime_info
            self.guard = digest(guard, runtime_info())
            self._load()

    # ------------------------------------------------------------------------------------------ kept results
    def _load(self):
        p = self.partial / f"{self.key}.jsonl"
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue  # cut by a crash
            if r.get("guard") == self.guard:
                self.kept[r["tag"]] = (r["result"], float(r.get("s") or 0.0))
        self.path = p

    def _keep(self, task):
        if not (task.cache and self.key and self.partial is not None):
            return
        if self.file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.file = open(self.path, "a", encoding="utf-8")
            self.file.write("\n")  # the last line may have been cut by a crash
        self.file.write(json.dumps({"tag": task.tag, "guard": self.guard, "result": task.result,
                                    "s": round(task.seconds, 2)}) + "\n")
        self.file.flush()

    # ------------------------------------------------------------------------------------------------- tasks
    def submit(self, tag: str, fn, cache: bool = False) -> Task:
        t = Task(tag, fn, cache)
        if cache and tag in self.kept:
            t.result, t.seconds = self.kept[tag]
            t.state = "done"
            with self.cond:
                self.seconds += t.seconds
            return t
        with self.cond:
            self.queue.append(t)
            self._tell()
            self.cond.notify_all()
        return t

    def get(self, task: Task, ctx):
        while True:
            with self.cond:
                if task.state == "done":
                    break
                if task.state == "failed":
                    raise task.error
                self._check_yield()
                run = task if task.state == "queued" else (self.queue[0] if self.queue else None)
                if run is not None:
                    self._start(run)
                else:
                    stack = self.local.__dict__.get("stack")
                    if stack:  # the waiting is no work of the task that waits
                        stack[-1][1] += time.perf_counter() - stack[-1][0]
                    self.busy -= 1
                    self._tell()
                    self.cond.wait(TICK)
                    self.busy += 1
                    self._tell()
                    if stack:
                        stack[-1][0] = time.perf_counter()
                    continue
            self._run(run, ctx)
        return task.result

    def _start(self, task):  # under the lock
        self.queue.remove(task)
        task.state = "running"
        self._tell()

    def _run(self, task, ctx):
        stack = self.local.__dict__.setdefault("stack", [])
        now = time.perf_counter()
        if stack:  # a task this one interrupts (it waits in get): its own clock stops
            stack[-1][1] += now - stack[-1][0]
        stack.append([now, 0.0])
        try:
            task.result = task.fn(ctx)
            state = "done"
        except BaseException as e:  # noqa: BLE001 (raised where the result is asked for)
            task.error, state = e, "failed"
        now = time.perf_counter()
        t0, own = stack.pop()
        task.seconds = own + now - t0
        if stack:
            stack[-1][0] = now
        with self.cond:
            self.seconds += task.seconds
            if state == "done":
                try:
                    self._keep(task)
                except (OSError, TypeError, ValueError):
                    pass  # only a kept copy is lost
            task.state = state
            self.cond.notify_all()
        if isinstance(task.error, Yield):
            raise task.error

    # ------------------------------------------------------------------------------------------- the helpers
    def _grant(self) -> int:
        return 0 if self.share is None else int(self.share[0].value)

    def _tell(self):
        self.peak = max(self.peak, self.busy)
        if self.share is not None:
            self.share[1].value = len(self.queue)
            self.share[2].value = max(0, self.busy)

    def _check_yield(self):
        if not self.yielding and self.key and self.partial is not None and self._grant() < 0:
            self.yielding = True
            self.cond.notify_all()
        if self.yielding:
            raise Yield()

    def _helper(self):
        ctx = None
        try:
            while True:
                with self.cond:
                    if self.ended or self.yielding or self.helpers > max(0, self._grant()):
                        return
                    if not self.queue:
                        self.cond.wait(TICK)
                        continue
                    task = self.queue[0]
                    self._start(task)
                    self.busy += 1
                    self._tell()
                try:
                    if ctx is None:
                        ctx = self._helper_ctx()
                    self._run(task, ctx)
                except Yield:
                    return
                except BaseException as e:  # noqa: BLE001 (no context: the task fails where it is asked for)
                    with self.cond:
                        task.state, task.error = "failed", e
                        self.cond.notify_all()
                    return
                finally:
                    with self.cond:
                        self.busy -= 1
                        self._tell()
        finally:
            with self.cond:
                if ctx is not None:
                    _spare.setdefault(id(self.ctx), []).append(ctx)
                self.helpers -= 1
                self.cond.notify_all()

    def _helper_ctx(self):
        with self.cond:
            spare = _spare.get(id(self.ctx))
            if spare:
                return spare.pop()
        return self.clone(self.ctx)

    def _ticker(self):
        while True:
            with self.cond:
                if self.ended:
                    return
                grant = self._grant()
                while self.helpers < grant and self.helpers < len(self.queue) + self.busy - 1 and self.queue and not self.yielding:
                    self.helpers += 1
                    threading.Thread(target=self._helper, daemon=True).start()
                self.cond.wait(TICK)

    def __enter__(self):
        if self.share is not None:
            self.share[3].value = 1
            self._tell()
            threading.Thread(target=self._ticker, daemon=True).start()
        return self

    def __exit__(self, kind, exc, tb):
        global _last
        with self.cond:
            if kind is not None:
                self.queue.clear()
                self.yielding = True  # helpers end after their task, whose result is kept
            self.ended = True
            self.cond.notify_all()
            self.busy -= 1
            while self.helpers:  # a running game ends (minutes at most)
                self._tell()
                self.cond.wait(TICK)
            if self.share is not None:
                self.share[1].value = self.share[2].value = self.share[3].value = 0
        if self.file is not None:
            self.file.close()
        _last = (self.seconds, self.peak)
        return False
