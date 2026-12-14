"""Elastic test scripts: a pool of worker processes whose size can change while it runs.

A test script splits its work into small pieces (fights, games, seeds) and gives a function that
computes one piece. The pool hands pieces to worker processes one at a time:

    from stsbot import elastic

    def setup(ckpt):                 # once per worker process (load the network here)
        return load(ckpt)

    def work(net, item):             # one piece; must depend only on the piece (seed it from item)
        return {"won": play(net, item["fight"])}

    if __name__ == "__main__":
        items = [{"key": f"fight-{i}", "fight": i} for i in range(400)]
        results = elastic.run("data/tests/my-test", items, work, setup=setup, setup_args=(ckpt,),
                              cores=4, summary=lambda rs: f"won {sum(r['won'] for r in rs)}")

Files in the output directory:
- results.jsonl: one line per finished piece, written at once. A rerun skips pieces already there,
  so an interrupted script resumes where it stopped. Each line also names the host and the engine build
  (runtime_info(): "host", "engine"), so two arms of a paired test can be checked to have run on the same ones.
- errors.jsonl: pieces that raised (with the traceback); they are not retried by a rerun unless
  `retry_errors=True`. A worker that dies (not an exception) gets its piece retried twice. A worker whose
  setup fails is replaced by a new process, at most SETUP_RETRIES times in one run, then the run fails.
- control.json: {"cores": N}, the target number of cores. Anyone may change it while the script runs
  (`resources.py set-cores`, the scheduler, or by hand); the pool reads it after every piece and every
  few seconds. More cores start new workers; fewer let workers finish their current piece and exit.
  0 pauses the pool (all workers stop after their piece; the script waits).
- state.json: done/total, errors, target and live workers, PID, host, start, heartbeat (every few
  seconds), pace and expected end, status (running, paused, done, failed), and worker_ram_gb (the
  largest RAM a worker reported, so the scheduler knows how much RAM fewer workers give back). The
  register and the scheduler read it to see that a job is alive or has ended.
- progress.json: the job's estimate (stsbot/progress.py). A script with one run() call needs nothing: the
  pool writes it. A script that calls run() more than once must make a stsbot.progress.Progress for its
  whole work; without one, the second call says there is no estimate, because a call's end is not the job's.

A central pool (scripts/pool.py) runs one such script on many machines and hands out the pieces itself:
- feed.json in the output directory (written by the pool's driver, before the job starts and whenever it changes):
  {"keys": [...], "closed": false, "pool": {"name", "done", "total", "eta"}}. While it exists the run computes only
  the pieces in "keys" (in that order), skips the others, keeps its workers when the list runs dry and waits for
  more, and ends when "closed" is true and its pieces are done. A piece taken out of "keys" is not started (one in
  progress finishes). Pieces in "stop" (another machine has done them, or the pool has ended) are dropped also in
  progress: their worker process is killed and a new one takes its place when there is work (until 2026-12-02 a machine
  ended every piece it had begun: 7 cores on pieces nobody needed at g2g30's end, 8 hours on one of g2a30's). The job's
  estimate is then the pool's ("pool"), not this machine's.
- STS_ELASTIC_LIST=<file> in the environment: run() writes the piece keys there ({"keys": [...]}) and exits, without
  computing anything or touching the output directory: the driver learns the pieces of a command this way.

Cores a piece cannot use (stsbot/spread.py): work that splits its piece into tasks with spread.Team gets helper threads on
the cores of the target that no piece needs (the pool's tail), and with fewer cores than running pieces for YIELD_AFTER
seconds the newest such pieces stop after their current task (their results are kept) and go back first in the line.
state.json's "can_use" says how many cores the run could use now; the feed's "left" counts them too.

Every process runs at low priority (BelowNormal on Windows, nice 10 on Linux) with one thread for
PyTorch and BLAS (`threads` per worker; cores = workers * threads), so a test never starves training.
Progress lines with the time go to stdout with flush every `log_every` seconds.

A piece's result must not depend on how many workers run or which other pieces share a worker:
seed everything from the piece, and if fights are batched together on the GPU for speed, make the
whole batch one piece (results of a fight can change with the rows it shares a network call with).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import socket
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta
from multiprocessing.connection import wait
from pathlib import Path

from stsbot import progress, spread
from stsbot.fileio import replace_file, replace_status_file

POLL_S = 5.0
YIELD_AFTER = 60.0  # seconds with more running pieces than cores before pieces give their cores back
FEED = "feed.json"  # a central pool hands out the pieces (scripts/pool.py)
LIST_ENV = "STS_ELASTIC_LIST"
RETRIES = 2
SETUP_RETRIES = 8
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
_calls = 0  # run() calls of this process: one call's end is the job's end only when it is the only one


def lower_priority() -> None:
    """BelowNormal on Windows, nice >= 10 on Linux, for this process (children inherit it)."""
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
    else:
        try:
            if os.getpriority(os.PRIO_PROCESS, 0) < 10:
                os.setpriority(os.PRIO_PROCESS, 0, 10)
        except OSError:
            pass


_RUNTIME: dict | None = None


def runtime_info() -> dict:
    """Where and with what a piece ran: the host and the engine build (first 8 hex digits of the sha1 of the
    `slaythespire` module file; "" when it is not installed). Written into every results.jsonl record and state.json, so
    that two arms of a paired test can be checked to have run on the same host with the same build (GPT 6.2 Astra's
    audit, 2026-12-02: 448 of 576 pairs on different machines differed before the first changed decision)."""
    global _RUNTIME
    if _RUNTIME is None:
        engine = ""
        try:
            import hashlib
            import importlib.util
            spec = importlib.util.find_spec("slaythespire")
            if spec and spec.origin and os.path.isfile(spec.origin):
                with open(spec.origin, "rb") as f:
                    engine = hashlib.sha1(f.read()).hexdigest()[:8]
        except Exception:
            pass
        _RUNTIME = {"host": socket.gethostname(), "engine": engine}
    return _RUNTIME


def process_ram_gb() -> float:
    """This process's resident memory (working set on Windows), in GB."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (f, ctypes.c_size_t) for f in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                   "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                   "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            c = Counters()
            c.cb = ctypes.sizeof(c)
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = wintypes.HANDLE  # a 64-bit handle, not a C int
            k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            if not k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return 0.0
            return c.WorkingSetSize / 1e9
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (OSError, ValueError, AttributeError):
        return 0.0


def limit_threads(threads: int) -> None:
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)


def _worker(conn, setup, setup_args, work, threads, report_ram=False, share=None, out_dir=None):
    # report_ram: add this process's RAM to every message. Off by default, so a pool started with older code
    # (which reads 4-element messages) still understands workers started after an update.
    lower_priority()
    spread.attach(share, out_dir)
    for v in THREAD_VARS:
        os.environ[v] = str(threads)
    start_trimmer()
    try:
        ctx = setup(*setup_args) if setup else None
    except BaseException:
        conn.send(("setup", None, traceback.format_exc(), 0.0) + ((0.0,) if report_ram else ()))
        return
    try:
        while True:
            limit_threads(threads)
            msg = conn.recv()
            if msg is None:
                return
            key, item = msg
            t0 = time.perf_counter()
            try:
                out = ("ok", key, work(ctx, item) if setup else work(item), time.perf_counter() - t0)
            except spread.Yield:
                out = ("yield", key, None, time.perf_counter() - t0)
            except Exception:
                out = ("err", key, traceback.format_exc(), time.perf_counter() - t0)
            last = spread.take_last()  # core seconds, its helpers' too: what the pool's speeds are measured on
            if last is not None:
                out = (*out[:3], last[0])
            _trim_memory()
            ram = process_ram_gb() / (last[1] if last else 1)  # a core's share
            conn.send(out + ((ram,) if report_ram else ()))
    except (EOFError, OSError, KeyboardInterrupt):
        return  # the main process is gone


_LIBC = None


def _malloc_trim() -> None:
    global _LIBC
    if _LIBC is None:
        import ctypes
        _LIBC = ctypes.CDLL("libc.so.6")
    _LIBC.malloc_trim(0)


def _trim_memory() -> None:
    """Release unused glibc heap pages back to the OS on Linux after a piece finishes."""
    if sys.platform != "linux":
        return
    try:
        import gc
        gc.collect()
        _malloc_trim()
    except Exception:
        pass


TRIM_EVERY = 120.0  # seconds; STSBOT_TRIM_EVERY=0 turns it off


def start_trimmer() -> None:
    """Linux: a thread of the worker gives the free holes inside the heap back to the OS every TRIM_EVERY seconds while
    a piece runs. A piece of act 2 data lasts hours, the search trees of its fights come and go, and the trim after a
    piece alone left 0.6-0.7 GB of holes in a process of 1.0-1.6 GB (read from live workers, 2026-12-03). It frees
    memory nobody holds: a start played with and without it gave the same games."""
    if sys.platform != "linux":
        return
    try:
        every = float(os.environ.get("STSBOT_TRIM_EVERY", TRIM_EVERY))
    except ValueError:
        every = TRIM_EVERY
    if every <= 0:
        return

    def loop():
        while True:
            time.sleep(every)
            try:
                _malloc_trim()  # ctypes releases the GIL
            except Exception:
                return

    threading.Thread(target=loop, name="malloc-trim", daemon=True).start()


def _thread_worker(wid, in_q, done_q, shared, thread_setup, work, has_setup, threads):
    try:
        ctx = thread_setup(shared) if thread_setup is not None else shared
    except BaseException:
        done_q.put((wid, "setup", None, traceback.format_exc(), 0.0, process_ram_gb()))
        return
    while True:
        msg = in_q.get()
        if msg is None:
            return
        key, item = msg
        t0 = time.perf_counter()
        try:
            limit_threads(threads)
            out = ("ok", key, work(ctx, item) if has_setup else work(item), time.perf_counter() - t0)
        except Exception:
            out = ("err", key, traceback.format_exc(), time.perf_counter() - t0)
        _trim_memory()
        done_q.put((wid, *out, process_ram_gb()))


def _dump(path: Path, obj, status: bool = False) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    (replace_status_file if status else replace_file)(tmp, path)


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line cut by a crash: that piece runs again
    return out


def read_cores(out_dir, default: int) -> int:
    try:
        return max(0, int(json.loads((Path(out_dir) / "control.json").read_text(encoding="utf-8"))["cores"]))
    except (OSError, ValueError, KeyError, TypeError):
        return default


def set_cores(out_dir, cores: int) -> None:
    _dump(Path(out_dir) / "control.json", {"cores": int(cores), "set_at": datetime.now().isoformat(timespec="seconds")})


def _alive_elsewhere(state: dict) -> bool:
    """Another live run of this directory (same host, its PID alive, a fresh heartbeat)."""
    if state.get("status") not in ("running", "paused", "waiting") or state.get("host") != socket.gethostname():
        return False
    try:
        beat = datetime.fromisoformat(state["heartbeat"])
    except (KeyError, ValueError):
        return False
    if datetime.now() - beat > timedelta(minutes=2) or state.get("pid") == os.getpid():
        return False
    if sys.platform == "win32":
        return True  # a fresh heartbeat is enough there
    try:
        os.kill(int(state["pid"]), 0)
        return True
    except (OSError, ValueError, KeyError):
        return False


class Feed:
    """The pieces a central pool hands this run (feed.json, see the module's text)."""

    def __init__(self, path: Path, by_key: dict):
        self.path, self.by_key = path, by_key
        self.data: dict = {}
        self.keys: list = []
        self.closed = False
        self.stop: set = set()
        self.mtime = None
        self.unknown: set = set()

    def read(self) -> bool:
        """Read the file again if it changed; True when it did."""
        try:
            m = self.path.stat().st_mtime_ns
            if m == self.mtime:
                return False
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False  # being replaced: the next look reads it
        self.mtime, self.data = m, data
        self.keys = [str(k) for k in data.get("keys") or []]
        self.closed = bool(data.get("closed"))
        self.stop = {str(k) for k in data.get("stop") or []}
        new = {k for k in self.keys if k not in self.by_key} - self.unknown
        if new:
            self.unknown |= new
            print(f"[{datetime.now():%H:%M:%S}] feed: {len(new)} key(s) not among this run's pieces, skipped: "
                  + ", ".join(sorted(new)[:5]), flush=True)
        return True

    def todo(self, results: dict, errors: dict, running: set) -> list:
        """The stack of pieces to start (pop() from the end keeps the feed's order)."""
        out = [(k, self.by_key[k]) for k in self.keys
               if k in self.by_key and k not in results and k not in errors and k not in running and k not in self.stop]
        out.reverse()
        return out


def run(out_dir, items: list[dict], work, setup=None, setup_args: tuple = (), cores: int = 1,
        threads: int = 1, key=None, summary=None, log_every: float = 60.0, retry_errors: bool = False,
        name: str | None = None, piece_timeout: float | None = None,
        threaded: bool = False, thread_setup=None) -> dict:
    """Compute work for every item with an elastic pool; return {key: result} for all finished pieces.

    items: JSON-serializable pieces; key(item) (default item["key"]) names each one, unique and stable
    across reruns. work(ctx, item) with setup, else work(item); both must be module-level functions
    (worker processes import them). cores: the target when control.json does not exist yet.
    summary(results) -> str: a preliminary result for the progress lines (main process).
    piece_timeout: optional elapsed seconds from dispatch (including worker setup). An overdue
    piece is recorded as an error, and a fresh worker can take the next piece.
    threaded: run workers as threads in this process instead of child processes, calling setup() once
    and sharing PyTorch/networks across workers (optional thread_setup(shared) builds per-thread state)."""
    if piece_timeout is not None and not 0 < piece_timeout < float("inf"):
        raise ValueError("piece_timeout must be positive and finite")
    global _calls
    _calls += 1
    out = Path(out_dir)
    key = key or (lambda it: it["key"])
    if os.environ.get(LIST_ENV):  # the pool's driver asks only for the piece keys
        keys = [str(key(it)) for it in items]
        if len(set(keys)) != len(keys):
            raise ValueError("piece keys must be unique")
        Path(os.environ[LIST_ENV]).write_text(json.dumps({"keys": keys, "out": str(out)}), encoding="utf-8")
        raise SystemExit(0)
    out.mkdir(parents=True, exist_ok=True)
    lower_priority()
    for v in THREAD_VARS:
        os.environ.setdefault(v, str(threads))
    state_path = out / "state.json"
    try:
        old = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    if _alive_elsewhere(old):
        raise SystemExit(f"{out} is already being computed by PID {old.get('pid')} (state.json)")
    if not (out / "control.json").exists():
        set_cores(out, cores)

    keys = [str(key(it)) for it in items]
    if len(set(keys)) != len(keys):
        raise ValueError("piece keys must be unique")
    results = {r["key"]: r["result"] for r in _read_jsonl(out / "results.jsonl")}
    errors = {r["key"]: r for r in _read_jsonl(out / "errors.jsonl")}
    if retry_errors:
        errors = {}
    todo = [(k, it) for k, it in zip(keys, items) if k not in results and k not in errors]
    total = len(items)
    done0 = total - len(todo)
    todo.reverse()  # pop() from the end keeps the given order
    retries: dict[str, int] = {}
    feed = Feed(out / FEED, dict(zip(keys, items))) if (out / FEED).exists() else None
    if feed is not None:
        feed.read()
        todo = feed.todo(results, errors, set())
        done0 = sum(k in results for k in keys)

    ctx = None if threaded else mp.get_context("spawn")
    workers: dict = {}  # conn (or wid in threaded mode) -> {"proc"/"thread", "in_q", "piece"}
    worker_ram = 0.0     # the largest RAM one worker reported (GB); marginal per thread in threaded mode
    peak_workers = 0
    done_q = queue.Queue() if threaded else None
    next_wid = 0
    shared = None
    base_ram = 0.0
    if threaded:
        for v in THREAD_VARS:
            os.environ[v] = str(threads)
        limit_threads(threads)
        shared = setup(*setup_args) if setup else None
        limit_threads(threads)
        base_ram = process_ram_gb()
    t_start = datetime.now()
    t0 = time.monotonic()
    outer = progress.current  # the script's own estimate of the whole job, if it made one
    pace = progress.Progress(out, total, unit="pieces", done=done0, name=name or out.name,
                             own=outer is None and _calls == 1 and feed is None, whole_job=False, log_every=float("inf"))
    if outer is None and _calls > 1:
        pace.own = True
        pace.note = "several elastic.run calls and no stsbot.progress.Progress: a call's end is not the job's"
        pace.write()
    last_log = 0.0
    last_state = 0.0
    status = "running"
    label = name or out.name
    res_f = open(out / "results.jsonl", "a", encoding="utf-8")
    err_f = open(out / "errors.jsonl", "a", encoding="utf-8")

    def busy():
        return sum(1 for w in workers.values() if w["piece"] is not None)

    def can_use():
        """Cores the run could use now: its pieces, running ones by their tasks (spread)."""
        n = len(todo)
        for w in workers.values():
            if w["piece"] is not None:
                sh = w.get("share")
                n += max(1, sh[1].value + sh[2].value) if sh and sh[3].value else 1
        return n

    def share_cores(tw):
        """Cores nobody's piece needs go to the helpers of the running pieces; above the target the newest give way."""
        nonlocal over_since
        running = [w for w in workers.values() if w["piece"] is not None and w.get("share")]
        over = busy() - tw
        if over > 0:
            over_since = over_since or time.monotonic()
        else:
            over_since = None
        grants = {id(w): 0 for w in running}
        if over_since and time.monotonic() - over_since >= YIELD_AFTER:
            for w in sorted((w for w in running if w["share"][3].value), key=lambda w: -w.get("since", 0))[:over]:
                grants[id(w)] = -1
        free = tw - busy() - len(todo)
        cap = {id(w): w["share"][1].value + max(0, w["share"][2].value - 1) for w in running if w["share"][3].value}
        while free > 0 and any(grants[i] < c for i, c in cap.items()):
            for i, c in sorted(cap.items(), key=lambda x: -x[1]):
                if free > 0 and grants[i] < c:
                    grants[i] += 1
                    free -= 1
        for w in running:
            w["share"][0].value = grants[id(w)]

    def drop(conn, why):
        """Kill a worker in the middle of its piece."""
        w = workers.pop(conn)
        w["proc"].kill()
        w["proc"].join()
        conn.close()
        print(f"[{datetime.now():%H:%M:%S}] {w['piece'][0]}: {why}", flush=True)

    def write_state(target, final=False):
        n = sum(k in results for k in keys)  # the output directory may hold earlier calls' pieces
        rate = pace.per_min()
        job_end = pace.state()["eta"] if outer is None else None  # the whole job's end; with `outer` in progress.json
        pace.write()
        if outer is not None:
            outer.write()
        extra = {}
        if feed is not None:  # the pool's numbers: this machine's part changes as the driver hands out pieces
            pool = feed.data.get("pool") or {}
            job_end = pool.get("eta")
            extra = {"feed": {"closed": feed.closed, "keys": len(feed.keys), "left": can_use(), "pool": pool}}
            _dump(out / progress.FILE, {
                "name": label, "status": status, "unit": "pieces", "done": pool.get("done", n), "total": pool.get("total", total),
                "phase": f"pool {pool.get('name', '?')}: {n} here, {len(todo) + busy()} handed out",
                "per_min": pool.get("per_min") or rate, "eta": job_end, "marks": {},
                "note": None if job_end else "the pool has no estimate yet", "started": t_start.isoformat(timespec="seconds"),
                "heartbeat": datetime.now().isoformat(timespec="seconds"), "pid": os.getpid(), "host": socket.gethostname()},
                status=True)
        st = {"name": label, "status": status, "done": n, "errors": len(errors), "total": total, **extra,
              "cores_target": target, "threads": threads, "workers": len(workers), "busy": busy(), "can_use": can_use(),
              "running": sorted(w["piece"][0] for w in workers.values() if w["piece"] is not None),
              "pid": os.getpid(), "host": socket.gethostname(), "engine": runtime_info()["engine"],
              "started": t_start.isoformat(timespec="seconds"),
              "heartbeat": datetime.now().isoformat(timespec="seconds"), "per_min": rate, "eta": job_end,
              "worker_ram_gb": round(worker_ram, 3), "argv": sys.argv,
              **({"threaded": True, "process_ram_gb": round(process_ram_gb(), 3)} if threaded else {})}
        _dump(state_path, st, status=True)  # the next write refreshes it
        return st

    def log(target):
        st = write_state(target)
        eta = st["eta"][11:16] if st["eta"] else "?"
        speed = f"{st['per_min']:.2f}/min" if st["per_min"] else "?/min"
        prelim = ""
        if summary and results:
            try:
                prelim = f"; {summary(list(results.values()))}"
            except Exception as e:
                prelim = f"; summary failed: {type(e).__name__}: {e}"
        print(f"[{datetime.now():%H:%M:%S}] {label}: {st['done']}/{total} done, {st['errors']} errors, "
              f"{len(workers)} workers (target {max(1, target // threads) if target else 0}), {speed}, "
              + (f"whole job: {outer.line()}" if outer is not None else f"end ~{eta}") + prelim, flush=True)

    def stop(conn):
        w = workers.pop(conn)
        if threaded:
            w["in_q"].put(None)
            w["thread"].join(timeout=30)
            return
        if w["proc"].is_alive():
            try:
                conn.send(None)
            except OSError:
                pass
            w["proc"].join(timeout=30)
            if w["proc"].is_alive():
                w["proc"].kill()
        conn.close()

    print(f"[{datetime.now():%H:%M:%S}] {label}: {total} pieces, {done0} already done, output {out}", flush=True)
    target = read_cores(out, cores)
    setup_failures = 0
    over_since = None
    try:
        while todo or busy() or (feed is not None and not feed.closed):
            target = read_cores(out, target)
            tw = max(1, target // threads) if target else 0
            waiting = False
            if feed is not None:
                if feed.read():
                    for conn, w in list(workers.items()):
                        if not threaded and w["piece"] is not None and w["piece"][0] in feed.stop and not conn.poll():
                            spread.forget(out, w["piece"][0])
                            drop(conn, "not needed any more (the pool has it), dropped")
                    todo = feed.todo(results, errors, {w["piece"][0] for w in workers.values() if w["piece"]})
                waiting = not feed.closed and not todo and not busy()
            want = keep = min(tw, len(todo) + busy())
            if feed is not None:
                if not feed.closed:
                    keep = tw  # idle workers stay (their setup is done) while more pieces may come
            status = "paused" if target == 0 and not busy() else "waiting" if waiting else "running"
            # grow: new workers get a piece once their setup is done (first message goes out at once)
            while len(workers) < want and todo:
                if threaded:
                    wid = next_wid
                    next_wid += 1
                    in_q = queue.Queue()
                    th = threading.Thread(
                        target=_thread_worker,
                        args=(wid, in_q, done_q, shared, thread_setup, work, setup is not None, threads),
                        daemon=True,
                    )
                    th.start()
                    workers[wid] = {"thread": th, "in_q": in_q, "piece": None}
                else:
                    a, b = ctx.Pipe()
                    share = tuple(ctx.Value("i", 0, lock=False) for _ in range(4))  # spread: grant, want, busy, in a Team
                    p = ctx.Process(target=_worker, args=(b, setup, setup_args, work, threads, True, share, str(out)), daemon=True)
                    p.start()
                    b.close()
                    workers[a] = {"proc": p, "piece": None, "share": share}
            # hand out pieces to idle workers; extra idle workers above the target exit
            for conn, w in list(workers.items()):
                if w["piece"] is None:
                    if len(workers) > keep or (not todo and keep == want):
                        stop(conn)
                    elif todo:
                        w["piece"] = todo.pop()
                        w["since"] = time.monotonic()
                        if piece_timeout is not None:
                            w["dispatched"] = time.monotonic()
                        if threaded:
                            w["in_q"].put(w["piece"])
                        else:
                            conn.send(w["piece"])
            if not threaded:
                share_cores(tw)
            now = time.monotonic()
            if now - last_log >= log_every:
                last_log = now
                last_state = now
                log(target)
            elif now - last_state >= POLL_S:
                last_state = now
                write_state(target)
            if not workers:
                time.sleep(POLL_S)  # paused
                continue
            if threaded:
                events = []
                try:
                    events.append(done_q.get(timeout=POLL_S))
                    while True:
                        events.append(done_q.get_nowait())
                except queue.Empty:
                    pass
                for wid, kind, k, payload, secs, ram in events:
                    if wid not in workers:
                        continue
                    w = workers[wid]
                    if kind == "setup":
                        workers.pop(wid)
                        setup_failures += 1
                        if setup_failures > SETUP_RETRIES:
                            raise RuntimeError(f"worker setup failed:\n{payload}")
                        if w["piece"] is not None:
                            todo.append(w["piece"])
                        print(f"[{datetime.now():%H:%M:%S}] worker setup failed ({setup_failures}/{SETUP_RETRIES}), starting a new one: "
                              f"{payload.strip().splitlines()[-1]}", flush=True)
                        continue
                    w["piece"] = None
                    peak_workers = max(peak_workers, len(workers))
                    # Marginal RAM per thread above the shared base, divided by peak threads so shrinking
                    # workers does not artificially inflate worker_ram_gb (glibc keeps arena pages).
                    worker_ram = max(worker_ram, max(0.15, (ram - base_ram) / max(1, peak_workers)))
                    t = datetime.now().isoformat(timespec="seconds")
                    if kind == "ok":
                        results[k] = payload
                        res_f.write(json.dumps({"key": k, "result": payload, "s": round(secs, 3), "t": t, **runtime_info()}) + "\n")
                        res_f.flush()
                        pace.step()
                    else:
                        errors[k] = {"key": k, "error": payload, "t": t}
                        err_f.write(json.dumps(errors[k]) + "\n")
                        err_f.flush()
                        pace.step()
                        print(f"[{datetime.now():%H:%M:%S}] {k} failed:\n{payload}", flush=True)
                continue
            ready = wait(list(workers) + [w["proc"].sentinel for w in workers.values()], timeout=POLL_S)
            for r in ready:
                conn = r if r in workers else next((c for c, w in workers.items() if w["proc"].sentinel == r), None)
                if conn is None or conn not in workers:
                    continue
                w = workers[conn]
                try:
                    if not conn.poll():
                        raise EOFError
                    kind, k, payload, secs, ram = conn.recv()
                except (EOFError, OSError):
                    # the worker died: its piece goes back to the queue (at most RETRIES times)
                    piece = w["piece"]
                    workers.pop(conn)
                    conn.close()
                    if piece is not None:
                        k = piece[0]
                        retries[k] = retries.get(k, 0) + 1
                        if retries[k] <= RETRIES:
                            todo.append(piece)
                            print(f"[{datetime.now():%H:%M:%S}] worker died on {k}; retrying", flush=True)
                        else:
                            errors[k] = {"key": k, "error": "worker died", "t": datetime.now().isoformat()}
                            err_f.write(json.dumps(errors[k]) + "\n")
                            err_f.flush()
                    continue
                if kind == "setup":
                    # A new process can do what this one could not: a process that missed the card keeps
                    # missing it, however long it waits (CLAUDE.md, pitfalls). Its piece was never started.
                    workers.pop(conn)
                    conn.close()
                    setup_failures += 1
                    if setup_failures > SETUP_RETRIES:
                        raise RuntimeError(f"worker setup failed:\n{payload}")
                    if w["piece"] is not None:
                        todo.append(w["piece"])
                    print(f"[{datetime.now():%H:%M:%S}] worker setup failed ({setup_failures}/{SETUP_RETRIES}), starting a new one: "
                          f"{payload.strip().splitlines()[-1]}", flush=True)
                    continue
                piece, w["piece"] = w["piece"], None
                worker_ram = max(worker_ram, ram)
                t = datetime.now().isoformat(timespec="seconds")
                if kind == "yield":  # its core went to another job: first in the line, from its kept results
                    if feed is None or k in feed.keys:
                        todo.append(piece)
                    print(f"[{datetime.now():%H:%M:%S}] {k}: gave its core back, its finished tasks are kept", flush=True)
                    continue
                spread.forget(out, k)
                if kind == "ok":
                    results[k] = payload
                    res_f.write(json.dumps({"key": k, "result": payload, "s": round(secs, 3), "t": t, **runtime_info()}) + "\n")
                    res_f.flush()
                    pace.step()
                else:
                    errors[k] = {"key": k, "error": payload, "t": t}
                    err_f.write(json.dumps(errors[k]) + "\n")
                    err_f.flush()
                    pace.step()
                    print(f"[{datetime.now():%H:%M:%S}] {k} failed:\n{payload}", flush=True)
            if piece_timeout is not None:
                now = time.monotonic()
                for conn, w in list(workers.items()):
                    if w["piece"] is None or now - w["dispatched"] < piece_timeout or conn.poll():
                        continue
                    k = w["piece"][0]
                    w["proc"].kill()
                    w["proc"].join()
                    workers.pop(conn)
                    conn.close()
                    message = f"piece exceeded {piece_timeout:g}s since dispatch"
                    errors[k] = {"key": k, "error": message, "t": datetime.now().isoformat()}
                    err_f.write(json.dumps(errors[k]) + "\n")
                    err_f.flush()
                    pace.step()
                    print(f"[{datetime.now():%H:%M:%S}] {k} failed: {message}", flush=True)
        status = "done"
    except BaseException:
        status = "failed"
        raise
    finally:
        for conn in list(workers):
            stop(conn)
        res_f.close()
        err_f.close()
        pace.status = status
        log(target)
    return results
