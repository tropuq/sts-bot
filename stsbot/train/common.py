"""Paths, small file helpers and the run directory shared by the training processes."""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from stsbot.fileio import replace_file

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
DATA = REPO / "data" / "runs"
LOGS = REPO / "logs" / "train"


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def dump_json(path: Path, obj) -> None:
    """Write atomically, so readers never see half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    replace_file(tmp, path)


class RunLimit:
    """When a run ends. Starts as `t0 + hours` and follows `runs/<run>/control.json` while the launcher runs.

    The file holds one of `{"ends_at": "<ISO time>"}` (no zone means UTC), `{"hours": <from t0>}` or
    `{"ends_at": null}` / `{"hours": 0}` for no limit. A bad file is reported once and the old limit stays.
    """

    def __init__(self, control_path: Path, t0: float, hours: float | None):
        self.path = control_path
        self.t0 = t0
        self.ends_at = datetime.fromtimestamp(t0 + hours * 3600, timezone.utc) if hours else None
        self._last_text = None
        self.path.unlink(missing_ok=True)  # a file from an earlier launch must not cut this one short

    @property
    def hours_limit(self) -> float | None:
        return (self.ends_at.timestamp() - self.t0) / 3600 if self.ends_at else None

    def expired(self) -> bool:
        return self.ends_at is not None and time.time() > self.ends_at.timestamp()

    def poll(self) -> None:
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError:
            return
        if text == self._last_text:
            return
        self._last_text = text
        try:
            new = self.parse(text, self.t0)
        except (ValueError, TypeError, OverflowError) as e:
            print(f"{self.path.name} ignored, keeping the old limit: {e}", flush=True)
            return
        if new != self.ends_at:
            print(f"time limit changed: {self.ends_at} -> {new}", flush=True)
            self.ends_at = new

    @staticmethod
    def parse(text: str, t0: float) -> datetime | None:
        ctl = json.loads(text)
        if not isinstance(ctl, dict) or ("ends_at" in ctl) == ("hours" in ctl):
            raise ValueError('need exactly one of "ends_at" and "hours"')
        if "hours" in ctl:
            h = ctl["hours"]
            if h is None or h == 0:
                return None
            if isinstance(h, bool) or not isinstance(h, (int, float)) or h < 0:
                raise ValueError(f"bad hours: {h!r}")
            return datetime.fromtimestamp(t0 + h * 3600, timezone.utc)
        if ctl["ends_at"] is None:
            return None
        if not isinstance(ctl["ends_at"], str):
            raise ValueError(f"bad ends_at: {ctl['ends_at']!r}")
        t = datetime.fromisoformat(ctl["ends_at"])
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path) -> list:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except ValueError:  # a line being written right now
                        pass
    except OSError:
        pass
    return out


def append_jsonl(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=str) + "\n")


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def low_priority() -> None:
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)  # below normal
    else:
        os.nice(5)


class Run:
    """The directory of one training run."""

    def __init__(self, name: str):
        self.name = name
        self.dir = RUNS / name
        self.checkpoints = self.dir / "checkpoints"
        self.samples = self.dir / "samples"
        self.workers = self.dir / "workers"
        self.log = LOGS / f"{name}.jsonl"
        self.train_batch = DATA / f"{name}-train"
        self._started: datetime | None = None

    @property
    def config(self) -> dict:
        return read_json(self.dir / "config.json", {})

    def started_at(self) -> datetime:
        if self._started is None:  # read once: hours() is called for every fight
            s = self.config.get("started_at")
            if not s:
                return now_utc()
            self._started = datetime.fromisoformat(s)
        return self._started

    def hours(self) -> float:
        return (now_utc() - self.started_at()).total_seconds() / 3600.0

    def latest(self) -> dict | None:
        """{'step', 'path', 'samples', 'hours', 'beta', ...} of the newest checkpoint, or None."""
        return read_json(self.checkpoints / "latest.json")

    def stop_requested(self) -> bool:
        return (self.dir / "STOP").exists()

    def checkpoint(self, step: int) -> dict | None:
        """The checkpoints.jsonl line of that step, its path pointing into this run directory."""
        for c in read_jsonl(self.dir / "checkpoints.jsonl"):
            if c.get("step") == step:
                if not Path(c.get("path", "")).exists():
                    c["path"] = str(self.checkpoints / f"{checkpoint_label(step)}.pt")
                return c
        return None

    def eval_batch(self, step: int, testset: str | None = None, variant: str | None = None) -> Path:
        """The main test set's batch of a checkpoint; another test set's has its name at the end, and
        a variant's (another way to play, like the deeper search) has the variant after that."""
        return DATA / (f"{self.name}-eval-{step:08d}" + (f"-{testset}" if testset else "")
                       + (f"-{variant}" if variant else ""))

    def evals_file(self, testset: str | None = None, variant: bool = False) -> Path:
        """Results per checkpoint: evals.jsonl for the main test set, evals-<set>.jsonl for others,
        evals-variants.jsonl for the variants on every test set (each line names both)."""
        if variant:
            return self.dir / "evals-variants.jsonl"
        return self.dir / (f"evals-{testset}.jsonl" if testset else "evals.jsonl")


def extra_testsets(cfg: dict) -> list[str]:
    """evaluate.extra_testsets: a list, or "a,b" as --set gives it without JSON quotes."""
    extra = cfg.get("evaluate", {}).get("extra_testsets") or []
    if isinstance(extra, str):
        extra = [t.strip() for t in extra.split(",")]
    return [t for t in extra if t]


def checkpoint_label(step: int) -> str:
    return f"ckpt-{step:08d}"


def camp_device(device: str) -> str:
    """The device a camp process plays or trains on. One that should use the card and finds none
    stops with an error, so the launcher starts it again, instead of going on on the CPU: in camp4
    a worker that did that took about six CPU threads for a tenth of a worker's fights and slowed
    the other workers down (PLAN.md 14.2)."""
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("device cuda, but torch finds no GPU; to play on the CPU on purpose give "
                         "--device cpu (or start the run with --set device=cpu)")
    return device


def wait_for(pred, timeout: float, poll: float = 1.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(poll)
    return pred()
