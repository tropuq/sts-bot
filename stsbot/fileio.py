"""File replacement and JSON files that survive Windows readers.

On Windows os.replace fails with "Access is denied" while any other process has the target open
(Python opens files without FILE_SHARE_DELETE), for example the dashboard reading progress.json at
that moment. Readers hold such files for microseconds, so retrying for a moment is enough.
"""
from __future__ import annotations

import json
import os
import sys
import time


def replace_file(src, dst, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    delay = 0.005
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(delay)
            delay = min(0.2, delay * 2)


def replace_status_file(src, dst, timeout_s: float = 10.0) -> bool:
    """replace_file for status files (progress.json, an elastic job's state.json), which the next write refreshes.

    A reader that holds the file longer than the timeout (on a machine that pages heavily, PLAN.md 14.2, part 11,
    2026-11-17 14:44) skips this one write instead of ending a job of many hours."""
    try:
        replace_file(src, dst, timeout_s)
        return True
    except PermissionError as e:
        print(f"warning: {dst} not replaced this time ({e})", file=sys.stderr, flush=True)
        try:
            os.remove(src)
        except OSError:
            pass
        return False


def read_json(path, default=None):
    """The JSON in path, or default when the file is missing or does not parse (a half-written file)."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_text(path, text: str, timeout_s: float = 10.0) -> None:
    """Write text to path through a temporary file of this process and replace_file: readers never see half of it."""
    path = os.fspath(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    replace_file(tmp, path, timeout_s)


def write_json(path, data, indent=1, ensure_ascii=False, timeout_s: float = 10.0) -> None:
    """write_text of the JSON of data."""
    write_text(path, json.dumps(data, ensure_ascii=ensure_ascii, indent=indent), timeout_s)
