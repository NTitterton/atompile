"""Cooperative CPU measurements with independently checkable receipts."""

from __future__ import annotations

import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from atompile.fetch import atomic_json


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


@contextmanager
def lock(path, *, wait=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def ensure(path, value, create=False):
    if create and not path.exists():
        atomic_json(path, value)
    if load(path) != value:
        raise ValueError(f"Mismatched record in {path}")


def collect(folder, header, tasks, one, workers):
    """Locks are released by the OS on interruption. Only verification requires every row."""
    meta = folder / "run.json"
    if workers:
        with lock(folder / ".run.lock"):
            ensure(meta, header, create=True)
    ensure(meta, header)
    if len(tasks) != len(set(tasks)) or not tasks or not 0 <= workers <= 12:
        raise ValueError("Expected distinct measurement jobs")
    if not workers:
        return [one(task, False) for task in tasks]

    def work(i):
        with lock(folder / "locks" / f"{i:06d}", wait=False) as held:
            return held and one(tasks[i], True) is not None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        count = 0
        for i, done in enumerate(pool.map(work, range(len(tasks))), 1):
            count += int(done)
            if i % 25 == 0 or i == len(tasks):
                print(count, "checked here after", i, "of", len(tasks), flush=True)
    return None
