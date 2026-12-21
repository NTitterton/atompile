"""Bind five-probe inputs to the Full Turns schedule without opening any held-out grades."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import probe_game as pg
from nanollm.gears import probe_picker as cpu
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CONFIG = ROOT / "configs/five-probes.json"
PIN = "82cdde34ef7146d41ee56633d9401153d3d97f96ac3795b6d60a8cf976b1925c"
INPUTS = "probe-inputs.json"
BUNDLE = Path("artifacts/experiments/full-turns")
CACHE = Path("runs/full-inputs")


def read(path):
    return json.loads(Path(path).read_bytes())


def settings():
    cfg = read(CONFIG)
    if (
        digest(CONFIG) != PIN
        or cfg["parent"] != digest(CONFIG.with_name("full-policy.json"))
        or cfg["schedule"] != digest(REPORTS / "full-menu.json")
        or cfg["seeds"] != list(pg.SEEDS)
        or cfg["inputs"] != list(pg.MODES)
        or cfg["objectives"] != list(pg.STAGES)
        or cfg["conditions"] != pg.TRIALS
        or cfg["decisions"] != pg.CALLS
        or cfg["outcomes"] != list(ta.CASES)
        or cfg["architecture"]["width"] != cpu.WIDTH
        or len(pg.coords.REQUEST_FEATURES) != 33
        or len(pg.coords.MOVE_FEATURES) != 8
    ):
        raise ValueError("Inconsistent five-probe game")
    return cfg


def save(path, record):
    if not path.exists():
        atomic_json(path, record)
    if path.is_symlink() or read(path) != record:
        raise ValueError(f"Changed file at {path}")


def store(path, data):
    """Commit a complete binary once. Concurrent runs must agree byte for byte."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(data)
            tmp.flush()
            with contextlib.suppress(FileExistsError):
                path.hardlink_to(tmp.name)
    pin = hashlib.sha256(data).hexdigest()
    if path.is_symlink() or digest(path) != pin:
        raise ValueError(f"Different bytes at {path}")
    return pin


def weight(mode, stage):
    if mode not in pg.MODES or stage not in pg.STAGES:
        raise ValueError("Unregistered searcher")
    return f"probe-{mode}-{stage}.safetensors"


class Source:
    """The cache and a restored public snapshot must yield the same input arrays."""

    def __init__(self, *, cache=None, dataset=None, sha256=None, reports=REPORTS):
        self.cfg = settings()
        self.reports = reports
        if cache is not None:
            if dataset is not None or sha256 is not None:
                raise ValueError("Pass either a cache or a snapshot")
            self.snapshot = None
            self.cache = cache
        else:
            pin = sha256 or read(reports / "full-turns.json")["sha256"]
            self.snapshot = Snapshot(dataset or BUNDLE, sha256=pin)

    def _table(self, role, name):
        if role not in ta.ROLES or name not in ("prompts", "states", "short", "cycles"):
            raise ValueError("Unknown role or field")
        if name == "cycles" and role not in ("train", "play"):
            raise ValueError("No validation or test grades for fitting or selecting moves")
        if self.snapshot is not None:
            return ta.read(self.snapshot, role, name)
        key = {"states": "states", "prompts": "states", "short": "short", "cycles": "train"}[name]
        report = read(self.reports / f"full-{key}.json")
        expected = report["roles"][role][name]
        path = self.cache / name / (role + ".parquet")
        if (
            report["protocol"] != self.cfg["parent"]
            or digest(path) != expected["sha256"]
            or expected["rows"] != ta.SIZES[role]
        ):
            raise ValueError("Unexpected Full Turns input")
        table = pq.ParquetFile(path).read(use_threads=False)
        if len(table) != expected["rows"] or table.schema != ta.schema(name):
            raise ValueError("Wrong input schema")
        return table

    def inputs(self, role, *, verify=True):
        rows = self._table(role, "prompts").to_pylist()
        ids = [r["id"] for r in rows]
        short = ta.unpack("short", self._table(role, "short"), ids)
        states = ta.unpack("states", self._table(role, "states"), ids)
        x = pg.Inputs.make(rows, short, states["hidden"])
        if verify and proof(x) != read(self.reports / INPUTS)["roles"][role]:
            raise ValueError("Changed observations")
        return x

    def fitting(self, role):
        if role not in ("train", "play"):
            raise ValueError("Use train or play")
        x = self.inputs(role)
        ids = [r["id"] for r in x.questions]
        scores = ta.unpack("cycles", self._table(role, "cycles"), ids)
        game = ta.Game(x.questions, scores["delivery"], scores["passed"])
        x.training(game, role)
        return x, game


def proof(x):
    return dict(
        requests=len(x),
        meshes=sorted({r["mesh"] for r in x.questions}),
        contexts=sorted({r["cohort"] for r in x.questions}),
        proposals=len(x) * ta.N,
        short_trials=len(x) * ta.N * pg.TRIALS,
        arrays=x.identity(),
        prompts=fingerprint(x.questions),
    )


def inventory(source):
    out = {}
    seen = set()
    for role in ta.ROLES:
        data = source.inputs(role, verify=False)
        ids = {q["id"] for q in data.questions}
        if seen & ids or len(data) != ta.SIZES[role]:
            raise ValueError("Overlapping or incomplete prompts")
        seen.update(ids)
        out[role] = proof(data)
    train, play, v, t = (set(out[r]["meshes"]) for r in ta.ROLES)
    if train != play or len(train) != 5 or len(v) != 2 or len(t) != 3 or len(train | v | t) != 10:
        raise ValueError("Wrong pair partition")
    return dict(protocol=PIN, schedule=source.cfg["schedule"], roles=out)


def options(p):
    p.add_argument("--dataset", type=Path, help="Verified Full Turns snapshot")
    p.add_argument("--sha256", help="Override the expected snapshot manifest digest")
    p.add_argument(
        "--cache", type=Path, help="Use the simulation workspace with published input receipts"
    )
    p.add_argument("--reports", type=Path, default=REPORTS)


def reader(a):
    return Source(cache=a.cache, dataset=a.dataset, sha256=a.sha256, reports=a.reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--out", type=Path, default=REPORTS / INPUTS)
    a = p.parse_args()
    result = inventory(reader(a))
    save(a.out, result)
    print(sum(r["requests"] for r in result["roles"].values()), "requests", digest(a.out))
