"""Verify both physical sweeps, then score or regrade the two chain presentations."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import exchange_results as e
from nanollm.workshop import exchange_players as players

j, g, api = players.j, players.j.g, e.api
REPORT = Path("reports/open-exchange.json")
GRADES = Path("reports/exchange-grades.json.gz")
LIMIT = 39_000_000


def export(cases, matrices):
    raw = api.canonical([[r["id"], m.tolist()] for (_, r), m in zip(cases, matrices, strict=True)])
    if len(raw) > LIMIT:
        raise ValueError("Too many responses")
    return raw


def load(raw, cases):
    if len(raw) > LIMIT:
        raise ValueError("Oversized grades")
    names = []
    result = []
    for value, (_, row) in zip(json.loads(raw), cases, strict=True):
        name, v = value
        if name != row["id"] or any(any(type(q) is not int for q in a) for a in v):
            raise ValueError("Corrupt grade names or values")
        names.append(name)
        result.append(e.t.validate(np.asarray(v), len(row["pairs"])))
    if len(set(names)) != len(cases) or export(cases, result) != raw:
        raise ValueError("Different exchange tables")
    return result


def archived():
    if GRADES.is_symlink() or GRADES.stat().st_size > LIMIT:
        raise ValueError("Unrecognized exchange file")
    with gzip.open(GRADES, "rb") as f:
        data = f.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("Exceeded the grade budget")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify", "check"))
    parser.add_argument("--root", type=Path, default=j.ROOT)
    parser.add_argument("--test", required=True)
    parser.add_argument("--choices", required=True)
    parser.add_argument("--reserve-gb", type=float, default=10)
    a = parser.parse_args()
    if (
        REPORT.is_symlink()
        or GRADES.is_symlink()
        or REPORT.exists() == (a.mode == "record")
        or j.digest(j.REPORTS["test"]) != a.test
    ):
        parser.error("Use checked physical data and the correct grade phase")
    note, _, cases, q = players.locked(a.choices)
    inventory = note["inventory"]
    if a.mode != "check":
        data = j.load(a.root, "test", a.test, inventory, a.choices)
        raw = export(cases, [y for _, _, y in data])
        if a.mode == "record":
            g.BUDGET(GRADES.parent, a.reserve_gb, LIMIT + 5_000_000)
            if not GRADES.exists():
                g.atomic(GRADES, gzip.compress(raw, compresslevel=6, mtime=0))
        if raw != archived():
            raise ValueError("Grades do not match independent sweeps")
    raw = archived()
    grades = load(raw, cases)
    parents = g.originals()["test"]
    report = e.report(cases, grades, parents, note["answers"], q)
    record = dict(
        version="exchange-results-1",
        protocol=api.SPEC,
        inventory=inventory,
        choices=a.choices,
        observations=a.test,
        raw=hashlib.sha256(raw).hexdigest(),
        scoring=j.digest(Path(e.__file__)),
        program=j.digest(Path(__file__)),
        **report,
    )
    if a.mode == "record":
        g.atomic(REPORT, (json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
    if api.canonical(json.loads(REPORT.read_bytes())) != api.canonical(record):
        raise ValueError("Changed comparison")
    print(a.mode, j.digest(REPORT), record["available"], record["trades"], flush=True)


if __name__ == "__main__":
    main()
