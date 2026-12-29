"""Replay paired H16 thinning searches with frozen and refreshed spring energy maps."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from nanollm.workshop import body_cuts as c
from nanollm.workshop import body_response as v
from nanollm.workshop import body_topology as t

BASE = "050e72ed3d8c20e2fa64ad77db7eec32d9c5752c01a9659b5300807b2693f1bc"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def header():
    b = Path("reports/body-search.json").read_bytes()
    if digest(b) != BASE:
        raise ValueError("Different original drawing")
    original = json.loads(b)
    d, body = c.stock()
    if c.describe(d, body.base) != original["reference"]:
        raise ValueError("Different fixture")
    src = [Path(__file__), Path(t.__file__), Path(c.__file__), Path(v.__file__)]
    return dict(
        version="body-topology-v1",
        baseline=BASE,
        sources={p.name: digest(p.read_bytes()) for p in src},
        reference=original["reference"],
        proxy=v.screen(body.base),
        seeds=list(t.SEEDS),
        arms=list(t.ARMS),
        attempts=t.ATTEMPTS,
        percentage_cap=c.BUDGET,
        parents=t.PARENTS,
        widths=list(t.WIDTHS),
        axial=list(t.AXIAL),
    )


def evaluate(rows):
    best = t.winner(rows)
    choice = None
    if best is not None:
        path, ids = t.lineage(rows, best["id"])
        choice = t.describe(best, path, ids)
    return dict(counts=t.summary(rows), choice=choice)


def validate_run(base, rows, seed):
    """Reproduce all parent choices, budgets and carbon lineages from public scores."""
    if len(rows) != t.ATTEMPTS:
        raise ValueError("Changed proposal count")
    groups = defaultdict(list)
    t.put(groups, base, base)
    rng = random.Random(seed)
    deleted = {-1: set()}
    seen = set()
    for i, row in enumerate(rows):
        p, w, z, n = t.parameters(rng, i, groups, base)
        if (row["id"], row["parent"], row["width"], row["axial"], row["target"]) != (
            i,
            p.id,
            w,
            z,
            n,
        ):
            raise ValueError("Changed proposal")
        requested = row["requested"]
        if (
            requested != sorted(set(requested))
            or len(requested) != n
            or deleted[p.id].intersection(requested)
        ):
            raise ValueError("Wrong requested IDs")
        k = row["result"]
        if "new" not in row:
            if k not in ("growth limit", "restoration limit", "boundary"):
                raise ValueError("Missing edit")
            continue
        add = row["new"]
        old = deleted[p.id]
        if add != sorted(set(add)) or old.intersection(add) or (k == "no change") != (not add):
            raise ValueError("Invalid restored set")
        ids = old.union(add)
        stamp = c.stamp(sorted(ids))
        if stamp != row["carbon_sha256"] or (add and (k == "duplicate") != (stamp in seen)):
            raise ValueError("Invalid carbon stamp")
        if add:
            seen.add(stamp)
        if k in ("eligible", "intermediate"):
            mass = row["pair_mDa"]
            if mass >= p.total or c.eligible(mass, base.total) != (k == "eligible"):
                raise ValueError("Invalid mass change")
            if k == "intermediate":
                deleted[i] = ids
                t.put(groups, t.State(i, mass, row["proxy"]["score_A2"], np.empty(0)), base)
        elif "proxy" in row:
            raise ValueError("Invalid solver status")


def validate(report, trace):
    h = header()
    if (
        any(report[k] != a for k, a in h.items())
        or report["history_sha256"] != digest(c.encode(trace))
        or set(report["searches"]) != set(t.ARMS)
        or set(trace) != set(t.ARMS)
    ):
        raise ValueError("Changed measurements")
    base = t.State(-1, h["reference"]["pair_mDa"], h["proxy"]["score_A2"], np.empty(0))
    for arm in t.ARMS:
        runs = report["searches"][arm]
        if set(runs) != set(map(str, t.SEEDS)) or set(runs) != set(trace[arm]):
            raise ValueError("Missing search")
        for seed in t.SEEDS:
            key = str(seed)
            rows = trace[arm][key]
            validate_run(base, rows, seed)
            if evaluate(rows) != runs[key]:
                raise ValueError("Different winning body")


def measure():
    report = header()
    trace = {}
    runs = {}
    for arm in t.ARMS:
        trace[arm] = {}
        runs[arm] = {}
        for seed in t.SEEDS:
            rows = t.generate(arm, seed, attempts=t.ATTEMPTS)
            trace[arm][str(seed)] = rows
            runs[arm][str(seed)] = evaluate(rows)
            print("completed", arm, seed, flush=True)
    report.update(searches=runs, history_sha256=digest(c.encode(trace)))
    validate(report, trace)
    return report, trace


def load_history(path):
    with gzip.open(path, "rb") as src:
        raw = src.read(16000001)
    if len(raw) > 16000000:
        raise ValueError("History too large")
    return json.loads(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--check", type=Path)
    p.add_argument("--history", type=Path, required=True)
    a = p.parse_args()
    if a.check:
        validate(json.loads(a.check.read_bytes()), load_history(a.history))
        print("checked choices")
        return
    if a.record and (a.record.exists() or a.history.exists() or a.history == a.record):
        p.error("Choose new output paths")
    report, trace = measure()
    if a.record:
        with a.history.open("xb") as f:
            f.write(gzip.compress(c.encode(trace), mtime=0))
        with a.record.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        print("recorded")
    elif c.encode(report) != c.encode(json.loads(a.verify.read_bytes())) or c.encode(
        trace
    ) != c.encode(load_history(a.history)):
        raise ValueError("Different thinning experiment")
    else:
        print("verified")


if __name__ == "__main__":
    main()
