"""Freeze the lighter gear nominations before running the compliance fixture."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import lighter as m

LIMIT = 20_000_000


def evidence():
    return dict(
        version="lighter-gears-v1",
        rules=m.PIN,
        proposal_code=digest(Path(m.__file__)),
        runner=digest(Path(__file__)),
        topology=digest(Path(m.t.__file__)),
        geometry=digest(Path(m.c.__file__)),
        spring=digest(Path(m.t.v.__file__)),
        reference=digest(m.START),
        compliance=digest(m.CYCLE),
    )


def measure():
    cfg = m.settings()
    histories = {}
    fixed = {}
    for seed in cfg["seeds"]:
        key = str(seed)
        histories[key] = {}
        fixed[key] = {}
        for arm in cfg["guide"]:
            trial = m.run(seed, arm)
            fixed[key][arm] = m.resolve(seed, trial)
            histories[key][arm] = trial
            print("checked", seed, arm, flush=True)
        a, b = histories[key].values()
        if a[0] != b[0]:
            raise ValueError("Unequal starting edit")
    return fixed, histories


def nominees(fixed):
    nominated = {}
    for seed, group in fixed.items():
        for arm, summary in group.items():
            for band, candidate in summary["choices"].items():
                if candidate is None:
                    continue
                key = candidate["carbon_sha256"]
                if key not in nominated:
                    nominated[key] = dict(pair_mDa=candidate["pair_mDa"], entries=[])
                item = nominated[key]
                if item["pair_mDa"] != candidate["pair_mDa"]:
                    raise ValueError("Changed drawing under the same ID")
                item["entries"].append([int(seed), arm, int(band)])
    return nominated


def pack(fixed, histories):
    raw = m.c.encode(histories)
    if len(raw) > LIMIT:
        raise ValueError("History too long")
    return dict(
        **evidence(),
        history_sha256=hashlib.sha256(raw).hexdigest(),
        selection=fixed,
        nominations=nominees(fixed),
    ), raw


def verify(report, history):
    cfg = m.settings()
    if set(history) != set(map(str, cfg["seeds"])):
        raise ValueError("Wrong seeds")
    fixed = {}
    for seed in cfg["seeds"]:
        key = str(seed)
        group = history[key]
        if set(group) != set(cfg["guide"]):
            raise ValueError("Changed guides")
        if group["once"][0] != group["refresh"][0]:
            raise ValueError("Unmatched first edit")
        fixed[key] = {arm: m.resolve(seed, group[arm]) for arm in cfg["guide"]}
    if m.c.encode(pack(fixed, history)[0]) != m.c.encode(report):
        raise ValueError("Different choices")


def read(path):
    with gzip.open(path, "rb") as z:
        raw = z.read(LIMIT + 1)
    if len(raw) > LIMIT or m.c.encode(json.loads(raw)) != raw:
        raise ValueError("Invalid trajectory log")
    return raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--check", type=Path, help="Restore each choice using the archived fields")
    p.add_argument("--history", type=Path, required=True)
    a = p.parse_args()
    if a.check:
        verify(json.loads(a.check.read_bytes()), json.loads(read(a.history)))
        print("verified nominations")
        return
    if a.record and (
        a.record.exists() or a.history.exists() or a.record.resolve() == a.history.resolve()
    ):
        p.error("Choose unused paths")
    fixed, records = measure()
    doc, raw = pack(fixed, records)
    if a.record:
        with a.history.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=9, mtime=0))
        with a.record.open("x") as f:
            json.dump(doc, f, allow_nan=False, indent=2)
            f.write("\n")
    elif m.c.encode(json.loads(a.verify.read_bytes())) != m.c.encode(doc) or raw != read(a.history):
        raise ValueError("Different lighter-gear search")
    print("checked", len(fixed), "seeds")


if __name__ == "__main__":
    main()
