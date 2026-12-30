"""Drive each saved thermal state twice at each of two shorter timesteps."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears import stationary
from nanollm.workshop import thermal_repeat as t


def summarize(records, evidence):
    cfg, _, prior, observers = records
    report = t.check.report(cfg, prior, evidence["records"], observers)
    audits = evidence["endpoints"]
    targets = [
        (trial["job"]["id"], name, trial["arms"][name]["endpoint"])
        for gear in t.check.GEARS
        for key in t.check.STEPS
        for trial in [evidence["records"][gear][key]]
        for name in t.check.m.BRANCHES
        if not trial["arms"][name]["stop"]
    ]
    if [(v["job"], v["branch"], v["endpoint"]) for v in audits] != targets or any(
        not 0 <= r[k] <= 2e-6 for r in audits for k in ("energy_error_eV", "force_error_eV_A")
    ):
        raise ValueError("Incomplete endpoint checks")
    return dict(
        protocol=t.check.PROTOCOL,
        code=t.identity(),
        script=digest(Path(__file__)),
        payload=hashlib.sha256(t.s.encode(evidence)).hexdigest(),
        samples=digest(t.SAMPLES),
        endpoints=audits,
        **report,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["inspect", *t.PHASES, "record", "verify", "score"])
    p.add_argument("--gear", choices=t.check.GEARS)
    p.add_argument("--starts", type=Path)
    p.add_argument("--root", type=Path, default=Path("runs/thermal-repeat"))
    p.add_argument("--library", type=Path, default=stationary.SHARED)
    p.add_argument("--reserve-gb", type=float, default=12)
    a = p.parse_args()
    if a.stage != "score" and not a.starts:
        p.error("Set --starts to the original parent of warm-rim")
    root = a.root.absolute()
    starts = a.starts.absolute() if a.starts else None
    if a.stage in t.PHASES and not a.gear:
        p.error("Choose one gear")
    if a.gear and a.stage not in t.PHASES:
        p.error("--gear is for the two measurement passes")
    if a.stage == "inspect" or a.stage in t.PHASES:
        for name in [a.gear] if a.gear else t.check.GEARS:
            t.exercise(starts, root, a.library, a.stage, name, a.reserve_gb)
        return
    if any(p.is_symlink() for p in (t.SAMPLES, t.RESULT)):
        p.error("Unexpected file link")
    records = t.inputs(a.library if a.stage != "score" else None)
    if a.stage == "record":
        if t.SAMPLES.exists() or t.RESULT.exists():
            p.error("Use new report paths")
        t.s.require_space(t.SAMPLES.parent, a.reserve_gb, 5_000_000)
    observed = None if a.stage == "score" else t.collect(starts, root, a.library, records)
    if a.stage == "record":
        data = gzip.compress(t.s.encode(observed), mtime=0)
        t.s.exact(t.SAMPLES, data)
    if t.SAMPLES.stat().st_size > 2_000_000:
        raise ValueError("Unexpected archive size")
    with gzip.GzipFile(fileobj=io.BytesIO(t.SAMPLES.read_bytes())) as f:
        block = f.read(4_000_001)
    if len(block) > 4_000_000:
        raise ValueError("Unexpected sample volume")
    payload = json.loads(block)
    if t.s.encode(payload) != block or (observed is not None and payload != observed):
        raise ValueError("Different measurements")
    doc = summarize(records, payload)
    if a.stage == "record":
        t.s.exact(t.RESULT, t.s.encode(doc))
    if t.RESULT.read_bytes() != t.s.encode(doc):
        raise ValueError("Different score")
    print(digest(t.RESULT), doc["new_steps"], len(doc["endpoints"]))


if __name__ == "__main__":
    main()
