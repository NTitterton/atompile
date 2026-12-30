"""Estimate both motor types on the nine development patterns, then compare with direct runs."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile import indexed_motion as score
from atompile.fetch import digest
from nanollm.workshop import indexed_motion as sim

src, m = sim.src, sim.m
OUT = Path("reports/indexed-motion-pilot.json")
TAPE = Path("reports/indexed-motion-pilot.json.gz")
LIMIT = 4_000_000
encode = m.c.encode


def signature(pin):
    cfg = src.spec()
    table = m.m.s.read(src.REPORT)
    if (
        src.REPORT.is_symlink()
        or digest(src.REPORT) != pin
        or table["rules"] != src.PIN
        or max(table["maximum_scaled_error"]) > 1e-8
        or table["checked"] != 44864
    ):
        raise ValueError("Different contact table")
    return dict(
        version="indexed-motion-pilot-1",
        fields=pin,
        rules=src.PIN,
        measurements=cfg["launches"],
        patterns=cfg["control"],
        settings={k: list(v) for k, v in score.SETTINGS.items()},
        columns=list(score.COLUMNS),
        code=dict(
            **sim.signature(), score=digest(Path(score.__file__)), script=digest(Path(__file__))
        ),
    )


def controls(words):
    plan, rows = m.archive("check", None, None)
    expected, values = score.truth(plan, m.f.settings(), rows, words)
    prior = m.m.s.read(m.RESULTS)
    for ix, name in enumerate(words):
        match = np.logical_and.reduce([expected[k][ix] for k in score.old.PANELS])
        indices = {score.start(int(k)) for k in np.flatnonzero(match)}
        if indices != set(map(tuple, prior["results"][name]["both"]["both_steps"])):
            raise ValueError("Previous paired labels differ")
    return expected, values


def estimate(blocks, words, workers, reverse):
    sim.native()
    direction = -1 if reverse else 1
    codes = list(range(score.N))[::direction]
    # Do not invoke the geometry caches concurrently.
    physical = {}
    for name in words:
        if not sim.p.eligible(name):
            raise ValueError("Different balance eligibility")
        physical[name] = sim.parameters(sim.p.assembly(name)[0])

    def job(pair):
        name, key = pair
        step, lag, dt = score.SETTINGS[key]
        grid = sim.convert(sim.combine(blocks, name, step, lag))
        rows = sim.drive(grid, physical[name], dt, codes)[::direction]
        score.validate(rows)
        return name, key, rows

    tasks = [(name, key) for name in words for key in score.SETTINGS][::direction]
    data = {k: {} for k in score.SETTINGS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (name, key, values) in enumerate(pool.map(job, tasks)):
            data[key][name] = values
            print("calibrated", i + 1, len(tasks), name, key, flush=True)
    return {k: np.stack([v[name] for name in words]) for k, v in data.items()}


def read():
    if TAPE.is_symlink() or not TAPE.is_file() or TAPE.stat().st_size > LIMIT:
        raise ValueError("Invalid pilot results")
    with gzip.open(TAPE, "rb") as handle:
        body = handle.read(LIMIT + 1)
    if len(body) > LIMIT or encode(values := json.loads(body)) != body:
        raise ValueError("Corrupt motion estimates")
    return {k: np.array(v, dtype="<f8") for k, v in values.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("record", "verify", "check"))
    cli.add_argument("--fields", required=True)
    cli.add_argument("--root", type=Path, default=src.ROOT)
    cli.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    cli.add_argument("--reserve-gb", type=float, default=10)
    args = cli.parse_args()
    plan = signature(args.fields)
    words = plan["patterns"]
    writing = args.mode == "record"
    if writing:
        src.f.budget(OUT.parent, args.reserve_gb, 2 * LIMIT)
        if any(x.is_symlink() or x.exists() for x in (OUT, TAPE)):
            cli.error("Need fresh files")
    if args.mode == "check":
        values = read()
    else:
        data = src.load(args.fields, args.root)
        values = estimate(data, words, args.workers, not writing)
    report = score.report(values, controls(words), words)
    raw = encode({k: x.tolist() for k, x in values.items()})
    if len(raw) > LIMIT:
        raise ValueError("Record exceeds budget")
    if writing:
        src.write_once(TAPE, gzip.compress(raw, mtime=0), False)
    compare = read()
    if set(compare) != set(values) or any(
        sim.fingerprint(v) != sim.fingerprint(compare[k]) for k, v in values.items()
    ):
        raise ValueError("Different repeated motion estimates")
    info = dict(
        **plan,
        tape=digest(TAPE),
        hashes={k: sim.fingerprint(x) for k, x in values.items()},
        results=report,
    )
    src.write_once(OUT, encode(info), not writing)
    print(digest(OUT), flush=True)


if __name__ == "__main__":
    main()
