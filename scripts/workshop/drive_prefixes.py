"""Reproduce both work ledgers on the same 64 archived Ring 94 launches."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from atompile import startup_feedback as rules
from atompile.fetch import digest

if __package__:
    from . import drive_confirmation as run
else:
    import drive_confirmation as run

w, api = run.start, run.api
OUT = Path("reports/drive-prefixes.json")
CALIBRATION = "ae0df81acdfdbf331b2f38bbdae7c53dd8479af8dd4500d9a53385a7ca3a1197"
KEYS = tuple(product((api.REGULAR,), api.POSITIONS, api.STEPS, api.DIRECTIONS))
WORK = (
    "net_work_ev",
    "positive_work_ev",
    "energy_error_ev",
    "energy_error_fraction",
    "delivery_fraction",
)


def entry(key, original, command):
    """Only two formulae for input work and their numerical consequences can differ."""
    delta = {}
    for name in WORK:
        a, b = original["result"][name], command["result"][name]
        if w.encode(a) == w.encode(b):
            continue
        if (
            type(a) is not float
            or type(b) is not float
            or not math.isfinite(a)
            or not math.isfinite(b)
        ):
            raise ValueError("Invalid rounding data")
        rules.close(a, b)
        delta[name] = [a, b]
    expected = dict(
        original, result=dict(original["result"], **{k: v[1] for k, v in delta.items()})
    )
    if w.encode(expected) != w.encode(command):
        raise ValueError("Different motion, command, acceptance or credit")
    return dict(
        key=list(key),
        trace=original["trace"],
        constant=w.fingerprint(original),
        command=w.fingerprint(command),
        changes=delta,
    )


def measure(env, key):
    mesh, source = w.fixture(env, *key, *api.REFERENCE)
    seat = w.solver.inspect(w.solver.equilibrium(mesh, source))
    if seat[0] is None or seat[0] != env.prior[key]["initial_phase_teeth"]:
        raise ValueError("Different launch angle")
    src = dict(source, initial_phase_teeth=seat[0])
    trace, tape = w.solver.drive(mesh, src, "step", 1)
    legacy = w.solver.history.fast.record(trace, tape, "step", env.prior[key])
    if w.encode(legacy) != w.encode(env.previous["step"][key]):
        raise ValueError("Failed to reproduce the stored constant-torque observation")
    row = w.solver.history.record(trace, tape, src)[0]
    api.check(row, source, seat, mesh.follower.inertia, "step", 1)
    return entry(key, legacy, row["startup"])


def header(env):
    doc = run.header(env, "confirm", CALIBRATION)
    if w.OUTPUTS["calibrate"].is_symlink() or digest(w.OUTPUTS["calibrate"]) != CALIBRATION:
        raise ValueError("Different chosen installation")
    return dict(
        protocol=api.PIN,
        run=w.fingerprint(doc),
        reader=digest(Path(__file__)),
        choice_sha256=CALIBRATION,
        reference=list(api.REFERENCE),
        records=len(KEYS),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("record", "repeat"))
    p.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    args = p.parse_args()
    check = args.phase == "repeat"
    if OUT.is_symlink() or OUT.exists() != check:
        p.error("Record once in a fresh location, then repeat against that report")
    env = w.prepare(True)
    doc = header(env)
    w.f.budget(OUT.parent, 8, 300_000)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = []
        for row in pool.map(lambda k: measure(env, k), reversed(KEYS) if check else KEYS):
            results.append(row)
            if len(results) % 8 == 0:
                print(args.phase, len(results), "of", len(KEYS), flush=True)
    if check:
        results.reverse()
    doc["starts"] = results
    w.op.write_once(OUT, w.encode(doc), check)
    print(digest(OUT), len(KEYS), sum(bool(a["changes"]) for a in results))


if __name__ == "__main__":
    main()
