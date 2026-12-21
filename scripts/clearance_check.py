"""Replay the one nominal clearance verdict that changed at half step.

This post hoc diagnostic never reads challenge outcomes or changes any benchmark.
"""

import argparse
import math
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.gears import transfer
from nanollm.gears.tournament import fingerprint

REGISTRATION = Path("reports/clearance/registration.json")
LOCK = "f6f346189b209610038af1eb5ec84560c7bfe224858b38c5a9e23a9568ccbb87"


def run(record, path=None):
    if digest(REGISTRATION) != LOCK:
        raise ValueError("The recorded clearance case changed")
    source = transfer.read(REGISTRATION)
    if path is None and digest(transfer.REFERENCE) != source["cad"]:
        raise ValueError("Different CAD input")
    if path is not None and record:
        raise ValueError("Choose a new run or an offline verification")
    expected = transfer.read(path) if path else {}
    build = expected["build"] if path else transfer.compiled()
    if not build or set(build) != {"os", "arch", "contact", "trajectory"}:
        raise ValueError("Missing native build")
    request = dict(brief=source["brief"], slot=0)
    checks = []
    for level in range(3):
        cfg = dict(cases={"nominal": {}}, refine_per_cell=1, dt_ps=0.005 / 4**level)
        trials = transfer.session(
            cfg, request, source["action"], existing=expected["trials"][level] if path else None
        )
        if not level and build == source["build"] and trials != source["cases"]:
            raise ValueError("Original build no longer reproduces the original two cases")
        checks.append(trials)
        for k in ("nominal", "half_step"):
            m = trials[k]
            print(
                build["os"],
                m["dt_ps"] * 1000,
                "fs",
                m["admissible"],
                m["min_r_over_sigma"],
                m["peak_reaction_nn"],
                m["delivery_fraction"],
                flush=True,
            )
    audit = dict(
        registration=LOCK,
        script=digest(Path(__file__)),
        simulator=transfer.source_hashes(),
        build=build,
        trials=checks,
        results=fingerprint(checks),
    )
    if path:
        if expected != audit:
            raise ValueError("Changed clearance measurements or source")
    else:
        atomic_json(record, audit)
    return [v for row in checks for v in row.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--record", type=Path)
    action.add_argument("--verify", type=Path, nargs=2)
    a = parser.parse_args()
    if a.record:
        if a.record.exists() or a.record.is_symlink():
            raise FileExistsError(a.record)
        run(a.record)
        return
    if {transfer.read(p)["build"]["os"] for p in a.verify} != {"Darwin", "Linux"}:
        raise ValueError("Expected the two different hosts")
    first, second = (run(None, p) for p in a.verify)
    for x, y in zip(first, second, strict=True):
        if not math.isclose(x["dt_ps"], y["dt_ps"]):
            raise ValueError("Different time steps")
        print(
            x["dt_ps"] * 1000,
            "fs  verdicts agree",
            x["admissible"] == y["admissible"],
            "absolute clearance difference",
            abs(x["min_r_over_sigma"] - y["min_r_over_sigma"]),
        )


if __name__ == "__main__":
    main()
