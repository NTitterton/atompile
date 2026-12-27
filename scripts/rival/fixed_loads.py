"""Apply the original flexible static load protocol to the frozen 120B assemblies."""

import argparse
from pathlib import Path

import seat

from atompile.fetch import digest
from nanollm.gears.tournament import save
from nanollm.workshop import fixed_load as exp


def prepared(sha):
    v = exp.plan(sha)
    if seat.read(exp.PLAN) != v:
        raise ValueError("Changed fixed mounting tests")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "check", "run", "replay", "verify"))
    p.add_argument("--sha256", required=True)
    p.add_argument("--root", type=Path, default=exp.ROOT)
    p.add_argument("--reserve-gb", type=float, default=48)
    a = p.parse_args()
    if not 1 <= a.reserve_gb <= 1e5:
        p.error("Use a positive disk reserve")
    if a.stage == "plan":
        save(exp.PLAN, exp.plan(a.sha256))
    v = prepared(a.sha256)
    if a.stage in ("plan", "check"):
        print(exp.PLAN, digest(exp.PLAN), len(v["study"]["jobs"]), "positions")
    elif a.stage == "run":
        for i, key, args in seat.tasks(v):
            seat.measure(a.root, i, key, args, a.reserve_gb)
    else:
        seat.audit(a.root, v, a.stage == "replay", exp.AUDIT)


if __name__ == "__main__":
    main()
