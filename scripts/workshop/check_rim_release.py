"""Recompute the energy, hub reaction and residual shift after each unloading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from . import release_rim as sim
else:
    import release_rim as sim

audit, p, recovery = sim.audit, sim.p, sim.returns


def inspect(rotor, folder, source, zero, start, rows, records, engine, library):
    if set(rows) != set(records):
        raise ValueError("Mismatched endpoints")
    z = rotor.atoms.numbers
    x = rotor.atoms.xyz
    inventory = {"receipt.json"}
    details = {}
    for k, loaded in rows.items():
        j = int(k.split(".")[0])
        reading = records[k]
        item = reading["record"]
        mid = p.positions(source, k + ".bin", loaded, len(z))
        result = None
        if reading["failure"] is not None:
            if item is not None or reading["failure"] not in sim.lab.FAILURES:
                raise ValueError("Unexpected solver stop")
        else:
            inventory.add(k + ".bin")
            yf = p.positions(folder, k + ".bin", item, len(z))
            result = recovery.contrast(z, x, j, start, mid, yf, zero, loaded, item)
            result.update(p.inspect(engine, library, rotor, item, yf))
        details[k] = dict(**reading, audit=result)
    if {f.name for f in folder.iterdir()} != inventory:
        raise ValueError("Unexpected files in release sequence")
    return details


def check(args):
    plan, jobs, _ = sim.roster(args)
    stamp = sim.checked(args.root, plan, jobs)
    engine = p.rig.Simulator.local()
    states = {}
    for job in jobs:
        name = sim.key(job)
        source, folder, rotor, start = sim.setup(job, args)
        data = json.loads(audit.regular(folder / "receipt.json"))
        states[name] = inspect(
            rotor, folder, source, job[-2], start, job[-1], data, engine, args.library
        )
        print("verified", len(states), "of", len(jobs), flush=True)
    return dict(
        version="rim-release-audit-1",
        plan=args.plan,
        header=stamp,
        study=sim.PIN,
        checker=sim.digest(Path(__file__)),
        states=states,
    )


def main():
    options = argparse.ArgumentParser(description=__doc__)
    sim.options(options)
    args = options.parse_args()
    audit.output(sim.CHECKED, args.record, check(args))


if __name__ == "__main__":
    main()
