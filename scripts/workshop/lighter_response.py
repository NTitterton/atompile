"""Test every distinct lightweight H16 nomination with the original load solver."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.workshop import lighter as m

if __package__:
    from . import compliance as rig
    from . import lighter_gears as search
else:
    import compliance as rig
    import lighter_gears as search


DECISIONS = Path("reports/lighter-gears.json")
PIN = "64a8edc477fca5fd7cd0343e05bb72962a725efbddf2c15c57dd4229ac6776af"
SOLVER = "1e06195ff32624f64cf2c4b82a4ece98f6a79c30615faa052fc839757959a489"
LIBRARY = "255c9fd7b8fff3dda4c5e4fec6122a37762785945e42937ffc4368f09a997e95"


def plan():
    if digest(DECISIONS) != PIN or digest(Path(rig.__file__)) != SOLVER:
        raise ValueError("Changed nomination or fixture")
    data = json.loads(DECISIONS.read_bytes())
    if (
        data["nominations"] != search.nominees(data["selection"])
        or any(data[k] != v for k, v in search.evidence().items())
        or data["compliance"] != rig.PIN
    ):
        raise ValueError("Changed search")
    return data


def supports(rotor):
    z, x, _, hub, rim = rig.initial.fixture(rotor)
    return [(z[q].tobytes(), x[q].tobytes()) for q in (hub, rim)]


def drawings(data):
    """One entry per carbon set, with its own state directory and parent reference."""
    driver, body = m.c.stock()
    common = supports(body.base)
    parts = {}
    mapping = {}
    for sha, q in data["nominations"].items():
        seed, guide, floor = q["entries"][0]
        entry = data["selection"][str(seed)][guide]["choices"][str(floor)]
        ids = np.asarray(entry["removed_carbon_ids"])
        variant = body.build(ids)
        new = variant.part
        if (
            m.c.stamp(ids) != sha
            or len(variant.caps) != entry["new_caps"]
            or q["pair_mDa"] != m.c.mass(driver.atoms) + m.c.mass(new.atoms)
            or supports(new) != common
        ):
            raise ValueError("Different chemistry or fixture")
        name = f"{seed}-{guide}-{entry['proposal']:03d}"
        if name in parts:
            raise ValueError("Repeated measurement")
        parts[name] = new
        mapping[name] = dict(
            carbon_sha256=sha,
            pair_mDa=q["pair_mDa"],
            source=f"updated-{seed}",
            atoms=len(new.atoms),
            proposal=entry["proposal"],
            entries=q["entries"],
        )
    return parts, mapping


def ranking(data, mapping, grades):
    if set(mapping) != set(grades) or any(
        g["status"] not in {"unresolved", "failed", "passed"} for g in grades.values()
    ):
        raise ValueError("Missing outcome")
    names = {q["carbon_sha256"]: name for name, q in mapping.items()}
    if len(names) != len(mapping) or set(names) != set(data["nominations"]):
        raise ValueError("Incomplete test")

    def compare(arm):
        unique = {}
        for band, q in arm["choices"].items():
            if q is None:
                continue
            name = names[q["carbon_sha256"]]
            if q["pair_mDa"] != mapping[name]["pair_mDa"]:
                raise ValueError("Different mass")
            if name not in unique:
                unique[name] = dict(
                    pair_mDa=q["pair_mDa"], status=grades[name]["status"], minimum_percent=[]
                )
            unique[name]["minimum_percent"].append(int(band))
        eligible = [name for name, d in unique.items() if d["status"] == "passed"]
        lightest = min(eligible, key=lambda s: unique[s]["pair_mDa"], default=None)
        return dict(outcomes=unique, lightest=lightest)

    return {
        seed: {guide: compare(arm) for guide, arm in group.items()}
        for seed, group in data["selection"].items()
    }


def report(cfg, data, mapping, records):
    if list(records) != list(mapping):
        raise ValueError("Changed lineup")
    grades = {name: rig.score.assess(cfg, rows) for name, rows in records.items()}
    return dict(
        version="lighter-response-v1",
        selection=PIN,
        script=digest(Path(__file__)),
        solver=rig.header(LIBRARY),
        drawings=mapping,
        readings=records,
        judgments=grades,
        ranking=ranking(data, mapping, grades),
    )


def run(args):
    target = args.record or args.verify or args.check
    if target.is_symlink() or args.record and target.exists():
        raise ValueError("Choose a new result filename")
    cfg, _ = rig.inputs()
    data = plan()
    parts, mapping = drawings(data)
    saved = None if args.record else json.loads(target.read_bytes())
    if args.check:
        rows = saved["readings"]
    else:
        if digest(args.library) != LIBRARY:
            raise ValueError("Different LAMMPS library")
        if args.record:
            rig.f.budget(target.parent, args.reserve_gb, 4_000_000)
        verify = bool(args.verify)
        if args.states is not None:
            rig.accessible(args.states, verify, args.state_reserve_gb)
        sim = rig.Simulator.local()
        rows = {}
        for name, rotor in parts.items():
            parent = mapping[name]["source"]
            folder = None
            if args.states is not None:
                folder = args.states / name
                rig.accessible(folder, verify, args.state_reserve_gb)
            print("drawing", name, flush=True)
            rows[name] = rig.cycle(sim, args.library, cfg, parent, rotor, folder, verify)
    summary = report(cfg, data, mapping, rows)
    if saved is not None:
        if m.c.encode(saved) != m.c.encode(summary):
            raise ValueError("Different cycle evidence")
    else:
        rig.save(target, (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    for mode in ("record", "verify", "check"):
        m.add_argument("--" + mode, type=Path)
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument("--states", type=Path, help="One directory per distinct nomination")
    p.add_argument("--reserve-gb", type=float, default=1.0)
    p.add_argument("--state-reserve-gb", type=float, default=1.0)
    result = run(p.parse_args())
    print(result["version"], len(result["drawings"]), "drawings")


if __name__ == "__main__":
    main()
