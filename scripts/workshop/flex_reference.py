"""Measure a free-rim load in AIREBO on the tooth-edited H16 reference."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import sector_flex as score
from atompile.fetch import digest
from nanollm.workshop import flex_panel as panel
from nanollm.workshop import sector_forces as model

if __package__:
    from . import compliance as rig
    from . import lighter_response as lighter
else:
    import compliance as rig
    import lighter_response as lighter

REFERENCE = Path("reports/sector-reference.json")
LIBRARY = lighter.LIBRARY
TARGET = 1e-6


def evidence():
    return dict(
        version="flex-reference-v1",
        engine=rig.VERSION,
        library=LIBRARY,
        potential=rig.POTENTIAL_SHA256,
        target_eV_A=TARGET,
        solver=digest(Path(model.__file__)),
        probe=digest(Path(__file__)),
        sources={
            m.__name__: digest(Path(m.__file__))
            for m in (model.stationary, model.sectors, score, panel)
        },
        helpers={Path(m.__file__).name: digest(Path(m.__file__)) for m in (rig, rig.initial)},
    )


def reading(sim, library, frame, metric, initial, load, path, repeat=False):
    if path.is_symlink() or repeat and not path.is_file():
        raise ValueError("Missing or unexpected endpoint")
    start = frame.x if initial is None else initial
    with rig.initial.check_state(sim, library, frame.z, start, frame.hub) as engine:
        if engine.version != rig.VERSION:
            raise ValueError("Unexpected LAMMPS version")
        y, e, f, trace = model.relax(engine.compute, frame, metric, start, load, target=TARGET)
    with rig.initial.check_state(sim, library, frame.z, y, frame.hub) as engine:
        energy, forces = engine.compute(y)
    base = y if initial is None else initial
    result = model.diagnostics(frame, base, y, energy, forces, load)
    raw = rig.state_bytes(frame.order, y, forces)
    rig.save(path, raw)
    return y, dict(
        **result,
        contacts=rig.initial.contacts(frame.z, y, frame.bonds),
        fresh_eV=abs(e - energy),
        fresh_force_eV_A=float(np.max(np.abs(forces - f))),
        state_sha256=hashlib.sha256(raw).hexdigest(),
        solver=trace,
    )


def measure(library, rotor, arcs, folder, *, repeat=False):
    if not arcs or len(set(arcs)) != len(arcs) or folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected distinct arcs and an existing endpoint directory")
    sim = rig.Simulator.local()
    first = model.Fixture.build(rotor, arcs[0])
    metric = first.metric()
    base, zero = reading(sim, library, first, metric, None, 0, folder / "zero.bin", repeat)
    print("zero", zero["solver"]["refine"], flush=True)
    records = {}
    for j in arcs:
        frame = model.Fixture.build(rotor, j)
        if any(
            not np.array_equal(getattr(frame, k), getattr(first, k))
            for k in ("x", "hub", "z", "order", "bonds")
        ):
            raise ValueError("Inconsistent origin")
        items = []
        for load in score.LOADS[1:]:
            _, point = reading(
                sim, library, frame, metric, base, load, folder / f"{j}.{load}.bin", repeat
            )
            items.append(point)
            print("arc", j, load, point["solver"]["refine"], flush=True)
        records[str(j)] = dict(load=panel.common(frame), rows=items)
    return dict(count=len(first.z), zero=zero, arcs=records)


def reference(library):
    if digest(library) != LIBRARY:
        raise ValueError("Different reference AIREBO library")
    _, body = panel.data.c.stock()
    with TemporaryDirectory() as d:
        record = measure(library, body.base, [0], Path(d))
    checks = score.stiffness([record["zero"], *record["arcs"]["0"]["rows"]], {})
    return dict(**evidence(), reference=record, check=checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--out", type=Path, default=REFERENCE)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.out.is_symlink() or args.record == args.out.exists():
        p.error("Check existing references and record only to new outputs")
    result = reference(args.library)
    if args.record:
        with args.out.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
    elif result != json.loads(args.out.read_bytes()):
        raise ValueError("Changed reference")
    print(digest(args.out), result["check"])


if __name__ == "__main__":
    main()
