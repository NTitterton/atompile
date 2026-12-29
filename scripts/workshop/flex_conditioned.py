"""Repeat the reference loading with a coordinate metric for bond stretching."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import free_states
from atompile.fetch import digest
from nanollm.geometry import Atoms
from nanollm.workshop import sector_metric as scale

if __package__:
    from . import flex_reference as original
else:
    import flex_reference as original

rig = original.rig
model = original.model
panel = original.panel
score = original.score
REFERENCE = Path("reports/sector-refined.json")


def measure(library, rotor, arcs, folder, *, repeat=False):
    """Relax once at zero load. Start each signed probe from that same state."""
    if not arcs or len(set(arcs)) != len(arcs) or folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected distinct arcs and a directory")
    sim = rig.Simulator.local()
    first = model.Fixture.build(rotor, arcs[0])
    metric = scale.metric(first)

    def read(frame, base, load, name):
        pos, rec = original.reading(sim, library, frame, metric, base, load, folder / name, repeat)
        print("point", folder.name, name, flush=True)
        return pos, rec

    base, zero = read(first, None, 0, "zero.bin")
    out = {}
    for j in arcs:
        frame = model.Fixture.build(rotor, j)
        if not all(
            np.array_equal(getattr(frame, k), getattr(first, k))
            for k in ("x", "hub", "z", "order", "bonds")
        ):
            raise ValueError("Changed site order")
        rows = [read(frame, base, t, f"{j}.{t}.bin")[1] for t in score.LOADS[1:]]
        out[str(j)] = dict(load=panel.common(frame), rows=rows)
    return dict(count=len(first.z), zero=zero, arcs=out)


def positions(folder, name, item, sites):
    p = folder / name
    if p.is_symlink() or p.stat().st_size != sites * 48:
        raise ValueError("Expected saved finished-order positions and internal forces")
    return free_states.gear_states.array(sites, p.read_bytes(), item["state_sha256"])


def inspect(sim, library, rotor, item, yf):
    """Repeat the force calculation in the original local order."""
    z = rotor.atoms.numbers
    y, f = yf[:, :3], yf[:, 3:]
    n = len(z) // 2
    pair = Atoms(z[:n], y[:n]), Atoms(z[n:], y[n:])
    with rig.stationary.forces(sim, pair, path=library) as engine:
        if engine.version != rig.VERSION:
            raise ValueError("Changed force engine")
        energy, force = engine.compute(y)
    de = abs(energy - item["energy_eV"])
    df = float(np.max(np.abs(f - force)))
    if max(de, df) > 2e-6 or rig.initial.contacts(z, y, rotor.bonds) != item["contacts"]:
        raise ValueError("Changed engine measurements")
    return dict(delta_eV=de, delta_eV_A=df)


def audit(library, rotor, arcs, folder, data, *, physics=True):
    if folder.is_symlink():
        raise ValueError("Unexpected state link")
    z, x = rotor.atoms.numbers, rotor.atoms.xyz
    if data["count"] != len(z) or list(data["arcs"]) != list(map(str, arcs)):
        raise ValueError("Changed load panel")
    expected = {"zero.bin", *(f"{j}.{load}.bin" for j in arcs for load in score.LOADS[1:])}
    if {p.name for p in folder.iterdir()} != expected:
        raise ValueError("Unexpected state inventory")
    sim = rig.Simulator.local() if physics else None
    zero = data["zero"]
    base = positions(folder, "zero.bin", zero, len(z))

    def check(j, record, yf):
        stats = free_states.compare(z, x, j, record, yf, base[:, :3])
        if physics:
            stats.update(inspect(sim, library, rotor, record, yf))
        if record["nominal_pN_nm"]:
            change = record["energy_eV"] - zero["energy_eV"]
            stats["potential_drop_eV"] = stats["work_eV"] - change
        return stats

    out = dict(zero=check(arcs[0], zero, base))
    for j in arcs:
        group = data["arcs"][str(j)]
        if group["load"] != panel.common(model.Fixture.build(rotor, j)):
            raise ValueError("Changed loaded atoms")
        points = []
        for t, reading in zip(score.LOADS[1:], group["rows"], strict=True):
            if t != reading["nominal_pN_nm"]:
                raise ValueError("Changed load order")
            state = positions(folder, f"{j}.{t}.bin", reading, len(z))
            points.append(check(j, reading, state))
        out[str(j)] = points
    return out


def evidence():
    return dict(
        **original.evidence(),
        preconditioner=digest(Path(scale.__file__)),
        runner=digest(Path(__file__)),
        reader=digest(Path(free_states.__file__)),
    )


def reference(library):
    if digest(library) != original.LIBRARY:
        raise ValueError("Wrong serial build")
    _, body = panel.data.c.stock()
    with TemporaryDirectory() as d:
        record = measure(library, body.base, [0], Path(d))
        verified = audit(library, body.base, [0], Path(d), record)
    checks = score.stiffness([record["zero"], *record["arcs"]["0"]["rows"]], {})
    return dict(**evidence(), reference=record, check=checks, audit=verified)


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
