"""Do two starting relaxations of one H16 design follow the same twist curve?"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from nanollm.gears import stationary
from nanollm.lammps import Simulator

if __package__:
    from . import check_topology as trial
else:
    import check_topology as trial


first = trial.test.initial
refine = trial.test.refine
MEASUREMENTS = Path("reports/body-paths-twist.json")
PIN = "2753040467789900a21529e5bf43b0a55f8e5cee23be3852cd0440dd5ef26180"
ARM = "updated"
SEED = 240318
SEQUENCES = (
    ("zero", ((0.0, None), (-0.1, 0.0), (-0.2, -0.1), (0.1, 0.0), (0.2, 0.1))),
    ("negative", ((-0.2, None), (-0.1, -0.2), (0.0, -0.1), (0.1, 0.0), (0.2, 0.1))),
)


def prepare():
    doc = trial.selection()
    raw = trial.test.screen.read(MEASUREMENTS, PIN)
    trial.run(None, raw)
    q = doc["searches"][ARM][str(SEED)]["choice"]
    values = raw["measurements"][q["carbon_sha256"]]
    _, rotor = trial.t.recover(doc, ARM, SEED)
    fields = first.fixture(rotor)
    hub = trial.c.radii(rotor.atoms.xyz) <= 10
    idx = np.r_[np.flatnonzero(hub), np.flatnonzero(~hub)]
    if not np.array_equal(rotor.atoms.xyz[idx], fields[1]):
        raise ValueError("Changed site ordering")
    return raw, q, values, fields, idx


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()


def solve(sim, path, fields, transform, angle, previous, original):
    z, x, bonds, hub, rim = fields
    mask = hub | rim
    start = first.initial(x, hub, rim, angle)
    if previous is not None:
        if previous.shape != start.shape or not np.isfinite(previous).all():
            raise ValueError("Invalid starting positions")
        start[~mask] = previous[~mask]
    with first.check_state(sim, path, z, start, hub) as lib:
        if lib.version != 20250722:
            raise ValueError("Different engine")
        stats, y, _, _ = stationary.solve(
            lib.compute, start, mask, transform, limit=first.LIMIT, target=first.TARGET
        )
    with first.check_state(sim, path, z, y, hub) as lib:
        pos, e0, f0, trace = refine.settle(lib.compute, transform, y, mask)
    with first.check_state(sim, path, z, pos, hub) as lib:
        e, f = lib.compute(pos)
    if not np.array_equal(pos[mask], start[mask]):
        raise ValueError("Moved support")
    if not np.isfinite(e) or not np.isfinite(f).all() or not np.isfinite(pos).all():
        raise ValueError("Non-finite endpoint")
    row = dict(
        angle_deg=angle,
        energy_eV=e,
        holding_eV_per_rad=-first.torque(pos[rim], f[rim]),
        mobile_norm_eV_A=float(np.linalg.norm(f[~mask])),
        torque_imbalance_eV_per_rad=abs(first.torque(pos, f)),
        net_eV_A=float(np.linalg.norm(np.sum(f, axis=0))),
        checks=first.contacts(z, pos, bonds),
        fresh_energy_eV=abs(e - e0),
        fresh_force_eV_A=float(np.max(np.abs(f - f0))),
        iterations=len(trace) - 1,
        initial=stats,
        position_sha256=digest(pos),
        valid=True,
    )
    validate(row)
    if previous is None:
        for key in ("angle_deg", "energy_eV", "holding_eV_per_rad", "mobile_norm_eV_A"):
            if row[key] != original["refined"][key]:
                raise ValueError("Original endpoint did not repeat")
        if stats != original["initial"]["solver"]:
            raise ValueError("Changed original relaxation")
    return row, pos


def validate(row):
    if not (
        row["angle_deg"] in first.ANGLES
        and row["valid"] is True
        and 0 <= row["mobile_norm_eV_A"] <= refine.TARGET
        and 0 <= row["torque_imbalance_eV_per_rad"] <= 1e-5
        and 0 <= row["net_eV_A"] < 1e-6
        and 0 <= row["fresh_energy_eV"] <= 2e-6
        and 0 <= row["fresh_force_eV_A"] <= 2e-6
        and row["checks"]["inner"] == row["checks"]["lost_bonds"] == 0
        and 0 <= row["iterations"] <= refine.LIMIT
        and math.isfinite(row["energy_eV"])
        and math.isfinite(row["holding_eV_per_rad"])
    ):
        raise ValueError("Unresolved relaxation")


def difference(z, idx, ncap, a, b):
    """Use zero-based finished rotor IDs in every returned entry."""
    if not (a.shape == b.shape == (len(z), 3) and np.array_equal(np.sort(idx), np.arange(len(z)))):
        raise ValueError("Inconsistent arrays")
    delta = np.linalg.norm(b - a, axis=1)
    if not np.isfinite(delta).all() or not 0 <= ncap <= len(z):
        raise ValueError("Invalid distance")
    eligible = idx >= len(z) - ncap

    def stats(mask):
        cut = delta[mask]
        return dict(
            max_A=float(cut.max(initial=0)),
            over_0p05_A=int((cut > 0.05).sum()),
            over_0p1_A=int((cut > 0.1).sum()),
        )

    sites = []
    for j in np.argsort(-delta, kind="stable")[:16]:
        sites.append(
            dict(
                site=int(idx[j]),
                Z=int(z[j]),
                new_cap=bool(eligible[j]),
                distance_A=float(delta[j]),
                zero_A=a[j].tolist(),
                negative_A=b[j].tolist(),
            )
        )
    return dict(
        carbon=stats(z == 6),
        hydrogen=stats(z == 1),
        caps=stats(eligible),
        largest=sites,
        rms_A=float(np.sqrt(np.mean(delta**2))),
    )


def analyze(rows, prior):
    originals = {p["angle_deg"]: p for p in prior["trials"]}
    by = {}
    curves = {}
    for label, seq in SEQUENCES:
        track = rows[label]
        if [(r["angle_deg"], r["from_deg"]) for r in track] != list(seq):
            raise ValueError("Different sequence")
        for r in track:
            validate(r)
            if r["from_deg"] is None:
                ref = originals[r["angle_deg"]]
                if r["initial"] != ref["initial"]["solver"] or any(
                    r[k] != ref["refined"][k]
                    for k in ("energy_eV", "holding_eV_per_rad", "mobile_norm_eV_A")
                ):
                    raise ValueError("Different original point")
        by[label] = {r["angle_deg"]: r for r in track}
        curves[label] = first.slopes([by[label][a] for a in first.ANGLES])
    gaps = []
    for a in first.ANGLES:
        p = by["zero"][a]
        q = by["negative"][a]
        old = originals[a]["refined"]
        gaps.append(
            dict(
                angle_deg=a,
                energy_eV=q["energy_eV"] - p["energy_eV"],
                holding_eV_per_rad=q["holding_eV_per_rad"] - p["holding_eV_per_rad"],
                original_minus_zero_eV=old["energy_eV"] - p["energy_eV"],
                original_minus_negative_eV=old["energy_eV"] - q["energy_eV"],
            )
        )
    return dict(stiffness=curves, negative_minus_zero=gaps)


def run(path, saved=None):
    raw, q, old, fields, idx = prepare()
    z, x, bonds, hub, rim = fields
    if saved is not None:
        rows = saved["tracks"]
        displacements = saved["separations"]
    else:
        if first.digest(path) != raw["library"]:
            raise ValueError("Different LAMMPS")
        sim = Simulator.local()
        transform = stationary.Transform(stationary.springs(x, bonds, [], hub | rim))
        originals = {r["angle_deg"]: r for r in old["trials"]}
        rows = {}
        xyz = {}
        for label, seq in SEQUENCES:
            rows[label] = []
            xyz[label] = {}
            for angle, prev in seq:
                init = None if prev is None else xyz[label][prev]
                point, pos = solve(sim, path, fields, transform, angle, init, originals[angle])
                rows[label].append(dict(from_deg=prev, **point))
                xyz[label][angle] = pos
                print(label, angle, flush=True)
        displacements = [
            dict(
                angle_deg=a, **difference(z, idx, q["new_caps"], xyz["zero"][a], xyz["negative"][a])
            )
            for a in first.ANGLES
        ]
    if [r["angle_deg"] for r in displacements] != list(first.ANGLES):
        raise ValueError("Missing angles")
    rotor_z = z[np.argsort(idx)]
    for r in displacements:
        for s in r["largest"]:
            i = s["site"]
            if not (
                0 <= i < len(z)
                and type(i) is int
                and rotor_z[i] == s["Z"]
                and s["new_cap"] == (i >= len(z) - q["new_caps"])
                and math.isclose(
                    math.dist(s["zero_A"], s["negative_A"]), s["distance_A"], abs_tol=1e-12
                )
            ):
                raise ValueError("Changed atom")
    report = dict(
        version="twist-paths-v1",
        source=PIN,
        arm=ARM,
        seed=SEED,
        library=raw["library"],
        CH_airebo=raw["CH_airebo"],
        carbon_sha256=q["carbon_sha256"],
        script=first.digest(Path(__file__)),
        tracks=rows,
        separations=displacements,
        **analyze(rows, old),
    )
    if saved is not None and trial.c.encode(report) != trial.c.encode(saved):
        raise ValueError("Changed curves")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=stationary.SHARED)
    m = parser.add_mutually_exclusive_group(required=True)
    for key in ("record", "verify", "check"):
        m.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if args.record and args.record.exists():
        parser.error("Choose a new filename")
    saved = json.loads(args.check.read_bytes()) if args.check else None
    result = run(args.library, saved)
    if args.verify and trial.c.encode(result) != trial.c.encode(
        json.loads(args.verify.read_bytes())
    ):
        raise ValueError("Different path results")
    if args.record:
        with args.record.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    print(result["version"], "ok")


if __name__ == "__main__":
    main()
