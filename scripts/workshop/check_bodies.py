"""Perform the preselected H16 stiffness test. No further geometry selection."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from nanollm.gears import stationary
from nanollm.lammps import POTENTIAL_SHA256, Simulator
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.workshop import body_cuts as c

if __package__:
    from . import body_settle as refine
    from . import body_twist as initial
    from . import screen_bodies as screen
else:
    import body_settle as refine
    import body_twist as initial
    import screen_bodies as screen

CANDIDATES = Path("reports/body-screen.json")
PIN = "da65e909ef211090f22b3068f6712ed096b6df3a279049b3342e4d2cfd8b1d23"
NAMES = ("ring", "selected")
RETAIN = 0.8


def frozen():
    designs = screen.read(CANDIDATES, PIN)
    original = screen.read(initial.DESIGNS, initial.PIN)
    known = screen.read(screen.PREVIOUS, screen.KNOWN)
    prior = screen.read(refine.PRIOR, refine.BASELINE)
    if (
        designs["sources"] != screen.sources()
        or designs["prior"] != initial.PIN
        or prior["script"] != initial.digest(Path(initial.__file__))
        or prior["CH_airebo"] != POTENTIAL_SHA256
        or known["script"] != initial.digest(Path(refine.__file__))
        or known["original"] != refine.BASELINE
        or prior["search"] != initial.PIN
    ):
        raise ValueError("Changed control or solver")
    return designs, original, known["results"], prior


def supports(fields):
    z, x, _, hub, rim = fields
    return [(z[m].tobytes(), x[m].tobytes()) for m in (hub, rim)]


def evaluate(sim, path, fields):
    _, x, bonds, hub, rim = fields
    change = stationary.Transform(stationary.springs(x, bonds, [], hub | rim))
    trials = []
    for angle in initial.ANGLES:
        record = dict(angle_deg=angle)
        try:
            p = initial.pose(sim, path, fields, change, angle)
            record["initial"] = p
            record["refined"] = refine.point(sim, path, fields, change, p)
        except (ValueError, ArithmeticError) as err:
            # Retain every attempted angle. An unresolved angle blocks the verdict.
            record["error"] = str(err)
        trials.append(record)
        print("completed angle", angle, flush=True)
    return trials


def valid(p, r):
    """Check the recorded stop reason and contacts without rerunning LAMMPS."""
    norm = r["mobile_norm_eV_A"]
    trace = r["residuals_eV_A"]
    if (
        not 0 <= r["iterations"] <= refine.LIMIT
        or r["iterations"] + 1 != len(trace)
        or not math.isclose(trace[0], p["mobile_norm_eV_A"], rel_tol=1e-8, abs_tol=1e-11)
        or not math.isclose(trace[-1], norm, rel_tol=1e-8, abs_tol=1e-10)
        or not math.isclose(r["holding_pN_nm"], EV_TO_PN_NM * r["holding_eV_per_rad"])
        or r["energy_drop_eV"] != p["energy_eV"] - r["energy_eV"]
        or r["energy_drop_eV"] < -2e-7
        or max(r["fresh_force_change_eV_A"], r["fresh_energy_change_eV"]) > 2e-6
    ):
        raise ValueError("Changed force or energy check")
    passed = (
        norm <= refine.TARGET
        and r["torque_imbalance_eV_per_rad"] <= 1e-5
        and r["net_eV_A"] < 1e-6
        and all(
            q["lost_bonds"] == q["inner"] == 0 for q in (p["initial_contacts"], r["final_contacts"])
        )
    )
    if passed != r["valid"]:
        raise ValueError("Contradictory endpoint")
    return passed


def assess(trials):
    if [r["angle_deg"] for r in trials] != list(initial.ANGLES):
        raise ValueError("Changed angles")
    coarse = []
    final = []
    for row in trials:
        angle = row["angle_deg"]
        p = row.get("initial")
        r = row.get("refined")
        if p is not None:
            if p["angle_deg"] != angle:
                raise ValueError("Changed initial angle")
            coarse.append(p)
        if "error" in row:
            if r is not None:
                raise ValueError("Contradictory outcome")
            continue
        if p is None or r is None or r["angle_deg"] != angle:
            raise ValueError("Missing refinement")
        valid(p, r)
        final.append(r)
    return dict(
        initial=initial.slopes(coarse) if len(coarse) == 5 else None,
        final=initial.slopes(final) if len(final) == 5 else None,
    )


def compare(slopes, design, reference, controls, name):
    base = controls["reference"]["stiffness"]
    old = controls[name]["stiffness"]
    if not c.eligible(design["pair_mDa"], reference["pair_mDa"]):
        raise ValueError("Over mass limit")
    if not all(row["valid"] for row in base + old):
        raise ValueError("Missing control")
    if not slopes or not all(s["valid"] for s in slopes):
        return {"status": "unresolved"}

    def ratio(rows):
        return [
            p["torque_eV_per_rad2"] / q["torque_eV_per_rad2"]
            for p, q in zip(slopes, rows, strict=True)
        ]

    fraction = ratio(base)
    return dict(
        status="met" if fraction[0] >= RETAIN else "below",
        fraction_of_original=fraction,
        fraction_of_previous=ratio(old),
    )


def run(path, saved=None):
    designs, original, controls, prior = frozen()
    if saved is None:
        if initial.digest(path) != prior["library"]:
            raise ValueError("Different LAMMPS")
        sim = Simulator.local()
    fixture = initial.fixture(c.recover(original, "reference")[1])
    result = {}
    for name in NAMES:
        _, rotor = c.recover(designs, name)
        fields = initial.fixture(rotor)
        if supports(fields) != supports(fixture):
            raise ValueError("Different clamps")
        _, _, _, hub, rim = fields
        print("checking", name, flush=True)
        records = evaluate(sim, path, fields) if saved is None else saved["results"][name]["trials"]
        stiffness = assess(records)
        result[name] = dict(
            hub=int(hub.sum()),
            rim=int(rim.sum()),
            free=int((~(hub | rim)).sum()),
            carbon_sha256=designs[name]["carbon_sha256"],
            trials=records,
            stiffness=stiffness,
            verdict=compare(
                stiffness["final"], designs[name], designs["reference"], controls, name
            ),
        )
    doc = dict(
        version="body-endpoints-v1",
        designs=PIN,
        original=screen.KNOWN,
        script=initial.digest(Path(__file__)),
        engine=prior["lammps"],
        library=prior["library"],
        CH_airebo=POTENTIAL_SHA256,
        force_target_eV_A=refine.TARGET,
        minimum_retention=RETAIN,
        results=result,
    )
    if saved is not None and c.encode(saved) != c.encode(doc):
        raise ValueError("Changed measurements")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=stationary.SHARED)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.record and args.record.exists():
        parser.error("Choose a new output")
    doc = run(args.library, None if args.check is None else json.loads(args.check.read_bytes()))
    if args.verify and c.encode(doc) != c.encode(json.loads(args.verify.read_bytes())):
        raise ValueError("Different endpoints")
    if args.record:
        with args.record.open("x", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    print(doc["version"], "recorded" if args.record else "checked")


if __name__ == "__main__":
    main()
