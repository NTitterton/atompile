"""How much smaller can repeated tooth edits make the S8 and H16 rotors?

Use the two distributed drawings and the canonical cuts. No simulator outcomes,
trained choices or held-out installations are inputs to this calculation.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from atompile import rebuild_game
from nanollm.gears import carve, joint, turn_live
from nanollm.workshop import tooth_rows

# Millidaltons. Same atomic weights as Rotor.inertia. Compare caps as integers.
WEIGHTS = {1: 1008, 6: 12011}
BUDGETS = (100, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 85, 80)


def measure(z, xyz):
    """Use nuclear centers relative to the specified axis through the xy origin."""
    z = np.asarray(z)
    xyz = np.asarray(xyz, float)
    if (
        z.ndim != 1
        or not z.size
        or z.dtype.kind not in "iu"
        or not np.isin(z, list(WEIGHTS)).all()
        or xyz.shape != (len(z), 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Expected finite C/H centers")
    counts = {k: int((z == k).sum()) for k in WEIGHTS}
    mass = sum(WEIGHTS[k] * v for k, v in counts.items())
    weights = np.where(z == 6, WEIGHTS[6], WEIGHTS[1])
    radii = np.hypot(xyz[:, 0], xyz[:, 1])
    diameter = 2 * float(radii.max())
    inertia = float(np.sum(radii * radii * weights)) / 1000
    thickness = float(np.ptp(xyz[:, 2]))
    offset = float(np.linalg.norm(np.average(xyz[:, :2], weights=weights, axis=0)))
    if not all(math.isfinite(v) for v in [diameter, inertia, thickness, offset]):
        raise ValueError("Nonfinite geometry")
    return dict(
        atoms=len(z),
        carbon=counts[6],
        hydrogen=counts[1],
        mass_mDa=mass,
        diameter_A=round(diameter, 8),
        thickness_A=round(thickness, 8),
        moment_Da_A2=round(inertia, 5),
        center_offset_A=round(offset, 8),
    )


def part_rows(side):
    index = tooth_rows.inventory(side)
    original = tooth_rows.material(side)[0].atoms
    data = {}
    for mask in index.masks:
        item = tooth_rows.variant(side, mask)
        part = item.part
        atoms = part.atoms
        record = measure(atoms.numbers, atoms.xyz)
        mass, center = carve.centered(atoms)
        lifted = np.concatenate((original.numbers[item.retained], np.ones(len(item.caps), int)))
        if (
            not np.array_equal(lifted, atoms.numbers)
            or not math.isclose(mass, record["mass_mDa"] / 1000, abs_tol=1e-8, rel_tol=0)
            or not math.isclose(
                float(np.linalg.norm(center[:2])),
                record["center_offset_A"],
                abs_tol=6e-9,
                rel_tol=0,
            )
            or not math.isclose(part.inertia, record["moment_Da_A2"], abs_tol=6e-6, rel_tol=1e-14)
            or not math.isclose(part.radius * 2, record["diameter_A"], abs_tol=6e-9, rel_tol=0)
        ):
            raise ValueError("Mass, dimensions or cut does not match rotor")
        data[mask] = dict(
            mask=mask,
            original_menu=mask in index.legacy.values(),
            new_hydrogens=len(item.caps),
            **record,
        )
    return data


def bounds(part):
    fields = ("mass_mDa", "diameter_A", "thickness_A", "moment_Da_A2")
    result = {}
    for key in fields:
        values = [x[key] for x in part.values()]
        low = min(values)
        ties = [r["mask"] for r in part.values() if r[key] == low]
        result[key] = dict(
            original=part[0][key],
            minimum=low,
            maximum=max(values),
            distinct=len(set(values)),
            first_minimum=min(ties),
            at_minimum=len(ties),
        )
    return result


def pairs(left, right, choices):
    """Deduplicate by masks. No statement here about compatibility under load."""
    requested = set(choices)
    if not requested:
        raise ValueError("No shapes")
    masses = {x: left[x[0]]["mass_mDa"] + right[x[1]]["mass_mDa"] for x in requested}
    base = left[0]["mass_mDa"] + right[0]["mass_mDa"]
    low = min(masses.values())
    best = [k for k, v in masses.items() if v == low]
    counts = {
        str(percent): sum(m * 100 <= base * percent for m in masses.values()) for percent in BUDGETS
    }
    return dict(
        shapes=len(masses),
        distinct_masses=len(set(masses.values())),
        min_mDa=low,
        max_mDa=max(masses.values()),
        first_minimum=list(min(best)),
        at_minimum=len(best),
        under_or_at_percent_of_intact=counts,
    )


def report():
    a, b = (part_rows(s) for s in joint.KEYS)
    prior = itertools.product(
        *([i for i, r in side.items() if r["original_menu"]] for side in (a, b))
    )
    site = dict(start=0, span=0.0, axial=0.0, pitch=0.0, load=0.0, diameter=0.0)
    builds = [(r["s8_mask"], r["h16_mask"]) for r in rebuild_game.menu(site)]
    families = dict(
        intact=[(0, 0)],
        shims=[builds[0]],
        rebuild=builds,
        original_menu=prior,
        all_rows=itertools.product(a, b),
    )
    return dict(
        version="shape-budget-v1",
        cad_sha256={s: turn_live.CAD[s] for s in joint.KEYS},
        weights_mDa={"H": WEIGHTS[1], "C": WEIGHTS[6]},
        scope="One S8 and one H16. Unmounted. Nuclear centers only. No mechanical grades.",
        parts={s: bounds(p) for s, p in zip(joint.KEYS, (a, b), strict=True)},
        pairs={k: pairs(a, b, c) for k, c in families.items()},
        rotors={s: list(p.values()) for s, p in zip(joint.KEYS, (a, b), strict=True)},
    )


def main():
    args = argparse.ArgumentParser(description=__doc__)
    mode = args.add_mutually_exclusive_group()
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    a = args.parse_args()
    results = report()
    if a.verify and results != json.loads(a.verify.read_bytes()):
        raise ValueError("Different drawing, masks or measurements")
    if a.record:
        with a.record.open("x", encoding="utf-8") as dest:
            json.dump(results, dest, indent=2, allow_nan=False)
            dest.write("\n")
    print("Reference and minimum masses in Da, with the first pair of masks attaining the minimum")
    for k, r in results["pairs"].items():
        print(k, r["shapes"], r["min_mDa"] / 1000, r["max_mDa"] / 1000, r["first_minimum"])
    print("Pair counts by budget", results["pairs"]["all_rows"]["under_or_at_percent_of_intact"])


if __name__ == "__main__":
    main()
