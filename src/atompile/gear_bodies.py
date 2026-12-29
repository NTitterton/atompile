"""Portable reconstruction of AtomPile Gear Bodies from the released tables.

Use only the geometry table for the twelve complete pairs. A recorded
proposal is relative to the tooth-edited reference, including when its
parent copied some of the same carbon deletions.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from nanollm.gears import carve
from nanollm.gears.mount_report import compare_lock
from nanollm.workshop import body_cuts as cuts

from . import compliance, five_loads, gear_states
from . import rebuild_geometry as geo
from .shim_results import rows

BODIES = (
    "intact",
    "reference",
    "ring",
    "selected",
    "spring-ring",
    "spring-varied",
    *(f"{label}-{seed}" for label in ("fixed", "updated") for seed in (240317, 240318, 240319)),
)
STARTS = ("moving_forward", "moving_reverse", "cold_forward", "cold_reverse")


def consistent(row, part):
    rotor = part.part
    if (
        row["teeth"] != rotor.teeth
        or row["origin"] != rotor.origin
        or row["retained"] != part.retained.tolist()
        or row["removed"] != part.removed.tolist()
        or row["caps"] != part.caps.tolist()
        or row["cap_length_angstrom"] != carve.LENGTH
        or row["bond_index"] != rotor.bonds.tolist()
        or row["mass_mDa"] != cuts.mass(rotor.atoms)
        or row["atomic_numbers"] != rotor.atoms.numbers.tolist()
        or np.shape(row["positions_angstrom"]) != rotor.atoms.xyz.shape
        or not np.allclose(row["positions_angstrom"], rotor.atoms.xyz, rtol=0, atol=2e-11)
        or not math.isclose(row["moment_Da_A2"], rotor.inertia, rel_tol=1e-12)
    ):
        raise ValueError("Different finished shape")


def tooth_mask(source, mask):
    graph = carve.neighbors(source)
    families = carve.identify(source, *graph)
    recipe = tuple(k for j, k in enumerate(carve.TYPES) if mask & (1 << j))
    return carve.cut(source, graph, families, recipe)


def convert(body, ids, stamp):
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int for i in ids)
        or ids != sorted(set(ids))
        or ids[0] < 0
        or ids[-1] >= len(body.z)
        or cuts.stamp(ids) != stamp
    ):
        raise ValueError("Wrong deletion set")
    return body.build(np.asarray(ids, dtype=int))


@dataclass
class Drawings:
    original: dict
    variants: dict
    stock: cuts.Body

    @classmethod
    def read(cls, records):
        stored = {}
        for r in records:
            k = r["id"]
            if (
                k in stored
                or k not in ("S8", *BODIES)
                or r["rotor"] != ("S8" if k == "S8" else "H16")
            ):
                raise ValueError("Unknown or duplicate drawing")
            stored[k] = r
        if len(stored) != len(BODIES) + 1:
            raise ValueError("Missing geometry")
        root = {k: geo.original(stored[k]) for k in ("S8", "intact")}
        variants = {}
        for k in ("S8", *BODIES):
            rec = stored[k]
            source = "S8" if k == "S8" else "intact"
            if rec["source"] != stored[source]["source"] or rec["tooth_mask"] != (
                0 if k == source else 963
            ):
                raise ValueError("Changed source or teeth")
            if k in ("S8", "intact", "reference"):
                if (
                    rec["parent"] != (None if k == source else source)
                    or rec["body_carbons"]
                    or rec["carbon_sha256"] is not None
                ):
                    raise ValueError("Unexpected base edit")
                item = tooth_mask(root[source], rec["tooth_mask"])
                if k == "reference":
                    stock = cuts.Body(item.part)
            else:
                if rec["parent"] != "reference":
                    raise ValueError("Missing tooth-edited parent")
                item = convert(stock, rec["body_carbons"], rec["carbon_sha256"])
            consistent(rec, item)
            variants[k] = item
        return cls(stored, variants, stock)

    @classmethod
    def from_tables(cls, db):
        return cls.read(rows(db, "rotors", "geometry"))

    def proposal(self, entry):
        """Rebuild an accepted or overweight opening, including its cap sites."""
        if entry["result"] not in ("eligible", "intermediate", "over mass"):
            raise ValueError("Expected a constructed proposal")
        item = convert(self.stock, entry["body_carbons"], entry["carbon_sha256"])
        mass = cuts.mass(item.part.atoms) + self.original["S8"]["mass_mDa"]
        reference = self.original["reference"]["mass_mDa"] + self.original["S8"]["mass_mDa"]
        if entry["pair_mDa"] != mass or cuts.eligible(mass, reference) != (
            entry["result"] == "eligible"
        ):
            raise ValueError("Different mass or eligibility")
        return item

    def launch(self, trial):
        """Restore an actual seated start with its recorded phase in the pair frame."""
        name = trial["body"]
        tooth = trial["driver_start"]
        if (
            name not in BODIES
            or type(tooth) is not int
            or not 0 <= tooth < 8
            or trial["candidate"] != BODIES.index(name)
            or trial["clock"] != (5 - tooth) % 16
            or trial["span_angstrom"] != 81.5
            or trial["axial_angstrom"] != -5.75
            or trial["start"] not in STARTS
            or trial["drive"] not in ("speed", "torque")
            or trial["cold"] is not trial["start"].startswith("cold")
            or trial["pitch_ps"] != 42
            or trial["pitches"] != 16
            or trial["scale"] != 1
            or abs(trial["load_pn_nm"]) not in (650, 787.5, 925, 1062.5, 1200)
            or (trial["load_pn_nm"] < 0) != trial["start"].endswith("reverse")
        ):
            raise ValueError("Different Five Loads start")
        phase = geo.seated(trial)
        a = self.variants["S8"].part
        b = self.variants[name].part
        driver = a.placed(tooth * a.period)
        follower = b.placed(math.pi + b.period * (trial["clock"] + 0.5) + b.period * phase)
        w = 0.0 if trial["cold"] else math.copysign(a.period / 42, trial["load_pn_nm"])
        return dict(
            atomic_numbers=np.r_[driver.numbers, follower.numbers],
            positions_angstrom=np.vstack((driver.xyz, follower.xyz + [81.5, 0.0, -5.75])),
            velocities_angstrom_ps=np.vstack(
                (geo.velocity(w, driver.xyz), geo.velocity(-w / 2, follower.xyz))
            ),
            bond_index=np.vstack((a.bonds, b.bonds + len(driver))),
            component=np.repeat(np.asarray(["S8", name]), [len(driver), len(follower)]),
            site=np.r_[np.arange(len(driver)), np.arange(len(follower))],
        )

    def equilibrium(self, db, name, index):
        """Read one static state and its AIREBO single-point ASE calculator."""
        if name not in BODIES[1:] or type(index) is not int or not 0 <= index < 9:
            raise ValueError("Expected a static cycle point")
        selectors = dict(body=name, index=index)
        reading = geo.unique(db, "cycles", "practice", **selectors)
        offset = 9 * (BODIES.index(name) - 1) + index
        entries = [
            row
            for part in db.batches("states", "practice", offset=offset, take=1)
            for row in part.to_pylist()
        ]
        if len(entries) != 1:
            raise ValueError("Missing static state")
        state = entries[0]
        return gear_states.ase(self.original[name], reading, state)


def task(db, key):
    row = geo.unique(db, "tasks", "practice", id=key)
    return tuple(json.loads(row[k]) for k in ("rules", "plan", "results"))


def loads(db):
    """Recompute the full torque score including every failed launch."""
    cfg, plan, results = task(db, "five-loads")

    def grid():
        for r in rows(db, "measurements", "practice"):
            k = [r["panel"], r["body"], r["load_index"], r["driver_start"], r["drive"], r["start"]]
            yield dict(key=k, result=json.loads(r["result_json"]))

    found = five_loads.report(cfg, plan, grid())
    compare_lock(results["services"], found)
    return found


def elastic(db):
    """Recheck all equilibrium tests and both lightest passing designs."""
    cfg, plan, results = task(db, "compliance")
    grouped = {k: [] for k in cfg["bodies"]}
    for row in rows(db, "cycles", "practice"):
        r = {k: v for k, v in row.items() if k not in ("body", "solver_json")}
        grouped[row["body"]].append(r)
    for readings in grouped.values():
        readings.sort(key=lambda r: r["index"])
    grades = {k: compliance.assess(cfg, v) for k, v in grouped.items()}
    limits = compliance.leaders(cfg, plan, grades)
    if grades != results["judgments"] or results["limits"] != limits:
        raise ValueError("Changed compliant gear ranking")
    return grades, limits
