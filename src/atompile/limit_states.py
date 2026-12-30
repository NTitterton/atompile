"""Restore original-order forces and displacements for each free-rim trial."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from . import free_states
from . import gear_states as atoms
from . import rim_limits as a

ss, rt, precision = a.op.shared, a.rt, a.precision


def mass(z):
    return int((z == 1).sum() * 1008 + (z == 6).sum() * 12011)


def inventory(db):
    stock = {}
    for item in a.rows(db, "rotors", "geometry"):
        name = item["gear"]
        if name in stock or item["drawing"] != a.signals.identity(item):
            raise ValueError("Unknown or repeated geometry")
        stock[name] = item
    weight = mass(atoms.numbers_and_positions(stock["S8"])[0])
    for name, item in stock.items():
        z, _ = atoms.numbers_and_positions(item)
        expected = weight if name == "S8" else weight + mass(z)
        if expected != item["pair_mDa"]:
            raise ValueError("Changed moving mass")
    return stock


def patterns(study, doc):
    """Labels and shares in order. The release follows its own signed push."""
    if study in ("opposed", "paths", "conditioned"):
        for pair, n in a.op.CASES:
            yield f"{pair}.{n}", a.op.layout(pair)
    elif study == "service":
        for pair, s in a.service.AXES:
            yield a.service.key(pair, s), a.op.layout(pair)
    elif study == "threshold":
        for n in rt.schedule(doc["name"]):
            yield str(n), doc["shares"]
    else:
        raise ValueError("No applied load pattern here")


def sequence(study, doc):
    """Link each original state to the correct unloaded or loaded predecessor."""
    if study == "precision":
        for group, loads in precision.schedule().items():
            for n in loads:
                name = f"{group}.{n}"
                zero = ("final" if group == "fresh" else group) + ".0"
                yield name, ("refine" if n else "zero"), zero, None, doc[name]
        return
    yield "zero", "zero", None, None, doc["zero"]
    for key, w in patterns(study, doc):
        step = doc["loads"][key]
        yield key, "load", "zero", w, step
        if step["release"] is not None:
            yield key + ".off", "release", key, w, step["release"]


@dataclass(frozen=True)
class Point:
    gear: dict
    name: str
    step: str
    record: dict
    data: np.ndarray
    shares: list | None
    origin: np.ndarray

    def projections(self):
        """All eight displacements relative to the current unloaded reference, in mdeg."""
        z, x = atoms.numbers_and_positions(self.gear)
        return rt.design.projections(rt.design.unit(z, x), self.data[:, :3] - self.origin[:, :3])

    def ase(self):
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator

        z, x = atoms.numbers_and_positions(self.gear)
        part = Atoms(numbers=z, positions=self.data[:, :3], pbc=False)
        part.set_masses(np.where(z == 6, 12.011, 1.008))
        part.new_array("hub", (z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10))
        part.new_array("site", np.arange(len(z), dtype=np.int32))
        part.info.update(
            gear=self.gear["gear"], step=self.name, nominal_pN_nm=self.record["nominal_pN_nm"]
        )
        part.calc = SinglePointCalculator(
            part, energy=self.record["energy_eV"], forces=self.data[:, 3:]
        )
        return part


def checked(trial, rotor, states, allocation=None):
    if (
        trial["gear"] != rotor["gear"]
        or trial["drawing"] != rotor["drawing"]
        or trial["pair_mDa"] != rotor["pair_mDa"]
        or a.signals.identity(rotor) != rotor["drawing"]
    ):
        raise ValueError("Wrong coordinate system")
    z, x = atoms.numbers_and_positions(rotor)
    study = trial["study"]
    doc = json.loads(trial["record_json"])
    it = iter(states)
    count = 0
    refs = {}
    for key, phase, base, w, item in sequence(study, doc):
        obs = item["record"]
        if obs is None:
            continue
        row = next(it, None)
        if (
            row is None
            or row["step"] != key
            or row["phase"] != phase
            or any(row[k] != trial[k] for k in ("gear", "level", "drawing"))
            or row["state_sha256"] != obs["state_sha256"]
        ):
            raise ValueError("Wrong state order or identity")
        data = atoms.array(len(z), atoms.packed(row), obs["state_sha256"])
        count += 1
        if study == "precision":
            w = allocation
            if w is None:
                raise ValueError("Supply the balanced shares for the precision study")
        if phase == "zero":
            original = data
            if study in ("threshold", "precision"):
                w = doc["shares"] if study == "threshold" else w
                proof = ss.check(z, x, w, data[:, :3], data, obs)
            else:
                proof = free_states.compare(z, x, 0, obs, data, data[:, :3])
            refs[key] = (data, obs)
        elif phase == "release":
            original, first = refs["zero"]
            triggered, on = refs.pop(base)
            measured = ss.check(z, x, w, triggered[:, :3], data, obs)
            proof = ss.off(z, original, triggered, data, first, on, obs, measured, w, x)
        else:
            original, source = refs[base]
            if study == "precision" and source["state_sha256"] != item["zero"]:
                raise ValueError("Wrong refined unloaded state")
            if study == "service":
                proof = a.service.check(z, x, w, original, data, obs)
            elif study in ("threshold", "precision"):
                proof = rt.check(z, x, w, original, data, obs)
            else:
                proof = ss.check(z, x, w, original[:, :3], data, obs)
            if phase == "load":
                refs[key] = (data, obs)
        a.signals.compare(item["audit"], proof)
        yield Point(rotor, key, phase, obs, data, w, original)
    if count != trial["saved"] or next(it, None) is not None:
        raise ValueError("Unexpected state count")


def points(db, trial, *, stock=None, docs=None):
    stock = stock or inventory(db)
    study = trial["study"]
    if study not in a.STUDIES:
        raise ValueError("Unrecognized load study")
    allocation = None
    if study == "precision":
        plans = docs or a.plans(db)
        allocation = rt.allocations(plans["sharing"], plans["bounds"])[precision.NAME]["shares"]

    def select():
        if trial["saved"]:
            for chunk in db.batches(
                "states", study, offset=trial["first_state"], take=trial["saved"]
            ):
                yield from chunk.to_pylist()

    yield from checked(trial, stock[trial["gear"]], select(), allocation)
