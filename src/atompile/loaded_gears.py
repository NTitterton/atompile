"""Read the flexible, two-shaft experiment. No model, LAMMPS or CAD checkout."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

import numpy as np

from . import gear_states, guide, mesh_results, mesh_state, tables
from .snapshot import Snapshot

ROOT = tables.DEFAULT / "loaded-mesh"
CONTROL = "963.reference"
SUBMISSIONS = ("0000000000000000", "3010100233132320")
SPLITS = ("calibration", "practice")
OUTPUT = np.array([81.5, 0.0, -5.75])
TARGETS = {"S8": 4518, CONTROL: 11274, **dict.fromkeys(SUBMISSIONS, 9362)}


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("loaded-mesh", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", sha256):
        raise ValueError("Supply the trusted Loaded Mesh digest")
    db = Snapshot(root, sha256=sha256)
    n = db.counts.get("states", {}).get("practice", 0)
    expected = dict(
        rotors=dict(geometry=4),
        measurements=dict(calibration=1, practice=1024),
        states=dict(calibration=1, practice=n),
        task=dict(practice=1),
    )
    if db.counts != expected or not 1 <= n <= 1024:
        raise ValueError("Expected the complete table inventory")
    return db


def rows(db, name, split, **options):
    for b in db.batches(name, split, **options):
        yield from b.to_pylist()


def conditions(db):
    (task,) = rows(db, "task", "practice")
    config = json.loads(task["rules_json"])
    if (
        tuple(config["entrants"]) != SUBMISSIONS
        or config["starts"] != 256
        or config["load_pN_nm"] != 925
    ):
        raise ValueError("Unexpected patterns or service")
    return config


@dataclass(frozen=True)
class Body:
    z: np.ndarray
    x: np.ndarray
    bonds: np.ndarray
    hub: np.ndarray

    @classmethod
    def from_row(cls, data):
        z, x = gear_states.numbers_and_positions(data)
        edges = np.asarray(data["bond_index"])
        if (
            len(z) != TARGETS.get(data["id"])
            or edges.ndim != 2
            or edges.shape[1] != 2
            or edges.dtype.kind not in "iu"
            or not len(edges)
            or edges.max() >= len(z)
            or edges.min() < 0
        ):
            raise ValueError("Invalid drawing size or bonds")
        sha = hashlib.sha256()
        for a, dtype in ((z, "<i2"), (x, "<f8"), (edges, "<i8")):
            sha.update(np.ascontiguousarray(a, dtype=dtype).tobytes())
        hub = (z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10)
        if (
            sha.hexdigest() != data["geometry_sha256"]
            or np.flatnonzero(hub).tolist() != data["anchors"]
        ):
            raise ValueError("Different drawing or supports")
        return cls(z, x, edges, hub)

    def rotated(self, angle):
        c, s = math.cos(angle), math.sin(angle)
        x = self.x @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        return Body(self.z, x, self.bonds, self.hub)


@dataclass(frozen=True)
class Assembly:
    driver: Body
    follower: Body
    axis: np.ndarray

    @property
    def z(self):
        return np.r_[self.driver.z, self.follower.z]

    @property
    def bonds(self):
        return np.vstack((self.driver.bonds, self.follower.bonds + len(self.driver.z)))

    @property
    def initial(self):
        return np.vstack((self.driver.x, self.follower.x + self.axis))


def library(db):
    result = {}
    for r in rows(db, "rotors", "geometry"):
        if r["id"] in result:
            raise ValueError("Repeated shape")
        result[r["id"]] = Body.from_row(r)
    if set(result) != set(TARGETS):
        raise ValueError("Incomplete geometry")
    return result


def place(shapes, row):
    turn = row["turn"]
    lag = row["initial_lag"]
    if not (type(lag) is float and abs(lag) <= 0.35 and type(turn) is float and 0 <= turn < 16):
        raise ValueError("No starting seat")
    x = shapes["S8"].rotated(turn * math.pi / 4)
    y = shapes[row["drawing"]].rotated(math.pi + math.pi / 8 * (0.5 - turn + 5 + lag))
    return Assembly(x, y, OUTPUT.copy())


def identify(row):
    if row["drawing"] == CONTROL:
        if (row["key"], row["turn"], row["load_pN_nm"]) != ("reference", 0.125, 925):
            raise ValueError("Unexpected reference")
        return SPLITS[0]
    i = row["index"]
    j = SUBMISSIONS.index(row["drawing"])
    load = row["load_pN_nm"]
    if (
        type(i) is not int
        or not 0 <= i < 256
        or row["turn"] != i / 16
        or abs(load) != 925
        or row["key"] != f"{i:03d}-{'p' if load > 0 else 'm'}-{j}"
    ):
        raise ValueError("Unexpected position or gear")
    return SPLITS[1]


def describe(key, entry, config, offset):
    r = entry["record"]
    proof = entry["check"]
    check = mesh_results.classify(config, r, proof)
    available = r["state"] is not None
    seen = r["final"] if available else None
    item = dict(
        key=key,
        drawing=r["drawing"],
        index=int(16 * r["turn"]),
        turn=r["turn"],
        load_pN_nm=r["load_pN_nm"],
        initial_lag=r["rigid"]["lag"],
        final_lag=r.get("lag"),
        initial_input_pN_nm=check["rigid"],
        final_input_pN_nm=check["flex"],
        ideal_pN_nm=r["load_pN_nm"] / 2,
        holder_pN_nm=seen["driver"]["hub_pN_nm"] if available else None,
        support_nN=seen["contact"]["support_nN"] if available else None,
        gap=seen["contact"]["gap"] if available else None,
        energy_eV=r.get("energy_eV"),
        status=check["status"],
        flags=check["reasons"],
        extra_cc=check["extra_cc"],
        state_sha256=r["state"],
        offset=offset if available else None,
    )
    identify(item)
    return item


def unpack(row, config):
    entry = dict(
        key=row["key"],
        record=json.loads(row["measurement_json"]),
        check=json.loads(row["audit_json"]),
    )
    if any(row[k] != v for k, v in describe(row["key"], entry, config, row["offset"]).items()):
        raise ValueError("Different physical labels")
    return entry


def sequence(db, split, *, config=None):
    """Yield all rows, including misses. A state offset belongs to its own split."""
    if split not in SPLITS:
        raise ValueError("Unknown panel")
    if config is None:
        config = conditions(db)
    offset = 0
    count = 0
    for item in rows(db, "measurements", split):
        if identify(item) != split:
            raise ValueError("Unexpected split")
        if split == "practice":
            index = (
                4 * item["index"]
                + 2 * int(item["load_pN_nm"] < 0)
                + SUBMISSIONS.index(item["drawing"])
            )
            if index != count:
                raise ValueError("Out of order")
        obs = unpack(item, config)
        if item["state_sha256"] is not None:
            if item["offset"] != offset:
                raise ValueError("Changed state offset")
            offset += 1
        count += 1
        yield item, obs
    if count != db.counts["measurements"][split] or offset != db.counts["states"][split]:
        raise ValueError("Missing measurements")


def grade(db):
    cfg = conditions(db)
    return mesh_results.grade(cfg, (entry for _, entry in sequence(db, "practice", config=cfg)))


@dataclass(frozen=True)
class Endpoint:
    """One loaded pair, with sites in the original order within each finished gear."""

    row: dict
    assembly: Assembly
    values: np.ndarray
    analysis: dict

    def ase(self):
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator

        frame = self.assembly
        n = len(frame.driver.z)
        obj = Atoms(numbers=frame.z, positions=self.values[:, :3], pbc=False)
        obj.new_array(
            "component", np.r_[np.zeros(n, dtype=int), np.ones(len(frame.follower.z), dtype=int)]
        )
        obj.new_array("site", np.r_[np.arange(n), np.arange(len(frame.follower.z))])
        obj.new_array("hub", np.r_[frame.driver.hub, frame.follower.hub])
        obj.new_array("initial", frame.initial)
        obj.set_masses(np.where(frame.z == 1, 1.008, 12.011))
        obj.info.update(
            {
                k: self.row[k]
                for k in ("key", "drawing", "turn", "status", "load_pN_nm", "state_sha256")
            }
        )
        obj.calc = SinglePointCalculator(
            obj, energy=self.row["energy_eV"], forces=self.values[:, 3:]
        )
        return obj


def compare(x, y):
    if type(x) is float:
        if type(y) is not float or not math.isclose(x, y, abs_tol=2e-7, rel_tol=1e-10):
            raise ValueError("Different reaction")
    elif isinstance(x, dict):
        if not isinstance(y, dict) or x.keys() != y.keys():
            raise ValueError("Different state fields")
        for k, v in x.items():
            compare(v, y[k])
    elif isinstance(x, list):
        for a, b in zip(x, y, strict=True):
            compare(a, b)
    elif x != y:
        raise ValueError("Inconsistent state identifiers")


def restore(shapes, row, entry, state):
    split = identify(row)
    if (
        state["key"] != row["key"]
        or row["offset"] is None
        or row["state_sha256"] != state["state_sha256"]
        or split != state["panel"]
    ):
        raise ValueError("State and request differ")
    frame = place(shapes, row)
    data = gear_states.array(len(frame.z), gear_states.packed(state), row["state_sha256"])
    props = mesh_state.evaluate(frame, data[:, :3], data[:, 3:])
    compare(props, entry["record"]["final"])
    return Endpoint(row, frame, data, props)


def endpoint(db, row, *, shapes=None):
    """Recover one recorded pose by the offset on its measurement."""
    split = identify(row)
    if row["offset"] is None:
        raise ValueError("No stored endpoint for this attempt")
    entry = unpack(row, conditions(db))
    (state,) = rows(db, "states", split, offset=row["offset"], take=1)
    return restore(shapes or library(db), row, entry, state)
