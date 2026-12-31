"""Two static gear assemblies placed at the force peaks of rigid launches.

Read the measurements without the atom shards. Request either end of a hold
when you need the actual coordinates, internal forces and clamped sites.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

import numpy as np

from . import gear_states, guide, loaded_gears, mesh_state, tables
from . import peak_contacts as score
from .snapshot import Snapshot

ROOT = tables.DEFAULT / "peak-contacts"
SHAPES = {
    "S8": (4518, "8dda0809d3ba7930da08205a4c0b26ef0898ab212f22cf4f033f421a90fe8954"),
    "both-34-042": (10127, "7a77ce8337bc6de38407b4ac342471da7bbc52b9d02190d4df4b3677feb149b0"),
    "ring-94": (10596, "7687dd7b78c6fa41c4a03bdb5f7856c2513ef8d8dbac0eb974884ed2fd2731ab"),
}
PLAN = "4bf9bc23bcb4689e7967406c3bf2b40b03e6ccd41b6af41a323113daf261cd77"
rows = loaded_gears.rows


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("peak-contacts", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", sha256):
        raise ValueError("Supply the Peak Contacts manifest digest")
    db = Snapshot(root, sha256=sha256)
    n = db.counts.get("states", {}).get("relaxed", 0)
    if not 1 <= n <= 256 or db.counts != dict(
        contacts=dict(practice=256),
        rotors=dict(geometry=3),
        states=dict(initial=256, relaxed=n),
        study=dict(practice=1),
    ):
        raise ValueError("Different study inventory")
    return db


def rotor(data):
    key = data["id"]
    z, x = gear_states.numbers_and_positions(data)
    n, pin = SHAPES[key]
    edges = np.asarray(data["bond_index"])
    if (
        len(z) != n
        or data["teeth"] != (8 if key == "S8" else 16)
        or edges.ndim != 2
        or edges.shape[1] != 2
        or edges.dtype.kind not in "iu"
        or not len(edges)
        or edges.min() < 0
        or edges.max() >= len(z)
    ):
        raise ValueError("Bad rotor")
    h = hashlib.sha256()
    for a, dtype in ((z, "<i2"), (x, "<f8"), (edges, "<i8")):
        h.update(np.ascontiguousarray(a, dtype=dtype).tobytes())
    hub = (z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10)
    if (
        pin != h.hexdigest()
        or data["geometry_sha256"] != pin
        or np.flatnonzero(hub).tolist() != data["anchors"]
    ):
        raise ValueError("Changed atoms, bonds or hub")
    return loaded_gears.Body(z, x, edges, hub)


def library(db):
    parts = list(rows(db, "rotors", "geometry"))
    if [q["id"] for q in parts] != list(SHAPES):
        raise ValueError("Different rotor order")
    return {q["id"]: rotor(q) for q in parts}


def entry(i, event, raw, offset):
    """A missing comparison, a stopped optimization and a small force are distinct."""
    if type(i) is not int or not 0 <= i < 256 or type(offset) is not int or not 0 <= offset <= i:
        raise ValueError("Invalid trial or state index")
    key = score.poses()[i]
    source, j, d, method, name = key
    if (
        event["key"] != list(key[:-1])
        or raw["key"] != list(key)
        or raw["event"] != score.stamp(event)
        or raw["flags"] != score.grade(raw)
    ):
        raise ValueError("Different held pose or grade")
    point = event["peak"]
    angle = point[1] + (j % 8) * (math.tau / 8)
    if event["pose"] != [angle, point[2], score.AXIS[0], score.AXIS[2]]:
        raise ValueError("Inconsistent shaft angles")
    complete = raw["stop"] is None
    usable = not raw["flags"]
    if complete:
        if score.rigid_consistency(event, raw["start"]["contact"]) != raw["reconstruction_error"]:
            raise ValueError("Changed contact")
        if (
            not re.fullmatch(r"[a-f0-9]{64}", raw["state"])
            or abs(raw["solver"]["initial_eV"] - raw["energy_eV"] - raw["solver"]["drop_eV"]) > 4e-6
        ):
            raise ValueError("Invalid relaxation")
    return dict(
        id=i,
        peak_id=i // 2,
        source=source,
        position=j,
        direction=d,
        alignment=method,
        drawing=name,
        time_ps=point[0],
        driver_rad=angle,
        follower_rad=point[2],
        trace_sha256=event["trace"],
        rigid_nN=event["rigid_nN"],
        held_nN=score.support(raw["final"]) if usable else None,
        valid=usable,
        stop=raw["stop"],
        flags=raw["flags"],
        relaxed_row=offset if complete else None,
        relaxed_sha256=raw["state"],
        drop_eV=raw["solver"]["drop_eV"] if complete else None,
        residual_eV_A=raw["final"]["mobile_eV_A"] if complete else None,
    )


def contacts(db):
    """Yield the full crossed schedule. Requires only the contacts table."""
    k = 0
    previous = None
    for i, row in zip(range(256), rows(db, "contacts", "practice"), strict=True):
        event = json.loads(row["peak_json"])
        raw = json.loads(row["measurement_json"])
        item = entry(i, event, raw, k)
        if not re.fullmatch(r"[a-f0-9]{64}", row["initial_sha256"]) or not math.isfinite(
            row["initial_energy_eV"]
        ):
            raise ValueError("Invalid initial measurement")
        if (
            raw["stop"] is None
            and abs(raw["solver"]["initial_eV"] - row["initial_energy_eV"]) > 2e-6
        ):
            raise ValueError("Different initial energy")
        if score.stamp(item) != score.stamp({key: row[key] for key in item}) or (
            i % 2 and event != previous
        ):
            raise ValueError("Different reaction or paired source")
        previous = event
        k += int(row["relaxed_row"] is not None)
        yield row
    if k != db.counts["states"]["relaxed"]:
        raise ValueError("Missing relaxed records")


def grade(db):
    (study,) = rows(db, "study", "practice")
    cfg = json.loads(study["rules_json"])
    score.validate(cfg)
    outcome = json.loads(study["results_json"])
    plan = json.loads(study["plan_json"])
    seen = list(contacts(db))
    records = [json.loads(r["measurement_json"]) for r in seen]
    if (
        hashlib.sha256(study["plan_json"].encode()).hexdigest() != PLAN
        or hashlib.sha256(study["rules_json"].encode()).hexdigest() != score.PIN
        or study["plan_sha256"] != PLAN
        or outcome["plan"] != PLAN
        or plan["rules"] != score.PIN
        or plan["peaks"] != [json.loads(x["peak_json"]) for x in seen[::2]]
        or score.stamp(records) != outcome["payload"]
        or outcome["traversals"] != 2
    ):
        raise ValueError("Different plans, panel or measurements")
    replay = score.score(plan["peaks"], records)
    if any(score.stamp(outcome[k]) != score.stamp(v) for k, v in replay.items()):
        raise ValueError("Different static results")
    return replay


def place(shapes, row):
    """The driver register is already present in driver_rad."""
    return loaded_gears.Assembly(
        shapes["S8"].rotated(row["driver_rad"]),
        shapes[row["drawing"]].rotated(row["follower_rad"]),
        np.array(score.AXIS),
    )


@dataclass(frozen=True)
class Hold:
    row: dict
    stage: str
    assembly: loaded_gears.Assembly
    values: np.ndarray
    energy_eV: float
    analysis: dict

    def ase(self):
        """Return bare internal forces, including at the constrained sites."""
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator

        frame = self.assembly
        n, m = len(frame.driver.z), len(frame.follower.z)
        obj = Atoms(numbers=frame.z, positions=self.values[:, :3], pbc=False)
        obj.set_masses(np.where(frame.z == 1, 1.008, 12.011))
        obj.new_array("site", np.r_[np.arange(n), np.arange(m)])
        obj.new_array("component", np.r_[np.zeros(n, dtype=int), np.ones(m, dtype=int)])
        obj.new_array("hub", np.r_[frame.driver.hub, frame.follower.hub])
        obj.new_array("reference", frame.initial)
        obj.info.update(
            {
                k: self.row[k]
                for k in (
                    "id",
                    "peak_id",
                    "source",
                    "position",
                    "direction",
                    "alignment",
                    "drawing",
                    "valid",
                )
            }
        )
        obj.info.update(
            stage=self.stage,
            state_sha256=self.row[self.stage + "_sha256"],
            flags=",".join(self.row["flags"]),
        )
        obj.calc = SinglePointCalculator(obj, energy=self.energy_eV, forces=self.values[:, 3:])
        return obj


def offset(row, stage):
    if stage == "initial":
        return row["id"]
    if stage != "relaxed":
        raise ValueError("Choose initial or relaxed")
    if row["relaxed_row"] is None:
        raise ValueError("Optimization stopped before an endpoint was recorded")
    return row["relaxed_row"]


def restore(shapes, row, stage, state):
    """Check atom identities, anchors, forces, and agreement with the published reading."""
    offset(row, stage)
    pin = row[stage + "_sha256"]
    if (
        state["id"] != row["id"]
        or state["stage"] != stage
        or state["state_sha256"] != pin
        or state["drawing"] != row["drawing"]
    ):
        raise ValueError("Mismatched contact and state")
    frame = place(shapes, row)
    a = gear_states.array(len(frame.z), gear_states.packed(state), pin)
    fixed = np.r_[frame.driver.hub, frame.follower.hub]
    x = a[:, :3].copy()
    f = a[:, 3:].copy()
    indices = fixed if stage == "relaxed" else slice(None)
    if not np.allclose(frame.initial[indices], x[indices], atol=3e-12, rtol=0):
        raise ValueError("Moved anchors or wrong initial pose")
    props = mesh_state.evaluate(frame, x, f)
    event = json.loads(row["peak_json"])
    raw = json.loads(row["measurement_json"])
    if stage == "initial":
        energy = row["initial_energy_eV"]
        score.rigid_consistency(event, props["contact"])
        if raw["stop"] is None:
            loaded_gears.compare(props, raw["start"])
    else:
        energy = raw["energy_eV"]
        if raw["state"] != pin:
            raise ValueError("Different relaxed file")
        loaded_gears.compare(props, raw["final"])
    if not math.isfinite(energy) or energy != state["energy_eV"]:
        raise ValueError("Changed potential energy")
    return Hold(row, stage, frame, a, energy, props)


def read(db, i, stage="initial", *, shapes=None):
    """Read one state. Check valid before including a hold in a physical comparison."""
    if type(i) is not int or not 0 <= i < 256:
        raise ValueError("Expected a trial number from 0 to 255")
    row = list(contacts(db))[i]
    number = offset(row, stage)
    if shapes is None:
        shapes = library(db)
    (data,) = rows(db, "states", stage, offset=number, take=1)
    return restore(shapes, row, stage, data)


def states(db, stage):
    """Stream states in trial order, skipping only absent endpoints."""
    if stage not in ("initial", "relaxed"):
        raise ValueError("Unknown stage")
    shapes = library(db)
    items = rows(db, "states", stage, batch_size=1)
    index = 0
    for row in contacts(db):
        if stage == "relaxed" and row["relaxed_row"] is None:
            continue
        state = next(items, None)
        if state is None or offset(row, stage) != index:
            raise ValueError("Missing atomic state")
        index += 1
        yield restore(shapes, row, stage, state)
    if next(items, None) is not None or db.counts["states"][stage] != index:
        raise ValueError("Extra or missing fixed-hub states")
