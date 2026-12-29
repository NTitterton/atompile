"""AtomPile Elastic Gears, in finite carbon/hydrogen drawing order.

Each trial points to its own shard. The outer rim either rotates as a rigid
body under an axial torque, or is completely free under fixed tangential
forces on the carbons in one sector. A nominal torque has a different
meaning in each fixture. Bare potential forces never include the load.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

import numpy as np

from . import (
    compliance,
    free_states,
    gear_bodies,
    gear_states,
    guide,
    sector_flex,
    sector_tables,
    tables,
)
from .brake import EV_TO_PN_NM
from .shim_results import rows
from .snapshot import Snapshot

DIRECTORY = tables.DEFAULT / "elastic-gears"
CYCLE = (0, 1000, 0, -1000, 0, 1000, 0, -1000, 0)
WHOLE = ("lighter", "regrow")
LOCAL = ("direct", "restart")
STUDIES = (*WHOLE, *LOCAL, "control")
COMMON = ("energy_eV", "max_departure_A")
RIGID_FIELDS = (
    "angle_mdeg",
    "holding_pN_nm",
    "hub_pN_nm",
    "max_increment_A",
    "mobile_norm_eV_A",
    "net_torque_eV_rad",
    "net_force_eV_A",
    "repeat_force_eV_A",
    "repeat_energy_eV",
)
FREE_FIELDS = (
    "axial_pN_nm",
    "shift",
    "max_relaxation_A",
    "free_norm_eV_A",
    "internal_net_eV_A",
    "internal_moment_eV",
    "balance_eV_A",
    "moment_error_pN_nm",
    "fresh_eV",
    "fresh_force_eV_A",
)


def evidence(source=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("elastic-gears", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Expected an Elastic Gears manifest digest")
    db = Snapshot(source, sha256=sha256)
    sizes = db.counts.get("trials", {})
    if (
        db.counts.get("rotors") != {"geometry": 3}
        or set(sizes) != set(STUDIES)
        or sizes["lighter"] != 12
        or not 1 <= sizes["regrow"] <= 30
        or sizes["direct"] != 42
        or sizes["restart"] != 12
        or sizes["control"] != 3
        or set(db.counts.get("states", {})) != set(STUDIES)
        or db.counts["states"] != db.counts.get("readings")
    ):
        raise ValueError("Different elastic test coverage")
    return db


def schedule(trial):
    """Return (step, sector, signed torque) including intermediate zero states."""
    family, kind, arcs = trial["study"], trial["fixture"], trial["arcs"]
    if family in WHOLE:
        if kind != "rigid" or arcs != []:
            raise ValueError("Invalid whole-rim trial")
        return [(str(i), None, t) for i, t in enumerate(CYCLE)]
    if family not in (*LOCAL, "control") or kind not in LOCAL:
        raise ValueError("Unrecognized experiment")
    if (
        not isinstance(arcs, list)
        or not all(type(j) is int and 0 <= j < 8 for j in arcs)
        or (family == "control" and arcs != [0])
        or (family in LOCAL and (family != kind or len(arcs) != 2 or arcs[1] != arcs[0] + 4))
    ):
        raise ValueError("Expected a calibration arc or two opposite arcs")
    zeros = ["graph", "zero"] if kind == "restart" else ["zero"]
    return [
        *((name, arcs[0], 0) for name in zeros),
        *((f"{j}.{load}", j, load) for j in arcs for load in sector_flex.LOADS[1:]),
    ]


def trials(db, study):
    """Iterate light metadata. Offset and saved give the exact rows to request."""
    if study not in STUDIES:
        raise ValueError("Unrecognized elastic study")
    seen = set()
    offset = 0
    for q in rows(db, "trials", study):
        n = q["saved"]
        planned = len(schedule(q))
        if (
            q["study"] != study
            or q["id"] in seen
            or type(q["offset"]) is not int
            or q["offset"] != offset
            or type(n) is not int
            or not 0 <= n <= planned
            or (q["failure"] is None) != (n == planned)
            or (q["finish_json"] is not None) != (q["fixture"] == "restart" and n >= 2)
            or q["planned"] != planned
        ):
            raise ValueError("Incomplete or overlapping trial inventory")
        seen.add(q["id"])
        offset += n
        yield q
    if offset != db.counts["readings"][study] or len(seen) != db.counts["trials"][study]:
        raise ValueError("Wrong state coverage")


def drawing(stock, q):
    """Rebuild the finished follower. Its order also indexes the stored forces."""
    ids = q["body_carbons"]
    if q["study"] == "control":
        if ids != [] or q["carbon_sha256"] != gear_bodies.cuts.stamp([]):
            raise ValueError("Unexpected calibration edit")
        part = stock.lattice.base
    else:
        part = gear_bodies.convert(stock.lattice, ids, q["carbon_sha256"]).part
    a = part.atoms
    if (
        len(a) != q["sites"]
        or gear_bodies.cuts.mass(stock.driver.atoms) + gear_bodies.cuts.mass(a) != q["pair_mDa"]
    ):
        raise ValueError("Changed atom count or mass")
    return dict(
        id=q["id"], atomic_numbers=a.numbers, positions_angstrom=a.xyz, bond_index=part.bonds
    )


def observation(row, rigid):
    """Restore original units, solver details and contact counts without rounding."""
    if not row["measured"]:
        if any(
            row[k] is not None
            for k in (
                *COMMON,
                *RIGID_FIELDS,
                *FREE_FIELDS,
                "external_force_pN",
                "contacts_json",
                "solver_json",
            )
        ):
            raise ValueError("Unmeasured row with scalar results")
        return None
    fields, other = (RIGID_FIELDS, FREE_FIELDS) if rigid else (FREE_FIELDS, RIGID_FIELDS)
    out = {k: row[k] for k in (*COMMON, *fields)}
    if not all(type(v) in (int, float) and math.isfinite(v) for v in out.values()) or any(
        row[k] is not None for k in other
    ):
        raise ValueError("Incompatible fixture measurements")
    force = row["external_force_pN"]
    if rigid:
        if force is not None:
            raise ValueError("Unexpected point force")
        out.update(index=row["index"], load_pN_nm=row["torque_pN_nm"])
    else:
        if (
            not isinstance(force, list)
            or len(force) != 3
            or not all(math.isfinite(x) for x in force)
        ):
            raise ValueError("Missing force vector")
        out.update(nominal_pN_nm=row["torque_pN_nm"], external_force_pN=force)
    return dict(
        **out,
        solver=json.loads(row["solver_json"]),
        contacts=json.loads(row["contacts_json"]),
        state_sha256=row["state_sha256"],
    )


def inspect_readings(trial, records):
    plan = schedule(trial)
    if len(records) != trial["saved"] or len(records) > len(plan):
        raise ValueError("Expected a saved prefix of the loading schedule")
    result = []
    for i, row in enumerate(records):
        if (
            row["id"] != trial["id"]
            or type(row["index"]) is not int
            or row["index"] != i
            or type(row["torque_pN_nm"]) is not int
            or type(row["measured"]) is not bool
            or (row["sector"] is not None and type(row["sector"]) is not int)
            or (row["step"], row["sector"], row["torque_pN_nm"]) != plan[i]
            or (not row["measured"] and (trial["study"] != "direct" or trial["failure"] is None))
            or not isinstance(row["state_sha256"], str)
            or not re.fullmatch("[a-f0-9]{64}", row["state_sha256"])
        ):
            raise ValueError("Different test path or state")
        result.append(observation(row, trial["fixture"] == "rigid"))
    return result


# sector-flex-1 reports simultaneous residual violations in protocol order.
# The snapshot stores canonical JSON, which sorts object keys alphabetically.
ARC_LIMITS = (
    "free_norm_eV_A",
    "internal_net_eV_A",
    "internal_moment_eV",
    "balance_eV_A",
    "moment_error_pN_nm",
    "fresh_eV",
    "fresh_force_eV_A",
)


def grade(trial, scalar, limits):
    """Re-evaluate the two-cycle design brief or both signed secants for each arc."""
    if trial["failure"] is not None:
        return dict(status="unresolved", failure=trial["failure"], saved=trial["saved"])
    if len(scalar) != len(schedule(trial)) or any(v is None for v in scalar):
        raise ValueError("Missing final measurements")
    if trial["fixture"] == "rigid":
        return compliance.assess(limits["compliance"], scalar)
    arc = limits["sector-flex"]
    if arc["version"] != "sector-flex-1" or set(arc["limits"]) != set(ARC_LIMITS):
        raise ValueError("Different sector residual checks")
    ordered = {name: arc["limits"][name] for name in ARC_LIMITS}
    start = int(trial["fixture"] == "restart")
    zero = scalar[start]
    points = scalar[start + 1 :]
    return {
        str(arc): sector_flex.stiffness([zero, *points[i * 4 : i * 4 + 4]], ordered)
        for i, arc in enumerate(trial["arcs"])
    }


def subset(db, name, q):
    if q["saved"]:
        for b in db.batches(name, q["study"], offset=q["offset"], take=q["saved"], batch_size=10):
            yield from b.to_pylist()


def checked(trial, rotor, records, states):
    """Pair every saved array with its digest and independently derive forces and motion."""
    scalar = inspect_readings(trial, records)
    z, x = gear_states.numbers_and_positions(rotor)
    if len(z) != trial["sites"] or rotor["id"] != trial["id"]:
        raise ValueError("Unpaired rotor and test")
    rigid = trial["fixture"] == "rigid"
    base = prev = graph = None
    for row, obs, state in zip(records, scalar, states, strict=True):
        if type(state["index"]) is not int or any(
            row[k] != state[k] for k in ("id", "index", "state_sha256")
        ):
            raise ValueError("Wrong point association")
        data = gear_states.array(len(z), gear_states.packed(state), row["state_sha256"])
        pos = data[:, :3]
        if obs is None:
            stats = None
        elif rigid:
            stats = gear_states.compare(rotor, obs, data, base, prev)
            if base is None:
                base = pos
            prev = pos
        else:
            j = row["sector"]
            if row["step"] == "graph":
                graph = pos
            if row["step"] == "zero":
                if graph is not None:
                    offset = json.loads(trial["finish_json"])
                    previous = dict(obs, shift=offset["shift"], max_departure_A=offset["maximum_A"])
                    gear_states.close(
                        offset["drop_eV"], scalar[0]["energy_eV"] - obs["energy_eV"], 1e-11
                    )
                    free_states.compare(z, x, j, previous, data, graph)
                base = pos
            stats = free_states.compare(
                z, x, j, obs, data, graph if row["step"] == "graph" else base
            )
        yield Point(row, rotor, data, stats)


@dataclass
class Point:
    record: dict
    rotor: dict
    data: np.ndarray
    diagnostics: dict | None

    def ase(self):
        """Return a nonperiodic ASE snapshot with unmodified AIREBO results.

        external_eV_A holds the separate applied site forces on free-rim trials.
        The rigid fixture applies a generalized torque with no such force array.
        """
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator

        row = self.record
        z, x = gear_states.numbers_and_positions(self.rotor)
        out = Atoms(numbers=z, positions=self.data[:, :3], pbc=False)
        out.set_masses(np.where(z == 1, 1.008, 12.011))
        out.new_array("site", np.arange(len(z), dtype=np.int32))
        if row["sector"] is None:
            r = np.hypot(x[:, 0], x[:, 1])
            out.new_array("hub", r <= 10)
            out.new_array("rim", r >= 40)
        else:
            hub, f = free_states.field(z, x, row["sector"])
            out.new_array("hub", hub)
            out.new_array("rim", f.any(1))
            out.new_array("external_eV_A", f * (row["torque_pN_nm"] / EV_TO_PN_NM))
        out.info.update(
            {k: row[k] for k in ("id", "index", "step", "sector", "torque_pN_nm", "measured")}
        )
        if self.diagnostics is None:
            out.new_array("forces_eV_A", self.data[:, 3:].copy())
        else:
            out.calc = SinglePointCalculator(out, energy=row["energy_eV"], forces=self.data[:, 3:])
        return out


def points(db, trial, *, stock=None):
    """Read one trial with just the three stock drawings and its two data tables."""
    if stock is None:
        stock = sector_tables.Stock.read(db)
    rotor = drawing(stock, trial)
    yield from checked(
        trial, rotor, list(subset(db, "readings", trial)), subset(db, "states", trial)
    )


def conditions(db):
    """Read both sets of tolerances from the public snapshot."""
    out = {}
    for name, part in (("sector-flex", "arc"), ("compliance", "cycle")):
        (row,) = rows(db, "rules", part)
        out[name] = json.loads(row["settings_json"])
    if (
        tuple(out["compliance"]["load_pN_nm"]) != CYCLE
        or tuple(out["sector-flex"]["loads"]) != sector_flex.LOADS
    ):
        raise ValueError("Different loading schedule")
    return out
