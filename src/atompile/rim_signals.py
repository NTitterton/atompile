"""Recover displaced sites and load comparisons without running the simulator."""

from __future__ import annotations

import hashlib
import json
from itertools import zip_longest

import numpy as np

from . import gear_states as atoms
from . import guide, rim_traces, shared_states, tables, warm_rim
from .shim_results import rows
from .snapshot import Snapshot

DIRECTORY = tables.DEFAULT / "rim-signals"
STUDIES = ("transient", "shared")
NAMES = {"transient": ("stock", "lighter", "reinforced"), "shared": shared_states.design.BODIES}
MATCH = (("lighter", "previous"), ("reinforced", "reinforced"))


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("rim-signals", {}).get("manifest")
    if not warm_rim.valid_hex(sha256):
        raise ValueError("Need a trusted Rim Signals manifest")
    db = Snapshot(root, sha256=sha256)
    counts = db.counts
    if not (
        counts.get("plans") == dict(settings=2)
        and counts.get("rotors") == dict(geometry=4)
        and counts.get("starts") == dict(transient=3, shared=3)
        and counts.get("cycles") == dict(shared=15)
        and counts.get("loads") == dict(shared=30)
        and 33 <= counts["branches"]["transient"] <= 126
        and counts["branches"]["transient"]
        <= counts["samples"]["transient"]
        <= 151 * counts["branches"]["transient"]
        and set(counts.get("states", {})) <= {"shared"}
        and counts.get("states", {}).get("shared", 0) <= 60
        and set(counts.get("endpoints", {})) <= {"transient"}
        and counts.get("endpoints", {}).get("transient", 0) <= counts["branches"]["transient"]
    ):
        raise ValueError("Unexpected shared-load or motion inventory")
    return db


def protocol(db, study):
    if study not in STUDIES:
        raise ValueError("Unknown study")
    plans = list(rows(db, "plans", "settings"))
    if tuple(k["study"] for k in plans) != STUDIES:
        raise ValueError("Different measurement grid")
    row = plans[STUDIES.index(study)]
    cfg = json.loads(row["settings_json"])
    plan = json.loads(row["plan_json"])
    if not warm_rim.valid_hex(row["plan_sha256"]) or not warm_rim.valid_hex(row["settings_sha256"]):
        raise ValueError("Invalid plan reference")
    return cfg, plan, row


def motions(db):
    """Read scalar traces and check the three-way starts and refinement pairs."""
    cfg, plan, _ = protocol(db, "transient")
    group = rim_traces.cases(db, cfg, plan)
    warm_rim.report(cfg, plan, group)
    return cfg, plan, group


def identity(rotor):
    z, x = atoms.numbers_and_positions(rotor)
    bonds = np.asarray(rotor["bond_index"])
    if (
        bonds.ndim != 2
        or bonds.shape[1] != 2
        or not len(bonds)
        or bonds.dtype.kind not in "iu"
        or np.min(bonds) != 0
        or np.max(bonds) != len(z) - 1
        or np.any(bonds[:, 0] == bonds[:, 1])
        or len(np.unique(np.sort(bonds, axis=1), axis=0)) != len(bonds)
    ):
        raise ValueError("Invalid bond list")
    digest = hashlib.sha256()
    for v, kind in ((z, "<i4"), (x, "<f8"), (bonds, "<i4")):
        digest.update(v.astype(kind, copy=False).tobytes())
    return digest.hexdigest()


def fixtures(db, study):
    """Map each local name to the exact drawing and the zero for this fixture."""
    _, plan, _ = protocol(db, study)
    stock = {}
    for rotor in rows(db, "rotors", "geometry"):
        h = identity(rotor)
        if rotor["drawing"] != h or h in stock:
            raise ValueError("Changed or duplicate rotor")
        stock[h] = rotor
    if len(stock) != 4:
        raise ValueError("Expected four geometry groups")
    found = {}
    for name, start in zip(NAMES[study], rows(db, "starts", study), strict=True):
        if start["gear"] != name or start["drawing"] not in stock:
            raise ValueError("Unknown start")
        rotor = stock[start["drawing"]]
        record = json.loads(start["record_json"])
        expected = (
            plan["fixtures"][len(found)]["zero"]
            if study == "transient"
            else plan["sources"][name]["zero"]
        )
        if start["state_sha256"] != expected or record["state_sha256"] != expected:
            raise ValueError("Incorrect zero")
        z, x = atoms.numbers_and_positions(rotor)
        state = atoms.array(len(z), atoms.packed(start), expected)
        if study == "transient":
            meta = plan["fixtures"][len(found)]
            if (
                meta["name"] != name
                or meta["pair_mDa"] != rotor["pair_mDa"]
                or meta["atoms"] != len(z)
            ):
                raise ValueError("Mismatched thermal fixture")
            atoms.compare(rotor, record, state)
        else:
            shares = plan["drawings"][name]["layouts"]["uniform"]["shares"]
            shared_states.check(z, x, shares, state[:, :3], state, record)
        found[name] = (rotor, state, record)
    return found


def matched(db):
    """Verify that the two named pairs use identical sites in identical order."""
    a, b = (fixtures(db, s) for s in STUDIES)
    result = {}
    for k, (first, start, _) in a.items():
        for name, (second, other, _) in b.items():
            if first["drawing"] == second["drawing"]:
                if (k, name) not in MATCH or first != second or np.array_equal(start, other):
                    raise ValueError("Unexpected shared drawing or zero")
                result[k] = name
    if result != dict(MATCH):
        raise ValueError("Lost the two paired interiors")
    return result


def endpoints(db, records=None):
    """Yield each completed branch's Cartesian state as an N × 9 array."""
    _, _, cases = motions(db) if records is None else records
    gear = fixtures(db, "transient")
    points = iter(rows(db, "endpoints", "transient") if "endpoints" in db.counts else ())
    for case in cases:
        job = case["job"]
        rotor, baseline, _ = gear[job["gear"]]
        for branch in rim_traces.order(job):
            arm = case["arms"].get(branch)
            if arm is None or arm["stop"] is not None:
                continue
            row = next(points, None)
            if row is None or row["drawing"] != rotor["drawing"]:
                raise ValueError("Missing or changed endpoint")
            yield job, branch, rim_traces.momentary(row, arm, rotor, baseline)
    if next(points, None) is not None:
        raise ValueError("Unexpected endpoint")


def load_row(name, layout, pred, grade, entry):
    """Flatten a signed observation, retaining failures in the prescribed order."""
    audit = entry["audit"]
    recovery = entry["release"]["audit"] if entry["release"] else None
    return dict(
        gear=name,
        layout=layout,
        load_pN_nm=grade["load"],
        shares=pred["shares"],
        predicted_mdeg=pred["deflection_mdeg"],
        along_mdeg=grade["along_mdeg"],
        actual_pN_nm=grade["actual_pN_nm"],
        readings_mdeg=audit["readings_mdeg"] if audit else None,
        work_eV=audit["work_eV"] if audit else None,
        after_mdeg=shared_states.design.CONVERT * recovery["released_shift"] if recovery else None,
        status=grade["status"],
        valid=grade["valid"],
        in_band=grade["in_band"],
        returns=grade["returns"],
        passed=grade["passed"],
    )


def load_rows(plan, results, records):
    for shape, layout in shared_states.KEYS:
        item = records[shape + "." + layout]
        pred = plan["drawings"][shape]["layouts"][layout]
        grade = results["outcomes"][shape][layout]
        for detail in grade["directions"]:
            signed = item["loads"][str(detail["load"])]
            yield load_row(shape, layout, pred, detail, signed)


def shared(db):
    """Reproduce predicted and measured signs, returns and errors from scalars."""
    _, plan, source = protocol(db, "shared")
    limits = json.loads(source["limits_json"])
    records = {}
    used = {}
    for k, row in zip(shared_states.KEYS, rows(db, "cycles", "shared"), strict=True):
        name = ".".join(k)
        entry = json.loads(row["record_json"])
        pair = (k[0], tuple(entry["shares"]))
        if (
            (row["gear"], row["layout"]) != k
            or entry["name"] != name
            or entry["plan"] != source["plan_sha256"]
            or used.setdefault(pair, entry["loads"]) != entry["loads"]
        ):
            raise ValueError("Assignment, grouping or duplicate changed")
        records[name] = entry
    metrics = shared_states.results(plan, records, limits)
    for expected, actual in zip_longest(
        load_rows(plan, metrics, records), rows(db, "loads", "shared")
    ):
        if actual != expected:
            raise ValueError("Changed paired load summary")
    return plan, records, metrics


def compare(record, proof):
    if isinstance(proof, dict):
        for k, value in proof.items():
            compare(record[k], value)
    elif isinstance(proof, list):
        for a, b in zip(record, proof, strict=True):
            compare(a, b)
    elif isinstance(proof, float):
        atoms.close(record, proof, 1e-9)
    elif record != proof:
        raise ValueError("Different atomic observation")


def load_points(db):
    """Yield loaded and then unloaded poses, independently checking the starting reference."""
    plan, records, _ = shared(db)
    gear = fixtures(db, "shared")
    points = iter(rows(db, "states", "shared") if "states" in db.counts else ())
    for shape, layout in shared_states.KEYS:
        rotor, zero, origin = gear[shape]
        z, x = atoms.numbers_and_positions(rotor)
        item = records[shape + "." + layout]
        shares = item["shares"]
        if item["zero"]["record"] != origin:
            raise ValueError("Changed starting point")
        compare(item["zero"]["audit"], shared_states.check(z, x, shares, zero[:, :3], zero, origin))
        for sign in shared_states.SIGNS:
            on = item["loads"][str(sign)]
            mid = None
            for label, entry in (("load", on), ("release", on["release"])):
                if entry is None or entry["record"] is None:
                    continue
                row = next(points, None)
                obs = entry["record"]
                if (
                    row is None
                    or (row["gear"], row["layout"], row["sign_pN_nm"], row["step"])
                    != (shape, layout, sign, label)
                    or row["state_sha256"] != obs["state_sha256"]
                    or row["drawing"] != rotor["drawing"]
                ):
                    raise ValueError("Different paired pose")
                state = atoms.array(len(z), atoms.packed(row), obs["state_sha256"])
                if label == "load":
                    proof = shared_states.check(z, x, shares, zero[:, :3], state, obs)
                    mid = state
                else:
                    if mid is None:
                        raise ValueError("No loaded pose")
                    check = shared_states.check(z, x, shares, mid[:, :3], state, obs)
                    proof = shared_states.off(
                        z, zero, mid, state, origin, on["record"], obs, check, shares, x
                    )
                compare(entry["audit"], proof)
                yield row, state
    if next(points, None) is not None:
        raise ValueError("Unexpected shared state")
