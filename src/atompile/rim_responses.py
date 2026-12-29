"""Atomic force arrays and paired reversibility measurements for five rim tests.

A rigid rotation uses a linear chain of loads. Under a local force all
eight or thirty-two departures branch from the same initial zero, and
each unloading branches only from its own signed load.
"""

from __future__ import annotations

import json
import re

from . import elastic_gears as e
from . import regrow_results, rim_arcs, rim_recovery, tables
from .shim_results import rows
from .snapshot import Snapshot

DIRECTORY = tables.DEFAULT / "rim-responses"
RIGID = ("reinforce", "travel")
PREVIOUS = ("direct", "restarted")
ARC = "arcs"
STUDIES = (*RIGID, *PREVIOUS, ARC)
COUNTS = dict(reinforce=18, travel=11, direct=42, restarted=12, arcs=3)
ANGULAR_LIMIT = 1500


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = e.guide.read()["editions"].get("rim-responses", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Need a trusted Rim Responses manifest")
    db = Snapshot(root, sha256=sha256)
    if (
        db.counts.get("rotors") != {"geometry": 3}
        or db.counts.get("trials") != COUNTS
        or set(db.counts.get("readings", {})) != set(STUDIES)
        or db.counts["readings"] != db.counts.get("states")
    ):
        raise ValueError("Different response coverage")
    return db


def conditions(db):
    result = {}
    for row in rows(db, "rules", "settings"):
        k = row["study"]
        if k in result:
            raise ValueError("Duplicate rule")
        result[k] = json.loads(row["settings_json"])
    if (
        set(result)
        != {"compliance", "sector-flex", "rim-recovery", "reinforce", "reinforce-guard", "rim-arcs"}
        or tuple(result["compliance"]["load_pN_nm"]) != e.CYCLE
        or result["reinforce-guard"]["limit_mdeg"] != ANGULAR_LIMIT
        or set(result["sector-flex"]["limits"]) != set(e.ARC_LIMITS)
        or tuple(result["rim-arcs"]["loads_pN_nm"]) != rim_arcs.LOADS
        or tuple(result["rim-arcs"]["band_mdeg"]) != rim_arcs.BAND
        or result["rim-recovery"]["energy_limit_eV"] != rim_recovery.ENERGY
        or tuple(result["rim-recovery"]["thresholds_A"]) != rim_recovery.THRESHOLDS
    ):
        raise ValueError("Different score rules")
    return result


def schedule(trial):
    """Return (state, sector, applied load, starting state) in file order."""
    study, arcs = trial["study"], trial["arcs"]
    if study in RIGID:
        if arcs != [] or trial["fixture"] != "rigid":
            raise ValueError("Wrong whole-rim fixture")
        return [(str(i), None, t, str(i - 1) if i else None) for i, t in enumerate(e.CYCLE)]
    if (
        not isinstance(arcs, list)
        or any(type(k) is not int or k not in rim_arcs.ARCS for k in arcs)
        or trial["fixture"] != "local"
    ):
        raise ValueError("Wrong local fixture or sector")
    if study in PREVIOUS:
        if len(arcs) != 2 or arcs[1] - arcs[0] != 4:
            raise ValueError("Use two opposite sectors")
    elif study != ARC or tuple(arcs) != rim_arcs.ARCS or trial["id"] not in rim_arcs.BODIES:
        raise ValueError("Expected all sectors for one nominated drawing")
    result = [("zero", arcs[0], 0, None)]
    for j in arcs:
        for load in rim_arcs.LOADS:
            tag = f"{j}.{load}"
            result.extend([(tag, j, load, "zero"), (tag + ".off", j, 0, tag)])
    return result


def selected(trial):
    plan = schedule(trial)
    failure = trial["failure"]
    stopped = json.loads(trial["stops_json"])
    n = trial["saved"]
    if (
        type(n) is not int
        or n < 0
        or n > len(plan)
        or trial["planned"] != len(plan)
        or (failure is not None and (type(failure) is not str or not failure))
        or not isinstance(stopped, dict)
        or any(type(v) is not str or not v for v in stopped.values())
    ):
        raise ValueError("Inconsistent endpoint record")
    if trial["study"] in RIGID:
        if stopped or (n == len(plan)) != (failure is None):
            raise ValueError("Expected the saved prefix of the rigid cycle")
        return plan[:n]
    if failure is not None:
        if trial["study"] not in PREVIOUS or stopped or n:
            raise ValueError("Unusable source with release data")
        return []
    kept = []
    names = set()
    missing = set()
    for item in plan:
        tag, _, _, parent = item
        if parent and parent not in names:
            continue
        if tag in stopped:
            if trial["study"] in PREVIOUS and not tag.endswith(".off"):
                raise ValueError("Original signed state is missing")
            missing.add(tag)
            continue
        names.add(tag)
        kept.append(item)
    if len(kept) != n or missing != set(stopped):
        raise ValueError("Different release inventory")
    return kept


def trials(db, study):
    if study not in STUDIES:
        raise ValueError("Unknown study")
    seen = set()
    offset = 0
    for trial in rows(db, "trials", study):
        if (
            trial["study"] != study
            or trial["id"] in seen
            or trial["offset"] != offset
            or type(trial["offset"]) is not int
        ):
            raise ValueError("Incorrect trial order")
        offset += len(selected(trial))
        seen.add(trial["id"])
        yield trial
    if offset != db.counts["readings"][study] or len(seen) != COUNTS[study]:
        raise ValueError("Incomplete reading coverage")


def readings(trial, records):
    """Validate the chain of dependencies and restore all scalar measurements."""
    result = {}
    for i, (row, slot) in enumerate(zip(records, selected(trial), strict=True)):
        if (
            row["id"] != trial["id"]
            or type(row["index"]) is not int
            or row["index"] != i
            or row["measured"] is not True
            or type(row["torque_pN_nm"]) is not int
            or (row["sector"] is not None and type(row["sector"]) is not int)
            or (row["step"], row["sector"], row["torque_pN_nm"], row["start"]) != slot
            or not re.fullmatch("[a-f0-9]{64}", row["state_sha256"])
        ):
            raise ValueError("Unexpected signed measurement or parent")
        audit = json.loads(row["audit_json"]) if row["audit_json"] is not None else None
        if (audit is None) != (trial["study"] in PREVIOUS and not slot[0].endswith(".off")):
            raise ValueError("Inconsistent audit inventory")
        obs = e.observation(row, trial["study"] in RIGID)
        result[slot[0]] = dict(record=obs, audit=audit, failure=None)
    return result


def cycle(ordered, rule, stop, wide=False):
    result = regrow_results.assess(rule, dict(readings=ordered, failure=stop))
    if wide and not stop:
        missed = [
            [i, s]
            for i, s in result["invalid"]
            if s != "angle bound" or abs(ordered[i]["angle_mdeg"]) >= ANGULAR_LIMIT
        ]
        status = "unresolved" if missed else "failed" if result["failed"] else "passed"
        result = dict(result, status=status, invalid=missed)
    return result


def grade(trial, records, rules):
    source = readings(trial, records)
    study = trial["study"]
    if study in RIGID:
        return cycle(
            [t["record"] for t in source.values()],
            rules["compliance"],
            trial["failure"],
            study == "travel",
        )
    if trial["failure"] is not None:
        return None
    stops = json.loads(trial["stops_json"])

    def item(tag):
        if tag in source:
            return source[tag]
        return dict(failure=stops.get(tag, "No common zero"), record=None, audit=None)

    if study in PREVIOUS:
        limits = rules["sector-flex"]["limits"]
        ordered = {k: limits[k] for k in e.ARC_LIMITS}
        return {
            f"{j}.{v}": rim_recovery.decision(item(f"{j}.{v}.off"), ordered)
            for j in trial["arcs"]
            for v in rim_arcs.LOADS
        }
    loads = {}
    for j in trial["arcs"]:
        for load in rim_arcs.LOADS:
            tag = f"{j}.{load}"
            row = item(tag)
            loads[tag] = dict(**row, release=item(tag + ".off") if row["record"] else None)
    limits = dict(sorted(rules["sector-flex"]["limits"].items()))
    return rim_arcs.judge(dict(zero=item("zero"), loads=loads), limits)


def compare(a, b):
    """Compare reconstructed displacement diagnostics, allowing floating reduction noise."""
    if isinstance(a, dict):
        if not isinstance(b, dict) or not set(a) <= set(b):
            raise ValueError("Missing diagnostic fields")
        for key, val in a.items():
            compare(val, b[key])
    elif isinstance(a, float):
        e.gear_states.close(a, b, 5e-9)
    elif a != b:
        raise ValueError("Changed endpoint diagnostics")


def checked(trial, rotor, records, states):
    """Reconstruct the support, applied force, rotation and return at all saved sites."""
    z, x = e.gear_states.numbers_and_positions(rotor)
    if len(z) != trial["sites"] or rotor["id"] != trial["id"]:
        raise ValueError("Unexpected body")
    by_name = readings(trial, records)
    base = prior = None
    for row, state in zip(records, states, strict=True):
        if type(state["index"]) is not int or any(
            state[k] != row[k] for k in ("id", "index", "state_sha256")
        ):
            raise ValueError("Wrong atomic record")
        data = e.gear_states.array(len(z), e.gear_states.packed(state), row["state_sha256"])
        tag, arc = row["step"], row["sector"]
        obs = by_name[tag]["record"]
        audit = by_name[tag]["audit"]
        if arc is None:
            stats = e.gear_states.compare(rotor, obs, data, base, prior)
            compare(stats, audit)
            if base is None:
                base = data[:, :3]
            prior = data[:, :3]
        elif tag.endswith(".off"):
            original = by_name["zero"]["record"]
            under = by_name[row["start"]]["record"]
            stats = rim_recovery.contrast(z, x, arc, base, prior, data, original, under, obs)
            compare(stats, audit)
        else:
            if tag == "zero":
                base = data
            stats = e.free_states.compare(z, x, arc, obs, data, base[:, :3])
            if audit is not None:
                compare(stats, audit)
            prior = data
        yield e.Point(row, rotor, data, stats)


def points(db, trial, *, stock=None):
    """Yield one dependency-ordered series. Each point has a ready-to-use ASE adapter."""
    if stock is None:
        stock = e.sector_tables.Stock.read(db)
    rotor = e.drawing(stock, trial)
    yield from checked(
        trial, rotor, list(e.subset(db, "readings", trial)), e.subset(db, "states", trial)
    )


def releases(db, trial, *, stock=None):
    """Iterate complete (reference, loaded, released) triples for a local experiment."""
    if trial["study"] in RIGID:
        raise ValueError("Whole-rim states have sequential loading")
    reference = hold = None
    for point in points(db, trial, stock=stock):
        name = point.record["step"]
        if name == "zero":
            reference = point
        elif name.endswith(".off"):
            if hold is None or hold.record["step"] != point.record["start"] or reference is None:
                raise ValueError("Loaded state missing")
            yield reference, hold, point
            hold = None
        else:
            hold = point
