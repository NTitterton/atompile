"""Read the four contact states at a common pose. States B and D carry full force vectors."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from dataclasses import dataclass

import numpy as np

from . import contact_preparation as test

held = test.held
rows = held.rows
ROOT = held.tables.DEFAULT / "prepared-contacts"
PEAKS = "23a202c07c843d6d606c3a0b7dcf92fbef31b7d59c68f15d1420cb16e5dafcda"
FROZEN = "95f64e87c95ee56b0d83fed61b9175b58d23895b4ff4b5ad9f87770d0766035e"
SEPARATE = "bf7b506ff695da3025204877f1e42eca18979473295364c77c1a083f6cdbf371"
STAGES = ("frozen", "relaxed")


def evidence(root=ROOT, *, sha256=None):
    """Open a pinned manifest. The comparisons table also works by itself."""
    if sha256 is None:
        sha256 = held.guide.read()["editions"].get("prepared-contacts", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", sha256):
        raise ValueError("Supply the Prepared Contacts manifest digest")
    db = held.Snapshot(root, sha256=sha256)
    n = db.counts.get("states", {}).get("relaxed", 0)
    if not 1 <= n <= 64 or db.counts != dict(
        comparisons=dict(practice=256),
        rotors=dict(geometry=3),
        isolated=dict(control=4),
        study=dict(practice=1),
        states=dict(frozen=238, relaxed=n),
    ):
        raise ValueError("Different contact inventory")
    return db


def entry(row, first, last, counts):
    """Keep the eligibility of B, C and D distinct from eligibility of their comparisons."""
    i = row["id"]
    schedule = i in test.selection()
    if schedule != (last is not None) or any(first[k] != v for k, v in test.label(row).items()):
        raise ValueError("Wrong path or trial")
    reading = first["reading"]
    if (first["B_nN"] is None) != bool(first["flags"]) or (reading is None) != bool(
        test.exclusions(first["contact"])
    ):
        raise ValueError("Wrong frozen inclusion")
    if not first["flags"] and first["B_nN"] != test.score.support(reading["start"]):
        raise ValueError("Changed frozen force")
    if schedule:
        trial = last["answer"]
        if (
            any(last[k] != v for k, v in test.label(row).items())
            or last["previous"] != row["relaxed_sha256"]
            or test.endpoint(row, first, trial) != last["flags"]
            or (last["delta"] is None) != bool(last["flags"])
        ):
            raise ValueError("Wrong relaxed endpoint or comparison")
    else:
        trial = None
    delta = last["delta"] if schedule else None
    endpoint = trial is not None and trial["stop"] is None
    observed = test.score.support(trial["final"]) if endpoint and not trial["flags"] else None
    if delta is not None and (delta["D_nN"] != observed or delta["C_nN"] != row["held_nN"]):
        raise ValueError("Mismatched endpoint forces")
    out = dict(
        **test.label(row),
        peak_id=row["peak_id"],
        time_ps=row["time_ps"],
        driver_rad=row["driver_rad"],
        follower_rad=row["follower_rad"],
        trace_sha256=row["trace_sha256"],
        A_nN=row["rigid_nN"],
        B_nN=first["B_nN"],
        C_nN=row["held_nN"],
        D_nN=observed,
        B_flags=first["flags"],
        C_flags=row["flags"],
        D_flags=None if trial is None else trial["flags"],
        D_scheduled=schedule,
        D_attempted=trial is not None,
        D_stop=None if trial is None else trial["stop"],
        matched_ABC=test.matched(row["rigid_nN"], first["B_nN"], row["held_nN"]) is not None,
        matched_CD=delta is not None,
        max_shift_A=None if delta is None else delta["max_shift_A"],
        same=None if delta is None else delta["same"],
        C_sha256=row["relaxed_sha256"],
    )
    for stage, record in (("frozen", reading), ("relaxed", trial if endpoint else None)):
        j = pin = energy = None
        if record is not None:
            pin, energy = record["state"], record["energy_eV"]
            if not re.fullmatch(r"[a-f0-9]{64}", pin) or not math.isfinite(energy):
                raise ValueError("Changed state identifier or energy")
            j = counts[stage]
            counts[stage] += 1
        out.update({stage + "_row": j, stage + "_sha256": pin, stage + "_eV": energy})
    return out


def trials(db):
    """Yield all 256 positions, including every exclusion and every unattempted path."""
    counts = dict.fromkeys(STAGES, 0)
    relaxed = 0
    previous = None
    for i, item in zip(range(256), rows(db, "comparisons", "practice"), strict=True):
        row = json.loads(item["original_json"])
        first = json.loads(item["frozen_json"])
        path = None if item["path_json"] is None else json.loads(item["path_json"])
        event = json.loads(row["peak_json"])
        raw = json.loads(row["measurement_json"])
        original = held.entry(i, event, raw, relaxed)
        if any(row[k] != v for k, v in original.items()) or (i % 2 and previous != event):
            raise ValueError("Wrong original peak")
        previous = event
        relaxed += int(row["relaxed_row"] is not None)
        expected = entry(row, first, path, counts)
        if test.score.stamp(expected) != test.score.stamp({k: item[k] for k in expected}):
            raise ValueError("Mismatched grade or join")
        yield item
    if counts != db.counts["states"]:
        raise ValueError("Missing or extra states")


def study(db):
    (record,) = rows(db, "study", "practice")
    for k, pin in (
        ("preparation", test.PIN),
        ("bending", test.bend.PIN),
        ("reference", SEPARATE),
        ("frozen", FROZEN),
    ):
        if hashlib.sha256(record[k + "_json"].encode()).hexdigest() != pin:
            raise ValueError("Wrong source " + k)
    info = {k.removesuffix("_json"): json.loads(v) for k, v in record.items()}
    test.inputs(info["preparation"])
    if (
        info["preparation"]["dataset"] != PEAKS
        or info["reference"]["issues"]
        or info["relaxed"]["frozen"] != FROZEN
    ):
        raise ValueError("Unexpected study lineage")
    return info


def grade(db):
    """Repeat both comparisons using only the study and the scalar tables."""
    info = study(db)
    original = []
    frozen = []
    final = []
    for row in trials(db):
        prior = json.loads(row["original_json"])
        first = json.loads(row["frozen_json"])
        energy = info["reference"]["measured"][row["drawing"]]["150"]["internal_eV"]
        if (
            test.measurement(info["preparation"], prior, first["contact"], energy, first["reading"])
            != first
        ):
            raise ValueError("Changed preparation checks")
        original.append(prior)
        frozen.append(first)
        if row["D_scheduled"]:
            final.append(json.loads(row["path_json"]))
    summary = {
        "frozen": test.summarize(original, frozen),
        "relaxed": test.compare(original, frozen, final),
    }
    for stage, records in zip(STAGES, (frozen, final), strict=True):
        report = info[stage]
        if (
            report["manifest"] != PEAKS
            or report["separated"] != SEPARATE
            or report["rules"] != test.PIN
            or report["passes"] != 2
            or report["payload"] != test.score.stamp(records)
            or any(report[k] != v for k, v in summary[stage].items())
        ):
            raise ValueError("Different force or displacement report")
    return summary


def isolated(db):
    """Restore the four independent control measurements, with the follower translated."""
    for key, row in zip(test.bend.KEYS, rows(db, "isolated", "control"), strict=True):
        item = json.loads(row["solver_json"])
        if (
            (row["drawing"], row["span_A"]) != key
            or item["key"] != list(key)
            or item["sha256"] != row["state_sha256"]
            or row["energy_eV"] != item["energy_eV"]
            or "binary" in item
        ):
            raise ValueError("Mismatched reference")
        raw = held.gear_states.packed(row)
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Changed isolated atoms")
        yield dict(**item, binary=base64.b64encode(raw).decode("ascii"))


def references(db):
    """Return original bodies and separately relaxed coordinates in each local frame."""
    shapes = held.library(db)
    info = study(db)
    batch = list(isolated(db))
    control, points = test.bend.reference(shapes, batch, info["bending"])
    recorded = info["reference"]
    if test.score.stamp(batch) != recorded["payload"] or control["issues"]:
        raise ValueError("Changed isolated shapes")
    held.loaded_gears.compare(control, {k: recorded[k] for k in control})
    return shapes, points


@dataclass(frozen=True)
class Prepared(held.Hold):
    """Reference is the frozen B pose. The original drawing remains available separately."""

    initial: np.ndarray

    def ase(self):
        obj = super().ase()
        obj.new_array("drawing", obj.arrays["reference"].copy())
        obj.set_array("reference", self.initial)
        obj.info["comparison"] = "B" if self.stage == "frozen" else "D"
        return obj


def offset(row, stage):
    if stage not in STAGES:
        raise ValueError("Choose frozen or relaxed")
    pos = row[stage + "_row"]
    if pos is None:
        if stage == "frozen":
            raise ValueError("Excluded before the frozen force calculation")
        if not row["D_scheduled"]:
            raise ValueError("Outside the 64-case endpoint study")
        if not row["D_attempted"]:
            raise ValueError("Ineligible for another minimization")
        raise ValueError("Optimization stopped before an endpoint was recorded")
    return pos


def restore(refs, row, stage, state):
    """Check the state against the original force reading and the new starting pose."""
    offset(row, stage)
    shapes, points = refs
    frame = held.place(shapes, row)
    ref = test.bend.pose(points, row)
    pin = row[stage + "_sha256"]
    if (
        state["id"] != row["id"]
        or state["stage"] != stage
        or state["drawing"] != row["drawing"]
        or state["state_sha256"] != pin
        or not math.isfinite(state["energy_eV"])
        or state["energy_eV"] != row[stage + "_eV"]
    ):
        raise ValueError("Mismatched prepared coordinates and energy")
    values = held.gear_states.array(len(frame.z), held.gear_states.packed(state), pin)
    frozen = stage == "frozen"
    anchors = np.r_[frame.driver.hub, frame.follower.hub]
    check = slice(None) if frozen else anchors
    if not np.allclose(values[check, :3], ref[check], atol=3e-11, rtol=0):
        raise ValueError("Moved prepared anchors or starting atoms")
    record = (
        json.loads(row["frozen_json"])["reading"]
        if frozen
        else json.loads(row["path_json"])["answer"]
    )
    if record["state"] != pin or record["energy_eV"] != state["energy_eV"]:
        raise ValueError("Different solver output")
    props = test.force.evaluate(frame, values[:, :3].copy(), values[:, 3:].copy())
    held.loaded_gears.compare(props, record["start" if frozen else "final"])
    flags = row["B_flags" if frozen else "D_flags"]
    return Prepared(
        dict(row, flags=flags, valid=not flags),
        stage,
        frame,
        values,
        state["energy_eV"],
        props,
        ref,
    )


def read(db, i, stage="frozen", *, refs=None):
    if type(i) is not int or not 0 <= i < 256:
        raise ValueError("Choose trial 0 to 255")
    row = list(trials(db))[i]
    j = offset(row, stage)
    if refs is None:
        refs = references(db)
    (state,) = rows(db, "states", stage, offset=j, take=1)
    return restore(refs, row, stage, state)


def states(db, stage, *, refs=None):
    if stage not in STAGES:
        raise ValueError("Choose frozen or relaxed")
    if refs is None:
        refs = references(db)
    stream = rows(db, "states", stage, batch_size=1)
    count = 0
    for row in trials(db):
        if row[stage + "_row"] is None:
            continue
        state = next(stream, None)
        if state is None or offset(row, stage) != count:
            raise ValueError("Different atomic coverage")
        count += 1
        yield restore(refs, row, stage, state)
    if next(stream, None) is not None or count != db.counts["states"][stage]:
        raise ValueError("Missing or unexpected final state")


def compare(previous, sample):
    """Recompute the full C to D change given a relaxed state from each study."""
    row = sample.row
    if (
        sample.stage != "relaxed"
        or previous.stage != "relaxed"
        or not row["matched_CD"]
        or previous.row != json.loads(row["original_json"])
        or row["C_sha256"] != previous.row["relaxed_sha256"]
    ):
        raise ValueError("Need two usable endpoints of the same hold")
    for item, pin in ((previous, row["C_sha256"]), (sample, row["relaxed_sha256"])):
        raw = np.ascontiguousarray(item.values, dtype="<f8").tobytes()
        held.gear_states.array(len(item.assembly.z), raw, pin)
    delta = test.differences(
        previous.values[:, :3],
        sample.values[:, :3],
        row["C_nN"],
        row["D_nN"],
        previous.energy_eV,
        sample.energy_eV,
    )
    held.loaded_gears.compare(delta, json.loads(row["path_json"])["delta"])
    return delta
