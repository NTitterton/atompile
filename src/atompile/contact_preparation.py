"""Compare four paired contact states. Keep the two path comparisons distinct."""

from __future__ import annotations

import math
import re
from itertools import product

import numpy as np

from . import contact_bending as bend

PIN = "b832f3f77a4ea6cafc02c32012ae1d47f8cbcda22ea7ca6c94c83ec04ec0beec"
held = bend.held
score = held.score
force = score.force
PRIMARY = score.NAMES[0]
TOLERANCE = 0.001


def inputs(cfg):
    if (
        cfg["version"] != "contact-preparation-1"
        or cfg["poses"] != len(score.poses())
        or cfg["primary"] != PRIMARY
        or cfg["alignments"] != list(score.METHODS)
        or cfg["directions"] != list(score.DIRECTIONS)
        or cfg["span_A"] != bend.SPANS[0]
        or cfg["frozen"]["min_gap_sigma"] != score.TOL["min_gap_sigma"]
        or cfg["second"]["site_tolerance_A"] != TOLERANCE
        or cfg["second"]["cases"] != len(selection())
    ):
        raise ValueError("Different contact preparation experiment")


def selection():
    return [
        i
        for i, (source, _, _, _, drawing) in enumerate(score.poses())
        if source == drawing == PRIMARY
    ]


def group(row):
    return row["source"], row["drawing"], row["alignment"]


def label(row):
    return {k: row[k] for k in ("id", "source", "drawing", "alignment", "direction", "position")}


def exclusions(info):
    if info is None:
        return ["overlap"]
    issues = []
    if info["reactive"]:
        issues.append("reactive")
    if info["gap"] < score.TOL["min_gap_sigma"]:
        issues.append("gap")
    return issues


def interface(frame, xyz):
    if xyz.shape != (len(frame.z), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid prepared coordinates")
    fixed = np.r_[frame.driver.hub, frame.follower.hub]
    if not np.allclose(xyz[fixed], frame.initial[fixed], rtol=0, atol=3e-11):
        raise ValueError("A prepared site moved on a hub")
    try:
        return force.interface(frame.z, xyz, len(frame.driver.z), frame.axis)
    except ValueError as exc:
        if str(exc) != "Interpenetrating components":
            raise
        return None


def measurement(cfg, row, info, energy, observed):
    """Match B to its independent pair sum. A failed B is unavailable, never zero."""
    fields = dict(**label(row), contact=info, reading=observed)
    flags = exclusions(info)
    if flags:
        if observed is not None:
            raise ValueError("Close contact must stay unscored")
        return dict(**fields, flags=flags, checks=None, B_nN=None)
    if observed is None or not re.fullmatch(r"[a-f0-9]{64}", observed["state"]):
        raise ValueError("Missing prepared reading")
    if observed["start"]["contact"] != info:
        raise ValueError("Changed contact")
    measured = observed["start"]
    limits = cfg["frozen"]
    energy_error = abs(observed["energy_eV"] - energy - info["energy_eV"])
    errors = dict(
        energy_error_eV=energy_error,
        force_error_nN=measured["contact_error_nN"],
        moment_error_pN_nm=measured["contact_error_pN_nm"],
    )
    if not all(math.isfinite(x) and x >= 0 for x in errors.values()):
        raise ValueError("Invalid force comparison")
    flags = score.check_state(measured)
    for name, v in errors.items():
        if v > limits["max_" + name] and "contact_" + name not in flags:
            flags.append(name)
    support = score.support(measured)
    return dict(**fields, checks=errors, flags=flags, B_nN=None if flags else support)


def statistics(values):
    return dict(
        summary=score.summary(values),
        positive=sum(x > 0 for x in values),
        negative=sum(x < 0 for x in values),
        zero=sum(x == 0 for x in values),
    )


def matched(a, b, c):
    if any(v is None for v in (a, b, c)):
        return None
    if not all(math.isfinite(v) and v >= 0 for v in (a, b, c)):
        raise ValueError("Expected support magnitudes")
    return dict(A_nN=a, B_nN=b, C_nN=c, A_minus_B_nN=a - b, B_minus_C_nN=b - c, A_minus_C_nN=a - c)


def describe(entries, fields):
    valid = [value for _, value, _ in entries if value is not None]
    missing = [dict(id=i, reasons=flags) for i, value, flags in entries if value is None]
    if (
        len(entries) != 32
        or len({i for i, _, _ in entries}) != 32
        or any((value is None) != bool(why) for _, value, why in entries)
    ):
        raise ValueError("Unmatched positions or invalid exclusions")
    return dict(
        matched=len(valid),
        complete=not missing,
        missing=missing,
        available={k: statistics([q[k] for q in valid]) for k in fields},
    )


def reviewed(contacts, records):
    for i, (row, r, k) in enumerate(zip(contacts, records, score.poses(), strict=True)):
        if (
            row["id"] != i
            or label(row)
            != dict(
                zip(("source", "position", "direction", "alignment", "drawing"), k, strict=True),
                id=i,
            )
            or any(r[f] != v for f, v in label(row).items())
        ):
            raise ValueError("Changed contact order")
        if row["valid"] != (not row["flags"]) or row["valid"] != (row["held_nN"] is not None):
            raise ValueError("Unexpected original endpoint")
        if (r["B_nN"] is None) != bool(r["flags"]):
            raise ValueError("Unexpected frozen grade")
        yield row, r


def summarize(contacts, records):
    groups = {k: [] for k in product(score.NAMES, score.NAMES, score.METHODS)}
    rows = []
    for row, r in reviewed(contacts, records):
        vals = matched(row["rigid_nN"], r["B_nN"], row["held_nN"])
        flags = ["B_" + s for s in r["flags"]] + ["C_" + s for s in row["flags"]]
        groups[group(row)].append((row["id"], vals, flags))
        rows.append(dict(id=row["id"], measured=vals))
    keys = list(matched(1, 1, 1))
    return dict(
        valid=sum(r["B_nN"] is not None for r in records),
        triples=sum(q["measured"] is not None for q in rows),
        groups={"/".join(k): describe(group, keys) for k, group in groups.items()},
        matched=rows,
    )


def differences(old, new, c_nN, d_nN, c_eV, d_eV):
    shifts = bend.distance(old, new)
    if not all(math.isfinite(x) for x in (c_nN, d_nN, c_eV, d_eV)) or min(c_nN, d_nN) < 0:
        raise ValueError("Invalid endpoint")
    maximum = float(shifts.max())
    return dict(
        max_shift_A=maximum,
        largest_pair_index=int(shifts.argmax()),
        different=int(np.count_nonzero(shifts > TOLERANCE)),
        same=maximum <= TOLERANCE,
        C_nN=c_nN,
        D_nN=d_nN,
        force_difference_nN=abs(c_nN - d_nN),
        energy_difference_eV=abs(c_eV - d_eV),
    )


def endpoint(row, prepared, answer):
    if row["id"] not in selection() or any(prepared[k] != v for k, v in label(row).items()):
        raise ValueError("Expected a primary case")
    flags = ["B_" + flag for flag in prepared["flags"]]
    if flags:
        if answer is not None:
            raise ValueError("Unexpected second path for excluded B")
    else:
        if not answer or answer["flags"] != score.grade(answer):
            raise ValueError("Missing or inconsistent second path")
        if answer["stop"] is None and (
            answer["start"] != prepared["reading"]["start"]
            or abs(answer["solver"]["initial_eV"] - prepared["reading"]["energy_eV"]) > 2e-6
        ):
            raise ValueError("Different prepared state at start of minimization")
        flags.extend("D_" + flag for flag in answer["flags"])
    flags.extend("C_" + flag for flag in row["flags"])
    return flags


def compare(contacts, frozen, final):
    lookup = {row["id"]: (row, r) for row, r in reviewed(contacts, frozen)}
    groups = {method: [] for method in score.METHODS}
    attempted = finished = passed = 0
    for i, last in zip(selection(), final, strict=True):
        row, prepared = lookup[i]
        if (
            any(last[k] != v for k, v in label(row).items())
            or last["previous"] != row["relaxed_sha256"]
        ):
            raise ValueError("Different path")
        trial = last["answer"]
        flags = endpoint(row, prepared, trial)
        if trial is not None:
            attempted += 1
            finished += int(trial["stop"] is None)
            passed += int(not trial["flags"])
        delta = last["delta"]
        if (delta is None) != bool(flags) or flags != last["flags"]:
            raise ValueError("Unlabeled endpoint")
        if delta is not None and (
            bool(delta["same"]) != (delta["max_shift_A"] <= TOLERANCE)
            or (delta["different"] == 0) != delta["same"]
            or delta["C_nN"] != row["held_nN"]
            or delta["D_nN"] != score.support(trial["final"])
            or delta["force_difference_nN"] != abs(delta["C_nN"] - delta["D_nN"])
        ):
            raise ValueError("Inconsistent displacement or force")
        groups[row["alignment"]].append((i, delta, flags))
    fields = ["max_shift_A", "force_difference_nN", "energy_difference_eV", "C_nN", "D_nN"]
    return dict(
        attempted=attempted,
        finished=finished,
        valid=passed,
        groups={
            k: dict(**describe(items, fields), same=sum(bool(v and v["same"]) for _, v, _ in items))
            for k, items in groups.items()
        },
    )
