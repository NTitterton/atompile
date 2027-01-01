"""A finite static torque comparison for four equally heavy gear pairs.

Each path starts independently at one designated zero and settles at two
loads. Whole trials are graded here without importing the simulator.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from . import load_steps as steps
from .fetch import digest

service = steps.service
CONFIG = Path("configs/tested-torque.json")
PIN = "49fc9ec3d8615a930b2908398fffcbbf381d4fc90e248d68aecd0542348160a8"
ARMS = ("shared", "spring", "loss", "original", "shifted")
GRID = (1000, 1040, 1045, 1050, 1055, 1060, 1065, 1070)
MASS = 121_998_151
START = 535
KNOWN = ("shared", "original", "shifted")


def plan(path=CONFIG):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8192:
        raise ValueError("Expected the registered study plan")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("Changed torque trial")
    cfg = json.loads(data)
    if (
        tuple(cfg["arms"]) != ARMS
        or len(set(cfg["arms"].values())) != 4
        or tuple(cfg["signs"]) != steps.TAGS
        or cfg["first_pN_nm"] != START
        or cfg["grid_pN_nm"] != list(GRID)
        or cfg["mass_mDa"] != MASS
        or (START, GRID[-1]) != steps.STEPS["half"]
        or tuple(service.arc.BAND) != (20, 40)
        or service.arc.recovery.THRESHOLDS[1] != 0.01
        or service.arc.recovery.ENERGY != 1e-5
    ):
        raise ValueError("Inconsistent fixture, schedule or grade")
    return cfg


def sources(cfg):
    for item, sha in cfg["sources"].items():
        path = Path(item)
        if path.is_symlink() or not path.is_file() or digest(path) != sha:
            raise ValueError(f"Changed reference {item}")


def jobs():
    return {f"{arm}-{peak}": (arm, peak) for arm in ARMS for peak in GRID}


def trajectory(trial, peak, tag, zero, layout, limits):
    """Keep failed increments and run the same return test at each terminal level."""
    if (
        type(peak) is not int
        or peak not in GRID
        or tag not in steps.TAGS
        or set(trial) != {"points", "release"}
        or layout["shares"] != service.op.layout(tag[:2])
    ):
        raise ValueError("Changed torque, sectors or path")
    sign = 1 if tag.endswith("+") else -1
    points = trial["points"]
    release = trial["release"]
    if not isinstance(points, list) or len(points) not in (1, 2):
        raise ValueError("Expected up to two increments")
    before = 0.0
    hashes = []
    angles = []
    for i, step in enumerate(points):
        load = sign * (START, peak)[i]
        if (
            set(step) != {"load", "change", "entry"}
            or type(step["load"]) is not int
            or step["load"] != load
        ):
            raise ValueError("Wrong load step")
        entry = step["entry"]
        if set(entry) != {"record", "failure", "audit"}:
            raise ValueError("Incomplete force record")
        status, x = steps.state(entry, load, limits)
        if x is None:
            if step["change"] is not None:
                raise ValueError("Stopped increment reports movement")
        else:
            if not math.isfinite(step["change"]):
                raise ValueError("Invalid movement")
            service.rt.close(x, before + step["change"], 1e-11)
            service.rt.close(
                service.rt.design.weights(layout["shares"]) @ entry["audit"]["readings_mdeg"],
                x * service.rt.design.CONVERT,
                1e-8,
            )
            before = x
            hashes.append(entry["record"]["state_sha256"])
        if status != "resolved":
            if release is not None or len(points) != i + 1:
                raise ValueError("Continuation after failed solve")
            return dict(
                status=status,
                at=load,
                passed=False,
                returns=False,
                along_mdeg=None,
                first_mdeg=angles[0] if angles else None,
                back=None,
                hashes=hashes,
            )
        angles.append(sign * x * service.rt.design.CONVERT)
    if len(points) != 2 or release is None:
        raise ValueError("Missing final load or release")
    observed = service.rt.one(
        zero, dict(**points[-1]["entry"], release=release), sign * peak, layout, limits
    )
    if observed["status"] != "resolved" or not math.isfinite(observed["along_mdeg"]):
        raise ValueError("Unexpected final state")
    service.rt.close(angles[-1], observed["along_mdeg"], 1e-11)
    if release["record"] is not None:
        hashes.append(release["record"]["state_sha256"])
    return dict(
        status="resolved",
        at=peak * sign,
        passed=observed["passed"],
        returns=observed["returns"],
        along_mdeg=observed["along_mdeg"],
        first_mdeg=angles[0],
        back=observed["back"],
        hashes=hashes,
    )


def trial(row, key, config, ref, info, known):
    """Grade one complete wheel at one level, leaving all eight signs visible."""
    arm, peak = jobs()[key]
    item = config["arms"][arm]
    profile = info["profiles"][item]
    if (
        set(row) != {"arm", "wheel", "peak", "start", "protocol", "directions"}
        or row["arm"] != arm
        or row["wheel"] != item
        or type(row["peak"]) is not int
        or row["peak"] != peak
        or row["start"] != ref["state_sha256"]
        or row["protocol"] != PIN
        or set(row["directions"]) != set(steps.TAGS)
        or profile["mass_mDa"] != MASS
    ):
        raise ValueError("Reassigned or incomplete torque trial")
    if arm in KNOWN and peak == GRID[-1] and known[arm] != row["directions"]:
        raise ValueError("Changed historical path")
    out = {}
    for tag in steps.TAGS:
        layout = {**info["fields"][tag[:2]], **profile["estimates"][tag]}
        path = row["directions"][tag]
        out[tag] = trajectory(path, peak, tag, ref, layout, info["limits"])
        if peak == GRID[-1]:
            anchor = steps.signed(path, "half", tag, ref, layout, info["limits"])
            if any(value != anchor[k] for k, value in out[tag].items() if k != "first_mdeg"):
                raise ValueError("Original end check differs")
    return out


def at_level(signs):
    if set(signs) != set(steps.TAGS):
        raise ValueError("Incomplete sign panel")
    angles = []
    missed = []
    failure = {}
    for tag in steps.TAGS:
        r = signs[tag]
        if r["status"] != "resolved":
            if r["along_mdeg"] is not None or r["returns"] or r["passed"]:
                raise ValueError("Invalid credit")
            issues = ["load-" + r["status"]]
        else:
            angle = r["along_mdeg"]
            if not math.isfinite(angle):
                raise ValueError("Invalid twist")
            angles.append(angle)
            issues = []
            if not r["returns"]:
                status = r["back"]["status"]
                issues.append("recovery" if status == "resolved" else "return-" + status)
            if not 20 <= angle <= 40:
                issues.append("high" if angle > 40 else "low")
        if r["passed"] != (not issues):
            raise ValueError("Inconsistent path grade")
        if issues:
            missed.append(tag)
            failure[tag] = issues
    return dict(
        passes=8 - len(missed),
        loaded=len(angles),
        returned=sum(v["returns"] for v in signs.values()),
        minimum_mdeg=min(angles, default=None),
        maximum_mdeg=max(angles, default=None),
        misses=failure,
    )


def rank(a, b):
    """Strict comparison, including ties when neither arm qualifies."""
    if a == b:
        return "tie"
    if b is None or (a is not None and a > b):
        return "higher"
    return "lower"


def decision(levels):
    if set(levels) != set(ARMS) or any(set(x) != set(GRID) for x in levels.values()):
        raise ValueError("Missing wheel or torque")
    passing = {a: [p for p in GRID if levels[a][p]["passes"] == 8] for a in ARMS}
    peak = {a: max(rows, default=None) for a, rows in passing.items()}
    delta = (
        peak["shared"] - peak["spring"] if None not in (peak["shared"], peak["spring"]) else None
    )
    return dict(
        accepted_pN_nm=passing,
        highest_pN_nm=peak,
        shared_minus_spring_pN_nm=delta,
        primary=rank(peak["shared"], peak["spring"]),
        shifted_vs_original=rank(peak["shifted"], peak["original"]),
    )


def grade(raw, cfg, refs, info, known):
    if set(raw) != set(jobs()):
        raise ValueError("Changed registrations")
    early = {}
    levels = {a: {} for a in ARMS}
    scores = {}
    for key, (arm, peak) in jobs().items():
        row = raw[key]
        grades = trial(row, key, cfg, refs[arm], info, known)
        for tag in steps.TAGS:
            first = row["directions"][tag]["points"][0]
            if first != early.setdefault((arm, tag), first):
                raise ValueError("Changed 535 endpoint across trials")
        levels[arm][peak] = at_level(grades)
        scores[key] = grades
    return dict(
        primary_and_secondary=decision(levels),
        ratings={a: {str(p): v for p, v in group.items()} for a, group in levels.items()},
        attempts=len(scores) * 8,
        states=sum(len(t["hashes"]) for group in scores.values() for t in group.values()),
        baseline_checks=len(KNOWN) * 8,
        directions=scores,
    )
