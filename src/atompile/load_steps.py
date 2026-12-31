"""Grade incremental static tests against the original unloaded wheel."""

from __future__ import annotations

import math
from collections import Counter

from . import service_loads as service

PIN = "187e00ea197daeedb2e3aeb5f27e0004ef565a78d787e616527f744d1c042654"
PRIMARY = "one-15"
GEARS = ("both-34-042", PRIMARY, "four-09-10-15-19", "four-04-07-14-15")
STEPS = {"half": (535, 1070), "fifth": (215, 430, 640, 855, 1070)}
TAGS = tuple(service.key(pair, sign) for pair, sign in service.AXES)
FINAL = 1070


def validate(spec):
    if (
        spec["version"] != "load-steps-1"
        or spec["groups"] != list(GEARS)
        or spec["increments"] != {k: list(v) for k, v in STEPS.items()}
        or spec["primary"] != PRIMARY
        or spec["torque_pN_nm"] != FINAL
        or spec["issue"] != "37+"
        or spec["comparison"] != [GEARS[-1], "26+"]
    ):
        raise ValueError("Changed load path or question")


def state(entry, load, limits):
    status = service.arc.point(entry, load, limits)
    if status == "stopped":
        if entry["record"] is not None or entry["audit"] is not None:
            raise ValueError("Invalid stopped record")
        return status, None
    q, proof = entry["record"], entry["audit"]
    service.rt.close(proof["work_eV"], load * q["shift"] / service.rt.EV, 1e-11)
    service.rt.close(proof["max_departure_A"], q["max_departure_A"], 5e-8)
    return status, q["shift"]


def signed(data, pace, axis, zero, layout, limits):
    """Require every earlier state and score release only at the prescribed endpoint."""
    if pace not in STEPS or axis not in TAGS or set(data) != {"points", "release"}:
        raise ValueError("Unexpected path")
    signs = 1 if axis.endswith("+") else -1
    required = [signs * x for x in STEPS[pace]]
    points, release = data["points"], data["release"]
    if not 1 <= len(points) <= len(required):
        raise ValueError("Missing increments")
    stop = None
    previous = 0.0
    readings = []
    hashes = []
    for point, load in zip(points, required[: len(points)], strict=True):
        if (
            stop
            or set(point) != {"load", "change", "entry"}
            or type(point["load"]) is not int
            or point["load"] != load
        ):
            raise ValueError("Skipped or reassigned increment")
        row = point["entry"]
        status, value = state(row, load, limits)
        angle = None
        if value is None:
            if point["change"] is not None:
                raise ValueError("Unexpected stopped displacement")
        else:
            shift = point["change"]
            if not math.isfinite(shift):
                raise ValueError("Invalid displacement")
            service.rt.close(value, previous + shift, 1e-11)
            service.rt.close(
                service.rt.design.weights(layout["shares"]) @ row["audit"]["readings_mdeg"],
                value * service.rt.design.CONVERT,
                1e-8,
            )
            previous = value
            angle = value * signs * service.rt.design.CONVERT
            hashes.append(row["record"]["state_sha256"])
        readings.append(
            dict(load=load, status=status, along_mdeg=angle if status == "resolved" else None)
        )
        if status != "resolved":
            stop = status
    if stop is not None:
        if release is not None:
            raise ValueError("Cannot release after a failed solve")
        return dict(
            passed=False,
            valid=False,
            returns=False,
            status=stop,
            at=required[len(points) - 1],
            along_mdeg=None,
            back=None,
            readings=readings,
            hashes=hashes,
        )
    if len(points) != len(required) or release is None:
        raise ValueError("Incomplete endpoint")
    case = dict(**points[-1]["entry"], release=release)
    test = service.rt.one(zero, case, required[-1], layout, limits)
    if test["status"] != "resolved" or not math.isfinite(test["along_mdeg"]):
        raise ValueError("Missing final displacement")
    if release["record"] is not None:
        hashes.append(release["record"]["state_sha256"])
    return dict(
        passed=test["passed"],
        valid=True,
        returns=test["returns"],
        status=test["status"],
        at=required[-1],
        along_mdeg=test["along_mdeg"],
        back=test["back"],
        readings=readings,
        hashes=hashes,
    )


def summarize(details, control):
    if set(details) != set(TAGS) or set(control) != set(TAGS):
        raise ValueError("Require every signed direction")
    changed = {"gains": [], "losses": []}
    differences = {}
    for k in TAGS:
        old, new = control[k], details[k]
        if old["passed"] != new["passed"]:
            changed["gains" if new["passed"] else "losses"].append(k)
        if old["valid"] and new["valid"]:
            differences[k] = new["along_mdeg"] - old["along_mdeg"]
    hits = sum(x["passed"] for x in details.values())
    moments = [x["along_mdeg"] for x in details.values() if x["valid"]]
    return dict(
        successes=hits,
        passed=hits == 8,
        valid=len(moments),
        returns=sum(x["returns"] for x in details.values()),
        peak_mdeg=max(moments) if len(moments) == 8 else None,
        failed=sorted(k for k, x in details.items() if not x["passed"]),
        status=dict(Counter(v["status"] for v in details.values())),
        change_mdeg=differences,
        **changed,
    )


def evaluate(row, name, pace, ref, profile, fields, limits):
    if (
        name not in GEARS
        or pace not in STEPS
        or row["wheel"] != name
        or row["pace"] != pace
        or row["protocol"] != PIN
    ):
        raise ValueError("Unregistered attempt")
    zero = row["zero"]
    if zero != ref or service.arc.point(zero, 0, limits) != "resolved":
        raise ValueError("Different unloaded reference")
    if set(row["directions"]) != set(TAGS):
        raise ValueError("Missing signs")
    result = {}
    for pair, s in service.AXES:
        tag = service.key(pair, s)
        if fields[pair]["shares"] != service.op.layout(pair):
            raise ValueError("Changed load shares")
        layout = {**fields[pair], **profile["estimates"][tag]}
        result[tag] = signed(row["directions"][tag], pace, tag, zero["record"], layout, limits)
    return result


def grade(trials, baseline):
    if (
        set(trials) != set(GEARS)
        or set(baseline) != set(GEARS)
        or any(set(v) != set(STEPS) for v in trials.values())
    ):
        raise ValueError("Need both schedules on every wheel")
    report = {}
    qualified = []
    for name, paths in trials.items():
        original = baseline[name]
        by = {k: summarize(t, original["directions"]) for k, t in paths.items()}
        joint = sorted(
            axis for axis in TAGS if all(data[axis]["passed"] for data in paths.values())
        )
        report[name] = dict(
            direct=original["successes"],
            steps=by,
            both=joint,
            every=sorted(k for k in joint if original["directions"][k]["passed"]),
        )
        if len(joint) == 8:
            qualified.append(name)
    return dict(
        primary=PRIMARY in qualified,
        both=sorted(qualified),
        wheels=report,
        total=len(GEARS) * len(STEPS) * len(TAGS),
    )
