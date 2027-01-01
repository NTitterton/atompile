"""Check two starting shapes of one fixed-hub gear, including all stopped paths."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import gear_states, shared_states
from . import load_steps as steps
from . import released_shape as shape

CONFIG = Path("configs/second-rest.json")
PIN = "46e8d1a00f24f38c10c9904c73c9de737f967e06693ad9ab89e7c241f8dc2a83"
ROUTES = ("A", "B")
SIGNS = steps.TAGS
TESTS = ("idle", *SIGNS)


def plan(path=CONFIG):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8192:
        raise ValueError("Expected the registered test")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Changed test plan")
    cfg = json.loads(raw)
    if (
        cfg["plan"] != shape.PIN
        or cfg["signs"] != list(SIGNS)
        or cfg["steps_pN_nm"] != list(steps.STEPS[cfg["pace"]])
        or cfg["from"] != {"A": "zero", "B": "half.26+"}
    ):
        raise ValueError("Unmatched sources")
    return cfg


def pairs():
    return {arm + "-" + tag: (arm, tag) for arm in ROUTES for tag in TESTS}


def freeze(cfg, part, frames, records):
    """Accept exactly the two listed starting states, including force components."""
    if set(frames) != set(ROUTES) or set(records) != set(ROUTES):
        raise ValueError("Need both initial states")
    for arm, x in frames.items():
        entry = records[arm]
        if (
            x.shape != (len(part.numbers), 6)
            or not np.isfinite(x).all()
            or entry["nominal_pN_nm"] != 0
            or not math.isfinite(entry["energy_eV"])
            or entry["state_sha256"] != cfg["states"][arm]
            or hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()
            != entry["state_sha256"]
        ):
            raise ValueError("Different starting state")
    gap = float(shape.distances(frames["A"][:, :3], frames["B"][:, :3]).max())
    if gap <= 2 * cfg["same_A"]:
        raise ValueError("Starting shapes overlap")


def identify(cfg, distances, energy, status):
    """Classify only valid releases, with an inclusive bound in each comparison."""
    if set(distances) != set(ROUTES) or set(energy) != set(ROUTES):
        raise ValueError("Missing comparison")
    if any(not math.isfinite(x) or x < 0 for x in distances.values()) or not all(
        math.isfinite(x) for x in energy.values()
    ):
        raise ValueError("Invalid difference")
    if status not in ("resolved", "unresolved", "damaged"):
        raise ValueError("Unknown endpoint")
    if status != "resolved":
        return "unknown"
    matches = [
        k for k in ROUTES if distances[k] <= cfg["same_A"] and abs(energy[k]) <= cfg["same_eV"]
    ]
    if len(matches) > 1:
        raise ValueError("Indistinguishable shapes")
    return matches[0] if matches else "other"


def compare(cfg, endpoint, row, status, frames, records):
    if endpoint is None:
        if status not in ("stopped", "missing"):
            raise ValueError("Missing endpoint")
        return dict(status=status, shape="unknown", maximum_A=None, change_eV=None)
    maximum = {
        k: float(shape.distances(y[:, :3], endpoint[:, :3]).max()) for k, y in frames.items()
    }
    energy = {k: row["energy_eV"] - v["energy_eV"] for k, v in records.items()}
    return dict(
        status=status,
        shape=identify(cfg, maximum, energy, status),
        maximum_A=maximum,
        change_eV=energy,
    )


def state(part, values, record):
    if record is None:
        if values is not None:
            raise ValueError("Unclaimed forces")
        return None
    n = len(part.numbers)
    values = gear_states.array(n, shape.unpack(values, 48 * n), record["state_sha256"])
    hub = (part.numbers == 6) & (np.hypot(part.xyz[:, 0], part.xyz[:, 1]) <= 10)
    if not hub.any() or not np.array_equal(values[hub, :3], part.xyz[hub]):
        raise ValueError("Moved hub")
    return values


def inspect(proof, saved):
    """Allow small differences in cross-platform reductions, never in the state bytes."""
    if not isinstance(saved, dict) or not set(proof) <= set(saved):
        raise ValueError("Incomplete force check")
    for k, x in proof.items():
        y = saved[k]
        if isinstance(x, dict):
            inspect(x, y)
        elif isinstance(x, list):
            for a, b in zip(x, y, strict=True):
                gear_states.close(a, b)
        else:
            gear_states.close(x, y)


def quiet(part, first, entry, value, limits):
    """An idle relaxation measures displacement from the supplied shape."""
    if entry["failure"] is not None:
        if (
            not entry["failure"]
            or entry["record"] is not None
            or entry["audit"] is not None
            or value is not None
        ):
            raise ValueError("Partial idle state")
        return "stopped"
    row = entry["record"]
    if row["nominal_pN_nm"] != 0 or any(
        not 0 <= entry["audit"][k] <= 2e-6 for k in ("delta_eV", "delta_eV_A")
    ):
        raise ValueError("Unexpected idle force")
    axes = steps.service.op.layout("04")
    check = shared_states.check(part.numbers, part.xyz, axes, first[:, :3], value, row)
    inspect(check, entry["audit"])
    invalid, damage = steps.service.arc.flex.faults(row, limits)
    return "unresolved" if invalid else "damaged" if damage else "resolved"


def verify_points(part, start, zero, trial, values, shares):
    """Recompute measurements from the raw coordinates and bare force at every step."""
    loaded = None
    for point, current in zip(trial["points"], values[:-1], strict=True):
        entry = point["entry"]
        loaded = state(part, current, entry["record"])
        if loaded is not None:
            check = steps.service.check(
                part.numbers, part.xyz, shares, start, loaded, entry["record"]
            )
            inspect(check, entry["audit"])
    release = trial["release"]
    if release is None:
        if values[-1] is not None:
            raise ValueError("Release after a stop")
        return None
    end = state(part, values[-1], release["record"])
    if end is not None:
        on = trial["points"][-1]["entry"]["record"]
        row = release["record"]
        check = shared_states.check(part.numbers, part.xyz, shares, loaded[:, :3], end, row)
        proof = shared_states.off(
            part.numbers, start, loaded, end, zero, on, row, check, shares, part.xyz
        )
        inspect(proof, release["audit"])
    return end


def evaluate(row, cfg, pair, part, frames, records, historical, info):
    origin, tag = pair
    if (
        set(row) != {"protocol", "origin", "start", "test", "states", "trial"}
        or row["protocol"] != PIN
        or (row["origin"], row["test"], row["start"]) != (origin, tag, cfg["states"][origin])
    ):
        raise ValueError("Changed path or starting shape")
    start, zero = frames[origin], records[origin]
    trial, values = row["trial"], row["states"]
    if not isinstance(values, list):
        raise ValueError("Unexpected states")
    n = sum(v is not None for v in values)
    limits = info["limits"]
    if tag == "idle":
        if len(values) != 1:
            raise ValueError("Need one idle state")
        end = state(part, values[0], trial["record"])
        status = quiet(part, start, trial, end, limits)
        test = None
        entry = trial["record"]
    else:
        if origin == "A" and historical[tag] != trial:
            raise ValueError("Different historical control")
        axis = tag[:2]
        layout = info["fields"][axis]
        if layout["shares"] != steps.service.op.layout(axis):
            raise ValueError("Changed load placement")
        profile = info["profiles"][cfg["wheel"]]["estimates"][tag]
        test = steps.signed(trial, cfg["pace"], tag, zero, {**layout, **profile}, limits)
        if len(values) != len(trial["points"]) + 1:
            raise ValueError("Different number of states")
        end = verify_points(part, start, zero, trial, values, layout["shares"])
        status = test["back"]["status"] if test["back"] else "missing"
        entry = trial["release"]["record"] if trial["release"] else None
    match = compare(cfg, end, entry, status, frames, records)
    if tag != "idle" and end is not None:
        gear_states.close(test["back"]["max_A"], match["maximum_A"][origin], 1e-12)
        gear_states.close(test["back"]["change_eV"], match["change_eV"][origin], 1e-10)
    return dict(states=n, load=test, end=match)


def summary(reports):
    if set(reports) != set(ROUTES) or any(set(cases) != set(TESTS) for cases in reports.values()):
        raise ValueError("Missing idle or load trials")
    fixed = all(v["idle"]["end"]["shape"] == arm for arm, v in reports.items())
    counts = {}
    for arm, trials in reports.items():
        loads = [trials[t]["load"] for t in SIGNS]
        counts[arm] = dict(
            full_loads=sum(x["valid"] for x in loads),
            returns=sum(x["returns"] for x in loads),
            passed=sum(x["passed"] for x in loads),
            releases=dict(Counter(trials[t]["end"]["shape"] for t in SIGNS)),
        )
    left, right = reports["A"], reports["B"]
    changes = {}
    for tag in SIGNS:
        a, b = left[tag]["load"], right[tag]["load"]
        changes[tag] = dict(
            passed_before=a["passed"],
            passed_after=b["passed"],
            difference_mdeg=b["along_mdeg"] - a["along_mdeg"]
            if a["valid"] and b["valid"]
            else None,
        )
    complete = counts["B"]["full_loads"] == len(SIGNS) and counts["B"]["releases"] == {
        "B": len(SIGNS)
    }
    return dict(idle=fixed, counts=counts, primary=fixed and complete, changes=changes)


def grade(cfg, raw, part, frames, records, historical, info):
    freeze(cfg, part, frames, records)
    jobs = pairs()
    if set(raw) != set(jobs):
        raise ValueError("Incomplete trial inventory")
    results = {arm: {} for arm in ROUTES}
    for name, pair in jobs.items():
        arm, tag = pair
        results[arm][tag] = evaluate(raw[name], cfg, pair, part, frames, records, historical, info)
    count = sum(q["states"] for data in results.values() for q in data.values())
    return dict(measured=count, repeated=count, results=results, decision=summary(results))
