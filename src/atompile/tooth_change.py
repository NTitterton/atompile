"""Independent analysis for local tooth substitutions and fixed-lag interventions."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path

STEPS = ("701", "1401", "2801", "5601")


def near(x, y, atol=2e-7):
    if not all(type(v) in (float, int) and math.isfinite(v) for v in (x, y)) or abs(x - y) > atol:
        raise ValueError("Inconsistent torque or position")


def difference(row):
    actual = row["total_pN_nm"]
    if not all(
        len(row[k]) == 2
        for k in ("derivatives_pN_nm", "estimate_pN_nm", "total_pN_nm", "group_pN_nm")
    ):
        raise ValueError("Need both moments")
    errors = []
    for m, a, (wide, narrow) in zip(
        actual, row["estimate_pN_nm"], row["derivatives_pN_nm"], strict=True
    ):
        near((4 * narrow - wide) / 3, a)
        errors.append(abs(m - a))
    return max(errors)


def compare(a, b, c, d):
    """Four readings in the order AA, BA, AB, BB. First index denotes the cut."""
    x, y, z, w = (r["total_pN_nm"][0] for r in (a, b, c, d))
    for old, new in ((a, b), (c, d)):
        for k in (0, 1):
            delta = new["total_pN_nm"][k] - old["total_pN_nm"][k]
            near(delta, new["group_pN_nm"][k] - old["group_pN_nm"][k])
    direct = ((y - x) + (w - z)) / 2
    seat = ((z - x) + (w - y)) / 2
    near(w - x, direct + seat)
    return dict(
        change_pN_nm=w - x,
        cut_pN_nm=direct,
        seat_pN_nm=seat,
        cut_at_original_pN_nm=y - x,
        cut_at_new_pN_nm=w - z,
        seat_at_original_pN_nm=z - x,
        seat_at_new_pN_nm=w - y,
        interaction_pN_nm=(w - z) - (y - x),
    )


def inspect(view, sign):
    """Distinguish measured torque zeroes and all other resolved roots."""
    if set(view) != set(STEPS):
        raise ValueError("Different grid")
    result = {}
    for tag in STEPS:
        doc = view[tag]
        profile = doc["profile"]
        q = doc["selected"]
        r = doc["roots"]
        if len(r) != (len(profile["brackets"]) if profile is not None else 0):
            raise ValueError("Missing roots")
        stable = [a for a in r if a["stable"]]
        for item in [q, *r]:
            if item["lag"] is not None:
                near(item["imbalance_pN_nm"], 0, 1e-5)
                near(round(1000 * (item["input_pN_nm"] - 462.5 * sign)), item["ticks"], 0)
        picked = None
        if tag != "701" and q["lag"] is not None:
            if not stable:
                raise ValueError("No matching stable seat")
            j = min(range(len(stable)), key=lambda i: abs(stable[i]["lag"] - q["lag"]))
            near(stable[j]["lag"], q["lag"], 5e-11)
            near(stable[j]["input_pN_nm"], q["input_pN_nm"], 1e-5)
            picked = dict(
                index=j,
                lag=q["lag"],
                input_pN_nm=q["input_pN_nm"],
                energy_above_lowest_eV=stable[j]["potential_eV"]
                - min(v["potential_eV"] for v in stable),
            )
        result[tag] = dict(stable=len(stable), sample=picked)
    return result


def summarize(item, pattern):
    """Compare the measured input torque for cuts 2 and 3 at both seated lags."""
    case = item["case"]
    i, sign = case["site"], case["sign"]
    cuts = item["cuts"]
    good = []
    details = []
    unbalanced = []
    for digit, entry in enumerate(cuts):
        if (
            len(entry["at_lags"]) != 4
            or entry["name"] != pattern[:i] + str(digit) + pattern[i + 1 :]
            or pattern[i] != "3"
        ):
            raise ValueError("Mismatched drawing")
        steps = entry["responses"]
        profiles = inspect(steps, sign)
        details.append(profiles)
        if item["offset"] == 0 and digit in (2, 3):
            near(steps["701"]["selected"]["ticks"], case["before" if digit == 3 else "after"], 1)
        shot = steps[STEPS[-1]]["selected"]
        fixed = entry["at_lags"]
        for j, v in enumerate(fixed):
            other = cuts[j]["responses"][STEPS[-1]]["selected"]
            if (other["lag"] is None) != (v is None):
                raise ValueError("Missing counterfactual")
            if v is not None:
                unbalanced.append(difference(v))
        applied = fixed[digit]
        if applied is not None:
            near(shot["input_pN_nm"], applied["total_pN_nm"][0])
            near(applied["total_pN_nm"][1], sign * 925, 1e-5)
            near(shot["gap"], applied["gap"])
            near(shot["support_nN"], applied["support_nN"])
        good.append(shot["reason"] is None)
    effect = None
    if good[2] and good[3]:
        a, b = cuts[3]["at_lags"], cuts[2]["at_lags"]
        effect = compare(a[3], b[3], a[2], b[2])
        x, y = details[3]["5601"]["sample"], details[2]["5601"]["sample"]
        effect.update(
            start=x["input_pN_nm"],
            end=y["input_pN_nm"],
            delta_lag=y["lag"] - x["lag"],
            min_gap=min(r["gap"] for r in (a[3], b[3], a[2], b[2])),
        )
    return dict(
        available=good,
        grids=details,
        trial=effect,
        derivative_error_pN_nm=max(unbalanced, default=None),
    )


def analyze(pattern, cases, items):
    if len(pattern) != 16 or [(c["site"], c["sign"], c["index"]) for c in cases] != [
        (8, 1, 234),
        (8, -1, 214),
        (9, 1, 250),
        (9, -1, 231),
    ]:
        raise ValueError("Changed intervention")
    windows = []
    derivatives = []
    refinements = []
    stable = []
    differences = 0
    tested = 0
    for j, case in enumerate(cases):
        group = items[9 * j : 9 * j + 9]
        entries = []
        for d, item in zip(range(-4, 5), group, strict=True):
            if (
                item["case"] != case
                or item["offset"] != d
                or item["turn"] != case["index"] / 16 + d / 128
            ):
                raise ValueError("Different input angles")
            result = summarize(item, pattern)
            if result["derivative_error_pN_nm"] is not None:
                derivatives.append(result["derivative_error_pN_nm"])
            for row in result["grids"]:
                a, b = row["2801"], row["5601"]
                stable.append(b["stable"])
                x, y = a["sample"], b["sample"]
                if x is not None and y is not None:
                    tested += 1
                    refinements.append(abs(y["input_pN_nm"] - x["input_pN_nm"]))
                    differences += int(abs(x["lag"] - y["lag"]) > 1e-7)
            entries.append(
                dict(
                    turn=item["turn"],
                    effect=result["trial"],
                    usable=result["available"],
                    roots=[g["5601"]["stable"] for g in result["grids"]],
                )
            )
        windows.append(dict(**case, entries=entries))
    if len(items) != 36 or len(stable) != 144:
        raise ValueError("Missing or extra measurements")
    return dict(
        windows=windows,
        stable_counts={str(k): stable.count(k) for k in sorted(set(stable))},
        derivative_error_pN_nm=max(derivatives, default=None),
        refinements=tested,
        changed_lag=differences,
        refinement_pN_nm=max(refinements, default=None),
    )


def verify(summary, readings):
    raw = Path(readings).read_bytes()
    doc = json.loads(Path(summary).read_bytes())
    if hashlib.sha256(raw).hexdigest() != doc["archive"]:
        raise ValueError("Different archive")
    with gzip.open(readings) as f:
        decoded = f.read(6_000_001)
    if len(decoded) > 6_000_000 or hashlib.sha256(decoded).hexdigest() != doc["observations"]:
        raise ValueError("Different profiles")
    items = json.loads(decoded)
    check = analyze(doc["pattern"], doc["cases"], items)
    if any(doc[k] != v for k, v in check.items()):
        raise ValueError("Different attribution")
    return check
