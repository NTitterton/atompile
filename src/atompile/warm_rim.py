"""Recompute the thermal rim readings from sampled motion. No simulator is needed."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from statistics import median

from .brake import EV_TO_PN_NM, real

KB_EV = 1.380649e-23 / 1.602176634e-19
MDEG = 180000 / math.pi
BRANCHES = ("zero", "positive", "negative")
COLUMNS = (
    "angle_rad",
    "rate_rad_ps",
    "potential_eV",
    "kinetic_eV",
    "rim_internal_eV_rad",
    "heat_eV",
    "work_eV",
    "energy_residual_eV",
    "peak_residual_eV",
    "max_shift_A",
)


def valid_hex(h):
    return isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) is not None


def mean(seq):
    a = list(seq)
    return math.fsum(a) / len(a) if a else None


def close(x, y, tol=1e-9):
    if not math.isclose(x, y, abs_tol=tol, rel_tol=1e-13):
        raise ValueError("Changed dynamics diagnostic")


def parse(record, cfg, job, branch, load):
    """Check progression, angular work and the first law independently for each arm."""
    duration = cfg["heating_fs" if branch == "heat" else "hold_fs"]
    delta = cfg["sample_fs"]
    step = job["step_fs"]
    stride = int(delta / step)
    n = int(duration / step)
    if (
        stride * step != delta
        or n * step != duration
        or n % stride
        or record["case"] != job["id"]
        or record["branch"] != branch
        or type(record["load_pN_nm"]) is not int
        or record["load_pN_nm"] != load
        or record["steps"] != n
        or not all(valid_hex(record[k]) for k in ("start", "initial_state"))
    ):
        raise ValueError("Unexpected motion")
    rows = record["samples"]
    stop = record["stop"]
    completed = n
    if stop is not None:
        if (
            type(stop["step"]) is not int
            or not 1 <= stop["step"] <= n
            or stop["reason"]
            not in ("coordinates", "velocity", "displacement", "energy", "forces", "sample")
            or record["end"] is not None
            or record["endpoint"] is not None
        ):
            raise ValueError("Invalid stopping condition")
        completed = stop["step"] - 1
    elif not all(valid_hex(record[k]) for k in ("end", "endpoint")):
        raise ValueError("Missing endpoint")
    if len(rows) != 1 + completed // stride or any(
        len(r) != len(COLUMNS) or not all(real(x) for x in r) for r in rows
    ):
        raise ValueError("Bad sample table")
    initial = rows[0]
    angle, _, u0, k0 = initial[:4]
    if any(initial[5:9]):
        raise ValueError("Heat or work before start")
    prior = 0.0
    for r in rows:
        a, _, u, k, _, heat, work, residual, peak, distance = r
        if (
            k < 0
            or (branch != "heat" and heat != 0)
            or peak < max(prior, abs(residual))
            or distance < 0
        ):
            raise ValueError("Inconsistent heat or extremes")
        close(work, load * (a - angle) / EV_TO_PN_NM, 1e-14)
        close(residual, math.fsum([u, k, -u0, -k0, -work, -heat]))
        prior = peak
    return completed


def load_cases(file, sha256):
    """Read at most the committed trace size, including on decompression."""
    with file.open("rb") as stream:
        payload = stream.read(6_000_001)
    if len(payload) > 6_000_000 or hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError("Wrong trace digest or length")
    import io

    with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
        raw = stream.read(10_000_001)
    if len(raw) > 10_000_000:
        raise ValueError("Unexpected trace volume")
    return [json.loads(line) for line in raw.splitlines()]


def window(rows, cfg):
    return [
        r
        for j, r in enumerate(rows)
        if cfg["read_after_fs"] < j * cfg["sample_fs"] <= cfg["hold_fs"]
    ]


def reading(row, cfg):
    if row["stop"] is not None:
        return None
    samples = row["samples"]
    z = samples[0][0]
    return MDEG * mean(r[0] - z for r in window(samples, cfg))


def verdict(dx, sign):
    return dx is not None and dx * sign > 0


def diagnose(arms, cfg):
    observed = [reading(arms[k], cfg) if k in arms else None for k in BRANCHES]
    drift, positive, negative = observed
    correct = [verdict(positive, 1), verdict(negative, -1)]
    out = dict(
        displacement_mdeg=dict(zip(BRANCHES, observed, strict=True)),
        hits=sum(correct),
        both=all(correct),
        paired=None,
    )
    if None in observed:
        return out
    rows = [arms[k]["samples"] for k in BRANCHES]
    residual = [
        max(abs(a[7] - b[7]) for a, b in zip(rows[i], rows[0], strict=True)) for i in (1, 2)
    ]
    work = [abs(mean(s[6] for s in window(rows[i], cfg))) for i in (1, 2)]
    half = (positive - negative) / 2
    out["paired"] = dict(
        half_difference_mdeg=half,
        positive_minus_zero_mdeg=positive - drift,
        negative_minus_zero_mdeg=negative - drift,
        midpoint_minus_zero_mdeg=(positive + negative) / 2 - drift,
        both_after_subtraction=negative < drift < positive,
        peak_residual_difference_eV=residual,
        abs_mean_window_work_eV=work,
        residual_at_least_work=sum(x >= y for x, y in zip(residual, work, strict=True)),
    )
    return out


def one_case(cfg, job, gear, case):
    if job != case["job"] or gear["name"] != job["gear"]:
        raise ValueError("Unexpected case")
    arms = case["arms"]
    expected = dict(zip(BRANCHES, cfg["loads_pN_nm"], strict=True))
    if job["seed"]:
        expected = {"heat": 0} | expected
        if arms["heat"]["stop"] is not None:
            expected = {"heat": 0}
    if set(arms) != set(expected):
        raise ValueError("Missing or unknown branch")
    steps = sum(parse(arms[k], cfg, job, k, v) for k, v in expected.items())
    first = arms[next(iter(expected))]["samples"][0]
    if first[0] or first[9] or (not job["seed"] and (first[1] or first[3])):
        raise ValueError("Incorrect initial conditions")
    close(first[2], gear["potential_eV"], 2e-6)
    if "zero" in arms:
        for k in BRANCHES:
            if any(arms[k][a] != arms["zero"][a] for a in ("start", "initial_state")) or (
                arms[k]["samples"][0] != arms["zero"]["samples"][0]
            ):
                raise ValueError("Loads do not share the same starting state")
        if job["seed"]:
            if arms["zero"]["start"] != arms["heat"]["end"]:
                raise ValueError("Lost thermal velocities")
            for j in (0, 1, 2, 3, 4, 9):
                close(arms["zero"]["samples"][0][j], arms["heat"]["samples"][-1][j], 2e-6)
    temperatures = (
        [r[3] * 2 / (KB_EV * gear["dof"]) for r in arms["heat"]["samples"][1:]]
        if job["seed"]
        else []
    )
    drives = [arms[k] for k in BRANCHES if k in arms]
    return dict(
        id=job["id"],
        gear=job["gear"],
        seed=job["seed"],
        step_fs=job["step_fs"],
        completed_steps=steps,
        stops={k: v["stop"] for k, v in arms.items() if v["stop"] is not None},
        preparation_end_K=temperatures[-1] if temperatures else None,
        preparation_tail_K=mean(temperatures[-40:]),
        preparation_end_mdeg=arms["heat"]["samples"][-1][0] * MDEG
        if job["seed"] and drives
        else None,
        peak_heat_residual_eV=arms["heat"]["samples"][-1][8] if job["seed"] else None,
        peak_drive_residual_eV=max((a["samples"][-1][8] for a in drives), default=None),
        **diagnose(arms, cfg),
    )


def summarize(items):
    good = [r for r in items if r["paired"] is not None]
    half = [r["paired"]["half_difference_mdeg"] for r in good]
    drift = [abs(r["displacement_mdeg"]["zero"]) for r in good]
    return dict(
        starts=len(items),
        correct=sum(r["hits"] for r in items),
        directions=2 * len(items),
        both=sum(r["both"] for r in items),
        complete=len(good),
        both_after_subtraction=sum(r["paired"]["both_after_subtraction"] for r in good),
        median_abs_drift_mdeg=median(drift) if drift else None,
        median_half_difference_mdeg=median(half) if half else None,
        half_difference_range_mdeg=[min(half), max(half)] if half else None,
        drift_at_least_signal=sum(d >= abs(h) for d, h in zip(drift, half, strict=True)),
        residual_at_least_work=sum(r["paired"]["residual_at_least_work"] for r in good),
        mean_tail_K=mean(r["preparation_tail_K"] for r in good),
        peak_drive_residual_eV=max((r["peak_drive_residual_eV"] for r in good), default=None),
    )


def resolution(first, second):
    out = dict(first=first["id"], second=second["id"], change_mdeg=None, sign_changes=None)
    if first["paired"] and second["paired"]:
        d1, d2 = first["displacement_mdeg"], second["displacement_mdeg"]
        out["change_mdeg"] = {k: d2[k] - d1[k] for k in BRANCHES}
        out["change_mdeg"]["half_difference"] = (
            second["paired"]["half_difference_mdeg"] - first["paired"]["half_difference_mdeg"]
        )
        out["sign_changes"] = sum(
            verdict(d1[k], s) != verdict(d2[k], s) for k, s in [("positive", 1), ("negative", -1)]
        )
    return out


def report(cfg, plan, cases):
    if plan["columns"] != list(COLUMNS) or plan["sample_interval_fs"] != cfg["sample_fs"]:
        raise ValueError("Changed trace conventions")
    rows = []
    keys = {}
    fixtures = {g["name"]: g for g in plan["fixtures"]}
    for case, job in zip(cases, plan["cases"], strict=True):
        result = one_case(cfg, job, fixtures[job["gear"]], case)
        index = (job["gear"], job["seed"], job["step_fs"])
        if index in keys:
            raise ValueError("Repeated job")
        keys[index] = result
        rows.append(result)
    raw = {r["job"]["id"]: r["arms"] for r in cases}
    primary = {}
    comparisons = []
    for name in fixtures:
        shared = [keys[(name, s, cfg["step_fs"])] for s in cfg["seeds"]]
        if len({raw[j["id"]]["heat"]["start"] for j in shared}) != len(shared):
            raise ValueError("Repeated heat stream")
        primary[name] = summarize(shared)
        for seed in (0, cfg["seeds"][0]):
            a = keys[(name, seed, cfg["step_fs"])]
            b = keys[(name, seed, cfg["check_step_fs"])]
            label = "heat" if seed else "zero"
            if raw[a["id"]][label]["initial_state"] != raw[b["id"]][label]["initial_state"]:
                raise ValueError("Refinement changed starting state")
            comparisons.append(resolution(a, b))
    return dict(
        primary=primary,
        refinement=comparisons,
        completed_steps=sum(r["completed_steps"] for r in rows),
        interrupted=sum(bool(r["stops"]) for r in rows),
        cases=rows,
    )
