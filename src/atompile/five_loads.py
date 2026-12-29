"""Grade a Five Loads practice run from physical launch records.

No simulation, search or threshold fitting happens here. Both integration
limits must pass. An incomplete launch never receives partial torque credit.
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import product

from . import brake

SERVICES = ("speed", "torque", "both")


def keys(spec):
    return product(
        spec["bodies"],
        range(len(spec["loads_pN_nm"])),
        spec["tooth_indices"],
        spec["drivers"],
        spec["conditions"],
    )


def single(data, moment, energy_limit):
    """Keep pass, input budget and completed motion as distinct facts."""
    ok = data["admissible"]
    done = data["status"] == "completed"
    if (
        type(ok) is not bool
        or type(data["failures"]) is not list
        or any(type(code) is not str or not code for code in data["failures"])
        or ok != (not data["failures"])
        or ok
        and not done
        or data["status"] not in ("completed", "unseated", "slipped", "collision")
    ):
        raise ValueError("Inconsistent launch status")
    if not done:
        return dict(ok=False, passed=False, supply_eV=None, mean_torque_pN_nm=None, blocked=False)
    positive = data["positive_work_ev"]
    drop = data["delta_energy_ev"]
    if (
        not brake.real(positive)
        or positive < 0
        or not brake.real(drop)
        or not brake.real(energy_limit)
        or energy_limit <= 0
    ):
        raise ValueError("Invalid energy")
    supply = positive + max(0.0, -drop)
    if not math.isfinite(supply):
        raise ValueError("Invalid total supply")
    q = brake.measurement(data, moment_da_a2=moment)
    if ok and (q["mean_torque_pN_nm"] <= 0 or supply <= 0):
        raise ValueError("No forward travel or supply on a pass")
    blocked = ok and supply > energy_limit
    return dict(ok=ok and not blocked, passed=ok, blocked=blocked, supply_eV=supply, **q)


def measure(r, spec, moment):
    panel, name, i, tooth, drive, start = r["key"]
    signed = spec["loads_pN_nm"][i] * (-1 if start.endswith("reverse") else 1)
    cold = start.startswith("cold")
    pitch = spec["pitch_ps"]
    duration = pitch * spec["pitches"]
    dt = spec["panels"][panel]
    if drive == "torque":
        steps = 2 * math.ceil(0.5 * duration / dt)
    else:
        duration += 0.5 * pitch * cold
        steps = math.ceil(duration / dt)
    d = r["result"]
    failures = d["failures" if drive == "torque" else "failed"]
    if d["status"] != "unseated" and d["dt_ps"] != duration / steps:
        raise ValueError("Different integrator grid")
    if drive == "torque":
        request = d["request"]
        if (
            request["loads"] != [signed]
            or request["start"] != tooth
            or d["torque_pn_nm"] != signed / 2
            or d["pitches"] != spec["pitches"]
            or request["pitch_ps"] != pitch
            or d["cold"] != cold
            or d["requested_steps"] != steps
        ):
            raise ValueError("Different torque start")
    elif d["status"] != "unseated" and (
        d["load_pn_nm"] != signed
        or d["pitch_ps"] != pitch
        or d["cold_start"] != cold
        or d["requested_pitches"] != spec["pitches"]
    ):
        raise ValueError("Different speed start")
    fields = dict(
        d,
        drive=drive,
        cold=cold,
        pitch_ps=pitch,
        pitches=spec["pitches"],
        requested_steps=steps,
        load_pn_nm=signed,
        failures=failures,
    )
    return single(fields, moment, spec["supply_cap_eV"])


def paired(left, right):
    if not left or set(left) != set(right):
        raise ValueError("Different starts")
    scores = []
    power = []
    work = []
    counts = Counter()
    for key in sorted(left):
        a = left[key]
        b = right[key]
        counts["first_passed"] += a["passed"]
        counts["second_passed"] += b["passed"]
        counts["first_over_cap"] += a["blocked"]
        counts["second_over_cap"] += b["blocked"]
        counts["first_only"] += a["ok"] and not b["ok"]
        counts["second_only"] += b["ok"] and not a["ok"]
        if not (a["ok"] and b["ok"]):
            continue
        scores.append(min(a["mean_torque_pN_nm"], b["mean_torque_pN_nm"]))
        power.append(min(a["power_nW"], b["power_nW"]))
        work.append(max(a["supply_eV"], b["supply_eV"]))
    return dict(
        starts=len(left),
        passing_both=len(scores),
        **counts,
        guaranteed_pN_nm=min(scores) if len(scores) == len(left) else None,
        mean_with_zeros_pN_nm=math.fsum(scores) / len(left),
        min_shared_power_nW=min(power, default=None),
        max_shared_input_eV=max(work, default=None),
    )


def best(raw, metric):
    choices = [(row[metric], row) for row in raw if row[metric] is not None]
    if not choices:
        return None
    # A zero in the diagnostic also means no shared pass.
    value, row = min(
        choices, key=lambda x: (-x[0], x[1]["mass_mDa"], x[1]["order"], x[1]["load_pN_nm"])
    )
    if value <= 0:
        return None
    return dict(
        body=row["body"],
        mass_mDa=row["mass_mDa"],
        load_pN_nm=row["load_pN_nm"],
        starts=row["starts"],
        passing_both=row["passing_both"],
        value_pN_nm=value,
    )


def leaders(rows):
    return dict(
        required=best(rows, "guaranteed_pN_nm"), diagnostic=best(rows, "mean_with_zeros_pN_nm")
    )


def report(spec, plan, records):
    panels = tuple(sorted(spec["panels"], key=spec["panels"].get, reverse=True))
    expected = {(panel, *key) for key in keys(spec) for panel in panels}
    if (
        len(panels) != 2
        or len(expected) != plan["launches"]
        or len(expected) != 2 * sum(1 for _ in keys(spec))
        or len(set(spec["loads_pN_nm"])) != len(spec["loads_pN_nm"])
        or set(spec["drivers"]) != {"speed", "torque"}
    ):
        raise ValueError("Different request grid")
    output = {k: {} for k in panels}
    for r in records:
        key = tuple(r["key"])
        if (
            len(key) != 6
            or type(key[2]) is not int
            or type(key[3]) is not int
            or key not in expected
        ):
            raise ValueError("Repeated or unexpected launch")
        expected.remove(key)
        output[key[0]][key[1:]] = measure(r, spec, plan["drawings"][key[1]]["moment_Da_A2"])
    if expected:
        raise ValueError("Missing launch")
    results = {}
    for service in SERVICES:
        summaries = []
        by_machine = {}
        for order, name in enumerate(spec["bodies"]):
            mass = plan["drawings"][name]["mass_mDa"]
            for i, load in enumerate(spec["loads_pN_nm"]):
                tested = spec["drivers"] if service == "both" else [service]
                indices = list(product(spec["tooth_indices"], tested, spec["conditions"]))
                a, b = (
                    {start: data[name, i, *start] for start in indices} for data in output.values()
                )
                summaries.append(
                    dict(body=name, order=order, mass_mDa=mass, load_pN_nm=load, **paired(a, b))
                )
            by_machine[name] = leaders([r for r in summaries if r["body"] == name])
        winners = {}
        for budget in spec["mass_percent"]:
            ok = [r for r in summaries if budget in plan["drawings"][r["body"]]["budgets"]]
            winners[str(budget)] = leaders(ok)
        results[service] = dict(comparisons=summaries, per_body=by_machine, budgets=winners)
    return results
