"""Score every selected lighter wheel against the same eight signed loads."""

from __future__ import annotations

from . import four_cuts as trial
from . import trim_transfer as base

service = trial.service


def estimates(known, child):
    """Express the ratio forecast at the reference torque used by service_loads."""
    current = child["k_A2"]
    if current is None:
        # A failed estimate must not prevent a force calculation. Keep the
        # parent as a flagged fallback just as in the transfer comparison.
        current = known["k_A2"]
    result = {}
    for pair, a, b in zip(service.PAIRS, known["k_A2"], current, strict=True):
        for sign in service.SIGNS:
            key = service.key(pair, sign)
            resolved = known["angles_mdeg"][key] * (a / b)
            result[key] = dict(deflection_mdeg=resolved * 1000 / trial.TORQUE, extrapolated=True)
    return result


def grade(jobs, drawings, results):
    """A lighter wheel qualifies only by its own test, including its own releases."""
    if set(jobs) != set(drawings) or set(jobs) != set(results):
        raise ValueError("Missing or extra measurements")
    scores = {g: dict.fromkeys(trial.PLAYERS) for g in trial.GROUPS}
    accepted = []
    for name, job in jobs.items():
        group = job["group"]
        target = trial.GROUPS[group][-1]
        if drawings[name]["mass_mDa"] != target or not job["players"]:
            raise ValueError("Different pair mass or empty assignment")
        detail = base.reduced(results[name], target)
        if detail["passed"]:
            accepted.append(name)
        for method in job["players"]:
            if method not in trial.PLAYERS or scores[group][method] is not None:
                raise ValueError("Unknown or repeated policy")
            scores[group][method] = dict(
                wheel=name,
                passed=detail["passed"],
                signs=detail["successes"],
                returns=detail["returned"],
            )
    for group, panel in scores.items():
        if any(v is None for v in panel.values()) and any(v is not None for v in panel.values()):
            raise ValueError("Incomplete decisions on " + group)
    primary = scores["four"]["league"]
    mass = min((drawings[k]["mass_mDa"] for k in accepted), default=None)
    return dict(
        primary=bool(primary and primary["passed"]),
        qualifying=sorted(k for k in accepted if drawings[k]["mass_mDa"] < 122_000_000),
        passes=sorted(accepted),
        minimum_mDa=mass,
        lightest=sorted(k for k in accepted if drawings[k]["mass_mDa"] == mass),
        distinct=len(jobs),
        signed_tests=len(jobs) * 8,
        methods=scores,
    )
