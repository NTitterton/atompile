"""Compare two prepared rims without changing the untreated trials."""

from __future__ import annotations

from . import opposed_loads as op

PAIR = ("spring-ring", "updated-240318")
PULSE = "04.-1000"
TOLERANCE = 0.01  # mdeg, only for a comparison of stiffness


def center(item, limits):
    """Reference the released pose to itself. Keep its forces and solver report."""
    cert = op.arc.recovery.decision(item, limits)
    if cert["status"] != "resolved":
        raise ValueError("Need an intact equilibrium after preparation")
    return dict(item["record"], shift=0.0, max_departure_A=0.0)


def prepare(prior, limits):
    if set(prior) != set(op.BODIES):
        raise ValueError("Incomplete initial trials")
    return {name: center(prior[name]["loads"][PULSE]["release"], limits) for name in PAIR}


def compare(groups):
    """Rank the largest signed deflection only after checking every return."""
    if set(groups) != set(PAIR):
        raise ValueError("Different matched pair")
    if any(v["valid"] != v["tests"] or v["returns"] != v["tests"] for v in groups.values()):
        return dict(stiffer=None, gap_mdeg=None)
    a, b = (groups[name]["worst_mdeg"] for name in PAIR)
    if min(a, b) <= 0 or any(g["minimum_mdeg"] <= 0 for g in groups.values()):
        return dict(stiffer=None, gap_mdeg=None)
    gap = b - a
    winner = PAIR[0] if gap > TOLERANCE else PAIR[1] if gap < -TOLERANCE else "tie"
    return dict(stiffer=winner, gap_mdeg=gap)


def score(plan, prior, entries):
    limits = plan["limits"]
    zeros = prepare(prior, limits)
    if set(entries) != set(PAIR):
        raise ValueError("Missing prepared gear")
    for name, zero in zeros.items():
        row = entries[name]
        if (
            row["name"] != name
            or row["source"] != PULSE
            or row["zero"]["record"] != zero
            or op.arc.point(row["zero"], 0, limits) != "resolved"
        ):
            raise ValueError("Changed prepared state")
    result = op.score({k: plan["roster"][k] for k in PAIR}, entries, plan["fields"], limits)
    gears = result["gears"]
    comparisons = {"opposed": compare({k: gears[k]["main"] for k in PAIR})}
    for pair in op.GROUPS:
        comparisons[pair] = compare({k: gears[k]["layouts"][pair] for k in PAIR})
    sign = (comparisons["opposed"]["stiffer"], comparisons["spread"]["stiffer"])
    expected = None if None in sign else sign == PAIR
    # Same preparation applied to a known stable rim. Test for numerical drift.
    key = PAIR[0]
    before = op.evaluate(prior[key], plan["fields"], limits)
    changes = {}
    for pair in op.GROUPS:
        for first, last in zip(
            before["layouts"][pair]["directions"],
            gears[key]["layouts"][pair]["directions"],
            strict=True,
        ):
            if first["load"] != last["load"]:
                raise ValueError("Different direction")
            tag = f"{pair}.{first['load']}"
            changes[tag] = (
                last["along_mdeg"] - first["along_mdeg"]
                if first["valid"] and last["valid"]
                else None
            )
    return dict(
        **result,
        prepared={k: v["state_sha256"] for k, v in zeros.items()},
        comparisons=comparisons,
        predicted_reversal=expected,
        control_change_mdeg=changes,
    )
