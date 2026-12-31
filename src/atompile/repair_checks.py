"""Re-evaluate the same three-step paths at two shorter timesteps, with no reselection."""

from __future__ import annotations

from . import neighbor_contacts as direct
from . import repair_rounds as score

x = score.x
PHASES = ("5fs", "1.25fs")
if tuple(direct.old.PANELS) != PHASES:
    raise ValueError("Unexpected launch steps")


def predicted(records, names):
    roster(records, names)
    return {p: {w: pair[i].passed for w, pair in records.items()} for i, p in enumerate(PHASES)}


def roster(data, names):
    if not names or names != sorted(set(names)) or sorted(data) != names:
        raise ValueError("Estimates for the wrong set of drawings")
    if any(len(v) != 2 or any(not isinstance(r, x.s.Outcome) for r in v) for v in data.values()):
        raise ValueError("Need both complete launch estimates")


def compare(cases, steps, *, small=False):
    drafts, routes, original = cases
    if (
        type(small) is not bool
        or set(steps) != set(PHASES)
        or any(set(row) != set(original) for row in steps.values())
    ):
        raise ValueError("Changed words or missing resolution")
    a, b = (steps[p] for p in PHASES)
    both = {}
    discordant = 0
    for w in original:
        score.counts(a[w], b[w])
        both[w] = a[w] & b[w]
        discordant += (a[w] ^ b[w]).bit_count()
    result = {}
    for key, masks in dict(steps, both=both).items():
        panel, per_policy = score.panel(drafts, routes, original, masks, direct=small)
        if small:
            panel["details"] = per_policy
        result[key] = panel
    if any(result["both"]["initial"] > result[p]["initial"] for p in PHASES):
        raise ValueError("Incorrect intersection")
    return dict(disagreements=discordant, starts=len(original) * x.s.N, results=result)


def measured(cases, tables, forecast):
    """Compare direct force integration to the same words on the full contact grid."""
    names = sorted(cases[2])
    if sorted(tables) != names:
        raise ValueError("Unregistered direct drawing")
    estimated = predicted(forecast, names)
    actual = direct.panel_masks(tables)
    records = {w: {k: actual[k][w] for k in PHASES} for w in names}
    confusion = direct.estimates(records, forecast)
    return dict(
        predicted=compare(cases, estimated, small=True),
        actual=compare(cases, actual, small=True),
        estimate_errors=confusion,
        performance={
            w: {
                k: direct.old.describe(direct.old.service(tables[w], k))
                for k in direct.motion.MOTORS
            }
            for w in names
        },
    )
