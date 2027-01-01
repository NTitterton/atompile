"""Direct paired outcomes for the cold-weighted and equal-weight searches."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import cold_ring as ring
from . import cut_finals as earlier

f, s = ring.f, ring.s
grade = earlier.grade
PANELS = earlier.old.PANELS
OUT = Path("reports/cold-ring.json")
RAW = OUT.with_name(OUT.name + ".gz")


def guesses(selection, data):
    offers = selection["proposals"]
    if set(offers) != set(f.ARMS) or set(data) != set(offers):
        raise ValueError("Missing finalist")
    result = {}
    for key, w in offers.items():
        if w not in selection["arms"][key]["shortlist"]:
            raise ValueError("Not a refined candidate")
        layers = {}
        for kind, names in (("screen", ("20fs",)), ("refine", PANELS)):
            hits = [row[1:] for row in data[key][kind] if row[0] == w]
            if len(hits) != 1:
                raise ValueError("Missing or repeated launch prediction")
            for name, values in zip(names, hits[0], strict=True):
                layers[name] = s.flags(s.Outcome.unpack(values).passed)
        layers["paired"] = layers[PANELS[0]] & layers[PANELS[1]]
        result[key] = layers
    return result


def from_rest(mask):
    """Count passing directions and list their openings without pooling them."""
    if mask.dtype != bool or mask.shape != (s.N,):
        raise ValueError("Expected the exact launch panel")
    cold = mask.reshape(16, 8)[:, f.COLD]
    return dict(
        count=int(cold.sum()),
        other=int(mask.sum() - cold.sum()),
        forward=np.flatnonzero(cold[:, 0]).tolist(),
        reverse=np.flatnonzero(cold[:, 1]).tolist(),
        both=np.flatnonzero(cold.all(1)).tolist(),
        neither=np.flatnonzero(~cold.any(1)).tolist(),
    )


def grade_panel(offers, previous, uniform, measured, estimates):
    if (
        set(offers) != set(f.ARMS)
        or set(measured) != set(offers.values())
        or set(estimates) != set(offers)
        or set(measured).intersection({f.PREVIOUS, grade.REFERENCE})
    ):
        raise ValueError("Need one fresh direct choice per method")
    prior = grade.matched(previous)
    if (
        int(prior.sum()) != f.THRESHOLD
        or from_rest(prior)["count"] != 23
        or int(grade.matched(uniform).sum()) != 111
    ):
        raise ValueError("Historical pass counts changed")
    results = {}
    diagnostics = {}
    for w, row in measured.items():
        mask = grade.matched(row)
        comp = earlier.comparisons(previous, row)
        paired = comp["both"]
        gain = mask & ~prior
        loss = prior & ~mask
        if (
            paired["passed_candidate"] != int(mask.sum())
            or int(gain.sum()) != len(paired["gained"])
            or int(loss.sum()) != len(paired["lost"])
            or paired["change"] != int(gain.sum() - loss.sum())
        ):
            raise ValueError("Inconsistent gain or loss")
        results[w] = dict(
            previous=comp,
            uniform=earlier.comparisons(uniform, row),
            passed=f"{s.mask(mask):032x}",
            starts=grade.paired_counts(prior, mask),
            cold=from_rest(mask),
            performance={
                motor: earlier.old.describe(earlier.old.service(row, motor))
                for motor in grade.MOTORS
            },
        )
    first, second = (offers[k] for k in f.ARMS)
    for key, w in offers.items():
        predictions = estimates[key]
        if set(predictions) != {"20fs", *PANELS, "paired"} or not np.array_equal(
            predictions["paired"], predictions[PANELS[0]] & predictions[PANELS[1]]
        ):
            raise ValueError("Incomplete predictions")
        mask = grade.matched(measured[w])
        diagnostics[key] = {
            name: grade.pilot.confusion(mask, forecast) for name, forecast in predictions.items()
        }
    if first == second and any(
        not np.array_equal(estimates[f.ARMS[0]][k], estimates[f.ARMS[1]][k])
        for k in ("20fs", *PANELS, "paired")
    ):
        raise ValueError("Conflicting screening predictions on a shared finalist")
    headline = results[first]["previous"]["both"]
    return dict(
        prior=f.PREVIOUS,
        uniform=grade.REFERENCE,
        primary=dict(name=first, **headline),
        improved=headline["passed_candidate"] > f.THRESHOLD,
        previous_cold=from_rest(prior),
        results=results,
        estimates=diagnostics,
        cold_against_equal=earlier.comparisons(measured[second], measured[first]),
    )
