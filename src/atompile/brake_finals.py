"""Grade direct motion separately for the learned entry and the engineering shortlist."""

from __future__ import annotations

from itertools import product
from pathlib import Path

from . import brake_transfer as t

d = t.d
score = t.score
loads = d.loads
OUT = Path("reports/brake-finals.json")
TAPE = d.archive(OUT)
LIMIT = 20_000_000


def roster(report):
    picks = report["nominations"]
    if (
        set(picks) != {"learned", "search"}
        or not 0 <= len(t.edits(picks["learned"])) <= 2
        or len(t.edits(picks["search"])) != 2
        or picks["search"] != report["order"][0]
        or len(set(report["order"])) != t.KEEP
        or len(report["order"]) != t.KEEP
    ):
        raise ValueError("Expected the two filed entries")
    names = sorted(set(picks.values()) - {d.REFERENCE})
    if names != report["integrate"] or not 1 <= len(names) <= 2:
        raise ValueError("Integrate each distinct new pair once")
    return names


def keys(names):
    if (
        not 1 <= len(names) <= 2
        or sorted(set(names)) != names
        or any(not 1 <= len(t.edits(w)) <= 2 for w in names)
    ):
        raise ValueError("Wrong direct submissions")
    return [
        (step, j, w, i) for j, w, i, step in product(range(16), names, loads.STEPS, loads.PANELS)
    ]


def join(drawings, rows, spec):
    names = sorted(drawings)
    bands = {w: [{p: {} for p in loads.PANELS} for _ in loads.STEPS] for w in names}
    for w, v in drawings.items():
        if v["name"] != w or v["mass_mDa"] != loads.MASS or not v["moment_Da_A2"] > 0:
            raise ValueError("Changed mass, moment or drawing name")
    for key, row in zip(keys(names), rows, strict=True):
        if row["key"] != list(key):
            raise ValueError("Missing, repeated or reordered start group")
        step, _, w, i = key
        opening = loads.decode(row, drawings[w]["moment_Da_A2"], spec)
        bands[w][i][step].update(opening)
    for band in bands.values():
        loads.robust(band)
    return bands


def outcomes(band):
    rows = [score.direct(band, p) for p in loads.PANELS]
    both = score.dual(*rows)
    if loads.mask(loads.robust(band)) != both["mask"]:
        raise ValueError("Robust masks disagree")
    return dict(
        **both,
        steps={
            p: dict(**r.summary(), mask=f"{r.robust:032x}")
            for p, r in zip(loads.PANELS, rows, strict=True)
        },
        labels=loads.rates(band),
    )


def success(comparison, changes):
    """Require better coverage and matched delivery at both resolutions."""
    if set(changes) != set(loads.PANELS) or set(comparison["matched_work"]) != set(loads.PANELS):
        raise ValueError("Incomplete contact comparison")
    gains = {
        p: record["change"]["uniform_fraction"] if record["change"] is not None else None
        for p, record in comparison["matched_work"].items()
    }
    coverage = comparison["change"] > 0 and all(v > 0 for v in changes.values())
    ratio = all(v is not None and v > 0 for v in gains.values())
    return dict(
        coverage=coverage,
        delivery=ratio,
        both=coverage and ratio,
        intersection_change=comparison["change"],
        step_changes=changes,
        uniform_change=gains,
    )


def single_step(control, candidate, common, panel):
    """These successes need only work at this integration step."""
    if panel not in loads.PANELS:
        raise ValueError("Choose a single step limit")
    a = loads.energy(control, common, panel, loads.STEPS)
    b = loads.energy(candidate, common, panel, loads.STEPS)
    delta = None if a is None else {k: b[k] - v for k, v in a.items() if k != "samples"}
    return dict(reference=a, candidate=b, change=delta)


def assess(entry, control, candidate, ref, observed, prediction):
    result = loads.compare(control, candidate)
    common = set(loads.robust(control)) & loads.robust(candidate)
    by_step = {}
    changes = {}
    for panel in loads.PANELS:
        first = ref["steps"][panel]
        other = observed["steps"][panel]
        steps = int(first["mask"], 16) & int(other["mask"], 16)
        changes[panel] = other["robust"] - first["robust"]
        net = observed["robust"] - ref["robust"]
        groups = {k for i, k in enumerate(loads.CODE) if steps >> i & 1}
        if net != result["change"] or not common <= groups:
            raise ValueError("Unpaired starts")
        by_step[panel] = dict(
            shared=len(groups),
            change=changes[panel],
            gained=(int(other["mask"], 16) & ~int(first["mask"], 16)).bit_count(),
            lost=(int(first["mask"], 16) & ~int(other["mask"], 16)).bit_count(),
            matched_work=single_step(control, candidate, groups, panel),
        )
    estimate = int(prediction["mask"], 16)
    actual = int(observed["mask"], 16)
    return dict(
        word=entry,
        changes=t.edits(entry),
        joint=success(result, changes),
        versus_control=result,
        step_comparisons=by_step,
        coarse=prediction["coarse"],
        fine=estimate.bit_count(),
        direct=actual.bit_count(),
        agreement=dict(
            shared=(actual & estimate).bit_count(),
            extra=(estimate & ~actual).bit_count(),
            missed=(actual & ~estimate).bit_count(),
        ),
    )


def grade(reference, bands, fine):
    names = roster(fine)
    if set(bands) != set(names):
        raise ValueError("Incomplete finalists")
    wheels = {d.REFERENCE: reference, **bands}
    results = {w: outcomes(band) for w, band in wheels.items()}
    original = results[d.REFERENCE]
    if original["robust"] != 81 or original["labels"]["nominal"] != 111:
        raise ValueError("Different repeating-wheel reference")
    details = {
        method: assess(w, reference, wheels[w], original, results[w], fine["tables"][w])
        for method, w in fine["nominations"].items()
    }
    return dict(
        evaluation=details,
        profiles=results,
        reference=d.REFERENCE,
        joint={method: q["joint"]["both"] for method, q in details.items()},
    )
