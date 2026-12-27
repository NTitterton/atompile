"""Paired work and reliability comparisons between machines kept after training."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import evaluation as ev
from nanollm.rival import results

from . import permanent as study

REPORT = Path("reports/permanent.json")
PAIRS = (
    ("trained", "original"),
    ("first", "original"),
    ("trained", "first"),
    ("trained", "rule"),
    ("trained_adjusted", "trained"),
    ("original_adjusted", "original"),
    ("rule_adjusted", "rule"),
    ("trained_adjusted", "original_adjusted"),
    ("trained_adjusted", "rule_adjusted"),
    ("trained", "trained_intact"),
    ("trained_adjusted", "trained_adjusted_intact"),
)


def paired_performance(a, b, indices, percentiles):
    """Resample installations (4 launches), never independent starts."""
    shared = results.common(a, b)
    paired = {
        k: results.paired(a["aggregate"][k], b["aggregate"][k], indices, percentiles)
        for k in results.METRICS
    }
    # Account for every unit of the mean credited fraction, including failures.
    # This is linear only for mean credit, not for the half-minimum metric.
    either = a["ok"] & b["ok"]
    x, y = a["credit"], b["credit"]
    parts = dict(
        shared=float(np.where(either, x - y, 0.0).mean()),
        left_only=float(np.where(~b["ok"], x, 0.0).mean()),
        right_only=-float(np.where(~a["ok"], y, 0.0).mean()),
    )
    if not np.isclose(sum(parts.values()), paired["mean_credit"]["delta"], rtol=1e-12, atol=1e-12):
        raise ValueError("Inconsistent work accounting")
    return dict(**paired, common=shared, mean_credit_change=parts)


def panel(records, stamp):
    groups = stamp["experiment"]["groups"]
    if not records or any(len(ids) != 1 for ids in groups.values()):
        raise ValueError("One fixed design per arm required")
    if any(len(row) != len(stamp["experiment"]["builds"]) for row in records):
        raise ValueError("Missing physical measurement")
    scores = {k: results.scores([[row[i]] for row in records]) for k, (i,) in groups.items()}
    cfg = study.settings()["analysis"]
    draws = results.draw(len(records), cfg)
    contrasts = {
        name + "-" + other: paired_performance(
            scores[name], scores[other], draws, cfg["percentiles"]
        )
        for name, other in PAIRS
    }
    return dict(
        inputs=stamp["inputs"],
        plan=fingerprint(stamp["experiment"]),
        distinct_builds=len(stamp["experiment"]["builds"]),
        launches=sum(len(items) for row in records for items in row),
        steps=sum(m["steps"] for row in records for items in row for m in items),
        averages={k: results.summarize(z) for k, z in scores.items()},
        paired=contrasts,
    ), scores


def measure(root, path, sha):
    doc = study.locked(path, sha)
    if doc != study.selection(root):
        raise ValueError("The recorded search does not give the published choices")
    studies = {}
    stability = {}
    for stage in study.PANELS:
        spec = study.panel(stage, doc)
        records, meta = ev.read(study.directory(root, stage), stage, spec)
        studies[stage], scores = panel(records, meta)
        if stage == "test":
            reference = scores
            duties = spec[2]
        if stage in ("refine", "endurance"):
            if spec[2] != duties[: len(spec[2])]:
                raise ValueError("Changed installation or order")
            stability[stage] = results.consistency(reference, scores)
    return dict(
        protocol=study.PIN,
        analysis=digest(Path(__file__)),
        metrics=digest(Path(results.__file__)),
        selection=sha,
        selection_launches=sum(doc[s]["launches"] for s in study.SEARCH),
        test_launches=sum(t["launches"] for t in studies.values()),
        primary=studies["test"]["paired"]["trained-original"]["score"],
        deployments=doc["deployments"],
        panels=studies,
        stability=stability,
    )
