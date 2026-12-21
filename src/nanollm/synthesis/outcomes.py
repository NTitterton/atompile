"""Analyze paired mechanical trials, keeping failed runs and same-mount controls."""

from __future__ import annotations

from collections import Counter

import numpy as np

from atompile.tasks import seed


def work(records):
    """Aggregate energy over trustworthy measurements, separately score failed attempts."""
    if not records:
        raise ValueError("No physical trials")
    measured = [r for r in records if r["accurate"]]
    terms = np.asarray(
        [
            [r["load_work_ev"], r["positive_work_ev"], max(0.0, -r["delta_energy_ev"])]
            for r in measured
        ],
        dtype=np.float64,
    ).reshape(-1, 3)
    supply = terms[:, 1] + terms[:, 2]
    delivery = np.array([r["delivery_fraction"] for r in measured], dtype=np.float64)
    if (
        not np.isfinite(terms).all()
        or not np.all(supply > 0)
        or not np.allclose(delivery, terms[:, 0] / supply, rtol=1e-8, atol=1e-9)
        or any(r["admissible"] and not r["accurate"] for r in records)
        or any(r["status"] != "completed" for r in measured)
    ):
        raise ValueError("Inconsistent energy accounting")
    useful, positive, released = terms.sum(axis=0)
    return dict(
        attempts=len(records),
        states=dict(Counter(r["status"] for r in records)),
        passed=sum(r["admissible"] for r in records),
        balanced=len(measured),
        load_work_ev=float(useful),
        positive_work_ev=float(positive),
        drawdown_ev=float(released),
        aggregate_delivery=float(useful / (positive + released)) if measured else None,
        mean_delivery=float(delivery.mean()) if measured else None,
        unconditional_delivery=sum(
            r["delivery_fraction"] if r["admissible"] else 0.0 for r in records
        )
        / len(records),
    )


def resample(strata, *, draws=4096, label="assemblies"):
    """A row is an independent request, with all its scenarios and policies kept together."""
    groups = np.asarray(strata)
    if not len(groups) or draws < 2 or groups.ndim != 1:
        raise ValueError("Missing resampling groups")
    rng = np.random.default_rng(seed("matched/" + label))
    chunks = []
    for key in sorted(set(groups)):
        positions = np.flatnonzero(groups == key)
        chunks.append(rng.choice(positions, size=(draws, len(positions)), replace=True))
    return np.concatenate(chunks, axis=1)


def paired(a, b, draws):
    """Positive differences favor the first option for higher-is-better metrics."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (
        x.shape != y.shape
        or x.ndim != 1
        or draws.shape[1] != len(x)
        or not (np.isfinite(x).all() and np.isfinite(y).all())
    ):
        raise ValueError("Unmatched observations")
    diff = x - y
    lo, hi = np.quantile(diff[draws].mean(1), (0.05, 0.95))
    return dict(
        n=len(x),
        left=float(x.mean()),
        right=float(y.mean()),
        difference=float(diff.mean()),
        p05=float(lo),
        p95=float(hi),
        wins=int((diff > 0).sum()),
        ties=int((diff == 0).sum()),
        losses=int((diff < 0).sum()),
    )
