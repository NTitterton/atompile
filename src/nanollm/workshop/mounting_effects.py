"""How much of the measured change in performance came from each setting?"""

from __future__ import annotations

from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.rival import evaluation as ev
from nanollm.rival import league, package, results

from . import fixed_gears, permanent, permanent_results
from . import mounting_changes as study

REPORT = Path("reports/mounting-changes.json")


def weights(n, cfg):
    take = results.draw(n, cfg)
    return (
        np.bincount((take + n * np.arange(len(take))[:, None]).ravel(), minlength=take.size)
        .reshape(take.shape)
        .astype(float)
    )


def estimate(observed, draws, percentiles):
    valid = np.isfinite(draws)
    if not np.isfinite(observed) or not valid.any():
        raise ValueError("No finite estimate")
    return dict(
        mean=float(observed),
        interval=np.percentile(draws[valid], percentiles).tolist(),
        resamples=int(valid.sum()),
    )


def enabling(key, axis):
    if key[axis] != "0":
        raise ValueError("The change must begin at the original value")
    return key[:axis] + "1" + key[axis + 1 :]


def effects(values, boot, percentiles):
    """Rows are installations. Telescope every path first, and bootstrap rows together."""
    n = boot.shape[1]
    if set(values) != set(study.LABELS) or any(
        m.shape != (n,) or not np.isfinite(m).all() for m in values.values()
    ):
        raise ValueError("One outcome per build and installation required")
    changes = {}
    for i in range(3):
        for key in study.LABELS:
            if key[i] == "0":
                after = enabling(key, i)
                changes[key + "-" + after] = values[after] - values[key]
    allocated = np.zeros((3, n))
    for order in permutations(range(3)):
        key = "000"
        for i in order:
            after = enabling(key, i)
            allocated[i] += changes[key + "-" + after]
            key = after
    allocated /= 6
    total = values["111"] - values["000"]
    if not np.allclose(allocated.sum(0), total, rtol=0, atol=2e-14):
        raise ValueError("The three effects did not sum to the endpoint change")

    def difference(v):
        return estimate(v.mean(), boot @ v / n, percentiles)

    edges = {k: difference(v) for k, v in changes.items()}
    allocation = {}
    for i, label in enumerate(study.FIELDS):
        part = {k: v for k, v in edges.items() if k[i] != k[i + 4]}
        means = [v["mean"] for v in part.values()]
        allocation[label] = dict(
            **difference(allocated[i]), range=[min(means), max(means)], changes=part
        )
    return dict(total=difference(total), settings=allocation)


def shared_energy(all_scores, boot, percentiles):
    """Keep one common subset over all eight builds, even in each bootstrap draw."""
    common = np.logical_and.reduce([score["ok"] for score in all_scores.values()])
    if common.shape != (boot.shape[1], 1, 4):
        raise ValueError("Expected four starts for each installation")
    n = int(common.sum())
    energy = {}
    for key, score in all_scores.items():
        if not n:
            energy[key] = None
            continue
        work, supply = (
            np.where(common, score[name], 0.0).sum(axis=(1, 2)) for name in ("useful", "cost")
        )
        fraction = work.sum() / supply.sum()
        cost = boot @ supply
        ok = cost > 0.0
        ratio = estimate(fraction, (boot @ work)[ok] / cost[ok], percentiles)
        energy[key] = dict(work_ev=float(work.sum()), supply_ev=float(supply.sum()), fraction=ratio)
    return dict(
        launches=n,
        installations=int(common.any(2).sum()),
        by_start=common.sum((0, 1)).tolist(),
        totals=energy,
    )


def paired_rows(original, new, base, extra):
    # Never use candidate indices from one experiment in the other.
    old = {
        label: base[0]["groups"][role] for label, role in (("000", "original"), ("111", "trained"))
    }
    indices = extra[0]["groups"]
    sources = {
        **{k: (original, i) for k, (i,) in old.items()},
        **{k: (new, i) for k, (i,) in indices.items()},
    }
    if set(sources) != set(study.LABELS) or len(original) != len(new) or base[2] != extra[2]:
        raise ValueError("The eight treatments must refer to exactly the same installations")
    return {k: results.scores([[line[i]] for line in rows]) for k, (rows, i) in sources.items()}


def measure(root, folder, sha):
    fixed = Snapshot(folder, sha256=sha)
    if fixed.sha256 != package.read(fixed_gears.RECEIPT)["sha256"]:
        raise ValueError("Use the original Fixed Gears release")
    spec = study.settings()
    choices, base, extra = study.specifications()
    primary = package.read(permanent_results.REPORT)
    with TemporaryDirectory() as temp:
        parent = Path(temp)
        fixed_gears.recover(fixed, "test", parent)
        where = parent / "panels"
        original, first = ev.read(where, "test", base)
        host = league.restore(ev.record_path(where / "test", 0))["run"]
        study.check_host(where / "test", host)
    if first["inputs"] != primary["panels"]["test"]["inputs"]:
        raise ValueError("Different original measurements")
    where = root / "panels"
    new, stamp = ev.read(where, "test", extra)
    study.check_host(where / "test", host)
    scores = paired_rows(original, new, base, extra)
    cfg = permanent.settings()["analysis"]
    n = len(new)
    boot = weights(n, cfg)
    per = cfg["percentiles"]
    summary = {k: results.summarize(z) for k, z in scores.items()}
    for key, label in (("000", "original"), ("111", "trained")):
        compare_lock(primary["panels"]["test"]["averages"][label], summary[key])
    attribution = {
        metric: effects({k: z["aggregate"][metric][:, 0] for k, z in scores.items()}, boot, per)
        for metric in results.METRICS
    }
    total = attribution["score"]["total"]
    compare_lock(
        [primary["primary"]["delta"], primary["primary"]["interval"]],
        [total["mean"], total["interval"]],
    )
    return dict(
        protocol=study.PIN,
        code=digest(Path(__file__)),
        metrics=digest(Path(results.__file__)),
        selection=spec["selection"],
        fixed_gears=sha,
        reference=first["inputs"],
        measurements=stamp["inputs"],
        experiment=fingerprint(extra[0]),
        installations=n,
        reused=8 * n,
        additional=24 * n,
        steps=sum(r["steps"] for row in new for group in row for r in group),
        builds={k: b.program for k, b in choices.items()},
        summary=summary,
        attribution=attribution,
        common=shared_energy(scores, boot, per),
    )
