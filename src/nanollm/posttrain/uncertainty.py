"""Paired sensitivity of a model difference to validation groups and optimizer seeds."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .continuation import MACHINES


def paired(first, second):
    """Keep both models' predictions tied to the same observation and seed."""
    if len(first) != len(second) or not first or not first[0]:
        raise ValueError("Missing matched predictions")
    tasks = []
    groups = []
    ids = set()
    difference = []
    for records in zip(*first, *second, strict=True):
        identity = {(r["task"], r["group"], r["id"], r["answer"]) for r in records}
        if len(identity) != 1:
            raise ValueError("Misaligned observation or label")
        task, group, idx, _ = identity.pop()
        if idx in ids:
            raise ValueError("Repeated observation")
        ids.add(idx)
        tasks.append(task)
        groups.append(group)
        values = np.array(
            [
                (1 + r["utility"]) / 2 if task in MACHINES else float(r["moves"][0] == r["answer"])
                for r in records
            ]
        )
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError("Score outside expected range")
        difference.append(values[: len(first)] - values[len(first) :])
    return np.asarray(tasks), np.asarray(groups), np.stack(difference)


def sensitivity(first, second, mix, *, draws=4096, seed=1361):
    """Vary whole geometries/compositions jointly, maintaining the score's task weights.

    For a machine, the basic unit is one whole geometry with the mean of its
    briefs. For a science task, multiply every question in the same composition
    by one shared exponential weight. The outer task proportions stay fixed.
    """
    tasks, groups, diffs = paired(first, second)
    if set(mix) != set(tasks).intersection(MACHINES) | {"science"} or not np.isclose(
        sum(mix.values()), 1
    ):
        raise ValueError("Missing score component")
    rng = np.random.default_rng(seed)
    chemistry = set(tasks) - set(MACHINES)
    if not chemistry:
        raise ValueError("Science questions are required")
    units, labels = np.unique(groups, return_inverse=True)
    n = len(first)
    tables = []
    nominal = np.zeros(n)
    machine_groups = defaultdict(dict)
    component = {}
    for task in sorted(set(tasks)):
        ids = np.flatnonzero(tasks == task)
        codes, local = np.unique(labels[ids], return_inverse=True)
        count = np.bincount(local)
        means = (
            np.stack([np.bincount(local, weights=v) for v in diffs[ids].T], axis=1) / count[:, None]
        )
        if task in MACHINES:
            weight = mix[task]
            count = np.ones_like(count)
            for g, m in zip(units[codes], means, strict=True):
                machine_groups[g][task] = float(m.mean())
        else:
            weight = mix["science"] / len(chemistry)
        average = (means * count[:, None]).sum(0) / count.sum()
        nominal += weight * average
        component[task] = dict(rows=len(ids), groups=len(codes), difference=float(average.mean()))
        tables.append((task, codes, count, means, weight, average))
    leave = {}
    for group in machine_groups:
        estimate = nominal.copy()
        for task, codes, _count, means, w, base in tables:
            if task not in MACHINES or group not in units[codes]:
                continue
            retained = means[units[codes] != group]
            if len(retained) == 0:
                estimate = None
                break
            estimate += w * (retained.mean(0) - base)
        leave[group] = float(estimate.mean()) if estimate is not None else None
    sampled = []
    for start in range(0, draws, 128):
        length = min(draws - start, 128)
        mass = rng.exponential(size=(length, len(units)))
        trial = np.zeros((length, n))
        for _, codes, count, means, w, _ in tables:
            p = mass[:, codes] * count[None, :]
            trial += w * (p @ means) / p.sum(1, keepdims=True)
        members = rng.integers(0, n, (length, n))
        sampled.append(np.take_along_axis(trial, members, axis=1).mean(1))
    distribution = np.concatenate(sampled)
    return dict(
        estimator="first minus second, paired by seed and question",
        perturbation="independent exponential weights per composition or machine, resampled paired seeds",
        draws=draws,
        seed=seed,
        unique_groups=len(units),
        n_seeds=n,
        difference=float(nominal.mean()),
        paired_seeds=nominal.tolist(),
        percentiles={str(p): float(np.percentile(distribution, p)) for p in (5, 50, 95)},
        fraction_positive=float(np.mean(distribution > 0)),
        tasks=component,
        machine_group_differences=machine_groups,
        without_group=leave,
    )
