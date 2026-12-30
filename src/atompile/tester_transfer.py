"""Small load testers whose probabilities are fit exclusively on training games."""

from __future__ import annotations

import numpy as np

from . import load_incentives as game


def keys(values):
    if (
        not isinstance(values, np.ndarray)
        or values.ndim != 1
        or not len(values)
        or values.dtype.kind != "i"
        or values.min() < 0
        or values.max() > 7
    ):
        raise ValueError("Expected one known load index per game")
    return values


def fit(bonuses, known):
    """Use one optimal distribution per incumbent load, back off to the global one."""
    n = len(keys(known))
    if (
        bonuses.shape != (n, 8)
        or bonuses.dtype != np.float64
        or not np.isfinite(bonuses).all()
        or bonuses.min() < 0
    ):
        raise ValueError("Expected eight finite training bonuses per question")
    counts = np.bincount(known, minlength=8)
    global_mean = bonuses.mean(axis=0)
    grouped = np.repeat(global_mean[None], 8, axis=0)
    for i in range(8):
        if counts[i]:
            grouped[i] = bonuses[known == i].mean(0)
    if not np.allclose(counts @ grouped / n, global_mean, atol=1e-8, rtol=1e-12):
        raise ValueError("Different conditional mean")
    return dict(
        rows=n,
        counts=counts.tolist(),
        mean=global_mean.tolist(),
        conditional=grouped.tolist(),
        single=game.response(global_mean[None])[0].tolist(),
        table=game.response(grouped).tolist(),
    )


def choose(row, known):
    """Apply just the public signal. Return log probabilities in the original order."""
    k = keys(known)
    n = row["rows"]
    counts = np.array(row["counts"])
    if (
        type(n) is not int
        or n <= 0
        or counts.shape != (8,)
        or counts.dtype.kind != "i"
        or counts.min() < 0
        or counts.max() > n
        or sum(map(int, counts)) != n
    ):
        raise ValueError("Wrong training counts")
    one = np.array(row["mean"], dtype=np.float64)
    many = np.array(row["conditional"], dtype=np.float64)
    if (
        one.shape != (8,)
        or many.shape != (8, 8)
        or not np.allclose(counts @ many / n, one, atol=1e-8, rtol=1e-12)
        or not np.all(many[counts == 0] == one)
    ):
        raise ValueError("Changed conditional means or missing fallback")
    a, b = game.response(one[None]), game.response(many)
    for raw, actual in ((row["single"], a[0]), (row["table"], b)):
        if np.shape(raw) != actual.shape or not np.allclose(
            raw, actual, atol=1.0e-10, rtol=1.0e-12
        ):
            raise ValueError("Different fixed response")
    return dict(single=np.repeat(a, len(k), axis=0), table=b[k]), int((counts[k] == 0).sum())


def payoffs(data, base, designer, tester, reference):
    """Cross-check the complete bonus vectors against the existing incentive analysis."""
    prior, gain, extra, incumbent = data
    n = len(keys(incumbent))
    if (
        extra.shape != (n, 432, 8)
        or gain.shape != (n, 432)
        or prior.shape != (n, 432)
        or any(
            x.dtype != np.float32 or x.shape != (n, width) or not np.isfinite(x).all()
            for x, width in ((base, 440), (designer, 432), (tester, 8))
        )
    ):
        raise ValueError("Different action panel")
    with np.errstate(over="raise", invalid="raise"):
        p = np.exp(game.logp(prior + (designer - base[:, :432])))
        learned = game.logp((tester - base[:, 432:]).astype(np.float64))
    b = np.einsum("ij,ijk->ik", p, extra)
    fixed = game.response(b.mean(0, keepdims=True))[0]
    if (
        reference["rows"] != n
        or abs((p * gain).sum(1).mean() - reference["expected_gain"]) > 1e-7
        or not np.allclose(
            np.exp(fixed), reference["mixed"]["constant"]["mean_probability"], atol=1.0e-8, rtol=0
        )
        or not np.allclose(
            np.exp(learned).mean(0),
            reference["mixed"]["learned"]["mean_probability"],
            atol=1.0e-8,
            rtol=0,
        )
    ):
        raise ValueError("Different saved designer or tester")
    return b, learned


def objectives(bonuses, logp):
    n = len(bonuses)
    if logp.shape != (n, 8) or logp.dtype != np.float64 or not np.isfinite(logp).all():
        raise ValueError("Expected a log probability per load")
    p = np.exp(logp)
    if not np.allclose(p.sum(axis=1), 1.0, atol=1.0e-12, rtol=0):
        raise ValueError("Unnormalized probabilities")
    best = game.response(bonuses)
    paid = (p * bonuses).sum(1)
    charge = game.TEMPERATURE * (p * (logp + np.log(8))).sum(1)
    cost = paid + charge
    optimum = -game.TEMPERATURE * np.logaddexp.reduce(
        -bonuses / game.TEMPERATURE, axis=1
    ) + game.TEMPERATURE * np.log(8.0)
    distance = game.TEMPERATURE * (p * (logp - best)).sum(1)
    if (
        not np.isfinite(cost).all()
        or np.min(distance) < -1e-8
        or np.max(np.abs(cost - optimum - distance)) > 2e-7
    ):
        raise ValueError("Inconsistent objective")
    return cost, dict(
        excess=float(paid.mean()),
        penalty=float(charge.mean()),
        objective=float(cost.mean()),
        gap=float(distance.mean()),
        frequency=np.bincount(logp.argmax(1), minlength=8).tolist(),
    )


def measure(b, actions, learned, reference, direction):
    if (
        set(actions) != {"single", "table"}
        or direction.shape != (len(b),)
        or direction.dtype.kind != "i"
        or set(direction) != set(range(4))
        or len(set(np.bincount(direction))) != 1
    ):
        raise ValueError("Incomplete comparison")
    summary = {}
    values = {}
    policies = {**actions, "learned": learned, "uniform": np.full_like(learned, -np.log(8.0))}
    for key, logp in policies.items():
        values[key], summary[key] = objectives(b, logp)
        if (
            key in ("learned", "uniform")
            and abs(summary[key]["objective"] - reference["mixed"][key]["objective"]) > 1.0e-7
        ):
            raise ValueError("Different earlier score")
    for key in ("table", "single"):
        diff = values["learned"] - values[key]
        summary[key].update(
            change=float(diff.mean()),
            direction=[float(diff[direction == k].mean()) for k in range(4)],
            omit=[float(diff[direction != k].mean()) for k in range(4)],
            better=int((diff > 0).sum()),
            worse=int((diff < 0).sum()),
            ties=int((diff == 0).sum()),
        )
    return summary
