"""Paired comparisons for the 4:1 extrapolation. Failed or unseated drives earn zero."""

from __future__ import annotations

from collections import Counter

import numpy as np


def draws(plan):
    options = plan["bootstrap"]
    rng = np.random.default_rng(options["seed"])
    block = len(plan["spans_angstrom"]) * len(plan["axials_angstrom"])
    cells = len(plan["loads_pn_nm"]) * len(plan["pitch_times_ps"])
    return (
        rng.integers(block, size=(options["draws"], block * cells))
        + np.arange(cells).repeat(block) * block
    )


def policies(choices, performance):
    """Supply each distribution over actions, including two explicit hindsight bounds."""
    n, k = performance.shape
    index = np.eye(k)
    frequencies = np.bincount(choices["motor"], minlength=k) / n
    fixed = int(performance.mean(0).argmax())
    return dict(
        **{key: index[v] for key, v in choices.items()},
        intact=index[np.zeros(n, dtype=int)],
        fixed=index[np.full(n, k - 1, dtype=int)],
        uniform=np.full_like(performance, 1 / k, dtype=float),
        shuffled=np.tile(frequencies, (n, 1)),
        hindsight_fixed=index[np.full(n, fixed, dtype=int)],
        oracle=index[performance.argmax(1)],
    )


def contrast(advantage, sample):
    shift = advantage[sample].mean(1)
    return dict(
        mean=float(advantage.mean()),
        interval=np.quantile(shift, [0.025, 0.975]).tolist(),
        wins=int((advantage > 1e-12).sum()),
        ties=int((np.abs(advantage) <= 1e-12).sum()),
        losses=int((advantage < -1e-12).sum()),
    )


def compare(plan, lock, motion):
    """Compute differences on paired windows. Fractional pass counts are expectations."""
    rows = sorted(
        motion, key=lambda v: (v["refined"], v["ordinal"], v["candidate"], v["challenge"])
    )
    base = [x for x in rows if not x["refined"]]
    fine = [x for x in rows if x["refined"]]
    selected = [x for x in base if x["ordinal"] % 8 in plan["refine_slots"]]
    for row, expected in zip(base, np.ndindex(64, 16, 4), strict=True):
        if (row["ordinal"], row["candidate"], row["challenge"]) != expected:
            raise ValueError("Missing or repeated measurement")
    for a, b in zip(selected, fine, strict=True):
        if a["dt_ps"] != 2 * b["dt_ps"] or any(
            a[k] != b[k]
            for k in (
                "ordinal",
                "candidate",
                "challenge",
                "load_pn_nm",
                "pitch_ps",
                "codes",
                "driver_start",
                "span_angstrom",
                "axial_angstrom",
                "sigma_multiplier",
                "condition",
            )
        ):
            raise ValueError("Unmatched half-step comparison")

    def matrix(key, items=base):
        return np.array([row[key] for row in items]).reshape(-1, 16, 4)

    credit = matrix("credit")
    passes = matrix("admissible")
    delivery = np.array(
        [row["delivery_fraction"] if row["admissible"] else 0.0 for row in base], dtype=float
    ).reshape(64, 16, 4)
    if not np.isfinite(delivery).all() or not np.isfinite(credit).all() or np.any(credit[~passes]):
        raise ValueError("Incorrect failure accounting")
    indices = [i for i in range(64) if i % 8 in plan["refine_slots"]]
    choices = {key: v["choices"] for key, v in lock["roles"].items()}
    weights = policies(choices, credit.mean(2))
    summary = {}
    scores = {}
    motor = np.arange(64), choices["motor"]
    both = {}
    for key, w in weights.items():
        scores[key] = (w[:, :, None] * credit).sum(1).mean(1)
        hits = (w[:, :, None] * passes).sum(1)
        counts = hits.sum(0)
        refined = (w[indices, :, None] * matrix("admissible", fine)).sum(1)
        same = (w[indices, :, None] * (matrix("admissible", fine) == passes[indices])).sum(1)
        record = dict(
            credit=float(scores[key].mean()),
            expected_passes=float(counts.sum()),
            by_case=dict(zip(plan["cases"], counts.tolist(), strict=True)),
            all_four=float((passes.all(2) * w).sum()),
            delivery_with_failures_zero=float((delivery * w[:, :, None]).sum(1).mean()),
            base_selected=float(hits[indices].sum()),
            refined=float(refined.sum()),
            identical=float(same.sum()),
        )
        if key not in ("uniform", "shuffled"):
            idx = w.argmax(1)
            record["action_counts"] = np.bincount(idx, minlength=16).tolist()
            record["different_from_motor"] = int((idx != choices["motor"]).sum())
            right = np.arange(64), idx
            overlap = passes[motor] & passes[right]
            if key != "motor":
                both[key] = dict(
                    count=int(overlap.sum()),
                    motor=float(delivery[motor][overlap].mean()) if overlap.any() else None,
                    other=float(delivery[right][overlap].mean()) if overlap.any() else None,
                )
        summary[key] = record
    sample = draws(plan)
    contrasts = {
        k: contrast(scores["motor"] - v, sample) for k, v in scores.items() if k != "motor"
    }
    metrics = {}
    for x, name in ((base, "base"), (fine, "refined")):
        metrics[name] = dict(
            trials=len(x),
            steps=sum(z["steps"] for z in x),
            status=dict(sorted(Counter(z["status"] for z in x).items())),
            failures=dict(sorted(Counter(k for z in x for k in z["failures"]).items())),
            passes=sum(z["admissible"] for z in x),
        )
    return dict(
        version=plan["version"],
        observations=lock["observations"],
        total=metrics,
        primary=contrasts["uniform"],
        policies=summary,
        motor_minus=contrasts,
        common_delivery=both,
        step_agreement=int((matrix("admissible", fine) == passes[indices]).sum()),
        windows_with_any_pass=int(passes.any((1, 2)).sum()),
        windows_with_any_all_four=int(passes.all(2).any(1).sum()),
        single_choices=[
            dict(
                candidate=j,
                passes=int(passes[:, j].sum()),
                all_four=int(passes[:, j].all(1).sum()),
                credit=float(credit[:, j].mean()),
            )
            for j in range(16)
        ],
    )
