"""Independent training targets from repeated measurements of the same mounting."""

from __future__ import annotations

import numpy as np

from . import shim_game as game
from . import shim_results as pairs

SIZES = dict(train=128, resolution=128, half=128, quarter=128, long=64, deep=64)
SHORT = ("resolution", "half", "quarter")
EXTENDED = (*SHORT, "long", "deep")
CONTRASTS = (
    ("resolution", "quarter"),
    ("train", "quarter"),
    ("resolution", "half"),
    ("half", "quarter"),
    ("long", "deep"),
    ("resolution", "long"),
    ("quarter", "deep"),
)


def organize(records):
    """Require complete, consecutive training IDs and equal physical inputs between repeats."""
    panels = {key: {} for key in SIZES}
    for item in records:
        stage = item["stage"]
        if stage not in panels:
            raise ValueError("Expected training installations only")
        index = 4 + len(panels[stage])
        if index >= 4 + SIZES[stage] or item["id"] != f"{stage}.{index:04d}":
            raise ValueError("Unexpected site order")
        pairs.check_game(item)
        panels[stage][index] = item
    if {k: len(v) for k, v in panels.items()} != SIZES:
        raise ValueError("Missing paired sites")
    seen = set()
    for i, base in panels["train"].items():
        site = tuple(base["installation"][k] for k in game.AXES)
        if site in seen:
            raise ValueError("A training site occurs twice")
        seen.add(site)
        if any(
            i in m and pairs.association(m[i]) != pairs.association(base) for m in panels.values()
        ):
            raise ValueError("Unpaired conditions or mounting")
    return panels


def target(group):
    """Keep the complete disagreement mask. Never train on -1 as a failure."""
    if not group or any(pairs.association(r) != pairs.association(group[0]) for r in group):
        raise ValueError("Expected one common installation")
    scores = np.stack([game.matrix(row).mean(1) for row in group])
    passed = np.array([row["passed"] for row in group], dtype=np.int8)
    lower = passed.min(0)
    shared = (scores == scores.max(1, keepdims=True)).all(0)
    return dict(
        agreement=np.where(lower == passed.max(0), lower, -1).tolist(),
        minimum=scores.min(0).tolist(),
        maximum=scores.max(0).tolist(),
        winners=[letter for letter, take in zip(game.CODES, shared, strict=True) if take],
    )


def labels(panels):
    """Exactly one row per site, matching the IDs and order in Shims training."""
    for i, base in panels["train"].items():
        yield dict(
            id=base["id"],
            **{k: base[k] for k in ("installation", "machines", "candidate", "prompt")},
            short=target([panels[k][i] for k in SHORT]),
            extended=target([panels[k][i] for k in EXTENDED]) if i in panels["deep"] else None,
        )


def interval(values, samples):
    arr = np.asarray(values, float)
    if arr.shape != (samples.shape[1],) or not np.isfinite(arr).all():
        raise ValueError("Resample one finite number per installation")
    a, b = np.percentile(arr[samples].mean(1), [5, 95])
    return dict(mean=float(arr.mean()), low=float(a), high=float(b))


def changes(a, b, physical, samples):
    diff = b.astype(int) - a.astype(int)
    return dict(
        total=int(a.size),
        lost=int((diff < 0).sum()),
        gained=int((diff > 0).sum()),
        before=int(a.sum()),
        after=int(b.sum()),
        distinct=int(a[physical].size),
        distinct_changed=int(np.count_nonzero(diff[physical])),
        fraction=interval(np.abs(diff).reshape(len(diff), -1).mean(1), samples),
    )


def compare(before, after, *, seed=2731510, draws=8192):
    if not before or len(before) != len(after):
        raise ValueError("Need equal, nonempty samples")
    if any(
        pairs.association(x) != pairs.association(y) for x, y in zip(before, after, strict=True)
    ):
        raise ValueError("Unpaired repeat")
    n = len(before)
    samples = np.random.default_rng(seed).integers(0, n, (draws, n))
    earlier, later = (
        np.stack([game.matrix(row).mean(1) for row in group]) for group in (before, after)
    )
    a, b = (np.asarray([row["passed"] for row in group]) for group in (before, after))
    physical = np.array(
        [
            [row["candidate"].index(x) == j for j, x in enumerate(row["candidate"])]
            for row in before
        ],
        bool,
    )
    left = earlier == earlier.max(1, keepdims=True)
    right = later == later.max(1, keepdims=True)
    kept = (left & right).sum(1)
    selected = (left * later).sum(1) / left.sum(1)
    optimal = later.max(1)
    return dict(
        sites=n,
        speed=changes(a[:, :, :4], b[:, :, :4], physical, samples),
        torque=changes(a[:, :, 4:], b[:, :, 4:], physical, samples),
        complete=changes(a.all(2), b.all(2), physical, samples),
        different=int((left != right).any(1).sum()),
        no_overlap=int((kept == 0).sum()),
        best_retained=interval(kept / left.sum(1), samples),
        selected=float(selected.mean()),
        optimum=float(optimal.mean()),
        loss=interval(optimal - selected, samples),
    )


def aggregate(panels):
    matches = {}
    for first, second in CONTRASTS:
        common = sorted(panels[first].keys() & panels[second].keys())
        matches[f"{first}-{second}"] = compare(
            [panels[first][i] for i in common], [panels[second][i] for i in common]
        )
    by_stage = {}
    for key, rows in panels.items():
        scores = np.array([r["score"] for r in rows.values()])
        samples = np.random.default_rng(2731510).integers(0, len(rows), (8192, len(rows)))
        by_stage[key] = dict(
            sites=len(rows),
            by_letter=dict(zip(game.CODES, scores.mean(0).tolist(), strict=True)),
            adjusted={
                pair: interval(scores[:, j + 3] - scores[:, j], samples)
                for j, pair in enumerate(("D-A", "E-B", "F-C"))
            },
        )
    items = list(labels(panels))
    stability = {}
    for horizon in ("short", "extended"):
        group = [r[horizon] for r in items if r[horizon] is not None]
        a = np.asarray([entry["agreement"] for entry in group])
        low = np.asarray([entry["minimum"] for entry in group])
        stability[horizon] = dict(
            sites=len(group),
            entries=int(a.size),
            passes=int((a == 1).sum()),
            failures=int((a == 0).sum()),
            mixed=int((a == -1).sum()),
            speed_mixed=int((a[:, :, :4] == -1).sum()),
            torque_mixed=int((a[:, :, 4:] == -1).sum()),
            shared_winner=sum(bool(entry["winners"]) for entry in group),
            any_complete=int((low == 1).any(1).sum()),
            always_complete=int((low == 1).sum()),
            best_worst_score=float(low.max(1).mean()),
        )
    return dict(
        primary=matches["resolution-quarter"]["loss"],
        paired=matches,
        panels=by_stage,
        stability=stability,
    )
