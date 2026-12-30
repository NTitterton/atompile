"""Measure all one-trial training challenges using the signed AtomPile panels."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import combination_tables as h
from atompile import pair_trial as g
from atompile.fetch import digest

from . import combination_controls as b

RULES = Path("configs/pair-trial.json")
PIN = "dd8b6f996def99b64cf51b44b6b34edba868869a0291a46ccafa3f3c687383a3"
TRAIN = Path("reports/pair-trial-training.json")
K, N = g.KNOWN, g.ACTIONS
SHAPE = (1024, N, 8)
SIZE = 1024 * N * 8 * 8


@lru_cache(maxsize=1)
def settings():
    spec = b.sweep.verify_file(RULES, PIN)
    if (
        spec["study"] != b.PIN
        or spec["ledger"] != digest(b.PLAN)
        or spec["feedback"] != digest(b.REPORT)
        or spec["observations"] != digest(b.OBS)
        or tuple(spec["controls"]) != g.BASELINES
        or spec["prior_temperature"] != g.TEMP
        or spec["prior_floor"] != g.FLOOR
        or spec["payoff_scale"] != g.SCALE
    ):
        raise ValueError("Different extra trial protocol")
    return spec


def source():
    return {**b.source(), **b.a.modules(g, h, b), __name__: digest(Path(__file__))}


def stamp(data):
    return hashlib.sha256(np.ascontiguousarray(data, dtype="<i8").tobytes()).hexdigest()


def feedback(part):
    key = {"train": "feedback", "test": "observations"}[part]
    return b.observations(part, settings()[key])


def measurements(db, part, reverse):
    probes = feedback(part)
    if [p.pack() for p in probes] != [p.pack() for p in h.questions(db, part)]:
        raise ValueError("Different single measurements")
    blocked = h.w.exclusions(db)
    if blocked != b.t.excluded():
        raise ValueError("Different balance exclusions")
    n, width = h.SITES[part], h.bands(part)
    step = -1 if reverse else 1
    for i in range(n)[::step]:
        panels = list(h.phases(db, i, part))[::step]
        windows = sum(h.c.windows(t.sums()) for t in panels)
        draft = probes[i * width].draft
        seq = g.catalog(draft)
        readings = sum(g.direct(t, seq[::step])[:, ::step] for t in panels)
        for j in range(width)[::step]:
            ix = i * width + j
            p = probes[ix]
            if p.draft != draft or p.phases != len(panels):
                raise ValueError("Different layout or angular grids")
            yield ix, p, g.score_band(p, blocked, windows, readings, j)
        if i % 8 == 0:
            print("verified", part, i, flush=True)


def library(actual, probes, blocked):
    deltas = np.empty_like(actual)
    for i, p in enumerate(probes):
        deltas[i] = actual[i] - g.guess(p, blocked)[0][K:]
    return b.TRAIN, [p.draft for p in probes], deltas


def arrays(actual, probes, blocked):
    """Convert measurements in physical order to prompt rank order."""
    measured, peaks, best, incumbent = (
        np.empty(shape, dtype=np.int64) for shape in (SHAPE, SHAPE[:2], SHAPE[:1], SHAPE[:1])
    )
    for i, p in enumerate(probes):
        pred = g.guess(p, blocked)[0]
        _, pos = g.order(p)
        measured[i] = actual[i, pos]
        peaks[i] = pred[K + pos].max(1)
        incumbent[i] = pred[:K].max(1).min()
        best[i] = g.choose(measured[i], g.catalog(p.draft)[K + pos])
    return measured, peaks, best, incumbent


def describe(actual, probes, blocked):
    measured, peaks, best, incumbent = arrays(actual, probes, blocked)
    ref = library(actual, probes, blocked)
    ix = np.arange(len(actual))
    controls = {k: [] for k in g.BASELINES}
    base = []
    for request, p in zip(b.TRAIN, probes, strict=True):
        s, actions = g.controls(request, p, blocked, ref)
        base.append(s)
        for k, j in actions.items():
            controls[k].append(j)
    controls["oracle"] = best
    worst = measured.max(2)
    record = {}
    for k, actions in controls.items():
        trial = worst[ix, actions]
        record[k] = dict(
            choices=stamp(actions),
            taken=int((trial < incumbent).sum()),
            worse=int((trial > incumbent).sum()),
            trial=float(trial.mean() / g.c.DENOM),
            peak=float(np.minimum(incumbent, trial).mean() / g.c.DENOM),
            gain=float(np.maximum(incumbent - trial, 0).mean() / g.c.DENOM),
        )
    return dict(
        training=stamp(actual),
        predicted=stamp(peaks),
        measurements=stamp(measured),
        targets=stamp(best),
        incumbent=stamp(incumbent),
        known=dict(
            peak=float(incumbent.mean() / g.c.DENOM), pairs=int((np.array(base) >= 49).sum())
        ),
        controls=record,
        interactions=int((ref[2] != 0).any(2).sum()),
    )


def labels(root, path, verify):
    """Store only training trial costs. Test outcomes never enter this file."""
    if path.is_symlink() or path.exists() != verify:
        raise ValueError("Unexpected trial file")
    db = h.evidence(root, sha256=settings()["dataset"])
    actual = np.empty(SHAPE, dtype="<i8")
    counts = np.zeros((3, 2), dtype=np.int64)
    seen = set()
    for i, _, (cost, illegal, missed, clipped) in measurements(db, "train", verify):
        if i in seen:
            raise ValueError("Duplicate training request")
        seen.add(i)
        actual[i] = cost[K:]
        for j, values in enumerate([illegal, missed, clipped]):
            counts[j] += [values[:K].sum(), values[K:].sum()]
    if seen != set(range(len(actual))):
        raise ValueError("Missing training requests")
    summary = describe(actual, feedback("train"), b.t.excluded())
    if not verify:
        with path.open("xb") as out:
            out.write(actual.tobytes())
    if path.stat().st_size != SIZE or digest(path) != summary["training"]:
        raise ValueError("Different trial file")
    return dict(
        protocol=PIN,
        dataset=settings()["dataset"],
        source=source(),
        **summary,
        requests=len(actual),
        drawings=len(actual) * (K + N),
        readings=len(actual) * (K + N) * 8 * g.c.ANGLES,
        groups=["known", "trial"],
        invalid=counts[0].tolist(),
        missed=counts[1].tolist(),
        clipped=counts[2].tolist(),
    )


def training(path, pin):
    report = b.sweep.verify_file(TRAIN, pin)
    if (
        report["protocol"] != PIN
        or report["dataset"] != settings()["dataset"]
        or report["source"] != source()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != SIZE
        or digest(path) != report["training"]
    ):
        raise ValueError("Changed training inputs")
    actual = np.fromfile(path, dtype="<i8").reshape(SHAPE)
    if stamp(actual) != report["training"]:
        raise ValueError("Changed training table")
    return actual
