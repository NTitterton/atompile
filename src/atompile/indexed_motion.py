"""Calibrate approximate starts on earlier mixed patterns, keeping both motors separate."""

from __future__ import annotations

import math

import numpy as np

from . import tooth_motion as old

N = old.POSITIONS * 8
SETTINGS = {"coarse": (4, 5, 40), "medium": (2, 2, 20), "fine": (1, 1, 10), "short_step": (1, 1, 5)}
COLUMNS = (
    "status",
    "initial",
    "ratio",
    "throughput",
    "late",
    "phase",
    "gap",
    "support",
    "supply",
    "residual",
    "delivery",
    "torque",
    "work",
    "net",
    "positive",
    "delta",
)
STATUSES = ("unseated", "completed", "outside", "collision")
SIGNALS = {"ratio": 2, "phase": 5, "gap": 6, "support": 7, "supply": 8, "torque": 11}
MOTORS = (*old.DRIVES, "both")


def start(code):
    if type(code) is not int or not 0 <= code < N:
        raise ValueError("Wrong start")
    return code // 8, old.DRIVES[(code // 4) % 2], old.STARTS[code % 4]


def validate(raw):
    if (
        raw.shape != (N, len(COLUMNS))
        or raw.dtype != np.float64
        or not np.isfinite(raw).all()
        or not np.isin(raw[:, 0], range(len(STATUSES))).all()
    ):
        raise ValueError("Unexpected motion estimates")
    done = raw[:, 0] == 1
    x = raw[done]
    if (
        np.any(raw[~done, 2:] != 0)
        or np.any(np.abs(raw[:, 1]) > 0.35)
        or np.any(x[:, [5, 6, 7, 8, 9, 12, 14]] < 0)
        or np.any(x[:, 5] > 0.3500001)
        or np.any(x[:, 6] < 0.62)
        or not np.allclose(x[:, 14] + np.maximum(0, -x[:, 15]), x[:, 8], rtol=1e-12, atol=1e-10)
        or not np.allclose(
            np.abs(x[:, 13] - x[:, 12] - x[:, 15])
            / np.maximum.reduce((np.full(len(x), 1e-8), x[:, 14], x[:, 12], np.abs(x[:, 15]))),
            x[:, 9],
            rtol=1e-10,
            atol=1e-12,
        )
        or not np.allclose(
            x[:, 10],
            np.divide(x[:, 12], x[:, 8], out=np.full(len(x), -1.0), where=x[:, 8] > 1e-10),
            rtol=1e-12,
            atol=1e-12,
        )
    ):
        raise ValueError("Inconsistent approximate launch accounting")


def signals(raw):
    validate(raw)
    free = (np.arange(N) % 8) >= 4
    good = raw[:, 0] == 1
    return dict(
        completed=good,
        ratio=np.abs(raw[:, 2] - 1) <= 0.05,
        throughput=(~free) | ((raw[:, 3] >= 0.8) & (raw[:, 3] <= 1.2)),
        settled=(~free) | ((raw[:, 4] >= 0.9) & (raw[:, 4] <= 1.1)),
        tracking=raw[:, 5] <= 0.3,
        clearance=raw[:, 6] >= 0.68,
        support=raw[:, 7] <= 8.0,
        supply=raw[:, 8] <= 80.0,
        energy=(raw[:, 9] <= 0.005) & (raw[:, 10] >= 0) & (raw[:, 10] <= 1 + 2 * raw[:, 9] + 1e-8),
    )


def admitted(raw):
    good = np.logical_and.reduce(list(signals(raw).values()))
    if np.any(raw[good, 11] <= 0):
        raise ValueError("No forward travel")
    return good


def labels(raw):
    return np.stack([admitted(x) for x in raw])


def truth(plan, spec, rows, words):
    """Require complete old integrations, including rejected starts and both step limits."""
    if len(set(words)) != 9 or sorted(words) != list(words):
        raise ValueError("Expected nine indexed control drawings")
    exact = old.unpack(plan, spec, rows)
    if set(exact) != {*words, "mask963"}:
        raise ValueError("Unmatched launches")
    counts = {panel: [] for panel in old.PANELS}
    scalar = {panel: [] for panel in old.PANELS}
    data = {
        (row["key"][0], row["key"][2], row["key"][1], v["drive"], v["start"]): v["result"]
        for row in rows
        for v in row["records"]
    }
    for panel in old.PANELS:
        for name in words:
            attempts = []
            scores = []
            for i in range(N):
                case = start(i)
                x = exact[name][panel][case]
                raw = data[(panel, name, *case)]
                if x["status"] != "completed":
                    raise ValueError("Need a complete reference")
                attempts.append(x["ok"])
                scores.append(
                    dict(
                        ratio=raw["ratio_fraction"],
                        phase=raw["peak_phase_teeth"],
                        gap=raw["min_r_over_sigma"],
                        support=raw["peak_reaction_nn"],
                        supply=x["supply_eV"],
                        torque=x["mean_torque_pN_nm"],
                        late=raw.get("late_throughput"),
                        throughput=raw.get("throughput"),
                    )
                )
            counts[panel].append(attempts)
            scalar[panel].append(scores)
    return counts, scalar


def confusion(expected, estimated):
    if (
        expected.shape != estimated.shape
        or expected.dtype != bool
        or estimated.dtype != bool
        or expected.size < 1
    ):
        raise ValueError("Mismatched outcomes")
    return dict(
        total=expected.size,
        measured=int(expected.sum()),
        estimated=int(estimated.sum()),
        both=int((expected & estimated).sum()),
        false_pass=int((~expected & estimated).sum()),
        false_reject=int((expected & ~estimated).sum()),
        neither=int((~expected & ~estimated).sum()),
    )


def errors(x, y):
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Unmatched outputs")
    if not x.size:
        return None
    diff = y - x
    absolute = np.abs(diff)
    return dict(
        n=diff.size,
        mean_absolute=float(absolute.mean()),
        maximum=float(absolute.max()),
        bias=float(diff.mean()),
        rms=math.sqrt(float((diff * diff).mean())),
    )


def compare(readings, truth, words):
    if (
        readings.shape != (len(words), N, len(COLUMNS))
        or not words
        or len(words) != len(set(words))
    ):
        raise ValueError("Expected one estimate per start")
    good = labels(readings)
    measured, ref = truth
    control = {k: np.asarray(measured[k]) for k in old.PANELS}
    if any(x.dtype != bool or x.shape != good.shape for x in control.values()):
        raise ValueError("Unexpected control masks")
    both = np.logical_and.reduce(list(control.values()))
    result = {}
    for motor in MOTORS:
        ix = [i for i in range(N) if motor == "both" or start(i)[1] == motor]
        active = readings[:, ix, 0] == 1
        summary = confusion(both[:, ix], good[:, ix])
        direct = {}
        for panel in old.PANELS:
            fields = dict(SIGNALS)
            if motor == "torque":
                fields.update(late=4, throughput=3)
            error = {}
            for field, j in fields.items():
                col = np.array(
                    [[row[i][field] for i in ix] for row in ref[panel]], dtype=np.float64
                )
                if col.shape != active.shape or not np.isfinite(col).all():
                    raise ValueError("Invalid reference outputs")
                error[field] = errors(col[active], readings[:, ix, j][active])
            direct[panel] = dict(**confusion(control[panel][:, ix], good[:, ix]), errors=error)
        individual = {name: confusion(both[i, ix], good[i, ix]) for i, name in enumerate(words)}
        result[motor] = dict(
            **summary, completed=int(active.sum()), by_step=direct, by_gear=individual
        )
    return result


def report(values, truth, words):
    if set(values) != set(SETTINGS):
        raise ValueError("Need all resolutions")
    scores = {k: compare(values[k], truth, words) for k in SETTINGS}
    fine = labels(values["short_step"])
    changes = {k: confusion(fine, labels(values[k])) for k in SETTINGS if k != "short_step"}
    return dict(grids=scores, versus_short_step=changes)
