"""Fit cyclic triples to the number of starts that move under each tooth pattern."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import cut_candidates as cuts
from . import inspection_choices as inspection
from .fetch import digest

s, g = cuts.s, cuts.game
PIN = "bf3bb21f90d1e03d733ace930785dcccb7ac9650e1f2fbf6c3fbbc553fa7f5e1"
CONFIG = Path("configs/cold-ring.json")
FIT = Path("reports/ring-fit.json")
SCALE = 1_000_000
SHRINK = 32
PASSES = 4
OTHER = slice(None, 6)
COLD = slice(6, 8)
PARTS = ("other", "cold")
ARMS = ("cold", "equal")
TRAIN = 2560 * 49
TOTAL = 4608 * 49
PREVIOUS = "3322010133222233"
WEIGHTS = dict(cold=[5, 6, 8, 16], equal=[4])
THRESHOLD = 119


def settings():
    if CONFIG.is_symlink() or digest(CONFIG) != PIN:
        raise ValueError("Changed cold launch study")
    cfg = json.loads(CONFIG.read_bytes())
    fit = cfg["model"]
    if (
        cfg["version"] != "cold-ring-1"
        or tuple(cfg["arms"]) != ARMS
        or cfg["primary"] != ARMS[0]
        or cfg["prior"] != PREVIOUS
        or cfg["threshold"] != THRESHOLD
        or cfg["mass_mDa"] != 115570736
        or cfg["torque_pN_nm"] != 925
        or cfg["starts"] != s.N
        or cfg["cold"] != [6, 7]
        or s.pilot.old.STARTS
        != ("moving_forward", "moving_reverse", "cold_forward", "cold_reverse")
        or s.pilot.old.DRIVES != ("speed", "torque")
        or cfg["sites"] != 16
        or cfg["choices"] != 4
        or cfg["training"] != [512, 2048, 2048]
        or cfg["drawings"] != TOTAL
        or (fit["scale"], fit["penalty"], fit["sweeps"]) != (SCALE, SHRINK, PASSES)
        or tuple(fit["targets"]) != PARTS
        or cfg["screen"]["ratios"] != WEIGHTS
        or cfg["screen"]["units"] != 4
    ):
        raise ValueError("Changed launch settings")
    for item, pin in cfg["sources"].items():
        f = Path(item)
        if f.is_symlink() or not f.is_file() or digest(f) != pin:
            raise ValueError("Changed input " + item)
    return cfg


def bank(cfg):
    """Keep each of the three historical panels in the published row order."""
    h = inspection.p.h
    panels = inspection.panels
    a, raw = h.training()
    pins = cfg["sources"]
    panel = inspection.bound(inspection.p.PLAN, pins[str(inspection.p.PLAN)])
    initial = inspection.measured(panel, "initial", pins[str(panels.OUT["initial"])])
    variants = inspection.measured(
        panel, "alternatives", pins[str(panels.OUT["alternatives"])], pins[str(inspection.p.PICKS)]
    )
    batch = np.concatenate((initial, variants), axis=1)
    b = panel["drafts"]
    h.rules.check(b, batch, True)
    names = [q for parent in a + b for q in g.edits(parent)]
    flags = np.concatenate((raw, batch)).reshape(-1, 16, 8) > 0
    if (
        len(a) * 49 != TRAIN
        or len(set(names)) != len(names)
        or len(names) != TOTAL
        or len(flags) != TOTAL
    ):
        raise ValueError("Need all 4,608 original families")
    return names, flags


def keys(words):
    """Column j holds the triple (j, j+1, j+2) at every observation."""
    codes = np.fromiter((s.number(w) for w in words), np.uint32, count=len(words))
    fields = []
    for j in range(16):
        position = 2 * j
        a = (codes << position) | (codes >> (32 - position))
        fields.append((a >> 26).astype(np.uint8))
    return np.stack(fields)


def nearest(a, b):
    """Round integer ratios to nearest with ties away from zero."""
    return np.sign(a) * ((np.abs(a) + b // 2) // b)


def fit(indices, targets):
    """Block coordinate descent with a separate penalty on each table cell."""
    n = len(targets)
    if (
        not 1 <= n <= TOTAL
        or indices.shape != (16, n)
        or indices.dtype != np.uint8
        or indices.max() >= 64
        or targets.shape != (n, 2)
        or targets.dtype != np.int64
        or (targets < 0).any()
        or (targets > [96, 32]).any()
    ):
        raise ValueError("Expected two counts in the registered ranges")
    truth = targets * SCALE
    baseline = nearest(truth.sum(axis=0), n)
    error = truth - baseline
    terms = np.zeros((16, 64, 2), np.int64)
    for turn in range(PASSES):
        for i in range(16)[:: (-1 if turn % 2 else 1)]:
            key = indices[i]
            error += terms[i, key]
            totals = np.zeros((64, 2), np.int64)
            np.add.at(totals, key, error)
            count = np.bincount(key, minlength=64).astype(np.int64)
            terms[i] = nearest(totals, count[:, None] + SHRINK)
            error -= terms[i, key]
    return dict(
        mean=baseline.tolist(),
        tables={name: terms[:, :, i].tolist() for i, name in enumerate(PARTS)},
    )


def weighted(model, ratio):
    if type(ratio) is not int or ratio not in WEIGHTS["cold"] + WEIGHTS["equal"]:
        raise ValueError("Unknown weight")
    a, b = (model["tables"][k] for k in PARTS)
    return cuts.order.Ring(
        tuple(
            tuple(4 * u + ratio * v for u, v in zip(x, y, strict=True))
            for x, y in zip(a, b, strict=True)
        )
    )


def counts(flags):
    if flags.ndim != 3 or flags.shape[1:] != (16, 8) or flags.dtype != bool:
        raise ValueError("Expected 16 openings with eight starts each")
    return np.column_stack([flags[:, :, s].sum((1, 2), dtype=np.int64) for s in (OTHER, COLD)])


def top(indices, targets, model, ratio, keep):
    rule = weighted(model, ratio)
    table = np.asarray(rule.parts, dtype=np.int64)
    score = table[np.arange(16)[:, None], indices].sum(axis=0)
    hit = targets[np.argsort(-score, kind="stable")[:keep]]
    total = hit.sum(axis=1)
    return dict(
        selected=len(hit),
        other=int(hit[:, 0].sum()),
        cold=int(hit[:, 1].sum()),
        at_least_116=int((total >= 116).sum()),
        best=int(total.max()),
    )


def leaders(names, targets):
    best = targets[:, 1].max()
    return [
        names[i]
        for i in sorted(
            np.flatnonzero(targets[:, 1] == best), key=lambda i: (-targets[i, 0], names[i])
        )
    ]


def describe(names, flags):
    x = keys(names)
    y = counts(flags)
    early = fit(x[:, :TRAIN], y[:TRAIN])
    validate = {
        str(ratio): top(x[:, TRAIN:], y[TRAIN:], early, ratio, 1024)
        for ratio in (4, *WEIGHTS["cold"])
    }
    model = fit(x, y)
    donors = leaders(names, y)
    prior = json.loads(Path("reports/cut-finals.json").read_bytes())
    if prior["proposals"]["neighbors"] != PREVIOUS:
        raise ValueError("Changed earlier winner")
    past = s.flags(int(prior["results"][PREVIOUS]["passed"], 16)).reshape(16, 8)
    if int(past.sum()) != THRESHOLD:
        raise ValueError("Changed reference mask")
    return dict(
        version="ring-fit-1",
        study=PIN,
        reader=digest(Path(__file__)),
        count=len(names),
        order=g.stamp(names),
        targets=g.stamp(y.tolist()),
        maximum=int(y.sum(1).max()),
        best_cold=int(y[:, 1].max()),
        prior_hits=past.sum(0).tolist(),
        both_cold=flags[:, :, COLD].all(2).sum(0).tolist(),
        leaders={w: y[names.index(w)].tolist() for w in donors},
        donor=donors[0],
        development=validate,
        initial=g.stamp(early),
        fit=model,
        penalty=SHRINK,
        scale=SCALE,
        sweeps=PASSES,
    )
