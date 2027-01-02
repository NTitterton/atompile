"""Compare aligned outputs under whole-marker permutations on eight practice drawings."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import separate_cuts as base
from .fetch import digest

p, d = base.p, base.d
VERSION = "marker-arithmetic-1"
CFG = Path("configs/marker-arithmetic.json")
PIN = "4bb9303508d2b44e70182e9990576ef3863f037bf8c0c93d3827c54809754f47"
OUT = Path("reports/marker-arithmetic.json")
KINDS = ("masked", "compact", "permuted")
STAGES = ("query", "key", "value", "mixture", "attention", "experts", "output")
ROWS = 8
LAYERS = 36


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed numerical protocol")
    doc = json.loads(CFG.read_bytes())
    if (
        doc["version"] != VERSION
        or doc["training"] != list(range(ROWS))
        or doc["layout"] != [p.BASE, p.COLS, p.STRIDE, p.WIDTH - p.USED]
        or doc["layers"] != LAYERS
        or doc["comparison"] != list(KINDS)
        or doc["observations"] != list(STAGES)
        or any(
            Path(path).is_symlink() or digest(Path(path)) != value
            for path, value in doc["sources"].items()
        )
    ):
        raise ValueError("Different probe settings or source")
    return doc


def history():
    pins = settings()["sources"]
    pin = pins[str(base.TOKENS)]
    tokens = base.token_report(pin)
    old = d.read(base.PROBE, pins[str(base.PROBE)])
    base.validate_probe(old, tokens, pin)
    return tokens, old


def permutations():
    order = list(range(p.COLS))
    rev = [order[::-1] for _ in range(ROWS)]
    g = np.random.default_rng(settings()["seed"])
    draws = [g.permutation(p.COLS).tolist() for _ in range(ROWS)]
    if any(seq == order or seq == rev[0] for seq in draws) or len(set(map(tuple, draws))) != ROWS:
        raise ValueError("Expected distinct shuffles")
    return dict(masked=rev, compact=rev, permuted=draws)


def restore(scores, order):
    x = np.asarray(scores, dtype=np.float64)
    perm = np.asarray(order)
    if (
        x.shape != (2 * ROWS, p.COLS, 2)
        or not np.isfinite(x).all()
        or perm.shape != (ROWS, p.COLS)
        or perm.dtype.kind not in "iu"
        or not np.all(np.sort(perm, axis=1) == np.arange(p.COLS))
    ):
        raise ValueError("Different digit scores or permutations")
    aligned = x[ROWS:][np.arange(ROWS)[:, None], np.argsort(perm, axis=1)]
    return x[:ROWS], aligned


def difference(left, right):
    def gap(pair):
        return pair[..., 1] - pair[..., 0]

    scores = base.differences(left, right)
    a, b = gap(left), gap(right)
    return dict(
        scores=scores, gaps=base.differences(a, b), same=int((a.argmax(-1) == b.argmax(-1)).sum())
    )


def earliest(layers, stage):
    return next((i for i, row in enumerate(layers) if row["stages"][stage]["tokens"] > 0), None)


def validate_stage(key, stat, last):
    short = last and key not in ("key", "value")
    if set(stat) != {"channels", "changed", "tokens", "prefix", "pads", "maximum"}:
        raise ValueError("Incomplete numerical record")
    width = stat["channels"]
    changed, n = stat["changed"], stat["tokens"]
    a, b = stat["prefix"], stat["pads"]
    peak = stat["maximum"]
    if (
        not all(type(x) is int for x in (n, changed, width, a, b))
        or width < 1
        or not 0 <= n <= ROWS * p.COLS * (1 if short else p.STRIDE)
        or not n <= changed <= width * n
        or not 0 <= a <= (0 if short else ROWS * p.BASE)
        or not 0 <= b <= (0 if short else ROWS * (p.WIDTH - p.USED))
        or (key == "experts" and peak is not None)
        or (
            key != "experts"
            and (
                type(peak) not in (float, int)
                or not math.isfinite(peak)
                or peak < 0
                or (peak == 0) != (n == 0)
            )
        )
    ):
        raise ValueError("Invalid change counts or maximum")


def analyze(run, order, solo):
    layers = run["layers"]
    if len(layers) != LAYERS or not d.fingerprint(run["prefix"]) or run["order"] != order:
        raise ValueError("Wrong depth, alignment or prefix fingerprint")
    for i, row in enumerate(layers):
        if (
            row["layer"] != i
            or not d.fingerprint(row["first_half"])
            or set(row["stages"]) != set(STAGES)
        ):
            raise ValueError("Missing observation or reordered layer")
        for key, stat in row["stages"].items():
            validate_stage(key, stat, i == LAYERS - 1)
    first = {key: earliest(layers, key) for key in STAGES}
    left, right = restore(run["scores"], order)
    check = difference(left, right)
    outside = sum(x["prefix"] + x["pads"] for row in layers for x in row["stages"].values())
    return dict(
        first=first,
        aligned=check,
        outside=outside,
        solo=difference(left[:1], np.asarray(solo)[None]),
        exact=first["output"] is None and outside == 0 and check["scores"]["changed"] == 0,
    )


def summarize(runs, previous):
    if set(runs) != set(KINDS):
        raise ValueError("All layouts required")
    masked = runs["masked"]
    if (
        d.encode(masked["scores"]) != d.encode(previous["raw"]["packed"])
        or masked["prefix"] != previous["prefixes"]["packed"]
    ):
        raise ValueError("The original numerical control changed")
    orders = permutations()
    values = {k: analyze(runs[k], orders[k], previous["raw"]["alone"]) for k in KINDS}
    left, right = runs["compact"], runs["permuted"]
    changed = [
        i
        for i, (a, b) in enumerate(zip(left["layers"], right["layers"], strict=True))
        if a["first_half"] != b["first_half"]
    ]
    unchanged = difference(*(np.asarray(data["scores"])[:ROWS] for data in (left, right)))
    shift = difference(*(np.asarray(data["scores"])[:ROWS] for data in (masked, left)))
    return dict(
        conditions=values,
        unchanged_rows=unchanged,
        changed_layers=changed,
        shift=shift,
        success=bool(
            not changed
            and not unchanged["scores"]["changed"]
            and all(values[k]["exact"] for k in ("compact", "permuted"))
        ),
    )


def check(record):
    _, prior = history()
    if (
        record["version"] != VERSION
        or record["protocol"] != PIN
        or record["revision"] != p.REVISION
        or record["analysis"] != summarize(record["runs"], prior)
    ):
        raise ValueError("Changed numerical analysis")
    return record["analysis"]
