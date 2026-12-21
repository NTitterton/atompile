"""Refine independent outer-rotor equilibria with the idler held at a common angle."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import idler_fields as fields
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.mechanics import EV_TO_PN_NM

RUNS = Path("runs/idler-equilibria")
LOADS = np.array([1620, 1944, -1620])
PASSES = 13
COLUMNS = (
    "bracketed",
    "phase",
    "tilted_ev",
    "outer_residual_ev_per_tooth",
    *fields.parts.OBSERVABLES,
)


def tilt(link, loads):
    # A and C rotate the same way. At the nominal ratio the motor and
    # brake do equal and opposite virtual work per pitch.
    return {"ab": -1, "bc": 1}[link] * np.asarray(loads) * math.tau / (32 * EV_TO_PN_NM)


def gradient(link, observations, bias):
    period, index = {"ab": (math.tau / 8, 4), "bc": (math.tau / 32, 5)}[link]
    return bias - period * observations[..., index]


def brackets(link, f, loads=LOADS):
    """Choose a downward-to-upward slope crossing with a low sampled tilted energy."""
    if f.ndim != 3 or f.shape[1:] != (len(fields.PHASES), 8):
        raise ValueError("Expected observations across all sampled phases")
    bias = tilt(link, loads)[:, None, None]
    grad = gradient(link, f, bias)
    value = np.where(
        (f[..., 7] >= 0.62) & (f[..., 0] < 40), f[..., 0] + bias * fields.PHASES, np.inf
    )
    score = np.where(
        (grad[..., :-1] <= 0) & (grad[..., 1:] >= 0),
        np.minimum(value[..., :-1], value[..., 1:]),
        np.inf,
    )
    left = score.argmin(axis=2)
    valid = np.isfinite(score).any(axis=2)
    return valid, fields.PHASES[left], fields.PHASES[left + 1]


def refine(edge, mesh, turns, f, loads=LOADS):
    valid, lo, hi = brackets(edge.link, f, loads)
    if len(turns) != len(f):
        raise ValueError("Wrong idler sample count")
    ii, jj = np.nonzero(valid)
    result = np.zeros((*valid.shape, len(COLUMNS)))
    if not len(ii):
        return result
    bias = tilt(edge.link, loads)[ii]
    t = np.asarray(turns)[jj]
    lo, hi = lo[valid], hi[valid]
    for j in range(PASSES + 1):
        phase = 0.5 * (lo + hi)
        obs = mesh.contacts(fields.poses(edge, t, phase))
        grad = gradient(edge.link, obs, bias)
        if j == PASSES:
            break
        hi = np.where(grad > 0, phase, hi)
        lo = np.where(grad > 0, lo, phase)
    tilted = obs[:, 0] + phase * bias
    result[valid] = np.column_stack([np.ones_like(phase), phase, tilted, grad, obs])
    return result


def method():
    return dict(
        version=1,
        script=digest(Path(__file__)),
        fields=digest(Path(fields.__file__)),
        loads=LOADS.tolist(),
        columns=list(COLUMNS),
        passes=PASSES,
    )


def read(root, i, source=None):
    path = root / f"{i:03d}.npy"
    rec = json.loads(path.with_suffix(".json").read_bytes())
    if rec["i"] != i or digest(path) != rec["sha256"] or (source and source != rec["input"]):
        raise ValueError("Changed equilibrium or surface")
    arr = np.load(path, allow_pickle=False)
    if (
        arr.shape != (len(LOADS), 32 * fields.SAMPLES, len(COLUMNS))
        or arr.dtype != np.float64
        or not np.isfinite(arr).all()
        or not np.isin(arr[..., 0], [0, 1]).all()
        or np.any(np.abs(arr[..., 1]) > 0.35)
        or (arr[arr[..., 0] == 0] != 0).any()
    ):
        raise ValueError("Bad equilibrium")
    return arr


def check(root):
    if json.loads((root / "plan.json").read_bytes()) != method():
        raise ValueError("Changed refinement")


def evaluate(snapshot, surfaces, out, available):
    if any(out.resolve().is_relative_to(p.resolve()) for p in (snapshot, surfaces)):
        raise ValueError("Keep derived data separate")
    fields.check(surfaces)
    stock = fields.Stock(snapshot)
    out.mkdir(exist_ok=True, parents=True)
    if not (out / "plan.json").exists():
        if any(out.iterdir()):
            raise ValueError("Expected an empty directory")
        atomic_json(out / "plan.json", method())
    check(out)
    turns = np.arange(32 * fields.SAMPLES) / fields.SAMPLES
    for i, edge in enumerate(fields.menu()):
        key = f"{i:03d}"
        if available and not (surfaces / (key + ".json")).exists():
            break
        f = fields.read(surfaces, i)
        source = digest(surfaces / (key + ".npy"))
        path = out / (key + ".npy")
        if not path.with_suffix(".json").exists():
            values = refine(edge, stock.mesh(edge), turns, f)
            with path.with_suffix(".tmp").open("wb") as fh:
                np.save(fh, values, allow_pickle=False)
            path.with_suffix(".tmp").replace(path)
            atomic_json(path.with_suffix(".json"), dict(i=i, input=source, sha256=digest(path)))
        v = read(out, i, source)
        print(
            i + 1,
            edge,
            int(v[..., 0].sum()),
            "of",
            v[..., 0].size,
            "residual",
            float(np.abs(v[..., 3]).max()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=fields.PARENT)
    p.add_argument("--fields", type=Path, default=fields.RUNS)
    p.add_argument("--out", type=Path, default=RUNS)
    p.add_argument("--available", action="store_true", help="Stop at the first unfinished surface")
    a = p.parse_args()
    evaluate(a.snapshot, a.fields, a.out, a.available)
