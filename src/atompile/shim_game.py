"""Read and play AtomPile Shims training games without Torch or a simulator."""

from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np

from . import drive_choices, guide, resources, tables
from .fetch import digest
from .snapshot import Snapshot

BASES = ((82.1, -2.0, 0), (81.5, -5.75, 5), (81.6, -4.75, 6))
CODES = "ABCDEF"
STARTS = ("speed", "torque")
CASES = ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse")
AXES = ("start", "span", "axial", "load", "pitch", "diameter")
DIRECTORY = tables.DEFAULT / "shims"


@lru_cache(maxsize=1)
def settings():
    path = resources.SNAPSHOTS.parent.parent / "configs/rivals.json"
    if digest(path) != drive_choices.RIVALS:
        raise ValueError("Changed installation conditions")
    return json.loads(path.read_bytes())


def matrix(row):
    """Return all 48 designer rewards, in letter by digit order, for training."""
    bits = np.asarray(row["passed"])
    if bits.shape != (6, 8) or bits.dtype.kind not in "iu" or not np.isin(bits, [0, 1]).all():
        raise ValueError("Expected a 6 by 8 binary table")
    result = (bits.astype(float) + bits.all(1, keepdims=True)) * 0.5
    if result.mean(1).tolist() != row["score"]:
        raise ValueError("Joint scores do not match the eight pass decisions")
    return result


def validate(row):
    s = row["installation"]
    _, dx, dz, *_ = drive_choices.condition(s, settings())
    if (
        row["stage"] != "train"
        or not re.fullmatch(r"train\.[0-9]{4}", row["id"])
        or not isinstance(row["prompt"], str)
        or not row["prompt"]
        or "<|" in row["prompt"]
        or set(s) != set(AXES)
    ):
        raise ValueError("Expected a Shims training game")
    dx = round(dx / 0.05) * 0.05
    dz = round(dz / 0.2) * 0.2
    builds = [
        dict(
            s8_mask=0, h16_mask=963, span=round(a - k * dx, 6), axial=round(b - k * dz, 6), clock=c
        )
        for k in range(2)
        for a, b, c in BASES
    ]
    if builds != row["machines"] or [builds.index(item) for item in builds] != row["candidate"]:
        raise ValueError("Unrecognized nominal mounting or candidate assignment")
    matrix(row)
    if len(row["work"]) != 6 or any(
        type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in row["work"]
    ):
        raise ValueError("Invalid work credits")
    if any(
        row["passed"][i] != row["passed"][j] or row["work"][i] != row["work"][j]
        for i, j in enumerate(row["candidate"])
    ):
        raise ValueError("Equivalent actions must have identical outcomes")
    return row


def training(source=DIRECTORY, *, sha256=None):
    """Read only the training shard. Pin it via the package guide or an explicit manifest."""
    if sha256 is None:
        sha256 = guide.read()["editions"].get("shims", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Supply a trusted Shims manifest digest or install its public guide")
    db = Snapshot(source, sha256=sha256)
    if db.counts.get("games", {}).get("train") != 1536:
        raise ValueError("Expected 1,536 training games")
    seen = 0
    for batch in db.batches("games", "train"):
        for row in batch.to_pylist():
            if row["id"] != f"train.{seen:04d}":
                raise ValueError("Missing or reordered training game")
            seen += 1
            yield validate(row)
    if seen != 1536:
        raise ValueError("Incomplete training game set")


def request(row, letter):
    """Export a chosen machine at its original installation for nanollm drives."""
    if not isinstance(letter, str) or len(letter) != 1 or letter not in CODES:
        raise ValueError("Use one of A through F")
    site = row["installation"]
    start, dx, dz, pitch, load, scale = drive_choices.condition(site, settings())
    return dict(
        machine=dict(row["machines"][CODES.index(letter)]),
        installation=dict(
            start=start,
            span_error_angstrom=dx,
            axial_error_angstrom=dz,
            load_pn_nm=load,
            pitch_ps=pitch,
            sigma_multiplier=scale,
        ),
        normalized=[site[k] for k in AXES],
    )


def equilibrium(row):
    """Hindsight strategies against a worst-case opponent, given every physical result.

    Solve the six-probability linear program. Its eight inequality prices
    give the opposing strategy. Verify both one-sided guarantees directly.
    """
    from scipy.optimize import linprog

    m = matrix(row)
    n, k = m.shape
    # max v s.t. p >= 0, 1'p = 1, M'p >= v.
    solved = linprog(
        np.r_[np.zeros(n), -1.0],
        A_ub=np.column_stack((-m.T, np.ones(k))),
        b_ub=np.zeros(k),
        A_eq=np.array([np.r_[np.ones(n), 0.0]]),
        b_eq=[1.0],
        bounds=[(0, None)] * n + [(None, None)],
        method="highs-ds",
    )
    if not solved.success:
        raise ValueError("Could not solve the recorded game")
    p, q = solved.x[:n].clip(min=0), (-solved.ineqlin.marginals).clip(min=0)
    for v in (p, q):
        if not np.all(np.isfinite(v)) or abs(v.sum() - 1) > 1e-8:
            raise ValueError("Invalid strategy probabilities")
        v /= v.sum()
    value = float(-solved.fun)
    if not np.isfinite(value) or (p @ m).min() < value - 1e-8 or (m @ q).max() > value + 1e-8:
        raise ValueError("Strategies fail the two security bounds")
    return p, q, value
