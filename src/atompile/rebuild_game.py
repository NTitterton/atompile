"""Observation, outcomes and simple policies for a single Rebuild attempt.

The proposer sees only conditions and draft bits. The selector sees the two
coarse scores. Neither is allowed to choose on a finer or longer measurement.
"""

from __future__ import annotations

import re

import numpy as np

from . import drive_choices, guide, shim_game, tables
from .snapshot import Snapshot

DIRECTORY = tables.DEFAULT / "rebuild"
MOVES = ("start", *shim_game.CODES)
AXES = shim_game.AXES
SOURCES = (*range(4), *range(132, 1536))
STAGES = {"train": len(SOURCES), "screen": 384, "test": 384, "refine": 32, "endurance": 48}
COARSE = ("train", "screen")
METHODS = ("always_a", "fixed", "neighbors", "feedback")
BASES = (
    (0, 81.5, -5.75, 5),
    (0, 82.1, -2.0, 0),
    (0, 82.1, -2.0, 0),
    (0, 81.122067, -5.63795, 0),
    (128, 81.122067, -5.63795, 0),
    (0, 82.208954, -0.353894, 0),
    (832, 82.208954, -0.353894, 0),
)


def conditions(site):
    if not isinstance(site, dict) or set(site) != set(AXES):
        raise ValueError("Expected one normalized installation")
    return drive_choices.condition(site, shim_game.settings())


def menu(site):
    _, dx, dz, *_ = conditions(site)
    dx, dz = round(dx / 0.05) * 0.05, round(dz / 0.2) * 0.2
    return [
        dict(
            s8_mask=mask,
            h16_mask=963,
            span=round(x - dx, 6) if i != 1 else x,
            axial=round(z - dz, 6) if i != 1 else z,
            clock=reg,
        )
        for i, (mask, x, z, reg) in enumerate(BASES)
    ]


def candidates(machines):
    """Contiguous physical indices. If A equals B, C is machine 2, not 3."""
    unique = []
    out = []
    for b in machines:
        if b not in unique:
            unique.append(b)
        out.append(unique.index(b))
    return out


def binary(values, shape):
    x = np.asarray(values)
    if x.shape != shape or x.dtype.kind not in "iu" or np.any((x != 0) & (x != 1)):
        raise ValueError(f"Expected binary start results with shape {shape}")
    return x.astype(np.uint8)


def swap(draft):
    return binary(draft, (8,)).reshape(4, 2)[:, ::-1].ravel().tolist()


def prompt(site, draft):
    """The text can be constructed before *any* alternative is simulated."""
    n, dx, dz, pitch, load, scale = conditions(site)
    bits = " ".join(map(str, binary(draft, (8,)).tolist()))
    lines = [
        "S8 driver, H16 follower mask 963. One retry. Keep the draft unless more starts pass.",
        "Designer proposes A to F. Tester targets a start. Move simultaneously.",
        "Designer earns half for passing all eight and half for passing the target. Tester earns the negative.",
        "Run 16 pitches. Forward, reverse, forward from rest, reverse from rest.",
        "0 1 2 3 at speed. 4 5 6 7 at steady torque. Maintain mesh, clearance, speed and safe forces.",
        f"Tooth {n}, pitch {pitch:.3f} ps, load {load:.2f} pN nm, contact scale {scale:.5f}.",
        f"Add {dx:+.5f} and {dz:+.5f} Å to spacing and axial offset.",
        "Code, S8 cut mask, spacing and offset in Å, register in teeth.",
    ]
    for code, b in zip(MOVES, menu(site), strict=True):
        lines.append(f"{code} {b['s8_mask']} {b['span']} {b['axial']} {b['clock']}")
    lines.extend(
        [f"Draft outcomes (1 pass, 0 fail)\n{bits}", "Answer with one code for your role."]
    )
    return "\n".join(lines)


def scores(passed):
    bits = binary(passed, (7, 8))
    return (bits.sum(1) + 8 * bits.all(1)) / 16


def retained(row):
    """Coarse installation index (0 to 6) for each proposed letter (0 to 5)."""
    if row["stage"] not in COARSE:
        raise ValueError("Choose only on a 20 fs trial")
    s = scores(row["passed"])
    if s.tolist() != row["score"] or binary(row["feedback"], (8,)).tolist() != row["passed"][0]:
        raise ValueError("Different screening values")
    return np.where(s[1:] > s[0], np.arange(1, 7), 0)


def outcomes(row):
    return binary(row["passed"], (7, 8))[retained(row)]


def matrix(row):
    """Designer rewards against each tester start for the retained machine."""
    bits = outcomes(row)
    return (bits.astype(float) + bits.all(1, keepdims=True)) / 2


def request(site, move):
    """Export the selected machine, including the original installation errors."""
    if move not in MOVES:
        raise ValueError("Use start or one letter from A to F")
    start, dx, dz, pitch, load, scale = conditions(site)
    return dict(
        machine=menu(site)[MOVES.index(move)],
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


def validate(row, stage, i):
    if stage not in STAGES or type(i) is not int or i not in range(STAGES[stage]):
        raise ValueError("Unexpected Rebuild stage or site")
    site = row["installation"]
    machines = menu(site)
    idx = candidates(machines)
    feedback = binary(row["feedback"], (8,)).tolist()
    if (
        row["id"] != f"{stage}.{i:04d}"
        or row["stage"] != stage
        or row["source_id"] != (f"train.{SOURCES[i]:04d}" if stage == "train" else None)
        or row["machines"] != machines
        or row["candidate"] != idx
        or row["prompt"] != prompt(site, feedback)
        or (stage in COARSE and feedback != row["passed"][0])
        or row["score"] != scores(row["passed"]).tolist()
        or len(row["work"]) != 7
        or any(type(w) not in (int, float) or not np.isfinite(w) or w < 0 for w in row["work"])
    ):
        raise ValueError("Mismatched Rebuild game")
    for j, c in enumerate(idx):
        first = idx.index(c)
        if any(row[k][j] != row[k][first] for k in ("passed", "work")):
            raise ValueError("Different outcomes for one physical assembly")
    return row


def training(source=DIRECTORY, *, sha256=None):
    """Read only the training games. Original Shims rows are already joined."""
    if sha256 is None:
        sha256 = guide.read()["editions"].get("rebuild", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Use a trusted manifest for Rebuild")
    db = Snapshot(source, sha256=sha256)
    if db.counts.get("games", {}).get("train") != len(SOURCES):
        raise ValueError("Expected the 1,408 training games")
    seen = 0
    unique = set()
    for batch in db.batches("games", "train"):
        for row in batch.to_pylist():
            validate(row, "train", seen)
            key = tuple(row["installation"][k] for k in AXES)
            if key in unique:
                raise ValueError("Repeated training installation")
            unique.add(key)
            seen += 1
            yield row
    if seen != len(SOURCES):
        raise ValueError("Missing training game")


class Rules:
    """Fit all four rules on screening scores only. Preserve training order on ties."""

    def __init__(self, rows):
        self.ids = []
        x, feedback, values = [], [], []
        for i, r in enumerate(rows):
            validate(r, "train", i)
            self.ids.append(r["id"])
            x.append([r["installation"][k] for k in AXES[1:]])
            feedback.append(r["feedback"])
            values.append(matrix(r).mean(1))
        if len(x) < 32:
            raise ValueError("Use at least 32 training games")
        self.x = np.asarray(x, float)
        self.feedback = np.asarray(feedback)
        self.values = np.stack(values)
        self.best = int(self.values.sum(0).argmax())

    def propose(self, site, draft, method="feedback"):
        conditions(site)
        if method not in METHODS:
            raise ValueError("Unknown Rebuild rule")
        bits = binary(draft, (8,))
        if method in ("always_a", "fixed"):
            return (0 if method == "always_a" else self.best), None
        d = np.square(self.x - np.asarray([site[k] for k in AXES[1:]])).sum(1)
        if method == "feedback":
            d += np.count_nonzero(self.feedback != bits, axis=1)
        order = np.argsort(d, kind="stable")[:32]
        return int(self.values[order].sum(0).argmax()), order

    def controls(self, observations):
        rows = list(observations)
        if not rows:
            raise ValueError("Expected draft observations")
        return {k: [self.propose(site, bits, k)[0] for site, bits in rows] for k in METHODS}
