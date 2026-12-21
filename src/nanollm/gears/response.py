"""Precompute one active gear pair at a time for independent, superposed contacts."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest

from . import backdrive as b
from . import beam, carve, parts, retrofit

STUDY = Path("runs/track-balance")
FIELDS = STUDY / "fields"
SPACING = tuple(np.arange(81.25, 83.01, 0.25).tolist())
OFFSETS = (-7, -6, -5, -4, -3, -1, 1, 3, 4, 5, 6, 7)
INPUTS = ("S16", "S8")
# One angular sweep per sixteen contacts. A phase sample is 1/128 of an output tooth.
PER_PITCH = 32
PHASE = 128
SHAPE = (PER_PITCH * 16, PHASE + 1, 8)
BASE = b.Program(53, 59, 82.0, -5, 0, 0.5)


def receipt():
    return dict(
        format="s8-s16-field-v1",
        spacing=list(SPACING),
        axial=list(OFFSETS),
        inputs=list(INPUTS),
        small=BASE.small,
        large=BASE.large,
        register=BASE.register,
        samples_per_tooth=PER_PITCH,
        phase_divisions=PHASE,
        source=digest(parts.REFERENCE),
        methods={
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(parts.__file__),
                Path(b.__file__),
                Path(beam.__file__),
                Path(carve.__file__),
                Path(retrofit.__file__),
                parts.LIBRARY,
                Path(parts.__file__).with_name("contact.c"),
            )
        },
    )


def field_index(shaft, span, axial):
    i = INPUTS.index(shaft)
    j = SPACING.index(span)
    k = OFFSETS.index(axial)
    return (i * len(SPACING) + j) * len(OFFSETS) + k


def entries():
    for key in INPUTS:
        for axial in OFFSETS:
            for span in SPACING:
                yield key, span, axial


def node_values(pair, raw):
    """U and its derivatives with respect to the grid coordinates plus support and clearance."""
    energy, fx, fy, fz, ta, tb, _, gap = np.moveaxis(raw, -1, 0)
    # q is elapsed driver pitches and e is error in follower pitches.
    # d alpha=pa*dq and d beta=pb*(de-dq).
    u = (-pair.driver.period * ta + pair.follower.period * tb) / PER_PITCH
    v = -pair.follower.period * tb / PHASE
    cross = 0.5 * (0.5 * (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) + np.gradient(u, axis=1))
    return np.stack((energy, u, v, cross, fx, fy, fz, gap), axis=-1)


def sample(pair, span, z):
    step = np.arange(SHAPE[0], dtype=float)[:, None] / PER_PITCH
    phase = np.linspace(-0.5, 0.5, PHASE + 1)[None, :]
    raw = pair.contacts(pair.poses(step, phase, span, z))
    if raw.shape != SHAPE or not np.isfinite(raw).all():
        raise ValueError("Invalid single-track samples")
    return node_values(pair, raw)


def read(path):
    return json.loads(path.read_bytes())


def verify(folder, index):
    file = folder / f"{index:03d}.npy"
    record = read(file.with_suffix(".json"))
    x = np.load(file, mmap_mode="r", allow_pickle=False)
    if (
        x.shape != SHAPE
        or x.dtype != np.float64
        or not x.flags.c_contiguous
        or not np.isfinite(x).all()
        or record != dict(index=index, study=digest(folder / "setup.json"), sha256=digest(file))
    ):
        raise ValueError(f"Inconsistent angular response {index}")
    return x


def store(folder, index, values):
    file = folder / f"{index:03d}.npy"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp) / file.name
        np.save(out, values, allow_pickle=False)
        if file.exists():
            if digest(file) != digest(out):
                raise ValueError("Uncommitted field differs")
        else:
            out.rename(file)
        atomic_json(
            file.with_suffix(".json"),
            dict(index=index, study=digest(folder / "setup.json"), sha256=digest(file)),
        )


def check(folder):
    if read(folder / "setup.json") != receipt():
        raise ValueError("Unexpected single-plane methods or CAD")


def run(folder=FIELDS, verify_only=False):
    folder.mkdir(parents=True, exist_ok=True)
    if not verify_only and not (folder / "setup.json").exists():
        atomic_json(folder / "setup.json", receipt())
    check(folder)
    base = b.bodies(BASE)
    meshes = {"S8": base, "S16": b.exchange(base)}
    for number, (key, span, axial) in enumerate(entries(), 1):
        i = field_index(key, span, axial)
        if not verify_only and not (folder / f"{i:03d}.json").exists():
            store(folder, i, sample(meshes[key], span, axial if key == "S8" else -axial))
        verify(folder, i)
        if number % 8 == 0 or number == 1:
            print(number, "single-plane fields", key, span, axial, flush=True)


def open_fields(folder=FIELDS):
    check(folder)
    result = np.empty((len(INPUTS) * len(SPACING) * len(OFFSETS), *SHAPE), dtype=np.float64)
    for key in entries():
        i = field_index(*key)
        result[i] = verify(folder, i)
    return result
