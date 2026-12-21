"""Tabulate two contacts against the same idler angle for an exploratory 4:1 design search."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.rotors import LargeRig, Rig
from nanollm.gears import parts
from nanollm.gears.parts import Mesh
from nanollm.transmission import free_idler as fi

REF = "20b84e9d89e715a40861e1a9ba3f82c594bc3515b16da71b01a2a65a1e2d6122"
PARENT = Path("artifacts/snapshots/v1/atompile")
RUNS = Path("runs/idler-fields")
CLOCKS = (0, 3)
SAMPLES = 8
PHASES = np.linspace(-0.35, 0.35, 29)
CUTS = (0, 28, 59, 60)
LARGE = (0, 57)


@dataclass(frozen=True)
class Edge:
    link: str
    first: int
    last: int
    span: float
    shift: float


def menu():
    for b in CUTS:
        for a, d, h in product(CUTS, (79.0, 79.5, 80.0, 80.5, 81.0), (0.0, 3.0, 6.0)):
            yield Edge("ab", a, b, d, h)
        for c, e, z in product(LARGE, (139.7, 140.2, 140.7, 141.2, 141.7), (0.0, 4.0, 7.0)):
            yield Edge("bc", b, c, e, z)


def join(left, right):
    if left.link != "ab" or right.link != "bc" or left.last != right.first:
        raise ValueError("Mismatched idler or contact order")
    return fi.Layout(
        (left.first, left.last, right.last),
        (left.span, right.span),
        (left.shift, right.shift),
        clocks=CLOCKS,
    )


class Stock:
    def __init__(self, snapshot):
        small = Rig(snapshot, sha256=REF)
        large = LargeRig(snapshot, sha256=REF)
        self.parts = {(key, x): small.part(key, x).part for key, x in product(("S8", "S16"), CUTS)}
        self.parts.update({("S32", x): large.part("S32", x).part for x in LARGE})

    def mesh(self, edge):
        a, b = {"ab": ("S8", "S16"), "bc": ("S16", "S32")}[edge.link]
        return Mesh(self.parts[a, edge.first], self.parts[b, edge.last])

    def machine(self, layout, request):
        rotors = tuple(
            self.parts[key, x] for key, x in zip(("S8", "S16", "S32"), layout.edits, strict=True)
        )
        disk = None if layout.wheel == "none" else self.parts[layout.wheel, 0]
        return fi.assemble(rotors, disk, layout, request)


def poses(edge, turn, phase):
    """Hold the middle angle fixed. Positive phase advances the outer rotor in its own coordinates."""
    pa, pb, pc = (math.tau / n for n in (8, 16, 32))
    j, k = CLOCKS
    t, p = np.broadcast_arrays(turn, phase)
    b = math.pi + pb * (0.5 + j - t)
    if edge.link == "ab":
        angles = (pa * (t + p), b)
    elif edge.link == "bc":
        angles = (b, math.pi + pc * (0.5 + k - b / pb + p))
    else:
        raise ValueError("Unknown contact")
    return np.stack(np.broadcast_arrays(*angles, edge.span, edge.shift), axis=-1)


def grid(edge):
    return poses(edge, np.arange(32 * SAMPLES)[:, None] / SAMPLES, PHASES)


def header():
    return {
        "version": 1,
        "parent": REF,
        "script": digest(Path(__file__)),
        "parts": digest(Path(parts.__file__)),
        "kernel": digest(Path(parts.__file__).with_name("contact.c")),
        "samples": SAMPLES,
        "phases": PHASES.tolist(),
        "clocks": list(CLOCKS),
        "observables": list(parts.OBSERVABLES),
        "menu": [asdict(edge) for edge in menu()],
    }


def read(out, i):
    path = out / f"{i:03d}.npy"
    lock = json.loads(path.with_suffix(".json").read_bytes())
    if lock != {"sha256": digest(path), "i": i, "edge": asdict(tuple(menu())[i])}:
        raise ValueError("Wrong contact or digest")
    f = np.load(path, allow_pickle=False)
    if (
        f.shape != (32 * SAMPLES, len(PHASES), 8)
        or f.dtype != np.float64
        or not np.isfinite(f).all()
        or (f[..., 7] < 0).any()
    ):
        raise ValueError("Malformed contact")
    return f


def check(out):
    if json.loads((out / "header.json").read_bytes()) != header():
        raise ValueError("Changed method or geometry")


def collect(snapshot, out):
    if out.resolve().is_relative_to(snapshot.resolve()):
        raise ValueError("Keep fields separate from the release")
    stock = Stock(snapshot)
    out.mkdir(exist_ok=True, parents=True)
    if not (out / "header.json").exists():
        if any(out.iterdir()):
            raise ValueError("Expected an empty directory")
        atomic_json(out / "header.json", header())
    check(out)
    for i, edge in enumerate(menu()):
        path = out / f"{i:03d}.npy"
        if not path.with_suffix(".json").exists():
            f = stock.mesh(edge).contacts(grid(edge))
            with path.with_suffix(".tmp").open("wb") as fh:
                np.save(fh, f, allow_pickle=False)
            path.with_suffix(".tmp").replace(path)
            atomic_json(
                path.with_suffix(".json"), dict(i=i, edge=asdict(edge), sha256=digest(path))
            )
        f = read(out, i)
        print(i + 1, edge, float(f[..., 7].min()), float(f[..., 7].max()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=PARENT)
    p.add_argument("--out", type=Path, default=RUNS)
    a = p.parse_args()
    collect(a.snapshot, a.out)


if __name__ == "__main__":
    main()
