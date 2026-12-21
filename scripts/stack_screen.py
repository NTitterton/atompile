"""Examine force peaks when more tracks share the same commanded torque."""

from __future__ import annotations

import argparse
import itertools
from dataclasses import asdict, replace
from pathlib import Path

import flywheel as fw
import numpy as np
import reducer_match as base

from atompile.fetch import atomic_json, digest
from nanollm.gears import beam, stack
from nanollm.gears.large import Mount
from nanollm.gears.parts import Mesh
from nanollm.transmission import coupled


def build(bench, t, tracks):
    """Turn the drive to the requested start tooth before adding the passive inertia."""
    pair = bench.meshes[t.design.program]
    if t.design.axial != tracks.axial[0] or t.wheel != "S32" or t.design.stagger is not None:
        raise ValueError("Expected the multi-track assembly to own the staggering")
    active = tracks.assemble(pair)
    wheel = bench.wheels[t.wheel]
    if t.start:
        theta = active.driver.period * t.start
        active = Mesh(beam.reorient(active.driver, theta), active.follower)
        wheel = beam.reorient(wheel, theta)
    mount = Mount(t.design.span, t.design.axial, (-t.start) % active.follower.teeth)
    q = replace(t.request(), start=0)
    active, whole, gap = fw.add_wheel(active, wheel, mount.axial + q.axial_delta)
    return active, whole, gap, mount, q


def check(tracks, mesh, whole, q, t, m, tr):
    """Direct contact with the entire site list and isolated-track sums at two measured poses."""
    extreme = int(np.argmax(np.linalg.norm(tr[:, 7:10], axis=1)))
    largest = 0.0
    for i in (0, extreme):
        x = tr[i]
        pose = (x[1], x[2], m["span_angstrom"] + x[14], m["axial_angstrom"])
        full = whole.contacts(pose, scale=q.scale)
        where = (pose[0] + mesh.driver.period * t.start, *pose[1:])
        parts = tracks.independent(mesh, where, scale=q.scale)
        np.testing.assert_allclose(full, parts, atol=1e-8, rtol=1e-9)
        entry = full[[0, 1, 2, 3, 4, 5, 7]]
        np.testing.assert_allclose(entry, x[6:13], atol=1e-8, rtol=1e-9)
        largest = max(largest, float(abs(entry - x[6:13]).max()), float(abs(parts - full).max()))
    return largest


def measure(bench, t, tracks, *, stiffness=100, zeta=0.3):
    active, whole, gap, mount, q = build(bench, t, tracks)
    m, tr = coupled.run(
        active,
        mount,
        q,
        stiffness=stiffness,
        zeta=zeta,
        gain=t.design.gain,
        pitches=t.pitches,
        cold=t.condition == "reverse",
        record=True,
    )
    pair = bench.meshes[t.design.program]
    return dict(
        trial=asdict(t),
        layout=asdict(tracks),
        condition=t.condition,
        axial_gap=gap,
        track_gap=tracks.gap(pair),
        atoms=len(whole.driver.atoms) + len(whole.follower.atoms),
        passive_sites=len(whole.driver.atoms) - len(active.driver.atoms),
        contact_error=None if tr is None else check(tracks, pair, whole, q, t, m, tr),
        run=m,
    )


def familiar():
    domain = base.frames(base.setup(), "development")
    for n, d, h, g in [
        (2, 121.55, 3.5, 1.4),
        *itertools.product((3, 4), (121.25, 121.55), (0.0, 3.5), (1.3, 1.4)),
    ]:
        for i in (0, 5, 7):
            t = domain[i]
            design = replace(t.design, stagger=None, span=d, axial=h, gain=g)
            yield replace(t, design=design, dt=0.01, pitches=32), stack.Tracks.even(n, h)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=Path("artifacts/snapshots/v1/atompile"))
    p.add_argument("--out", type=Path, default=Path("runs/stack-screen"))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.snapshot.resolve()):
        p.error("Store results outside the parent snapshot")
    cfg = base.setup()
    bench = fw.Bench(a.snapshot, cfg["snapshot"])
    trials = list(familiar())
    if a.check:
        trials = [
            (replace(t, pitches=1), layout) for t, layout in (trials[0], trials[10], trials[-1])
        ]
    else:
        a.out.mkdir(exist_ok=True, parents=True)
    header = dict(
        snapshot=cfg["snapshot"],
        builder=digest(Path(stack.__file__)),
        script=digest(Path(__file__)),
        kernel=digest(coupled.LIBRARY),
    )
    for i, (t, layout) in enumerate(trials):
        path = a.out / f"{i:03d}.json"
        if not a.check and path.exists():
            item = base.read(path)
            if (
                item["source"] != header
                or item["trial"] != asdict(t)
                or item["layout"]
                != {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(layout).items()}
            ):
                raise ValueError("Changed input after resumption")
        else:
            item = dict(source=header, **measure(bench, t, layout))
            if not a.check:
                atomic_json(path, item)
        m = item["run"]
        if a.check and len(layout.stagger) == 2:
            old = replace(t, design=replace(t.design, stagger=0.5))
            prior = bench.measure(old)
            if m != prior["run"] or item["atoms"] != prior["atoms"]:
                raise ValueError("Two-track reproduction differs")
        print(
            i,
            len(layout.stagger),
            t.design.span,
            t.design.axial,
            t.design.gain,
            t.condition,
            m["failures"],
            *(
                round(m.get(x) or 0, 4)
                for x in (
                    "throughput",
                    "late_throughput",
                    "peak_reaction_nn",
                    "peak_phase_teeth",
                    "delivery_fraction",
                )
            ),
            item.get("contact_error"),
            flush=True,
        )


if __name__ == "__main__":
    main()
