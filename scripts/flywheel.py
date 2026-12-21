"""Paired 4:1 inertia experiment. The added rotor is rigidly keyed to the input shaft."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
import reducer_probe as probe
from reducer_turns import STEPS, TurnPoint

from atompile.fetch import atomic_json, digest
from atompile.rotors import ReducerRig, Rig
from nanollm.gears import beam, tandem
from nanollm.gears.large import Mount
from nanollm.gears.parts import Mesh, Rotor
from nanollm.geometry import Atoms
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.transmission import coupled

# In this study it is the mass, and not the teeth, of the third input rotor that matters.
CASES = {
    "A": probe.Design(122.75, 0.0, 9, 0.5, 1620, 1.2),
    "B": probe.Design(121.25, 0.0, 15, 0.5, 1620, 1.4),
    "C": probe.Design(122.5, 7.0, 9, 0.5, 1080, 1.3),
}


@dataclass(frozen=True)
class Trial:
    name: str
    design: probe.Design
    wheel: str
    dt: float = 0.02
    pitches: int = 32
    setup: int = 0
    start: int = 0
    dx: float = 0.0
    dz: float = 0.0
    scale: float = 1.0

    @property
    def condition(self):
        if self.setup == 0:
            return "nominal"
        if 1 <= self.setup <= 4:
            return "mount"
        if 5 <= self.setup <= 6:
            return "overload"
        if 7 <= self.setup <= 8:
            return "reverse"
        raise ValueError("Unknown installation")

    def request(self):
        load = self.design.load
        pitch = self.design.pitch
        if self.condition == "overload":
            load = round(load * 1.2)
            pitch = 120
        if self.condition == "reverse":
            load = -load
        return TurnPoint((load,), pitch, self.dt, 8, self.start, self.dx, self.dz, self.scale)


def pilot(short):
    """Rebuild the two exploratory series in the same order as the initial measurements."""
    for name, base in CASES.items():
        for tracks, wheel, gain in product(
            (2, 1) if short else (2,),
            ("S32", "S16", "none") if short else ("S32",),
            (1.0, 1.1) if short else (1.2, 1.3, 1.4, 1.5),
        ):
            case = replace(base, gain=gain, stagger=0.5 if tracks == 2 else None)
            yield Trial(name, case, wheel, pitches=8 if short else 32)


def comparison():
    for dt, name, wheel in product(STEPS, CASES, ("S32", "none")):
        yield Trial(name, CASES[name], wheel, dt)
    rng = np.random.default_rng(991031)
    for slot in range(1, 9):
        shift = dict(
            start=int(rng.integers(4)) * 2 + 1,
            dx=round(float(rng.uniform(-0.25, 0.25)), 6),
            dz=round(float(rng.uniform(-0.9, 0.9)), 6),
            scale=round(float(rng.uniform(0.99, 1.01)), 6),
        )
        for dt, name, wheel in product(
            (0.02, 0.01) if slot in (1, 5, 7) else (0.02,), CASES, ("S32", "none")
        ):
            yield Trial(name, CASES[name], wheel, dt, setup=slot, **shift)


@dataclass(frozen=True)
class Active(Rotor):
    """Only active sites enter the neighbor list. Kinetic energy uses every input site."""

    extra: float

    @property
    def inertia(self):
        return super().inertia + self.extra


def add_wheel(mesh, wheel, axial, *, height=-100.0):
    """Validate the omitted contacts by an axial bound independent of angle and translation."""
    a, b = mesh.driver, mesh.follower
    disk = wheel.atoms.shifted((0.0, 0.0, height))
    gap = float(
        min(a.atoms.xyz[:, 2].min(), b.atoms.xyz[:, 2].min() + axial) - disk.xyz[:, 2].max()
    )
    if not gap > 3 * 3.4 * 1.05:
        raise ValueError("No guaranteed clearance for the extra rotor")
    sites = Atoms(np.r_[a.atoms.numbers, disk.numbers], np.vstack((a.atoms.xyz, disk.xyz)))
    full = Rotor(
        a.key + "+" + wheel.key,
        a.teeth,
        sites,
        np.vstack((a.bonds, wheel.bonds + len(a.atoms))),
        a.origin,
    )
    active = Active(a.key, a.teeth, a.atoms, a.bonds, a.origin, wheel.inertia)
    if not math.isclose(full.inertia, active.inertia, rel_tol=2e-14):
        raise ValueError("Full and reduced driver have different moments")
    return Mesh(active, b), Mesh(full, b), gap


class Bench:
    def __init__(self, snapshot, pin):
        main = ReducerRig(snapshot, sha256=pin)
        self.meshes = probe.meshes(main, {9, 15})
        self.wheels = {
            "S16": Rig(snapshot, sha256=pin).part("S16", 0).part,
            "S32": main.part("S32", 0).part,
        }
        self.pin = main.sha256

    def machine(self, t):
        """Re-index first so the generic reorientation cannot discard passive inertia."""
        d = t.design
        q = t.request()
        mesh = self.meshes[d.program]
        if d.stagger is not None:
            mesh = tandem.assemble(
                mesh,
                tandem.Mount(
                    d.span, d.axial, 0, second=-d.axial, stagger=d.stagger, separation=100.0
                ),
            )
        if t.start:
            mesh = Mesh(beam.reorient(mesh.driver, mesh.driver.period * t.start), mesh.follower)
        mount = Mount(d.span, d.axial, (-t.start) % mesh.follower.teeth)
        if t.wheel == "none":
            active, whole, gap = mesh, mesh, None
        else:
            wheel = self.wheels[t.wheel]
            if t.start:
                wheel = beam.reorient(wheel, mesh.driver.period * t.start)
            active, whole, gap = add_wheel(mesh, wheel, d.axial + t.dz)
        return active, whole, gap, mount, replace(q, start=0)

    def measure(self, t):
        active, whole, gap, mount, q = self.machine(t)
        m, _ = coupled.run(
            active, mount, q, pitches=t.pitches, gain=t.design.gain, cold=t.condition == "reverse"
        )
        return dict(
            trial=asdict(t),
            condition=t.condition,
            axial_gap=gap,
            atoms=len(whole.driver.atoms) + len(whole.follower.atoms),
            passive_sites=len(whole.driver.atoms) - len(active.driver.atoms),
            run=m,
        )

    def proof(self, t):
        """Reintegrate with the full unpruned geometry and direct all-site contacts."""
        active, whole, gap, mount, q = self.machine(t)
        m, trace = coupled.run(active, mount, q, pitches=1, gain=t.design.gain, record=True)
        if trace is None or len(trace) < 65:
            raise ValueError("Missing diagnostic trajectory")
        ia = m["driver_inertia_ev_ps2"]
        ib = m["follower_inertia_ev_ps2"]
        mass = m["mass_ev_ps2_a2"]
        dt = m["dt_ps"]
        output = active.follower
        w = m["target_driver_rad_ps"]
        p = (
            m["span_angstrom"],
            m["axial_angstrom"],
            q.scale,
            active.driver.period,
            output.period,
            math.pi + output.period * (mount.clock + 0.5),
            m["initial_phase_teeth"],
            dt,
            ia,
            ib,
            math.exp(-dt * m["drag_ev_ps"] / ib),
            m["torque_pn_nm"] / EV_TO_PN_NM,
            w,
            -w * active.ratio,
            mass,
            m["spring_ev_a2"],
            math.exp(-dt * m["damping_ev_ps_a2"] / mass),
            m["stroke_angstrom"],
        )
        reference = coupled.integrate(whole, p, 64, direct=True)
        if not np.allclose(reference, trace[:65], rtol=1e-8, atol=1e-9):
            raise ValueError("Explicit and reduced trajectories differ")
        return dict(
            name=t.name,
            passive=t.wheel,
            axial_gap=gap,
            full_inertia=whole.driver.inertia,
            reduced_inertia=active.driver.inertia,
            observations=len(reference),
            max_abs_delta=dict(
                zip(
                    coupled.COLUMNS,
                    np.abs(reference - trace[:65]).max(axis=0).tolist(),
                    strict=True,
                )
            ),
        )


def extensions(results):
    for name, case in CASES.items():
        for wheel in ("S32", "none"):
            rows = [
                r
                for r in results
                if r["trial"]["name"] == name
                and r["trial"]["wheel"] == wheel
                and r["condition"] == "nominal"
            ]
            if len(rows) != 3 or {r["trial"]["dt"] for r in rows} != set(STEPS):
                raise ValueError("Missing nominal tests")
            if all(r["run"]["admissible"] for r in rows):
                for arm in ("S32", "none"):
                    yield Trial(name, case, arm, dt=0.01, pitches=96)
                break


def run(bench, trials, folder, workers):
    context = dict(
        snapshot=bench.pin,
        code={
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(probe.__file__),
                Path(__file__).with_name("reducer_turns.py"),
                Path(coupled.__file__),
                coupled.LIBRARY,
            )
        },
    )

    def one(t):
        key = dict(context, trial=asdict(t))
        token = probe.reducer.fingerprint(key)
        path = folder / (token + ".json")
        if path.exists():
            saved = json.loads(path.read_bytes())
            if saved["key"] != key or saved["result"]["trial"] != asdict(t):
                raise ValueError("Incompatible cached trial")
            return saved["result"]
        result = bench.measure(t)
        atomic_json(path, dict(key=key, result=result))
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(one, trials):
            t = row["trial"]
            m = row["run"]
            print(
                t["name"],
                t["setup"],
                t["dt"],
                t["wheel"],
                round(m.get("late_throughput") or 0.0, 3),
                round(m.get("peak_reaction_nn") or 0.0, 3),
                m["failures"] or "pass",
                flush=True,
            )
            yield row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--runs", type=Path, default=Path("runs/flywheel"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("short", "pilot", "paired", "proof"), default="paired")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if not 1 <= a.workers <= 8 or any(
        p.resolve().is_relative_to(a.snapshot.resolve()) for p in (a.out, a.runs)
    ):
        ap.error("Use one to eight workers and write outside the snapshot")
    bench = Bench(a.snapshot, a.sha256)
    proofs = [bench.proof(Trial(name, d, w)) for name, d in CASES.items() for w in ("S32", "S16")]
    print("Full-geometry force and trajectory checks passed", flush=True)
    source = dict(
        snapshot=a.sha256,
        script=digest(Path(__file__)),
        kernel=digest(coupled.LIBRARY),
        proofs=proofs,
    )
    if a.mode == "proof":
        atomic_json(a.out, source)
        return
    trials = list(comparison() if a.mode == "paired" else pilot(a.mode == "short"))
    rows = list(run(bench, trials, a.runs, a.workers))
    if a.mode == "paired":
        rows.extend(run(bench, list(extensions(rows)), a.runs, a.workers))
    atomic_json(a.out, dict(source, mode=a.mode, rows=rows))


if __name__ == "__main__":
    main()
