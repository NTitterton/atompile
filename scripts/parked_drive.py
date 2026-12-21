"""Hold the motor and drive geometry fixed and vary only the unloaded starting angle."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import feedback as fb
import feedback_results as energy
import numpy as np
import reducer_match as base

from atompile.fetch import digest
from nanollm.gears import beam
from nanollm.gears.tournament import fingerprint

PLAN = Path("configs/parked-drive.json")
RUNS = Path("runs/parked-drive")
PHASES = ("calibration", "test", "jitter", "duration")


def settings():
    cfg = base.read(PLAN)
    old = base.setup()
    if (
        cfg["version"] != "parked-drive-v1"
        or cfg["parent"] != old["version"]
        or cfg["snapshot"] != old["snapshot"]
        or cfg["wheel"] != old["wheel"]
        or cfg["cases"] != {"original": 0, "quarter": 0.25}
        or cfg["starts"] != [1, 3, 5, 7]
        or cfg["calibration"]["offsets"] != [i / 8 for i in range(-4, 5)]
        or cfg["load_pn_nm"] != old["commands"][-1]
        or cfg["limit_nn"] != 8
        or (*cfg["layout"], cfg["layout"][-1], cfg["layout"][-1]) not in base.policies(old, "fixed")
    ):
        raise ValueError("Expected a fixed layout and the locked starting positions")
    return cfg


def frames(cfg, phase):
    if phase not in PHASES:
        raise ValueError("Invalid parking stage")
    fit = phase == "calibration"
    obj = cfg["calibration" if fit else "test"]
    rng = np.random.default_rng(obj["seed"])
    draws = cfg["mount"]
    cases = []
    if fit:
        prior = base.frames(base.setup(), "development")
        cases = [prior[i] for i in obj["known"]]
        starts = (int(rng.choice(cfg["starts"])) for _ in range(obj["new_draws"]))
    else:
        starts = cfg["starts"] * obj["draws_per_tooth"]

    def noise(limit):
        return round(float(rng.uniform(-limit, limit)), 6)

    for tooth in starts:
        cases.append(
            base.drive.Trial(
                "B",
                base.drive.fw.CASES["B"],
                cfg["wheel"],
                setup=7,
                start=tooth,
                dx=noise(draws["span"]),
                dz=noise(draws["axial"]),
                scale=round(1.0 + noise(draws["scale"]), 6),
            )
        )
    if len(cases) != (9 if fit else 32) or len(set(cases)) != len(cases):
        raise ValueError("Missing or duplicate installations")
    return cases


@dataclass(frozen=True)
class Placement:
    offset: float
    error: float
    task: tuple

    @property
    def experiment(self):
        return fb.Experiment("scheduled", fb.OPEN, self.task)

    def contract(self):
        return dict(**self.experiment.contract(), offset=self.offset, parking_error=self.error)


def schedule(cfg, phase, choice=None):
    spec = cfg[phase]
    if phase == "calibration":
        if choice is not None:
            raise ValueError("No decision before calibration")
        options = spec["offsets"]
    else:
        if choice not in cfg["calibration"]["offsets"]:
            raise ValueError("Missing calibrated angle")
        options = list(dict.fromkeys([*cfg["cases"].values(), choice]))
    cases = frames(cfg, phase)
    which = spec.get("indices", range(len(cases)))
    errors = np.zeros(len(cases))
    if phase == "jitter":
        lim = spec["max_error_teeth"]
        errors = np.random.default_rng(spec["seed"]).uniform(-lim, lim, len(cases)).round(6)
    for dt in spec["dt_ps"]:
        for i in which:
            t = base.job(cfg["layout"], i, cases[i], dt, spec["pitches"])
            q = t[2].request()
            if q.loads != (cfg["load_pn_nm"],) or q.pitch_ps != cfg["pitch_ps"]:
                raise ValueError("Changed command")
            for angle in options:
                yield Placement(angle, float(errors[i]), t)


class Fixture:
    def __init__(self, bench, offset):
        if not -0.525 <= offset <= 0.525:
            raise ValueError("Invalid parking angle")
        self.bench, self.offset = bench, offset

    def machine(self, t):
        active, whole, gap, mount, q = self.bench.machine(t)
        if self.offset:
            da = self.offset * active.driver.period
            db = -self.offset * active.follower.period
            a = active.driver
            # Retain the passive wheel's inertia in the reduced contact calculation.
            part = replace(a, atoms=beam.reorient(a, da).atoms)
            b = beam.reorient(active.follower, db)
            active = replace(active, driver=part, follower=b)
            whole = replace(whole, driver=beam.reorient(whole.driver, da), follower=b)
        if not math.isclose(whole.driver.inertia, active.driver.inertia, rel_tol=2e-14):
            raise ValueError("Passive rotor lost during parking")
        return active, whole, gap, mount, q


def measure(bench, j):
    (k, z, g), _, t = j.task
    active, whole, gap, mount, q = Fixture(bench, j.offset + j.error).machine(t)
    m, tr = fb.motor.run(
        active,
        mount,
        q,
        fb.motor.Governor(*fb.OPEN),
        stiffness=k,
        zeta=z,
        gain=g,
        cold=True,
        pitches=t.pitches,
        record=True,
    )
    r = dict(
        **j.contract(),
        run=m,
        condition=t.condition,
        axial_gap=gap,
        atoms=len(whole.driver.atoms) + len(whole.follower.atoms),
        passive_sites=len(whole.driver.atoms) - len(active.driver.atoms),
    )
    if tr is None:
        return r
    # Verify the unloaded contact on both complete rotors before the first impulse.
    position = [tr[0, 1], tr[0, 2], m["span_angstrom"], m["axial_angstrom"]]
    contact = whole.contacts(position, scale=q.scale)
    if (tr[0, [3, 4, 14, 15]] != 0).any():
        raise ValueError("Preloaded shaft, motion or spring")
    r.update(
        initial_contact_ev=float(tr[0, 6]),
        contact_check=float(np.max(np.abs(contact[[0, 1, 2, 3, 4, 5, 7]] - tr[0, 6:13]))),
        first_pitch_progress=float(
            (tr[min(m["steps"], round(q.pitch_ps / t.dt)), 2] - tr[0, 2]) / whole.follower.period
        ),
    )
    if t.pitches == 96 and m["status"] == "completed":
        r["peaks"] = base.drive.fine.peaks(whole, tr[:, :-1], m)
    return r


def check(j, r):
    fb.check(j.experiment, r)
    m = r["run"]
    energy.verify_work(m)
    if (
        r["offset"] != j.offset
        or r["parking_error"] != j.error
        or not m["cold"]
        or m["bias_torque_pn_nm"] != -567
        or not math.isclose(m["span_angstrom"], j.task[2].design.span + j.task[2].dx)
        or not math.isclose(m["axial_angstrom"], j.task[2].design.axial + j.task[2].dz)
    ):
        raise ValueError("Changed parking, mounting or drive")
    names = ("initial_contact_ev", "first_pitch_progress", "contact_check")
    if m["status"] == "unseated":
        if any(k in r for k in names):
            raise ValueError("No motion when unseated")
    elif not all(math.isfinite(r[k]) for k in names) or not 0 <= r["contact_check"] <= 1e-5:
        raise ValueError("Invalid starting contact")


def choose(cfg, rows):
    rewards = {p: [] for p in cfg["calibration"]["offsets"]}
    for j, r in zip(schedule(cfg, "calibration"), rows, strict=True):
        check(j, r)
        rewards[j.offset].append(base.drive.value(r["run"]))
    grades = [dict(offset=o, values=x, **base.drive.ranking(x)) for o, x in rewards.items()]
    best = max(grades, key=lambda v: (v["robust"], v["mean"], -abs(v["offset"]), -v["offset"]))
    return dict(angle=best["offset"], scores=grades, source=fingerprint(rows))


def plan(cfg, phase, selection):
    jobs = list(schedule(cfg, phase, None if selection is None else selection["angle"]))
    keys = [fingerprint(j.contract()) for j in jobs]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate motion")
    code = {
        **fb.sources(),
        **{
            p.name: digest(p)
            for p in map(Path, (__file__, beam.__file__, energy.__file__, base.audit.__file__))
        },
    }
    return jobs, dict(
        code=code,
        phase=phase,
        protocol=digest(PLAN),
        order=fingerprint(keys),
        selection=fingerprint(selection),
    )


def verified(cfg, phase, selection, record):
    jobs, wanted = plan(cfg, phase, selection)
    meta = record["plan"]
    if (
        wanted != {k: meta[k] for k in wanted}
        or record["id"] != fingerprint(meta)
        or record["sha256"] != fingerprint(record["rows"])
    ):
        raise ValueError("Changed experiment or trial order")
    base.audit.source_checks(cfg, meta, "development")
    for j, r in zip(jobs, record["rows"], strict=True):
        check(j, r)
    return record["rows"]


def run(a):
    cfg = settings()
    root, phase = a.out, a.phase
    selection = None
    if phase != "calibration":
        rows = verified(cfg, "calibration", None, base.read(root / "calibration.json"))
        selection = choose(cfg, rows)
        if phase == "select":
            base.drive.store(root / "selection.json", selection)
            print(phase, selection["angle"], fingerprint(selection))
            return
        if selection != base.read(root / "selection.json"):
            raise ValueError("Wrong angle selected")
    jobs, meta = plan(cfg, phase, selection)
    meta.update(**base.drive.context(cfg), binary=digest(fb.motor.LIBRARY))
    stamp = fingerprint(meta)
    folder = root / "records" / stamp
    print(phase, stamp, len(jobs), "measurements", flush=True)
    if a.plan:
        return
    base.drive.store(folder / "plan.json", meta)
    bench = base.drive.fw.Bench(a.snapshot, cfg["snapshot"])

    def simulate(j):
        path = folder / (fingerprint(j.contract()) + ".json")
        if not path.exists():
            if a.verify:
                raise FileNotFoundError(path)
            r = measure(bench, j)
            check(j, r)
            base.drive.store(path, dict(id=stamp, row=r, sha256=fingerprint(r)))
        data = base.read(path)
        if data["id"] != stamp or data["sha256"] != fingerprint(data["row"]):
            raise ValueError("Changed observation")
        check(j, data["row"])
        return data["row"]

    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, r in enumerate(pool.map(simulate, jobs), 1):
            rows.append(r)
            if i % 6 == 0 or i == len(jobs):
                print(
                    phase,
                    i,
                    "of",
                    len(jobs),
                    sum(r["run"]["admissible"] for r in rows),
                    "passes",
                    flush=True,
                )
    record = dict(plan=meta, id=stamp, sha256=fingerprint(rows), rows=rows)
    verified(cfg, phase, selection, record)
    base.drive.store(root / (phase + ".json"), record)
    print(phase, record["sha256"], sum(r["run"]["steps"] for r in rows), "steps")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=(*PHASES, "select"))
    p.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    p.add_argument("--out", type=Path, default=RUNS)
    p.add_argument("--snapshot", type=Path, default=fb.SNAPSHOT)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.snapshot.resolve()):
        p.error("Separate simulation outputs from the snapshot")
    run(a)
