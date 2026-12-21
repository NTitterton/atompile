"""Repeat measured installations on passively sliding output supports."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint

from . import radial
from . import torque_panel as motor

PLAN = Path("configs/radial.json")
ROOT = Path("runs/radial")
read = motor.read


def setup():
    settings = read(PLAN)
    if (
        Path(settings["protocol"]) != motor.PLAN
        or settings["stroke_angstrom"] != radial.STROKE
        or settings["version"] != "passive-support-panel-v1"
    ):
        raise ValueError("Wrong radial protocol")
    cfg = read(motor.PLAN)
    designs = motor.systems(cfg)
    prior = motor.study(cfg, designs)
    if read(motor.ROOT / "study.json") != prior:
        raise ValueError("Different original simulation or geometry")
    files = (
        Path(__file__),
        Path(radial.__file__),
        radial.LIBRARY,
        Path(radial.__file__).with_suffix(".c"),
        PLAN,
    )
    return (
        dict(
            settings=settings, source=fingerprint(prior), files={p.name: digest(p) for p in files}
        ),
        prior,
        designs,
    )


def fixed(data, limit):
    """Use the recorded fixed-rate trajectory with the original geometric constraints."""
    if data["status"] == "unseated":
        return dict(
            status=data["status"],
            reason=data["reason"],
            steps=0,
            admissible=False,
            accurate=False,
            failures=["unseated"],
            credit=0.0,
        )
    y = data["delivery_fraction"]
    e = data["energy_error_fraction"]
    accurate = (
        data["status"] == "completed"
        and y is not None
        and 0 <= y <= 1 + 2 * e + 1e-8
        and e <= 0.005
    )
    valid = (
        accurate
        and abs(data["ratio_fraction"] - 1) <= 0.05
        and data["min_r_over_sigma"] >= 0.68
        and data["peak_phase_teeth"] <= 0.30
        and data["peak_reaction_nn"] <= limit
    )
    fields = (
        "status",
        "steps",
        "initial_phase_teeth",
        "ratio_fraction",
        "positive_work_ev",
        "load_work_ev",
        "net_work_ev",
        "delivery_fraction",
        "energy_error_fraction",
        "energy_error_ev",
        "delta_energy_ev",
        "peak_reaction_nn",
        "peak_phase_teeth",
        "min_r_over_sigma",
        "dt_ps",
        "elapsed_ps",
    )
    return dict(
        **{k: data[k] for k in fields},
        accurate=accurate,
        admissible=valid,
        credit=min(y, 1.0) if valid else 0.0,
        peak_driver_nn=data["peak_reaction_nn"],
        peak_follower_nn=data["peak_reaction_nn"],
        min_travel_angstrom=0.0,
        max_travel_angstrom=0.0,
        rms_travel_angstrom=0.0,
        mount_heat_ev=0.0,
    )


def check_control(saved, locked):
    if any(saved[k] != locked[k] for k in ("status", "steps", "admissible", "accurate")):
        raise ValueError("The new fixed limit changed the motor control")
    if saved["status"] == "unseated":
        if saved["reason"] != locked["reason"]:
            raise ValueError("Different seating failure")
        return 0.0
    diffs = []
    for k in (
        "initial_phase_teeth",
        "ratio_fraction",
        "load_work_ev",
        "positive_work_ev",
        "net_work_ev",
        "delta_energy_ev",
        "peak_reaction_nn",
        "peak_phase_teeth",
        "min_r_over_sigma",
    ):
        x, y = saved[k], locked[k]
        if not math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-8):
            raise ValueError(f"Different fixed-axis {k} ({x}, {y})")
        diffs.append(abs(x - y) / max(1.0, abs(x), abs(y)))
    return max(diffs)


def reference(proof, cfg, case, res, name):
    file = motor.path(motor.ROOT, name, case["case"], res)
    source = dict(study=proof["source"], label=name, case=case["case"], resolution=res)
    original = read(file)
    motor.check_block(original, source, cfg)
    return fixed(original["trials"]["prescribed"], cfg["support_nn"]), digest(file)


def scheduled(proof, prior):
    tested = proof["settings"]
    for c in prior["cases"]:
        for res in ("regular", "refine"):
            if res == "refine" and not c["refine"]:
                continue
            for name in prior["designs"]:
                choices = {str(k): k for k in tested["stiffness_n_m"]}
                if c["start"] == tested["crosscheck_tooth"] and res == "regular":
                    choices["check"] = None
                yield name, c, res, choices


def verify(data, inputs, choices, control):
    if (
        data["inputs"] != inputs
        or set(data["trials"]) != set(choices)
        or data["sha256"] != fingerprint(dict(inputs=inputs, trials=data["trials"]))
    ):
        raise ValueError("Changed support trial or schedule")
    for name, t in data["trials"].items():
        if (
            t["stiffness_n_m"] != choices[name]
            or t.get("initial_phase_teeth") != control.get("initial_phase_teeth")
            or t.get("reason") != control.get("reason")
            or t["cold"]
        ):
            raise ValueError("Changed release from the radial clamp")
        if name == "check":
            check_control(control, t)


def collect(root, proof, prior, designs, *, workers=0, stop=None):
    if not 0 <= workers <= 6 or stop is not None and stop < 1:
        raise ValueError("Expected at most six support workers and a positive stop")
    lock = root / "study.json"
    if not lock.exists() and workers:
        atomic_json(lock, proof)
    if read(lock) != proof:
        raise ValueError("Changed passive support protocol")
    cfg = prior["plan"]
    key = digest(lock)
    settings = proof["settings"]

    def one(job):
        name, c, res, choices = job
        i = c["case"]
        file = motor.path(root, name, i, res)
        control, ref = reference(proof, cfg, c, res, name)
        inputs = dict(study=key, label=name, case=i, resolution=res, prior=ref)
        if not file.exists() and workers:
            mesh, mount, _ = designs[name]
            request = motor.schedule(cfg, c, res)
            trials = {
                label: radial.run(
                    mesh, mount, request, stiffness=k, zeta=settings["zeta"], pitches=cfg["pitches"]
                )[0]
                for label, k in choices.items()
            }
            data = dict(inputs=inputs, trials=trials)
            atomic_json(file, dict(**data, sha256=fingerprint(data)))
        data = read(file)
        verify(data, inputs, choices, control)
        return (name, i, res), dict(fixed=control, **data["trials"]), digest(file)

    jobs = list(scheduled(proof, prior))[:stop]
    table = {}
    hashes = []
    with ThreadPoolExecutor(max_workers=workers or 1) as pool:
        for i, (slot, results, record) in enumerate(pool.map(one, jobs), 1):
            table[slot] = results
            hashes.append(record)
            if i == 1 or i % 24 == 0 or i == len(jobs):
                print("Supports", i, "/", len(jobs), flush=True)
    if len(table) != len(jobs):
        raise ValueError("Repeated radial trial")
    return table, fingerprint(hashes)
