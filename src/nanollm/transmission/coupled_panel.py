"""Measure two releases under the exact motor and support study installations."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint

from . import coupled, radial_panel
from . import torque_panel as motor

PLAN = Path("configs/coupled.json")
ROOT = Path("runs/coupled")
read = motor.read


def setup():
    support, prior, designs = radial_panel.setup()
    cfg = read(PLAN)
    if (
        Path(cfg["torque"]) != motor.PLAN
        or Path(cfg["radial"]) != radial_panel.PLAN
        or cfg["stiffness_n_m"] != support["settings"]["primary_n_m"]
        or cfg["zeta"] != support["settings"]["zeta"]
        or cfg["starts"] != ["warm", "rest"]
        or cfg["version"] != "torque-and-support-v1"
    ):
        raise ValueError("Incompatible paired protocols")
    files = (
        PLAN,
        Path(__file__),
        Path(coupled.__file__),
        coupled.LIBRARY,
        Path(coupled.__file__).with_suffix(".c"),
    )
    proof = dict(
        settings=cfg,
        support=support,
        files={p.name: digest(p) for p in files},
    )
    return proof, prior, designs


def scheduled(proof, prior):
    for arm, c, resolution, _ in radial_panel.scheduled(proof["support"], prior):
        labels = {mode: proof["settings"]["stiffness_n_m"] for mode in proof["settings"]["starts"]}
        if c["start"] == proof["settings"]["control_start"] and resolution == "regular":
            labels.update({f"{mode}_locked": None for mode in tuple(labels)})
        yield arm, c, resolution, labels


def check_limit(data, fixed):
    for field in ("status", "steps", "admissible", "failures"):
        if data[field] != fixed[field]:
            raise ValueError("Different fixed-axis motor verdict")
    if data["status"] == "unseated":
        return 0.0
    worst = 0.0
    for field in (
        "net_work_ev",
        "positive_work_ev",
        "load_work_ev",
        "delta_energy_ev",
        "peak_reaction_nn",
        "driver_turns",
        "follower_turns",
        "peak_phase_teeth",
        "min_r_over_sigma",
        "throughput",
        "late_throughput",
        "delivery_fraction",
    ):
        a, b = data[field], fixed[field]
        if a is None and b is None:
            continue
        if a is None or b is None or not math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-8):
            raise ValueError(f"Different clamped {field}")
        worst = max(worst, abs(a - b) / max(1.0, abs(a), abs(b)))
    if any(data[k] for k in ("mount_heat_ev", "min_travel_angstrom", "max_travel_angstrom")):
        raise ValueError("Unexpected motion in clamped control")
    return worst


def verify(data, inputs, labels, control):
    trials = data["trials"]
    if (
        data["inputs"] != inputs
        or set(trials) != set(labels)
        or data["sha256"] != fingerprint(dict(inputs=inputs, trials=trials))
    ):
        raise ValueError("Changed combined trial")
    errors = []
    for label, t in trials.items():
        mode = label.removesuffix("_locked")
        fixed = control[mode]
        if (
            t["stiffness_n_m"] != labels[label]
            or t["cold"] != (mode == "rest")
            or t.get("reason") != fixed.get("reason")
            or t.get("initial_phase_teeth") != fixed.get("initial_phase_teeth")
            or any(
                t[k] != fixed[k]
                for k in (
                    "torque_pn_nm",
                    "request",
                    "dt_ps",
                    "clock",
                    "pitches",
                    "span_angstrom",
                    "axial_angstrom",
                    "driver_inertia_ev_ps2",
                    "follower_inertia_ev_ps2",
                    "target_driver_rad_ps",
                    "requested_steps",
                    "gain",
                    "ideal_work_ev",
                    "drag_ev_ps",
                )
            )
        ):
            raise ValueError("Changed torque, speed, release or installation")
        if labels[label] is None:
            errors.append(check_limit(t, fixed))
    return errors


def measure(root, proof, prior, designs, *, workers=0, stop=None):
    if not 0 <= workers <= 6 or (stop is not None and stop < 1):
        raise ValueError("Invalid worker count or stop")
    lock = root / "study.json"
    if workers and not lock.exists():
        atomic_json(lock, proof)
    if read(lock) != proof:
        raise ValueError("Changed study protocol")
    study_sha = digest(lock)
    cfg = prior["plan"]

    def one(job):
        arm, c, res, labels = job
        case = c["case"]
        file = motor.path(root, arm, case, res)
        source = motor.path(motor.ROOT, arm, case, res)
        control = read(source)
        inputs = dict(study=proof["support"]["source"], label=arm, case=case, resolution=res)
        motor.check_block(control, inputs, cfg)
        inputs.update(study=study_sha, prior=digest(source))
        if workers and not file.exists():
            mesh, mount, _ = designs[arm]
            request = motor.schedule(cfg, c, res)
            trials = {
                label: coupled.run(
                    mesh,
                    mount,
                    request,
                    stiffness=k,
                    zeta=proof["settings"]["zeta"],
                    pitches=cfg["pitches"],
                    cold=label.startswith("rest"),
                )[0]
                for label, k in labels.items()
            }
            data = dict(inputs=inputs, trials=trials)
            atomic_json(file, dict(**data, sha256=fingerprint(data)))
        data = read(file)
        errors = verify(data, inputs, labels, control["trials"])
        return (arm, case, res), data["trials"], digest(file), errors

    records = {}
    hashes = []
    checks = []
    jobs = list(scheduled(proof, prior))[:stop]
    with ThreadPoolExecutor(max_workers=workers or 1) as pool:
        for i, (key, results, sha, errors) in enumerate(pool.map(one, jobs), 1):
            records[key] = results
            hashes.append(sha)
            checks.extend(errors)
            if i == 1 or i % 24 == 0 or i == len(jobs):
                print("Combined", i, "/", len(jobs), flush=True)
    if len(records) != len(jobs):
        raise ValueError("Repeated installation")
    return records, dict(
        measurements=fingerprint(hashes),
        fixed=len(checks),
        max_relative_error=max(checks, default=None),
    )
