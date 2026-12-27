"""Recheck three frozen mountings with both shafts free to accelerate."""

from __future__ import annotations

import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile import torque as audit
from atompile.fetch import digest
from nanollm.gears import duty, dynamics, joint, tandem
from nanollm.gears.tournament import fingerprint
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from nanollm.rival import evaluation as ev
from nanollm.rival import game, league
from nanollm.transmission import torque

from . import permanent

CONFIG = Path("configs/fixed-torque.json")
PIN = "f029f471f274c43af592b395f7a24137eb2afff97251459c0cd3f5932417c3e2"
ROOT = Path("runs/fixed-torque")
LABELS = ("trained", "original", "rule")
PANELS = ("test", "refine", "endurance")


def settings():
    cfg = json.loads(CONFIG.read_bytes())
    if (
        digest(CONFIG) != PIN
        or list(cfg["choices"]) != list(LABELS)
        or list(cfg["panels"]) != list(PANELS)
        or sum(row[0] * 4 * len(LABELS) for row in cfg["panels"].values()) != cfg["launches"]
    ):
        raise ValueError("Different motor comparison")
    return cfg


def sources():
    path = Path(torque.__file__).parent
    files = [Path(p.__file__) for p in (duty, torque, audit, permanent)]
    files.extend([Path(__file__), path / "torque.c", path / "chain.c"])
    return {str(p.parent.name + "/" + p.name): digest(p) for p in files}


def plan(stage):
    cfg = settings()
    if stage not in PANELS:
        raise ValueError("Unknown motor panel")
    doc = permanent.locked(permanent.SEAL, cfg["selection"])
    picks = {k: doc["deployments"][k] for k in LABELS}
    builds = [game.Build(*v) for v in picks.values()]
    original, _, installations = permanent.panel(stage, doc)
    mode = game.settings()[stage]
    if (
        picks != cfg["choices"]
        or len(set(builds)) != len(LABELS)
        or any(b.program[:2] != [0, 59] for b in builds)
        or cfg["panels"][stage] != [len(installations), mode["pitches"], mode["dt"]]
        or game.settings()["duty"]["support"] != 8
    ):
        raise ValueError("Changed mechanical conditions")
    spec = dict(
        protocol=PIN,
        stage=stage,
        choices=picks,
        mode=mode,
        conditions=[s.vector for s in installations],
        parent=fingerprint(original),
        sources=sources(),
        columns=list(torque.COLUMNS),
    )
    return spec, builds, installations


def host():
    return dict(launch=league.identity(), binary=digest(torque.LIBRARY))


def prepare(build, case, mode):
    pair = joint.pair((build.driver, build.follower))
    mount = tandem.Mount(build.span, build.axial, build.clock)
    req = duty.Duty(
        (case["load_pn_nm"],),
        case["pitch_ps"],
        mode["dt"],
        game.settings()["duty"]["support"],
        case["start"],
        case["span_delta"],
        case["axial_delta"],
        case["scale"],
    )
    return pair, mount, req


def check_dynamics(trace, result):
    """Before downsampling independently check every kick, drift and brake impulse."""
    h = result["dt_ps"]
    ia, ib = result["driver_inertia_ev_ps2"], result["follower_inertia_ev_ps2"]
    drive = result["torque_pn_nm"] / EV_TO_PN_NM
    decay = math.exp(-h * result["drag_ev_ps"] / ib)
    x, y, u, v, work = trace[:, 1:6].T
    a, b = trace[:, 10:12].T
    umid = u[:-1] + h * (a[:-1] + drive) / (2 * ia)
    vmid = v[:-1] + h * b[:-1] / (2 * ib)
    for real, expected in (
        (u[1:], umid + h * (a[1:] + drive) / (2 * ia)),
        (v[1:], vmid * decay + h * b[1:] / (2 * ib)),
        (np.diff(x), h * umid),
        (np.diff(y), 0.5 * h * vmid * (1 + decay)),
        (np.diff(work), 0.5 * ib * vmid**2 * (1 - decay**2)),
    ):
        if not np.allclose(real, expected, atol=2e-11, rtol=1e-10):
            raise ValueError("Wrong drive impulse, angle or dissipation")


def regular(result):
    """Four intervals per nominal pitch plus start, observed middle and stop."""
    n, p = result["requested_steps"], result["pitches"] * 4
    end = result["steps"]
    return {k * n // p for k in range(p + 1) if k * n // p <= end} | {end // 2, end}


def peaks(z):
    return (
        int(np.argmax((z[:, 7:10] ** 2).sum(axis=1))),
        int(np.argmin(z[:, 12])),
        int(np.argmax(abs(z[:, 13]))),
        int(np.argmax(abs(z[:, 3]))),
    )


def sample(result, trace):
    if trace is None:
        if result["status"] != "unseated":
            raise ValueError("Missing moving trace")
        return dict(result=result, steps=[], motion=[])
    check_dynamics(trace, result)
    indices = sorted(regular(result) | set(peaks(trace)))
    return dict(result=result, steps=indices, motion=trace[indices].tolist())


def launch(build, case, mode):
    pair, mount, req = prepare(build, case, mode)
    result, z = torque.run(
        pair, mount, req, pitches=mode["pitches"], cold=case["cold"], gain=1.0, record=True
    )
    return sample(result, z)


def check_samples(row, mesh, request, *, contacts):
    m = row["result"]
    steps = row["steps"]
    if m["status"] == "unseated":
        if steps or row["motion"]:
            raise ValueError("Unseated pair has motion")
        return None
    z = np.asarray(row["motion"], dtype=float)
    if (
        not steps
        or not all(type(v) is int for v in steps)
        or z.shape != (len(steps), len(torque.COLUMNS))
        or not np.isfinite(z).all()
        or steps != sorted(regular(m) | {steps[k] for k in peaks(z)})
        or steps[0] != 0
        or steps[-1] != m["steps"]
        or not 0 <= steps[-1] <= m["requested_steps"]
        or np.any(np.diff(z[:, 5]) < 0)
    ):
        raise ValueError("Incomplete measurement grid")
    t, x, y, u, v, work, e = z[:, :7].T
    target = m["target_driver_rad_ps"]
    ideal = -target * m["ratio"]
    phase = (
        x / mesh.driver.period
        + (y - (math.pi + mesh.follower.period * (m["clock"] + 0.5))) / mesh.follower.period
    )
    if (
        not np.allclose(t, np.asarray(steps) * m["dt_ps"], atol=1e-10, rtol=0)
        or not np.allclose(phase, z[:, 13], atol=1e-11, rtol=0)
        or np.any(z[:, 12] < 0)
        or np.any(z[:-1, 12] < 0.62)
        or np.any(abs(phase[:-1]) > 0.45)
    ):
        raise ValueError("Inconsistent phase, duration or stopping point")
    for value, want in (
        (x[0], 0.0),
        (work[0], 0.0),
        (phase[0], m["initial_phase_teeth"]),
        (u[0], 0.0 if m["cold"] else target),
        (v[0], 0.0 if m["cold"] else ideal),
        (t[-1], m["elapsed_ps"]),
        (work[-1], m["load_work_ev"]),
        (x[-1] / (2 * math.pi), m["driver_turns"]),
        ((y[-1] - y[0]) / (2 * math.pi), m["follower_turns"]),
        (np.max(abs(phase)), m["peak_phase_teeth"]),
        (np.min(z[:, 12]), m["min_r_over_sigma"]),
        (np.max(abs(u / target)), m["peak_speed_ratio"]),
        (np.max(np.linalg.norm(z[:, 7:10], axis=1)) * EV_PER_ANGSTROM_TO_NN, m["peak_reaction_nn"]),
        (e[-1] - e[0], m["delta_contact_ev"]),
        (0.5 * m["driver_inertia_ev_ps2"] * (u[-1] ** 2 - u[0] ** 2), m["delta_driver_ev"]),
        (0.5 * m["follower_inertia_ev_ps2"] * (v[-1] ** 2 - v[0] ** 2), m["delta_follower_ev"]),
    ):
        audit.close(value, want)
    if len(steps) > 1:
        mid = steps.index(steps[-1] // 2)
        audit.close(m["late_throughput"], (y[-1] - y[mid]) / ((t[-1] - t[mid]) * ideal))
    if not contacts:
        return None
    poses = np.column_stack(
        [x, y, np.full(len(z), m["span_angstrom"]), np.full(len(z), m["axial_angstrom"])]
    )
    direct = mesh.contacts(poses, scale=request.scale)[:, [0, 1, 2, 3, 4, 5, 7]]
    if not np.allclose(direct, z[:, 6:13], atol=2e-8, rtol=2e-10):
        raise ValueError("Independent contact evaluation disagrees")
    return np.max(abs(direct - z[:, 6:13]), axis=0)


def check(row, build, case, mode, *, contacts=False):
    if set(row) != {"result", "motion", "steps"}:
        raise ValueError("Missing or unexpected measurement")
    m = row["result"]
    pair, mount, req = prepare(build, case, mode)
    mesh, span, axial, clock = duty.prepare(pair, mount, req)
    q = asdict(req)
    q["loads"] = list(req.loads)
    n = mode["pitches"]
    duration = req.pitch_ps * n
    steps = 2 * math.ceil(0.5 * duration / req.dt_ps)
    load = req.loads[0]
    target = math.copysign(mesh.driver.period / req.pitch_ps, load)
    if (
        m["version"] != "constant-torque-v1"
        or m["request"] != q
        or m["cold"] is not case["cold"]
        or m["gain"] != 1.0
        or m["ratio"] != 0.5
        or m["pitches"] != n
        or m["requested_steps"] != steps
        or m["clock"] != clock
        or m["span_angstrom"] != span
        or m["axial_angstrom"] != axial
        or m["torque_pn_nm"] != load / 2
        or m["target_driver_rad_ps"] != target
        or m["dt_ps"] != duration / steps
        or type(m["steps"]) is not int
        or any(type(v) is float and not math.isfinite(v) for v in m.values())
    ):
        raise ValueError("Unpaired input torque or geometry")
    for rotor, key in ((mesh.driver, "driver"), (mesh.follower, "follower")):
        audit.close(m[key + "_inertia_ev_ps2"], rotor.inertia * dynamics.INERTIA_CONVERSION)
    audit.close(m["drag_ev_ps"], abs(load / (target * 0.5)) / EV_TO_PN_NM)
    audit.close(m["ideal_work_ev"], n * abs(load) * math.pi / (8 * EV_TO_PN_NM))
    if m["status"] == "unseated" and m["reason"] not in duty.UNSEATED:
        raise ValueError("Unexpected failure to seat")
    # Reuse the independent v1 score, bounds, work balance and stopping checks.
    reduced = {k: m.get(k) for k in (*audit.RESULTS, "reason")}
    audit.verify(
        {
            **m,
            **reduced,
            "condition": "rest" if m["cold"] else "warm",
            "pitch_ps": req.pitch_ps,
            "support_nn": req.support_nn,
            "load_pn_nm": load,
            "applied_torque_pn_nm": m["torque_pn_nm"],
        }
    )
    return check_samples(row, mesh, req, contacts=contacts)


def verify(row, key, index, builds, stress, mode, *, contacts=False):
    if (
        row["panel"] != key
        or row["index"] != index
        or row["installation"] != stress.vector
        or row["elapsed"] < 0
        or not math.isfinite(row["elapsed"])
        or set(row["measurements"]) != set(LABELS)
    ):
        raise ValueError("Different installation or machine")
    errors = []
    for name, b in zip(LABELS, builds, strict=True):
        for trial, case in zip(row["measurements"][name], stress.trials(), strict=True):
            error = check(trial, b, case, mode, contacts=contacts)
            if error is not None:
                errors.append(error)
    return errors


def execute(root, stage, *, workers=3, stop=None, verify_only=False, reserve=48.0, contacts=False):
    spec, builds, tests = plan(stage)
    key = fingerprint(spec)
    folder = root / stage
    if stop is None:
        stop = len(tests)
    if not 1 <= stop <= len(tests) or not 1 <= workers <= 32 or not 0 < reserve <= 1e5:
        raise ValueError("Invalid panel length, worker count or disk reserve")
    origin = None if verify_only else host()
    errors = []
    total = 0
    with league.lock(folder, verify=verify_only), ThreadPoolExecutor(max_workers=workers) as pool:
        for i, stress in enumerate(tests[:stop]):
            path = ev.record_path(folder, i)
            new = not path.exists()
            if new:
                if verify_only:
                    raise ValueError("Incomplete torque measurements")
                if shutil.disk_usage(folder).free < reserve * 1e9 + 50e6:
                    raise ValueError("Insufficient disk space for a torque panel")
                start = time.monotonic()
                jobs = [
                    pool.submit(launch, b, case, spec["mode"])
                    for b in builds
                    for case in stress.trials()
                ]
                measures = {
                    name: [job.result() for job in jobs[4 * j : 4 * j + 4]]
                    for j, name in enumerate(LABELS)
                }
                row = dict(
                    run=origin,
                    panel=key,
                    index=i,
                    installation=stress.vector,
                    elapsed=time.monotonic() - start,
                    measurements=measures,
                )
            else:
                row = league.restore(path)
                if origin is None:
                    origin = row["run"]
                    league.consistent(origin["launch"])
                if row["run"] != origin:
                    raise ValueError("Do not mix torque runs across numerical builds")
            errors.extend(verify(row, key, i, builds, stress, spec["mode"], contacts=contacts))
            total += sum(len(v["motion"]) for group in row["measurements"].values() for v in group)
            if new:
                league.store(path, row)
                print(stage, i + 1, "of", stop, "12 launches", round(row["elapsed"], 2), flush=True)
        if stop == len(tests) and len(list(folder.glob("installation-*.json.gz"))) != stop:
            raise ValueError("Unexpected records outside planned panel")
    print("verified", stage, stop, total, key, flush=True)
    if contacts:
        print(
            "Maximum absolute differences in energy, 3 forces, 2 torques, reduced distance",
            (np.max(errors, axis=0).tolist() if errors else []),
            flush=True,
        )
    return dict(plan=key, host=origin, measured=total)
