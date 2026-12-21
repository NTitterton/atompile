"""Three consecutive output revolutions on the largest held-out gear pair."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from . import duty, dynamics, large, parts, tournament

ROOT = Path("runs/long-drive")
PLAN = Path("configs/long-drive.json")
PARENT = Path("reports/large.json")
PLAN_SHA = "b97fe65a5992c038a46b177cd5df527fa2fe797dd0f67f16bf478c893788e62d"
MODES = ("warm", "half", "cold")
SUMS = ("positive_work_ev", "load_work_ev", "net_work_ev", "delta_energy_ev", "elapsed_ps")
MAXIMA = ("peak_reaction_nn", "peak_phase_teeth", "peak_motor_torque_pn_nm")


def settings(plan):
    rng = np.random.default_rng(plan["seed"])
    w = plan["spread"]
    cases = []
    for load in plan["loads"]:
        for start in range(0, 32, 2):
            a, b, c = rng.uniform(-1, 1, 3)
            cases.append(
                dict(
                    setup=len(cases),
                    start=start,
                    load=load,
                    span=round(float(w["span"] * a), 6),
                    axial=round(float(w["axial"] * b), 6),
                    scale=round(float(1 + w["scale"] * c), 6),
                    repeated=start in plan["half_step_and_cold_starts"],
                )
            )
    return cases


def recipe():
    plan = large.read(PLAN)
    if digest(PLAN) != PLAN_SHA or digest(PARENT) != plan["predecessor_sha256"]:
        raise ValueError("Unexpected duration study or original selection")
    old = large.read(PARENT)
    small = large.read(Path("configs/large.json"))
    if (
        old["programs"] != large.arms(small)
        or plan["pair"] != small["pair"]
        or plan["pitches_per_cycle"] != small["pitches"]
    ):
        raise ValueError("Other rotor choices")
    return dict(
        plan=plan,
        programs={a: old["programs"][a] for a in plan["arms"]},
        setups=settings(plan),
        parent=old["recipe"],
        experiment=tournament.version(plan),
        reference=digest(parts.REFERENCE),
        sources={
            Path(n).name: digest(Path(n))
            for n in (
                __file__,
                large.__file__,
                large.retrofit.__file__,
                duty.__file__,
                Path(large.__file__).with_name("mount_report.py"),
            )
        },
    )


def grid(plan, mode):
    if mode not in MODES:
        raise ValueError("Invalid mode")
    dt = plan["stepsize_ps"] / (2 if mode == "half" else 1)
    n = round(plan["pitch_ps"] / dt)
    if n % 10 or abs(n * dt - plan["pitch_ps"]) > 1e-10:
        raise ValueError("Nonintegral stride")
    one = n * plan["pitches_per_cycle"]
    return (
        dt,
        [one * (i + 1) + (n // 2 if mode == "cold" else 0) for i in range(plan["cycles"])],
        n // 10,
    )


def tasks(study):
    for mode in MODES:
        for c in study["setups"]:
            if mode == "warm" or c["repeated"]:
                for name in study["programs"]:
                    yield mode, c["setup"], name


def setup(study, key):
    mode, i, arm = key
    plan = study["plan"]
    c = study["setups"][i]
    if c["setup"] != i or (mode != "warm" and not c["repeated"]):
        raise ValueError("Unscheduled motion")
    gears, mount = large.build(plan, study["programs"][arm], c["start"])
    return gears, mount.shift(c["span"], c["axial"]), c


def integrate(mesh, mount, case, pitch, cold, dt, steps):
    """Same contact and integration kernel as drive(), retaining cumulative load work."""
    a, b = mesh.driver, mesh.follower
    x, y = parts.packing(a.atoms), parts.packing(b.atoms)
    span, axial = mount.span, mount.axial
    factor = case["scale"]
    load = case["load"] / EV_TO_PN_NM
    phase = dynamics.initialize(mesh, span, axial, mount.clock, 0 if cold else load, factor)
    rate = math.copysign(a.period / pitch, load)
    desired = -rate * mesh.ratio
    inertia = b.inertia * dynamics.INERTIA_CONVERSION
    drag = abs(load / desired)
    controls = np.array(
        [
            [
                span,
                axial,
                factor,
                math.pi + b.period * (0.5 + mount.clock),
                phase,
                a.period,
                b.period,
                pitch if cold else 0.0,
                rate,
                dt,
                inertia,
                math.exp(-dt * drag / inertia),
                EV_PER_ANGSTROM_TO_NN,
                0.0 if cold else desired,
            ]
        ],
        dtype=np.float64,
    )
    if not 1 <= steps <= 5_000_000 or not np.isfinite(controls).all():
        raise ValueError("Invalid motion controls")
    buf = np.empty((steps + 1, len(duty.COLUMNS)))
    size = dynamics.integrator()(len(x), x, len(y), y, controls, steps, buf)
    if not 0 < size <= steps + 1 or not np.isfinite(buf[:size]).all():
        raise ValueError("Invalid native samples")
    return buf[:size]


def observe(trace, mesh, plan, mode):
    """Resolve every full-cycle boundary in the single continuous trace."""
    _, ends, stride = grid(plan, mode)
    inertia = mesh.follower.inertia * dynamics.INERTIA_CONVERSION

    def measure(sub, expected):
        result = duty.measure(sub, mesh.ratio, inertia, expected, plan["support_nn"])
        result["peak_step"] = int(sub[:, 9].argmax())
        return result

    full = measure(trace, ends[-1])
    periods = []
    marks = set(range(0, len(trace), stride)) | {len(trace) - 1}
    start = 0
    for end in ends:
        if start >= len(trace) - 1 and periods:
            break
        piece = measure(trace[start : end + 1], end - start)
        marks.add(start + piece["peak_step"])
        periods.append(piece)
        start = end
    passed = (
        full["admissible"] and len(periods) == len(ends) and all(r["admissible"] for r in periods)
    )
    selected = sorted(marks)
    return dict(
        status=full["status"],
        passed=passed,
        whole=full,
        cycles=periods,
        credit=float(min(1, full["delivery_fraction"])) if passed else 0.0,
        indices=selected,
        samples=trace[selected].tolist(),
    )


def simulate(study, key, record=False):
    mesh, mount, c = setup(study, key)
    plan = study["plan"]
    mode = key[0]
    dt, ends, _ = grid(plan, mode)
    try:
        trace = integrate(mesh, mount, c, plan["pitch_ps"], mode == "cold", dt, ends[-1])
    except ValueError as e:
        if str(e) not in duty.UNSEATED:
            raise
        result = dict(
            status="unseated",
            reason=str(e),
            passed=False,
            credit=0.0,
            cycles=[],
            whole=None,
            indices=[],
            samples=[],
        )
        trace = np.empty((0, 11))
    else:
        result = observe(trace, mesh, plan, mode)
    return (result, trace) if record else result


def check(result, plan, mode):
    dt, ends, stride = grid(plan, mode)
    w = result["whole"]
    periods = result["cycles"]
    if w is None:
        if (
            result
            != dict(
                status="unseated",
                reason=result.get("reason"),
                passed=False,
                credit=0.0,
                cycles=[],
                whole=None,
                indices=[],
                samples=[],
            )
            or result["reason"] not in duty.UNSEATED
        ):
            raise ValueError("Incorrect nonstart")
        return
    steps = w["steps"]
    ok = w["admissible"] and len(periods) == len(ends) and all(p["admissible"] for p in periods)
    if (
        not 1 <= len(periods) <= len(ends)
        or result["status"] != w["status"]
        or periods[-1]["status"] != w["status"]
        or result["passed"] != ok
        or result["credit"] != (min(1, w["delivery_fraction"]) if ok else 0.0)
        or sum(x["steps"] for x in periods) != steps
        or not 0 <= steps <= ends[-1]
        or (w["status"] == "completed" and steps != ends[-1])
        or not math.isclose(w["elapsed_ps"], steps * dt, abs_tol=1e-9)
        or any(
            not math.isclose(w[k], sum(x[k] for x in periods), rel_tol=1e-9, abs_tol=1e-8)
            for k in SUMS
        )
        or any(w[k] != max(x[k] for x in periods) for k in MAXIMA)
        or w["min_r_over_sigma"] != min(x["min_r_over_sigma"] for x in periods)
    ):
        raise ValueError("Inconsistent cycles or credit")
    samples = np.asarray(result["samples"])
    indices = result["indices"]
    peaks = [(ends[i - 1] if i else 0) + v["peak_step"] for i, v in enumerate(periods)]
    if (
        indices != sorted(set(range(0, steps + 1, stride)) | {steps, *peaks})
        or samples.shape != (len(indices), 11)
        or not np.isfinite(samples).all()
        or not np.allclose(samples[:, 0], np.asarray(indices) * dt, atol=1e-9, rtol=0)
        or np.any(np.diff(samples[:, 10]) < 0)
        or samples[0, 10] != 0
        or samples[-1, 10] != w["load_work_ev"]
        or w["peak_reaction_nn"] != samples[:, 9].max()
        or w["peak_step"] != indices[samples[:, 9].argmax()]
    ):
        raise ValueError("Different sampled times or peak reactions")
    last = 0
    for i, x in enumerate(periods):
        j = min(steps, ends[i])
        if (
            x["steps"] != j - last
            or not last <= peaks[i] <= j
            or (i + 1 < len(periods) and x["status"] != "completed")
            or samples[indices.index(peaks[i]), 9] != x["peak_reaction_nn"]
            or not math.isclose(
                x["load_work_ev"],
                samples[indices.index(j), 10] - samples[indices.index(last), 10],
                abs_tol=1e-9,
            )
        ):
            raise ValueError("Different cycle boundary or peak")
        last = j


def collect(root, workers=1, verify=False):
    current = recipe()
    path = root / "recipe.json"
    if verify and not path.is_file():
        raise FileNotFoundError(path)
    tournament.save(path, current)
    sha = digest(path)
    for name in current["programs"]:
        setup(current, ("warm", 0, name))
    schedule = list(tasks(current))

    def one(key):
        name = f"{key[0]}-{key[1]:02}-{key[2]}.json"
        file = root / "trials" / name
        if not verify and not file.exists():
            result = simulate(current, key)
            check(result, current["plan"], key[0])
            tournament.save(
                file,
                dict(
                    recipe=sha, task=list(key), result=result, digest=tournament.fingerprint(result)
                ),
            )
        row = large.read(file)
        if (
            row["recipe"] != sha
            or row["task"] != list(key)
            or row["digest"] != tournament.fingerprint(row["result"])
        ):
            raise ValueError("Changed trial")
        check(row["result"], current["plan"], key[0])
        return row

    if not 1 <= workers <= 12:
        raise ValueError("Use 1–12 workers")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = {}
        for i, (key, record) in enumerate(zip(schedule, pool.map(one, schedule), strict=True), 1):
            records[key] = record
            if i == 1 or i % 8 == 0:
                print(i, "of", len(schedule), "drives", flush=True)
    if len(list((root / "trials").glob("*.json"))) != len(schedule):
        raise ValueError("Unexpected number of saved drives")
    return current, records
