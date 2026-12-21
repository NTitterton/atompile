"""Reconstruct mobile-atom trajectories and audit work and boundary conditions."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import dynamics, flexible, segment, segment_run, stationary
from .flexible import System, Thermal, tangent
from .parts import rotate


def read(path):
    return json.loads(path.read_bytes())


def check(actual, expected, what, *, atol=1e-9):
    a, e = np.asarray(actual), np.asarray(expected)
    if a.shape != e.shape or not np.allclose(a, e, atol=atol, rtol=1e-10):
        raise ValueError(f"Invalid {what}")


def columns(values, names):
    if values.ndim != 2 or values.shape[1] != len(names) or not np.isfinite(values).all():
        raise ValueError("Malformed trajectory columns")
    return dict(zip(names, values.T, strict=True))


def increments(rate):
    return np.r_[0, np.cumsum(0.5 * (rate[1:] + rate[:-1]))]


def check_curve(curve, system, heat):
    """Recompute exact damping, angular kicks and integrated work from measured torques."""
    dt = system.dt
    c = columns(curve, flexible.HEAT_COLUMNS if heat else flexible.COLUMNS)
    check(c["time_ps"], np.arange(len(curve)) * dt, "clock")
    energy = c["potential_ev"] + c["kinetic_ev"]
    if np.any(c["kinetic_ev"] < 0):
        raise ValueError("Negative kinetic energy")
    if heat:
        net = c["bath_heat_ev"]
        check(net[0], 0, "initial heat")
    else:
        check(c["input_rad"], c["time_ps"] * system.goal, "driver angle")
        work = c["input_torque_ev"] * dt * system.goal
        check(c["input_work_ev"], increments(work), "net input")
        check(c["positive_work_ev"], increments(np.maximum(work, 0.0)), "positive input")
        kick = c["output_support_torque_ev"] * dt / (2 * system.inertia)
        before = c["output_rad_ps"][:-1] + kick[:-1]
        exponent = -dt * system.drag / system.inertia
        after = before * math.exp(exponent)
        check(c["output_rad_ps"][1:], after + kick[1:], "output velocity")
        theta = np.r_[0, np.cumsum(dt * (before + after) / 2)]
        check(c["output_rad"], theta, "output angle")
        loss = -0.5 * system.inertia * before**2 * math.expm1(2 * exponent)
        check(c["load_work_ev"], np.r_[0, np.cumsum(loss)], "viscous work")
        net = c["input_work_ev"] - c["load_work_ev"]
    check(c["residual_ev"], net - (energy - energy[0]), "work balance")
    return c


def boundary(state, system, heat):
    """Return Cartesian velocities for all sites, including the independently driven slabs."""
    if np.any(state.v[system.clamps]):
        raise ValueError("Unexpected independent clamp velocity")
    angle = 0 if heat else state.step * system.dt * system.goal
    check(state.x[system.a], rotate(system.a0, angle), "driver position", atol=1e-10)
    check(state.x[system.b], rotate(system.b0, state.theta) + system.axis, "output position")
    velocity = state.v.copy()
    if heat:
        if state.theta or state.omega:
            raise ValueError("Rotation during thermal preparation")
    else:
        velocity[system.a] = tangent(state.x[system.a]) * system.goal
        velocity[system.b] = tangent(state.x[system.b] - system.axis) * state.omega
    return velocity


def angle_around_axis(p, q, mass):
    x, y = p[:, :2].T
    u, v = q[:, :2].T
    return float(np.arctan2(mass @ (x * v - y * u), mass @ (x * u + y * v)))


def inspected(frame, state, system, initial, heat, record=None):
    """Measure angle of the rim relative to its own support, removing the hub sites."""
    v = boundary(state, system, heat)
    if not np.isfinite(state.x + state.f + v).all():
        raise ValueError("Nonfinite checkpoint")
    info = segment.observe(frame, state.x, state.f)
    if record is not None and info != record:
        raise ValueError("Geometry diagnostics differ")
    check(state.f.sum(0), np.zeros(3), "net internal force", atol=2e-6)
    for role, group, origin, theta in (
        ("driver", system.groups[0], 0.0, 0.0 if heat else state.step * system.dt * system.goal),
        ("follower", system.groups[1], system.axis, state.theta),
    ):
        rim = group[~frame.bushing[group]]
        ang = angle_around_axis(initial[rim] - origin, state.x[rim] - origin, frame.mass[rim])
        info[role + "_twist_deg"] = math.degrees(ang - theta)
    return v, info


def handoff(state, bath, x, v):
    """Check the physical restart, then retain the original force summation order."""
    if not np.array_equal(bath.x, x) or not np.array_equal(bath.v, v):
        raise ValueError("Different terminal bath state")
    err = float(np.max(np.abs(state.f - bath.f)))
    diff = abs(state.potential - bath.potential)
    if not err <= 1e-8 or not diff <= 1e-8:
        raise ValueError("Terminal bath forces or potential changed")
    # The final bath frame is in the verified checkpoint chain. The next
    # initial condition uses the same coordinates and force law, with only
    # the rigid velocities added. A new neighbor list may sum forces in a
    # different order. The archived trace still has to match bit for bit.
    state.f = bath.f.copy()
    return err, diff


def replay(
    folder, plan, frame, engine, x, v, heat, source, *, on_frame=None, limit=None, prepared=None
):
    """Read a hash chain without writing to the simulation directory.

    A prefix is sufficient for a pilot check. Only complete histories can carry a
    completion digest or be admitted to a release.
    """
    recipe = read(folder / "recipe.json")
    label = digest(folder / "recipe.json")
    system = System(frame, engine.compute, plan.dt)
    length = plan.steps(plan.heat_ps if heat else plan.duration_ps)
    block = recipe["checkpoint_steps"]
    names = flexible.HEAT_COLUMNS if heat else flexible.COLUMNS
    expected = dict(
        source=source,
        plan=asdict(plan),
        thermal_preparation=heat,
        columns=list(names),
        steps=length,
        checkpoint_steps=block,
        source_sha256=digest(Path(segment_run.__file__)),
        integrator_sha256=digest(Path(flexible.__file__)),
        numpy=np.__version__,
        support_inertia_ev_ps2=system.inertia,
        viscous_coefficient_ev_ps=system.drag,
    )
    if recipe != expected or block <= 0 or length <= 0 or limit is not None and limit < 1:
        raise ValueError("Changed protocol")
    if heat:
        bath = Thermal(frame, system, plan.kelvin, plan.gamma_per_ps, plan.seed)
        state = system.initial(x, bath.scale * bath.draw())
        observation = system.heat_observation
    else:
        state = system.initial(x, v, frame.speed[1])
        observation = system.observation
    error = potential_error = 0.0
    if prepared is not None:
        if heat or not plan.kelvin:
            raise ValueError("Only driven thermal stages have a bath handoff")
        error, potential_error = handoff(state, prepared, x, v)
    entry_error = error
    baseline = state.initial
    velocity, first = inspected(frame, state, system, x, heat)
    if on_frame:
        on_frame(state, velocity, first, None)
    snapshots = [first]
    values = [np.array([observation(state)])]
    previous = None
    for index, start in enumerate(range(0, length, block)):
        if limit is not None and index == limit:
            break
        stop = min(length, start + block)
        state, piece, meta, previous = segment_run.read(folder, label, previous, stop)
        if piece.shape != (stop - start, len(names)):
            raise ValueError("Missing time series")
        check(state.initial, baseline, "initial energy")
        check(piece[-1], observation(state), "scalar checkpoint")
        potential, forces = engine.compute(state.x)
        error = max(error, float(np.abs(forces - state.f).max()))
        potential_error = max(potential_error, abs(potential - state.potential))
        if error > 1e-5 or potential_error > 1e-5:
            raise ValueError("Forces or potential changed upon replay")
        velocity, info = inspected(frame, state, system, x, heat, meta["observation"])
        if on_frame:
            on_frame(state, velocity, info, previous)
        snapshots.append(info)
        values.append(piece)
    curve = np.concatenate(values)
    end = state.step == length
    complete = None
    if end:
        done = folder / "complete.json"
        trace = folder / "history.npy"
        if read(done) != dict(
            recipe=label, last=previous, steps=length, trace=digest(trace)
        ) or not np.array_equal(np.load(trace, allow_pickle=False), curve):
            raise ValueError("Trajectory differs from verified checkpoint chain")
        complete = digest(done)
    data = check_curve(curve, system, heat)
    result = dict(
        recipe=label,
        complete=complete,
        last=previous,
        steps=state.step,
        saved_frames=len(snapshots),
        initial_bath_force_error_ev_a=entry_error,
        peak_replayed_force_error_ev_a=error,
        peak_replayed_potential_error_ev=potential_error,
        min_snapshot_gap_angstrom=min(s["minimum_gap_angstrom"] for s in snapshots),
        peak_snapshot_bonds_over_cutoff=max(s["over_cutoff"] for s in snapshots),
        max_snapshot_bond_angstrom=max(s["longest_bond_angstrom"] for s in snapshots),
        peak_snapshot_twist_deg={
            k: max(abs(r[k + "_twist_deg"]) for r in snapshots) for k in ("driver", "follower")
        },
        final_temperature_k=float(data["temperature_k"][-1]),
        mean_temperature_k=float(data["temperature_k"].mean()),
        max_abs_residual_ev=float(np.abs(data["residual_ev"]).max()),
        energy_change_ev=float(
            sum(data[j][-1] - data[j][0] for j in ("potential_ev", "kinetic_ev"))
        ),
    )
    if heat:
        result["bath_heat_ev"] = float(data["bath_heat_ev"][-1])
    return state, data, result


def motion(c, frame, start):
    """Motion relative to the start of this six-ps interval, for either physical model."""
    a = c["input_rad"] - c["input_rad"][0]
    b = c["output_rad"] - c["output_rad"][0]
    phase = b / frame.pair.follower.period + a / frame.pair.driver.period
    t = c["time_ps"] - c["time_ps"][0]
    reaction = c["reaction_nn"]
    j = int(reaction.argmax())
    chunks = int(round(0.1 / (t[1] - t[0])))
    if chunks < 1 or chunks >= len(t):
        raise ValueError("Too short for a 0.1 ps mean")
    averaged = increments(reaction)
    avg = (averaged[chunks:] - averaged[:-chunks]) / chunks
    return dict(
        initial_output_speed_rad_ps=float(c["output_rad_ps"][0]),
        final_output_speed_rad_ps=float(c["output_rad_ps"][-1]),
        input_travel_deg=float(np.degrees(a[-1])),
        output_travel_deg=float(np.degrees(b[-1])),
        target_output_travel_deg=float(-np.degrees(a[-1]) * frame.pair.ratio),
        max_relative_phase_teeth=float(abs(phase).max()),
        end_relative_phase_teeth=float(phase[-1]),
        peak_net_contact_nn=float(reaction[j]),
        peak_net_contact_ps=float(start + t[j]),
        peak_mean_0p1ps_contact_nn=float(avg.max()),
        mean_contact_nn=float(averaged[-1] / (len(t) - 1)),
        contact_impulse_magnitude_integral_nn_ps=float(np.trapezoid(reaction, t)),
    )


def driven(c, frame, start):
    return dict(
        **motion(c, frame, start),
        peak_output_support_nn=float(c["output_support_force_nn"].max()),
        net_input_ev=float(c["input_work_ev"][-1]),
        positive_input_ev=float(c["positive_work_ev"][-1]),
        work_to_load_ev=float(c["load_work_ev"][-1]),
        end_residual_ev=float(c["residual_ev"][-1]),
    )


def rigid(trace, frame, start, duration):
    c = columns(trace, dynamics.COLUMNS)
    mask = (c["time_ps"] >= start - 1e-10) & (c["time_ps"] <= start + duration + 1e-10)
    data = {k: v[mask] for k, v in c.items()}
    check(data["time_ps"][[0, -1]], [start, start + duration], "reference interval")
    data["input_rad"] = data.pop("drive_rad")
    data["output_rad_ps"] = data.pop("omega_rad_ps")
    return motion(data, frame, start)


def sensitivity(a, b):
    if len(b["time_ps"]) != 2 * len(a["time_ps"]) - 1:
        raise ValueError("Expected a half timestep reference")
    check(a["time_ps"], b["time_ps"][::2], "paired clock")
    delta = {}
    for key in (
        "output_rad",
        "reaction_nn",
        "output_rad_ps",
        "temperature_k",
        "load_work_ev",
        "input_work_ev",
    ):
        x = a[key] - b[key][::2]
        delta[key] = dict(
            maximum_absolute=float(np.abs(x).max()),
            rms=float(np.sqrt(np.mean(x * x))),
            terminal_absolute=float(abs(x[-1])),
        )
    return delta


def study(root, folder, start, plans, *, sink=None, limit=None):
    """Reevaluate all saved frames in a new force calculation, including warm starts."""
    from nanollm.lammps import Simulator

    frame, x, relaxed = segment_run.checked(root, folder)
    if relaxed["recipe"]["start_ps"] != start or len({p.duration_ps for p in plans}) != 1:
        raise ValueError("Unmatched segments")
    record = read(root / "pair.json")
    initial = digest(folder / "relaxed.json")
    motion_path = root / "motion.npy"
    trace = np.load(motion_path, allow_pickle=False)
    if sink:
        sink.geometry(root, frame, record, x, trace, relaxed)
    measures = {}
    series = {}
    with stationary.forces(Simulator.local(), frame.parts(x)) as engine:
        for plan in plans:
            source = initial
            stages = {}
            position = x
            prepared = None
            v = np.zeros_like(position)
            for heat in [True, False] if plan.kelvin else [False]:
                stage = "bath" if heat else "driven"
                base = folder / plan.name / stage
                save = sink.receiver(plan, stage) if sink else None
                state, data, stats = replay(
                    base,
                    plan,
                    frame,
                    engine,
                    position,
                    v,
                    heat,
                    source,
                    on_frame=save,
                    limit=limit,
                    prepared=prepared,
                )
                if sink:
                    sink.curve(plan, stage, data, stats)
                stages[stage] = stats
                if heat:
                    if stats["complete"] is None:
                        break
                    position, v = state.x, state.v
                    prepared = state
                    source = stats["complete"]
                else:
                    series[plan.name] = data
                    stats.update(driven(data, frame, start))
            measures[plan.name] = stages
            print(root.name, plan.name, "replayed", state.step, "steps", flush=True)
    duration = plans[0].duration_ps
    if limit is not None:
        duration = min(duration, limit * 0.1)
    ref = rigid(trace, frame, start, duration)
    return dict(
        pair_sha256=digest(root / "pair.json"),
        rigid_motion_sha256=digest(motion_path),
        relaxed_sha256=initial,
        relaxation=relaxed,
        rigid=ref,
        trials=measures,
        step_sensitivity=sensitivity(series["zero"], series["half"])
        if {"zero", "half"} <= series.keys()
        else None,
    )
