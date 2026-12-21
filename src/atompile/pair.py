"""Export a single indexed row and optionally simulate its drive from scratch."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from nanollm.gears import duty, dynamics, exchange, kinetic, tandem
from nanollm.transmission import coupled

from .fetch import atomic_json, digest
from .rotors import LARGE, PROMPTS, REDUCER, LargeRig, ReducerRig, Rig, contacts, splits_for
from .tooth import FLOATS


def prescribed(pair, row):
    """Integrate once with a fresh load balance. The archived phase is never an input."""
    dt = row["dt_ps"]
    pitches = row["requested_pitches"]
    pitch = row["pitch_ps"]
    cold = row["cold_start"]
    duration = pitch * (pitches + 0.5 * cold)
    # Tables contain the adjusted integration step. Recover the integer step
    # count without an extra step from ceil(8000.000000000001).
    steps = round(duration / dt)
    try:
        motion = tandem.run(
            pair.mesh,
            pair.mount,
            load_pn_nm=row["load_pn_nm"],
            pitch_ps=pitch,
            pitches=pitches,
            dt=bound(duration, steps, dt, 0.05),
            cold=cold,
            scale=pair.scale,
        )
    except ValueError as e:
        if str(e) not in duty.UNSEATED:
            raise
        return dict(
            status="unseated",
            reason=str(e),
            steps=0,
            admissible=False,
            accurate=False,
            utility=-1.0,
        ), None
    metrics = motion.metrics
    obs = {k: np.asarray(metrics[k] if metrics[k] is not None else np.nan) for k in FLOATS}
    obs["state"] = np.asarray(kinetic.STATES.index(metrics["status"]))
    obs["completion"] = np.asarray(metrics["steps"] / steps)
    u, valid, accurate = kinetic.assess(obs, row["support_nn"], row["goal"])
    return dict(
        **metrics, utility=float(u), admissible=bool(valid), accurate=bool(accurate)
    ), motion.trace


def bound(duration, steps, dt, limit):
    if not 1 <= steps <= 5_000_000 or not math.isclose(duration / steps, dt, rel_tol=1e-12):
        raise ValueError("Invalid archived time step")
    result = min(limit, math.nextafter(duration / steps, math.inf))
    if math.ceil(duration / result) != steps:
        raise ValueError("Cannot recover the step count")
    return result


def powered(pair, row):
    """The reconstructed mesh already includes the prescribed mounting errors and start."""
    duration = row["pitches"] * row["pitch_ps"]
    steps = row["requested_steps"]
    if steps % 2 or row["condition"] not in ("warm", "rest"):
        raise ValueError("Invalid motor scenario")
    if row.get("pair") == "S8-S32":
        from nanollm.transmission.reducer import OperatingPoint as Reduction

        # Start, spacing and axial displacement were applied to the measured pose already.
        request = Reduction(
            (row["load_pn_nm"],),
            row["pitch_ps"],
            row["dt_ps"],
            row["support_nn"],
            0,
            0.0,
            0.0,
            pair.scale,
        )
        if row["pitches"] != 32 or steps != round(duration / request.dt_ps):
            raise ValueError("Wrong 4:1 duration")
    elif pair.mesh.follower.teeth == 32:
        from nanollm.transmission.large_motor import OperatingPoint

        request = OperatingPoint((row["load_pn_nm"],), row["dt_ps"], pair.scale)
        if (
            request.pitch_ps != row["pitch_ps"]
            or request.support_nn != row["support_nn"]
            or duration != 14400
        ):
            raise ValueError("Wrong large motor setting")
    else:
        request = duty.Duty(
            (row["load_pn_nm"],),
            row["pitch_ps"],
            dt_ps=bound(duration, steps, row["dt_ps"], 0.02),
            support_nn=row["support_nn"],
            scale=pair.scale,
        )
    return coupled.run(
        pair.mesh,
        pair.mount,
        request,
        stiffness=row["stiffness_n_m"],
        zeta=row["damping_ratio"],
        cold=row["condition"] == "rest",
        pitches=row["pitches"],
        record=True,
    )


def continuous(pair, row):
    from nanollm.gears import long_drive

    mode = row["mode"]
    spec = dict(
        pitch_ps=row["pitch_ps"],
        support_nn=row["support_nn"],
        cycles=row["target_turns"],
        pitches_per_cycle=32,
        stepsize_ps=row["dt_ps"] * (2 if mode == "half" else 1),
    )
    if spec["cycles"] != 3 or spec["stepsize_ps"] != 0.02 or spec["pitch_ps"] != 150:
        raise ValueError("Wrong three-turn setting")
    dt, ends, _ = long_drive.grid(spec, mode)
    try:
        trace = long_drive.integrate(
            pair.mesh,
            pair.mount,
            dict(scale=pair.scale, load=row["load_pn_nm"]),
            spec["pitch_ps"],
            mode == "cold",
            dt,
            ends[-1],
        )
    except ValueError as e:
        if str(e) not in duty.UNSEATED:
            raise
        return dict(
            status="unseated",
            reason=str(e),
            steps=0,
            passed=False,
            credit=0.0,
            cycles=[],
            whole=None,
        ), None
    result = long_drive.observe(trace, pair.mesh, spec, mode)
    result["steps"] = len(trace) - 1
    del result["samples"], result["indices"]
    return result, trace


def metric_fields(data):
    """Name scalar results for both the full drive and its individual turns."""
    fields = {k: v for k, v in data.items() if k not in ("cycles", "whole", "samples")}
    if "whole" in data:
        fields["cycle_count"] = len(data["cycles"])
        for name, values in [("whole", data["whole"]), *enumerate(data["cycles"], 1)]:
            fields.update({f"{name}.{key}": v for key, v in (values or {}).items()})
    return fields


def replay(pair, row):
    """Expose every mismatch to the archived observations, including the discrete verdict."""
    motor = "applied_torque_pn_nm" in row
    columns = dynamics.COLUMNS
    if "whole" in row:
        actual, trajectory = continuous(pair, row)
        columns = duty.COLUMNS
    elif motor:
        columns = coupled.COLUMNS
        actual, trajectory = powered(pair, row)
        actual["applied_torque_pn_nm"] = actual["torque_pn_nm"]
    else:
        if pair.mesh.follower.teeth == 32:
            row = dict(row, goal="delivery", cold_start=False)
        actual, trajectory = prescribed(pair, row)
    if trajectory is not None and (
        trajectory.shape != (actual["steps"] + 1, len(columns)) or not np.isfinite(trajectory).all()
    ):
        raise ValueError("Invalid simulated motion")
    actual.setdefault("reason", None)
    actual.setdefault("initial_phase_teeth", None)
    saved, fresh = metric_fields(row), metric_fields(actual)
    keys = sorted((saved.keys() & fresh.keys()) | {k for k in (*saved, *fresh) if "." in k})
    differences = {}
    for key in keys:
        x, y = saved.get(key), fresh.get(key)
        if isinstance(x, float) and isinstance(y, (float, int)):
            if math.isclose(x, y, abs_tol=1e-8, rel_tol=1e-7):
                continue
        elif x == y:
            continue
        differences[key] = dict(snapshot=x, replay=y)
    return dict(
        mode="torque" if motor else "prescribed",
        compared=keys,
        differences=differences,
        measurements=actual,
        trace_columns=list(columns) if trajectory is not None else [],
    ), trajectory


def export(
    snapshot,
    dest,
    *,
    table="assembly_motion",
    split=None,
    row=0,
    step=None,
    codes=None,
    simulate=False,
    sha256=None,
):
    """Write portable data for a proposal or a measured pose, atomically."""
    dest = Path(dest)
    if (
        dest.exists()
        or dest.is_symlink()
        or dest.resolve().is_relative_to(Path(snapshot).resolve())
    ):
        raise ValueError("Use a new directory outside the snapshot")
    large = table in LARGE
    if step is not None and table not in ("long_drive", "large_motor"):
        raise ValueError("Only the long drives include archived time steps")
    if split is None:
        split = splits_for(table)[0]
    reader = LargeRig if large else ReducerRig if table in REDUCER else Rig
    rig = reader(snapshot, sha256=sha256)
    record = rig.row(table, split, row)
    if large:
        if codes is not None:
            raise ValueError("The large-pair study stores measured designs")
        pair = rig.measured(record, step=step)
    elif table in (*PROMPTS, "reducer_prompts"):
        if simulate:
            raise ValueError("Choose a motion table for --replay")
        if codes is None:
            codes = record["target"]
        if codes is None:
            raise ValueError("Provide --codes for a request without a training target")
        pair = rig.program(record, codes)
    else:
        if codes is not None:
            raise ValueError("Use a prompt table to supply your own program")
        codes = record["codes"]
        pair = rig.measured(record)
    details, trace = replay(pair, record) if simulate else (None, None)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".rotors-") as tmp:
        folder = Path(tmp) / "pair"
        folder.mkdir()
        files = exchange.write_geometry(folder, pair.mesh, pair.pose, pair.variants)
        edges = contacts(*pair.mesh.place(pair.pose), pair.scale)
        np.savez_compressed(folder / "contacts.npz", **edges)
        files["contacts.npz"] = digest(folder / "contacts.npz")
        if trace is not None:
            np.save(folder / "motion.npy", trace, allow_pickle=False)
            files["motion.npy"] = digest(folder / "motion.npy")
        summary = dict(
            table=table,
            split=split,
            row=row,
            step=step,
            request_id=record.get("request_id"),
            pair=record.get("pair", "S16-S32"),
            design=record.get("design"),
            codes=None if codes is None else list(codes),
            state=pair.state,
            atoms=sum(len(v.part.atoms) for v in pair.variants),
            bonds=sum(len(v.part.bonds) for v in pair.variants),
            contacts=len(edges["contact_index"]),
            replay_differences=None if details is None else sorted(details["differences"]),
        )
        atomic_json(
            folder / "record.json",
            dict(
                version="atompile-pair-v1",
                snapshot_manifest_sha256=rig.sha256,
                **summary,
                driver=pair.variants[0].manifest(),
                follower=pair.variants[1].manifest(),
                pose_rad_rad_angstrom_angstrom=pair.pose.tolist(),
                sigma_multiplier=pair.scale,
                row_data=record,
                replay=details,
                files=files,
            ),
        )
        folder.rename(dest)
    return summary
