"""Compare a 10 fs switch, holding both initial gear states fixed."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import launch_audit
import numpy as np
import restart_gear as experiment

from atompile.fetch import digest
from nanollm.bevel import dynamics, elastic, forcecheck, launch
from nanollm.bevel import launch_checks as ck
from nanollm.bevel import restart as r
from nanollm.gears.tournament import fingerprint, save

base = experiment.base
REPORT = Path("reports/bevel-restart.json")


@dataclass(frozen=True)
class Endpoint:
    system: launch.System
    x: np.ndarray
    v: np.ndarray
    initial_force: np.ndarray
    trace: np.ndarray


def rates(system, row):
    return {
        launch.COLUMNS[k].removesuffix("_rad_ps"): float(row[k] / system.trial.omega)
        for k in (3, 4, 19, 20)
    }


def reduced(system, row, x, field):
    edges = elastic.graph(x)
    moments = r.moments(system, x, field)
    return dict(
        rates=rates(system, row),
        graph={
            k: edges[k]
            for k in (
                "lost",
                "inter_piece",
                "extra_hh",
                "extra_other",
                "inner_extra",
                "min_bond",
                "max_bond",
            )
        },
        member_moments_pn_nm=moments.tolist(),
        member_imbalance_nn=forcecheck.imbalance(field.force),
        member_output_force_nn=np.linalg.norm(forcecheck.resultant(field.force), axis=1).tolist(),
        charge_error=float(np.abs(field.charge.sum(axis=1)).max()) if field.charge.size else None,
    )


def source(data):
    return ck.hash_arrays(*(data[k] for k in ("origin", "x", "v", "f", "reference")))


def member_fields(field, row, stored):
    return ck.hash_arrays(
        field.energy,
        field.force,
        field.charge,
        row,
        stored["x"],
        stored["v"],
        stored["angle"],
        stored["rate"],
    )


def summarize(job, system, data, frames):
    trace = []
    observations = []
    records = []
    first = None
    for k, (field, row, stored) in enumerate(frames):
        if k > job.steps:
            raise ValueError("Too many measurements")
        trace.append(row)
        records.append(member_fields(field, row, stored))
        if k == 0:
            _, first = field.average()
        observations.append(reduced(system, row, stored["x"], field))
    if len(trace) != job.steps + 1:
        raise ValueError("Incomplete continuation")
    trace = np.array(trace)
    ck.check_trace(system, trace, False)
    col = ck.trace_columns(trace)
    edges = [d["graph"] for d in observations]
    imbalance = max(d["member_imbalance_nn"] for d in observations)
    energy_change = float(np.max(np.abs(col["potential_ev"] - trace[0, 5])))
    result = dict(
        start=observations[0],
        restart_sha256=source(data),
        data_sha256=fingerprint(records),
        end=observations[-1],
        evaluations=len(trace),
        command_pn_nm=float(col["command_ev"][0] * dynamics.TORQUE),
        max_abs_residual_ev=float(np.max(np.abs(col["residual_ev"]))),
        max_abs_potential_change_ev=energy_change,
        input_ev=float(col["input_ev"][-1]),
        load_ev=float(col["load_ev"][-1]),
        max_imbalance_nn=float(col["imbalance_nn"].max()),
        max_member_imbalance_nn=imbalance,
        max_mesh_nn=float(col["mesh_nn"].max()),
        max_edge_counts={
            key: max(e[key] for e in edges)
            for key in ("lost", "inter_piece", "inner_extra", "extra_hh", "extra_other")
        },
        max_end_moment_pn_nm=float(np.max(np.abs(trace[:, 13:15])) * dynamics.TORQUE),
        min_bond_angstrom=min(e["min_bond"] for e in edges),
        max_bond_angstrom=max(e["max_bond"] for e in edges),
        opposite_readings=int((col["drive_rad_ps"] * col["drive_rim_rad_ps"] < 0).sum()),
    )
    if job.model == "ensemble":
        result["max_abs_charge_e"] = max(d["charge_error"] for d in observations)
        result["imbalance_flags"] = sum(
            d["member_imbalance_nn"] > forcecheck.settings()["checks"]["max_imbalance_nn"]
            for d in observations
        )
    elif job.step_fs == 0.1:
        result["max_reference_error"] = r.compare_original(job, trace, data)
    return result, Endpoint(system, stored["x"], stored["v"], first, trace)


def difference(left, right):
    sys = left.system
    if (
        sys.trial != right.system.trial
        or not np.array_equal(sys.origin, right.system.origin)
        or sys.drive != right.system.drive
    ):
        raise ValueError("Compare the same selected launch")
    a, b = left.trace, right.trace
    if len(a) == 2 * len(b) - 1:
        a = a[::2]
    if len(a) != len(b):
        raise ValueError("Incompatible time grids")
    ck.same(a[:, 0], b[:, 0], 1.0e-12, "time grid")
    ck.same(
        a[0, [1, 2, 3, 4, 6, 12, 17, 18, 19, 20]],
        b[0, [1, 2, 3, 4, 6, 12, 17, 18, 19, 20]],
        1.0e-10,
        "paired start",
    )
    ck.same(a[:, 12], b[:, 12], 1.0e-12, "unchanged command")
    return dict(
        rate_delta=rates(sys, a[-1] - b[-1]),
        max_abs_drive_delta=float(np.abs((a[:, 3] - b[:, 3]) / sys.trial.omega).max()),
        position_rms_angstrom=r.mass_rms(sys, left.x, right.x),
        velocity_rms_angstrom_ps=r.mass_rms(sys, left.v, right.v),
        max_position_angstrom=float(np.linalg.norm(left.x - right.x, axis=1).max()),
        initial_force_rms_ev_a=r.mass_rms(sys, left.initial_force, right.initial_force),
        initial_end_moment_delta_pn_nm=((a[0, 13:15] - b[0, 13:15]) * dynamics.TORQUE).tolist(),
    )


def contrasts(table):
    rows = {}
    for name in r.settings()["runs"]:

        def at(model, step, run=name):
            return table[r.Job(run, model, step).name]

        original = at("airebo", 0.05)
        neural = at("ensemble", 0.05)
        rows[name] = dict(
            primary=difference(neural, original),
            coarse=difference(at("ensemble", 0.1), at("airebo", 0.1)),
            step={m: difference(at(m, 0.05), at(m, 0.1)) for m in ["ensemble", "airebo"]},
        )
    return rows


def study(root):
    entries = {}
    ends = {}
    manifests = set()
    engines = {}
    for job in r.jobs():
        path = root / job.name
        _, system, data = experiment.start(root, job)
        manifest = base.read(root / "starts" / (job.run + ".json"))["info"]["launch_sha256"]
        manifests.add(manifest)

        def frames(branch=job):
            for _, _, field, row, stored, _ in experiment.walk(root, branch):
                yield field, row, stored

        result, end = summarize(job, system, data, frames())
        receipt = base.read(path / "run.json")["engine"]
        if engines.setdefault(job.model, receipt) != receipt:
            raise ValueError("Different force implementations within a branch")
        entries[job.name] = dict(check=base.read(path / "complete.json"), outcome=result)
        ends[job.name] = end
        print(job.name, result["end"]["rates"], flush=True)
    (manifest,) = manifests
    if (
        engines["airebo"]["potential"] != base.lammps.POTENTIAL_SHA256
        or engines["ensemble"]["engine"]["protocol"] != forcecheck.PIN
    ):
        raise ValueError("Different potential")
    return dict(
        protocol=r.PIN,
        source=manifest,
        engines=engines,
        runner=experiment.source_tag(),
        analysis=digest(Path(__file__)),
        runs=entries,
        paired=contrasts(ends),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=experiment.ROOT)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    report = study(a.root)
    if a.verify:
        if not launch_audit.close(base.read(a.out), report):
            raise ValueError("Different analysis")
    else:
        save(a.out, report)
    for name, row in report["paired"].items():
        print(name, row["primary"]["rate_delta"]["drive"])


if __name__ == "__main__":
    main()
