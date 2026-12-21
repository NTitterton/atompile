"""Verify electronic convergence and compare the same three hydrogen displacements."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import moving_occupations as run
import numpy as np
import thermal_audit as checks

from atompile.fetch import atomic_json, digest

OPTIONS = run.measure.STEPS


def point(path, c, mode, task, record):
    key, z, _, axis, h = task
    if record["status"] == "failed":
        if "reason" not in record or "energy_ev" in record:
            raise ValueError("Inconsistent failure")
        return record
    if (
        record["status"] != "computed"
        or record["ao"] != 528
        or not all(math.isfinite(record[k]) for k in ("gap_ev", "energy_ev", "dispersion_ev"))
        or ("forces_ev_a" in record) != key["gradient"]
        or ("projected_ev_a" in record) != key["gradient"]
    ):
        raise ValueError("Invalid electronic measurement")
    keep = ("gap_ev", "energy_ev", "dispersion_ev")
    if mode == "integer":
        if (
            not 0 <= record["orbital_residual"] <= c["integer"]["residual_limit"]
            or record["gap_ev"] <= 0
        ):
            raise ValueError("Invalid integer solution")
        keep += ("orbital_residual", "cycles")
    else:
        protocol = dict(**c[mode], version="thermal-rks-density-v3", kb_ev_k=run.thermal.KB)
        checks.check_state(record, protocol, protocol["electronic_kelvin"])
        if not checks.history_ok(record, protocol):
            raise ValueError("Unverified convergence with thermal occupations")
        if key["choice"] == "stay":
            checks.validate_density(path.with_suffix(".npy"), record["density"], record["ao"])
        keep += ("frontier_occupation", "errors", "free_energy_ev", "entropy_kb")
    result = dict(status="computed", sha256=digest(path), **{k: record[k] for k in keep})
    if key["gradient"]:
        f = np.array(record["forces_ev_a"])
        if (
            f.shape != (len(z), 3)
            or not np.isfinite(f).all()
            or np.linalg.norm(f.sum(axis=0)) >= 0.005
            or not math.isclose(
                float(f[h] @ axis), record["projected_ev_a"], abs_tol=1e-10, rel_tol=0
            )
        ):
            raise ValueError("Inconsistent molecular gradient")
        result.update(
            projected_ev_a=record["projected_ev_a"],
            net_force_ev_a=float(np.linalg.norm(f.sum(axis=0))),
        )
    if mode == "fermi":
        result.update(cycles=len(record["inner_iterations"]))
    return result


def assess(c, mode, points):
    if set(points) != set(run.shifts(c, mode)):
        raise ValueError("Incomplete grid of measurements")
    missing = [k for k, p in points.items() if p["status"] == "failed"]
    details = dict(points=points, failed=missing, accepted=False)
    if missing:
        return details
    base = points["stay"]
    energy = "free_energy_ev" if mode == "fermi" else "energy_ev"
    if mode == "fermi":
        for field in ("energy_ev", "free_energy_ev"):
            diff = (points["check_toward"][field] - points["check_away"][field]) / (
                2 * c["probe_angstrom"]
            )
            details[field + "_slope_force"] = diff
        error = abs(details["free_energy_ev_slope_force"] - base["projected_ev_a"])
        details["slope_error_ev_a"] = error
        if not error < c["slope_tolerance_ev_a"]:
            return details
    deltas = [points[key][energy] - base[energy] for key in OPTIONS]
    details.update(
        accepted=True,
        choice=OPTIONS[deltas.index(min(deltas))],
        deltas=deltas,
        force=base["projected_ev_a"],
    )
    return details


def compare(cases, first, second):
    common = []
    for row in cases:
        a, b = row.get(first), row.get(second)
        if a and b and a.get("accepted", True) and b.get("accepted", True):
            common.append((a, b))
    return dict(
        common=len(common),
        agree=sum(x["choice"] == y["choice"] for x, y in common),
        max_force_difference_ev_a=max(
            (abs(x["force"] - y["force"]) for x, y in common), default=None
        ),
        max_delta_difference_ev=max(
            (abs(x - y) for a, b in common for x, y in zip(a["deltas"], b["deltas"], strict=True)),
            default=None,
        ),
    )


def results(inputs, root, reference):
    primary = run.read(reference)
    setting = primary["measurements"]["pbe"]["plan"]
    cases = primary["pbe"]["cases"]
    selected = {r["geometry"]: r for r in cases}
    header = dict(
        reference=digest(reference),
        script=digest(Path(__file__)),
        protocol=digest(run.CFG),
        modes={},
    )
    for mode in run.MODES:
        c, opt, tasks = run.specs(inputs, mode)
        if (
            setting["inputs"] != c["parent"]
            or len(cases) != 8
            or set(selected) != set(c["order"])
            or opt["pbe"]["reference"] != setting["solver"]["model"]
        ):
            raise ValueError("Inconsistent reference")
        folder = root / mode
        meta = run.read(folder / "plan.json")
        if meta != run.plan(c, mode, setting["solver"]):
            raise ValueError("Wrong solver, input or protocol")
        sha = run.measure.token(meta)
        raw = {j: {} for j in selected}
        for task in tasks:
            key = task[0]
            j, tag = key["geometry"], key["choice"]
            path = folder / f"{j}-{tag}.json"
            if key["contact"] != selected[j]["contact"]:
                raise ValueError("Wrong hydrogen")
            value = run.recover(path, dict(plan=sha, **key))
            raw[j][tag] = point(path, c, mode, task, value)
        for j, points in raw.items():
            selected[j][mode] = assess(c, mode, points)
        header["modes"][mode] = dict(
            plan=meta,
            sha256=sha,
            attempts=len(tasks),
            failed=sum(len(q[mode]["failed"]) for q in cases),
            accepted=sum(q[mode]["accepted"] for q in cases),
        )
    comparisons = {
        a + "_vs_" + b: compare(cases, a, b)
        for a, b in (
            ("integer", "pbe"),
            ("fermi", "integer"),
            ("fermi", "pbe"),
            ("integer", "xtb"),
            ("fermi", "xtb"),
            ("integer", "airebo"),
            ("fermi", "airebo"),
        )
    }
    return dict(**header, cases=cases, comparisons=comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=run.measure.INPUTS)
    p.add_argument("--root", type=Path, default=run.ROOT)
    p.add_argument("--reference", type=Path, default=Path("reports/moving-contacts.json"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.resolve() == a.reference.resolve() or any(
        a.out.resolve().is_relative_to(x.resolve()) for x in (a.root, a.inputs)
    ):
        p.error("Keep results separate from the inputs")
    summary = results(a.inputs, a.root, a.reference)
    atomic_json(a.out, summary)
    print({k: v["accepted"] for k, v in summary["modes"].items()})
    print(summary["comparisons"]["fermi_vs_integer"])
