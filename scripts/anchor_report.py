"""Audit the force convergence, shaft response and remaining distortion in paired mounts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import anchoring, beam, compliance, stationary
from nanollm.lammps import POTENTIAL_SHA256


def motion(original, relaxed, center):
    """Fit translation and a single rotation around the shaft. Preserve tilt and other strain."""
    a = original - np.asarray(center)
    b = relaxed - np.asarray(center)
    x = a - a.mean(0)
    y = b - b.mean(0)
    i, j = x[:, :2].T
    u, v = y[:, :2].T
    theta = float(np.arctan2(i @ v - j @ u, i @ u + j @ v))
    c, s = np.cos(theta), np.sin(theta)
    r = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    delta = b.mean(0) - a.mean(0) @ r
    residual = np.linalg.norm(b - a @ r - delta, axis=1)
    return dict(
        angle_deg=float(np.degrees(theta)),
        translation_angstrom=delta.tolist(),
        rms_after_fit_angstrom=float(np.sqrt(np.mean(residual**2))),
        maximum_after_fit_angstrom=float(residual.max()),
    )


def bond_changes(bonds, start, end, numbers):
    i, j = bonds.T
    if len(set(map(tuple, np.sort(bonds, axis=1)))) != len(bonds):
        raise ValueError("Repeated CAD bond")
    initial = np.linalg.norm(start[i] - start[j], axis=1)
    final = np.linalg.norm(end[i] - end[j], axis=1)
    kinds = numbers[i].astype(int) + numbers[j].astype(int)
    if not set(kinds) <= {12, 7}:
        raise ValueError("Unexpected CAD bond species")
    out = {}
    for total, key, cutoff in ((12, "CC", 2.0), (7, "CH", 1.8)):
        m = kinds == total
        if m.any():
            delta = final[m] - initial[m]
            out[key] = dict(
                count=int(m.sum()),
                maximum_angstrom=float(final[m].max()),
                rms_change_angstrom=float(np.sqrt(np.mean(delta**2))),
                maximum_change_angstrom=float(np.abs(delta).max()),
                beyond_cutoff=int((final[m] >= cutoff).sum()),
                cutoff_angstrom=cutoff,
            )
    return out


def read(path):
    return json.loads(path.read_bytes())


def study(args, system, label, all_bushings, distal):
    src = args.base / label / "result.json"
    raw = read(src)
    record = raw["config"]
    pose = np.array(record["pose"])
    parts = system.mesh.place(pose)
    x = np.vstack([p.xyz for p in parts])
    types = np.concatenate([p.numbers for p in parts])
    n = len(parts[0])
    if (
        record["protocol"] != digest(Path(compliance.__file__))
        or record["label"] != label
        or raw["dump_sha256"] != digest(src.parent / "relaxed.npy")
        or raw["minimization"]["potential_sha256"] != POTENTIAL_SHA256
    ):
        raise ValueError("Changed FIRE input")
    bonds = np.vstack([system.mesh.driver.bonds, n + system.mesh.follower.bonds])
    measurements = {}
    for support, mask in (("whole", all_bushings), ("ends", distal)):
        if support == "whole":
            cg_path = args.cg / label / "result.json"
            second = read(cg_path)
            if second["recipe"]["parent"] != digest(src) or second["sha256"] != digest(
                cg_path.parent / "refined.npy"
            ):
                raise ValueError("Changed CG run")
            fire, cg = raw["minimization"], second["measurements"]
        else:
            fire_path = args.ends / label / "fire.json"
            cg_path = args.ends / label / "cg.json"
            first, second = read(fire_path), read(cg_path)
            if (
                first["recipe"] != second["recipe"]
                or first["recipe"]["source"] != digest(src)
                or first["dump"] != digest(fire_path.with_suffix(".npy"))
                or second["dump"] != digest(cg_path.with_suffix(".npy"))
            ):
                raise ValueError("Inconsistent alternate attachment")
            fire, cg = first["stats"], second["stats"]
        path = args.settled / support / label / "result.json"
        result = read(path)
        recipe = result["config"]
        if (
            recipe["source"] != digest(cg_path)
            or recipe["support"] != support
            or recipe["label"] != label
            or recipe["protocol"] != digest(Path(stationary.__file__))
            or recipe["force_field"] != POTENTIAL_SHA256
            or recipe["reference"] != record["binary"]
            or recipe["target"] != record["tolerance"]
            or result["dump"] != digest(path.parent / "frame.npy")
            or result["trace"] != digest(path.parent / "trace.npy")
        ):
            raise ValueError("Inconsistent L-BFGS record")
        frame = np.load(path.parent / "frame.npy", allow_pickle=False)
        z = frame[:, 2:5]
        if np.max(np.abs(z[mask] - x[mask])) > 1e-8:
            raise ValueError("Moved support")
        prop = compliance.observe(frame, types, n, pose[2])
        norm = float(np.linalg.norm(frame[~mask, 5:]))
        stats = result["measurements"]
        if (
            not all(np.isclose(v, result["after"][k]) for k, v in prop.items())
            or not np.isclose(norm, stats["residual_fnorm_ev_a"], atol=1e-9)
            or stats["converged"] != (norm <= record["tolerance"])
            or not np.isclose(
                fire["before"]["reaction_nn"], raw["minimization"]["before"]["reaction_nn"]
            )
            or not np.isclose(fire["after"]["reaction_nn"], cg["before"]["reaction_nn"], atol=1e-7)
        ):
            raise ValueError("Unmatched starting points or mismatched results")
        a = (np.arange(len(x)) < n) & ~all_bushings
        b = (np.arange(len(x)) >= n) & ~all_bushings
        measurements[support] = dict(
            input_sha256=digest(path),
            fixed=int(mask.sum()),
            converged=stats["converged"],
            max_force_check_error_ev_a=result["final_error_ev_a"],
            iterations=[stage["iterations"] for stage in (fire, cg, stats)],
            force_norm_ev_a=[stage["residual_fnorm_ev_a"] for stage in (fire, cg, stats)],
            reaction_nn=[
                fire["after"]["reaction_nn"],
                cg["after"]["reaction_nn"],
                prop["reaction_nn"],
            ],
            energy_drop_ev=sum(stage["energy_drop_ev"] for stage in (fire, cg, stats)),
            final=prop,
            bonds=bond_changes(bonds, x, z, types),
            close_contacts=anchoring.contacts(system, z),
            displacement_angstrom=anchoring.block_motion(system, x, z),
            driver=motion(x[a], z[a], [0, 0, 0]),
            follower=motion(x[b], z[b], [pose[2], 0, pose[3]]),
        )
    return dict(
        label=label,
        pose=pose.tolist(),
        initial=raw["minimization"]["before"],
        rigid_contact_nn=raw["screened_reaction_nn"],
        target_ev_a=record["tolerance"],
        supports=measurements,
    )


def main(args):
    system = beam.recover()
    all_bushings = compliance.bushing_mask(system)
    distal, _ = anchoring.ends(system)
    cases = {label: study(args, system, label, all_bushings, distal) for label in args.poses}
    placement = [key for key in cases if key != "cad"]
    orderings = {}
    for mask in ("whole", "ends"):
        valid = [key for key in placement if cases[key]["supports"][mask]["converged"]]
        orderings[mask] = sorted(
            valid, key=lambda k: cases[k]["supports"][mask]["final"]["reaction_nn"]
        )
    orderings["before"] = sorted(placement, key=lambda k: cases[k]["initial"]["reaction_nn"])
    atomic_json(
        args.report,
        dict(
            source=system.report["source_sha256"],
            potential_sha256=POTENTIAL_SHA256,
            stages=["FIRE", "CG", "preconditioned L-BFGS"],
            frames=cases,
            ascending_reaction_at_selected_pose=orderings,
        ),
    )
    print(orderings)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/relax-beam"))
    p.add_argument("--cg", type=Path, default=Path(".local/refine-beam"))
    p.add_argument("--ends", type=Path, default=Path(".local/ends"))
    p.add_argument("--settled", type=Path, default=Path(".local/settle"))
    p.add_argument("--report", type=Path, default=Path("reports/supports.json"))
    p.add_argument("--poses", nargs="+", default=["cad", "original", "220", "440"])
    args = p.parse_args()
    if any(
        label not in {"cad", "original"} and (not label.isdigit() or len(label) != 3)
        for label in args.poses
    ):
        p.error("Unknown placement")
    main(args)
