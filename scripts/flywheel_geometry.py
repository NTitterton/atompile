"""Export one nominal two-track gear train with all five rotors and measured motion."""

from __future__ import annotations

import argparse
import math
import tempfile
from dataclasses import asdict
from pathlib import Path

import flywheel as fw
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN
from nanollm.transmission import coupled


def selected_steps(trace, obs):
    """Keep endpoints, every ps and exact extrema that can determine a rejection."""
    where = {0, len(trace) - 1, (len(trace) - 1) // 2}
    where.update(range(0, len(trace), round(1 / obs["dt_ps"])))
    where.add(int(np.argmin(trace[:, 12])))
    where.add(int(np.abs(trace[:, 13]).argmax()))
    for forces in reactions(trace, obs):
        where.add(int(np.argmax(forces)))
    return np.array(sorted(where), dtype=np.int64)


def reactions(trace, obs):
    radial = trace[:, 14] * obs["spring_ev_a2"] + trace[:, 15] * obs["damping_ev_ps_a2"]
    side = trace[:, 8] ** 2 + trace[:, 9] ** 2
    return tuple(EV_PER_ANGSTROM_TO_NN * np.sqrt(x**2 + side) for x in (trace[:, 7], radial))


def topology(mesh, passive):
    a, b = mesh.driver, mesh.follower
    na, nb = len(a.atoms), len(b.atoms)
    if not 0 < passive < na or (na - passive) % 2 or nb % 2:
        raise ValueError("Expected two active tracks and one wheel")
    first = (na - passive) // 2
    groups = np.repeat(np.arange(5, dtype=np.int8), [first, first, passive, nb // 2, nb // 2])
    edges = np.vstack([a.bonds, b.bonds + na])
    if (
        edges.min() < 0
        or edges.max() >= na + nb
        or np.any(groups[edges[:, 0]] != groups[edges[:, 1]])
    ):
        raise ValueError("Edges must stay within one rotor")
    return dict(
        numbers=np.r_[a.atoms.numbers, b.atoms.numbers],
        body_angstrom=np.vstack([a.atoms.xyz, b.atoms.xyz]),
        edges=edges,
        rotor=groups,
        shaft=(groups >= 3).astype(np.int8),
    )


def xyz_mol(folder, numbers, coords, edges):
    with (folder / "assembly.xyz").open("w") as xyz, (folder / "assembly.mol").open("w") as mol:
        xyz.write(
            f"{len(numbers)}\nAtomPile | two rigid tracks + input flywheel | angstrom | ideal shafts\n"
        )
        mol.write(
            "AtomPile 4 to 1\n  nanoLLM           3D\n\n  0  0  0     0  0            999 V3000\n"
        )
        mol.write(
            f"M  V30 BEGIN CTAB\nM  V30 COUNTS {len(numbers)} {len(edges)} 0 0 0\nM  V30 BEGIN ATOM\n"
        )
        for i, (z, point) in enumerate(zip(numbers, coords, strict=True), 1):
            line = {1: "H", 6: "C"}[z] + " " + " ".join(f"{p:.10f}" for p in point)
            xyz.write(line + "\n")
            mol.write(f"M  V30 {i} {line} 0\n")
        mol.write("M  V30 END ATOM\nM  V30 BEGIN BOND\n")
        for i, (u, v) in enumerate(edges, 1):
            mol.write(f"M  V30 {i} 1 {u + 1} {v + 1}\n")
        mol.write("M  V30 END BOND\nM  V30 END CTAB\nM  END\n")


def notice(folder):
    license_path = Path(__file__).resolve().parents[1] / "third_party/Diamond_Machine_Parts.LICENSE"
    (folder / "CREDITS.txt").write_text(
        "Input gears adapted from Tom Moore, Diamond Machine Parts.\n"
        "https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3\n\n"
        + license_path.read_text()
    )


def write(bench, t, folder):
    active, mesh, gap, mount, request = bench.machine(t)
    obs, trace = coupled.run(
        active, mount, request, pitches=t.pitches, gain=t.design.gain, record=True
    )
    if trace is None:
        raise ValueError("No seated trajectory")
    geometry = topology(mesh, len(bench.wheels["S32"].atoms))
    selected = selected_steps(trace, obs)
    samples = trace[selected]
    poses = np.column_stack(
        (
            samples[:, 1:3],
            obs["span_angstrom"] + samples[:, 14],
            np.full(len(selected), obs["axial_angstrom"]),
        )
    )
    # Validate the complete five-rotor machine against the short active list at
    # independent times and both support maxima. Cumulative angles use radians.
    peaks = reactions(samples, obs)
    if not math.isclose(max(float(v.max()) for v in peaks), obs["peak_reaction_nn"], rel_tol=1e-12):
        raise ValueError("Force peak missing after downsampling")
    check = np.unique(
        np.r_[np.linspace(0, len(samples) - 1, 9, dtype=int), [f.argmax() for f in peaks]]
    )
    direct = mesh.contacts(poses[check], scale=request.scale)[:, [0, 1, 2, 3, 4, 5, 7]]
    reference = samples[check, 6:13]
    if not np.allclose(direct, reference, rtol=1e-8, atol=1e-9):
        raise ValueError("Independent atomic contact check failed")
    placed = np.vstack([a.xyz for a in mesh.place(poses[0])])
    xyz_mol(folder, geometry["numbers"], placed, geometry["edges"])
    np.savez_compressed(folder / "geometry.npz", **geometry)
    np.savez_compressed(
        folder / "motion.npz",
        steps=selected,
        poses=poses,
        samples=samples,
        driver_nn=peaks[0],
        output_nn=peaks[1],
        columns=np.array(coupled.COLUMNS),
    )
    notice(folder)
    info = dict(
        snapshot=bench.pin,
        case=t.name,
        design=asdict(t.design),
        passive=t.wheel,
        components=["input 1", "input 2", "input flywheel", "output 1", "output 2"],
        counts=np.bincount(geometry["rotor"]).tolist(),
        atoms=len(placed),
        bonds=len(geometry["edges"]),
        pose_fields=["input_rad", "output_rad", "span_angstrom", "axial_angstrom"],
        samples=len(samples),
        full_contact_samples=check.tolist(),
        max_abs_contact_difference=float(abs(direct - reference).max()),
        passive_axial_gap_angstrom=gap,
        run=obs,
        files={p.name: digest(p) for p in sorted(folder.iterdir())},
    )
    atomic_json(folder / "result.json", info)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--case", choices=fw.CASES, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--pitches", choices=(32, 96), type=int, default=32)
    p.add_argument("--dt", type=float, choices=fw.STEPS, default=0.01)
    a = p.parse_args()
    if a.dest.exists() or a.dest.resolve().is_relative_to(a.snapshot.resolve()):
        p.error("Choose a fresh output folder outside the dataset")
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    bench = fw.Bench(a.snapshot, a.sha256)
    with tempfile.TemporaryDirectory(dir=a.dest.parent) as work:
        record = Path(work) / "example"
        record.mkdir()
        info = write(
            bench, fw.Trial(a.case, fw.CASES[a.case], "S32", dt=a.dt, pitches=a.pitches), record
        )
        record.rename(a.dest)
    print(a.case, info["atoms"], info["bonds"], info["run"]["status"], info["run"]["failures"])


if __name__ == "__main__":
    main()
