"""Portable atomic coordinates, indexed bond graph, edit provenance and rigid trajectory."""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np

from atompile.fetch import atomic_json, digest

from . import dynamics, tandem
from .parts import Mesh


def write_geometry(folder, pair, pose, variants, *, copies=1):
    driver, follower = pair.place(pose)
    z = np.r_[driver.numbers, follower.numbers]
    coordinates = np.vstack((driver.xyz, follower.xyz))
    bonds = np.vstack((pair.driver.bonds, pair.follower.bonds + len(driver)))
    if (
        copies not in (1, 2)
        or len(z) != copies * sum(len(v.part.atoms) for v in variants)
        or not np.isin(z, (1, 6)).all()
        or not np.isfinite(coordinates).all()
        or bonds.min() < 0
        or bonds.max() >= len(z)
        or np.any((bonds[:, 0] < len(driver)) != (bonds[:, 1] < len(driver)))
    ):
        raise ValueError("Invalid geometry, edges or rotor offsets")
    # Each track contains the retained sites followed by its own hydrogen caps.
    source = np.concatenate(
        [
            np.tile(np.r_[v.retained, np.full(len(v.caps), -1, dtype=np.int64)], copies)
            for v in variants
        ]
    )
    extra = {}
    if copies == 2:
        tracks = []
        for rotor, v in zip((pair.driver, pair.follower), variants, strict=True):
            n = len(v.part.atoms)
            if not np.array_equal(
                rotor.atoms.numbers, np.tile(v.part.atoms.numbers, 2)
            ) or not np.array_equal(rotor.bonds, np.vstack((v.part.bonds, v.part.bonds + n))):
                raise ValueError("Track atoms or bonds do not match the original variant")
            tracks.append(np.repeat(np.arange(copies), n))
        extra["track_index"] = np.concatenate(tracks)
    files = ("geometry.npz", "pair.xyz", "pair.mol")
    np.savez_compressed(
        folder / files[0],
        atomic_numbers=z,
        positions_angstrom=coordinates,
        body_angstrom=np.vstack((pair.driver.atoms.xyz, pair.follower.atoms.xyz)),
        bonds=bonds,
        driver_count=np.array(len(driver)),
        source_index=source,
        **extra,
        **{
            key + "_" + name: getattr(v, name)
            for key, v in zip(("driver", "follower"), variants, strict=True)
            for name in ("removed", "caps")
        },
    )
    with (
        (folder / files[1]).open("w", encoding="ascii") as xyz,
        (folder / files[2]).open("w", encoding="ascii") as mol,
    ):
        xyz.write(
            f"{len(z)}\nAtomPile | angstrom | driver sites 1-{len(driver)}, follower sites {len(driver) + 1}-{len(z)}\n"
        )
        mol.write(
            "AtomPile rigid gear pair\n  nanoLLM           3D\n\n  0  0  0     0  0            999 V3000\n"
        )
        mol.write(
            f"M  V30 BEGIN CTAB\nM  V30 COUNTS {len(z)} {len(bonds)} 0 0 0\nM  V30 BEGIN ATOM\n"
        )
        for i, (element, p) in enumerate(zip(z, coordinates, strict=True), start=1):
            symbol = "C" if element == 6 else "H"
            row = symbol + " " + " ".join(f"{v:.10f}" for v in p)
            xyz.write(row + "\n")
            mol.write(f"M  V30 {i} {row} 0\n")
        mol.write("M  V30 END ATOM\nM  V30 BEGIN BOND\n")
        for i, (a, b) in enumerate(bonds, start=1):
            mol.write(f"M  V30 {i} 1 {a + 1} {b + 1}\n")
        mol.write("M  V30 END BOND\nM  V30 END CTAB\nM  END\n")
    return {name: digest(folder / name) for name in files}


def package(folder, driver, follower, mount, duty, *, pitches=None, dt=0.01, provenance=None):
    """Write original coordinates for a failed engagement, equilibrium for a seated pair."""
    if mount.tracks != 1:
        raise ValueError("Expected one interacting gear pair")
    if folder.exists():
        raise FileExistsError("Choose a fresh geometry directory")
    pair = Mesh(driver.part, follower.part)
    if pitches is None:
        pitches = math.lcm(pair.driver.teeth, pair.follower.teeth)
    metrics = tandem.evaluate(pair, mount, duty, {}, pitches=pitches, dt=dt)
    files = {}
    pose = pair.poses(0, mount.clock, mount.span, mount.axial)
    seated = metrics["status"] != "unseated"
    if seated:
        sim = tandem.run(
            pair,
            mount,
            load_pn_nm=duty.load,
            pitch_ps=duty.pitch,
            pitches=pitches,
            dt=dt,
            phase=metrics["initial_phase_teeth"],
        )
        if sim.metrics != {k: metrics[k] for k in sim.metrics}:
            raise ValueError("Trajectory replay changed the measured result")
        pose[:2] = sim.trace[0, 1:3]
    folder.mkdir(parents=True)
    if seated:
        np.save(folder / "motion.npy", sim.trace, allow_pickle=False)
        files["motion.npy"] = digest(folder / "motion.npy")
    files.update(write_geometry(folder, pair, pose, (driver, follower)))
    report = dict(
        version="rotor-pair-v1",
        files=files,
        source=provenance,
        driver=dict(**driver.manifest(), key=driver.part.key, teeth=driver.part.teeth),
        follower=dict(**follower.manifest(), key=follower.part.key, teeth=follower.part.teeth),
        placement=asdict(mount),
        state="loaded" if seated else "unseated_registration",
        initial_pose_rad_rad_angstrom_angstrom=pose.tolist(),
        composition=tandem.composition(pair, mount),
        operation=dict(
            load_pn_nm=duty.load,
            pitch_ps=duty.pitch,
            goal=duty.goal,
            support_nn=duty.support,
            pitches=pitches,
            max_dt_ps=dt,
        ),
        simulation=metrics,
        trajectory_columns=list(dynamics.COLUMNS) if seated else [],
        assumptions=[
            "fixed parallel axes",
            "rigid C/H rotors",
            "warm start",
            "linear viscous load",
        ],
    )
    atomic_json(folder / "pair.json", report)
    return report
