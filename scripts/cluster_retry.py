"""Repeat a failed restricted PBE calculation with a tighter SCF solver and full provenance."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cluster_energy as qm
import cluster_profile as profile
import numpy as np

PROTOCOL = dict(
    version="shifted-scf-1",
    level_shift_hartree=0.12,
    diis_space=16,
    convergence=1e-11,
    gradient_tolerance=1e-6,
    residual_limit=1e-4,
)
OFFSETS = (10, -10, 100, -100, 150, -150, 50, -50, 180, -180)


def strict(z, xyz, cfg):
    from dftd3.interface import DispersionModel, RationalDampingParam
    from pyscf import dft, gto, lib

    if lib.num_threads() != 1:
        raise ValueError("Use one thread per electronic calculation")
    mol = gto.M(
        atom=[(int(i), x) for i, x in zip(z, xyz, strict=True)],
        unit="Angstrom",
        basis=cfg["basis"],
        verbose=0,
        spin=0,
        charge=0,
        max_memory=cfg["memory_mb"],
    )
    mf = dft.RKS(mol).density_fit(auxbasis=cfg["auxbasis"])
    mf.xc = cfg["functional"]
    mf.grids.level = cfg["grid"]
    mf.max_cycle = cfg["max_cycle"]
    mf.conv_tol = PROTOCOL["convergence"]
    mf.conv_tol_grad = PROTOCOL["gradient_tolerance"]
    mf.level_shift = PROTOCOL["level_shift_hartree"]
    mf.diis_space = PROTOCOL["diis_space"]
    # PySCF checks an additional unshifted diagonalization before reporting convergence.
    mf.conv_check = True
    mf.chkfile = None
    begin = time.monotonic()

    def monitor(env):
        if env["cycle"] % 5 == 0:
            print(
                "Strict SCF",
                env["cycle"] + 1,
                round(env["e_tot"], 9),
                round(time.monotonic() - begin, 1),
                flush=True,
            )

    mf.callback = monitor
    e = mf.kernel()
    if not mf.converged or not np.isfinite(e):
        raise ValueError("Tighter SCF also failed to converge")
    # Independently require a small orbital gradient with no level shift.
    dm = mf.make_rdm1()
    fock = mf.get_hcore() + mf.get_veff(mol, dm)
    norm = float(np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock)))
    if not norm <= PROTOCOL["residual_limit"]:
        raise ValueError("Unshifted orbital residual too large")
    gap = min(mf.mo_energy[mf.mo_occ == 0]) - max(mf.mo_energy[mf.mo_occ == 2])
    disp = DispersionModel(z, mol.atom_coords()).get_dispersion(
        RationalDampingParam(method="pbe", atm=False), grad=True
    )
    gradient = mf.nuc_grad_method()
    gradient.grid_response = True
    force = -qm.HARTREE / qm.BOHR * (gradient.kernel() + disp["gradient"])
    return dict(
        energy_ev=float((e + disp["energy"]) * qm.HARTREE),
        orbital_residual=norm,
        ao=mol.nao_nr(),
        cycles=mf.cycles,
        points=len(mf.grids.weights),
        gap_ev=float(gap * qm.HARTREE),
        dispersion_ev=float(disp["energy"] * qm.HARTREE),
        dispersion_force_ev_a=(-qm.HARTREE / qm.BOHR * disp["gradient"]).tolist(),
    ), force


def retry(root, key, step):
    if step not in (0, *OFFSETS) or key not in {
        f"{name}-{n}-{state}"
        for name in ("h15558", "h15703")
        for n in (1, 2, 3)
        for state in ("damped", "opened")
    }:
        raise ValueError("Unsupported geometry")
    source = root / "inputs" / (key + ".json")
    entry = json.loads(source.read_bytes())
    t = entry["topology"]
    xyz = np.array(entry["coordinates_angstrom"])
    z = np.array(t["numbers"], np.int32)
    if (
        key != f"{t['contact']}-{t['shell']}-{entry['preparation']}"
        or not np.isin(z, [1, 6]).all()
        or z.sum() % 2
        or xyz.shape != (len(z), 3)
        or not np.isfinite(xyz).all()
        or step
        and t["shell"] not in (1, 2)
    ):
        raise ValueError("Unexpected cluster")
    h, _, near = t["center"]
    unit = xyz[h] - xyz[near]
    unit /= np.linalg.norm(unit)
    cfg = qm.config(argparse.Namespace(method="pbe", basis="def2-svp", grid=1))
    script = qm.digest(Path(__file__))
    recipe = dict(
        key=key,
        settings=cfg,
        source=qm.digest(source),
        offset_angstrom=step / 1000,
        script=script,
        bohr_angstrom=qm.BOHR,
        hartree_ev=qm.HARTREE,
        retry=dict(**PROTOCOL, config_script=qm.digest(Path(qm.__file__))),
    )
    parent = root / "pbe-def2-svp-1" / (key + ".json")
    destination = parent
    if step:
        zero = json.loads(parent.read_bytes())
        if zero["recipe"]["source"] != recipe["source"] or zero["recipe"]["settings"] != cfg:
            raise ValueError("Mismatched reference point")
        recipe.update(profile=script, center=qm.digest(parent))
        destination = root / "line-pbe-def2-svp-1" / key / f"{step:+04d}.json"
    if destination.exists():
        if json.loads(destination.read_bytes())["recipe"] != recipe:
            raise ValueError("This point was already measured by another procedure")
        return
    print("Retrying", key, step, flush=True)
    start = time.monotonic()
    xyz[h] += step / 1000 * unit
    distances = np.linalg.norm(xyz - xyz[h], axis=1)
    if np.min(np.delete(distances, h)) < 0.8:
        raise ValueError("Displaced geometry is too close")
    stats, forces = strict(z, xyz, cfg)
    residual = float(np.linalg.norm(forces.sum(axis=0)))
    if not np.isfinite(forces).all() or residual > 0.005:
        raise ValueError("Unbalanced gradient")
    result = dict(
        recipe=recipe,
        seconds=round(time.monotonic() - start, 3),
        **stats,
        forces_ev_a=forces.tolist(),
        projected_h_ev_a=float(forces[h] @ unit),
        net_force_ev_a=residual,
        h_angstrom=xyz[h].tolist(),
        gap_angstrom=float(distances[near]),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(destination)
    print(
        key,
        step,
        "converged",
        stats["cycles"],
        "cycles, orbital gradient",
        stats["orbital_residual"],
        "force",
        result["projected_h_ev_a"],
        "eV/A",
        flush=True,
    )


def complete(root, shell, known_failures):
    for step in OFFSETS:
        for state in ("damped", "opened"):
            for name in ("h15558", "h15703"):
                key = f"{name}-{shell}-{state}"
                path = root / "line-pbe-def2-svp-1" / key / f"{step:+04d}.json"
                if (
                    path.exists()
                    and "retry" in json.loads(path.read_bytes())["recipe"]
                    or f"{key}/{step}" in known_failures
                ):
                    retry(root, key, step)
                    continue
                try:
                    profile.compute(root, key, step)
                except ValueError as error:
                    if str(error) != "Unconverged SCF":
                        raise
                    print(key, step, "default SCF failed", flush=True)
                    retry(root, key, step)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--profile", type=int, choices=(1, 2))
    group.add_argument("--center", type=str, nargs="+")
    p.add_argument("--failed", type=str, nargs="+", default=[])
    args = p.parse_args()
    if args.center:
        for key in args.center:
            retry(args.root, key, 0)
    else:
        complete(args.root, args.profile, set(args.failed))
