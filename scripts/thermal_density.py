"""Retry Fermi calculations with a separate convergence test on the full density."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import thermal_electrons as original

qm = original.qm
KB, STEP = original.KB, original.STEP
SMALL, LARGE = original.SMALL, original.LARGE


def response(mf, fock, overlap):
    """Density obtained by diagonalizing this Fock matrix and refilling all orbitals."""
    import copy

    probe = copy.copy(mf)
    eps, orbitals = probe.eig(fock, overlap)
    occ = probe.get_occ(eps, orbitals)
    return eps, occ, probe.make_rdm1(orbitals, occ)


def residual(lower, expected, current):
    """Use a fixed orthonormal basis. Its Euclidean norm includes occupation changes."""
    return (lower.T @ (expected - current) @ lower).ravel()


def convergence(mf, lower, overlap):
    """Apply PySCF's free-energy and gradient tests and also test the density.

    At a small orbital residual an incorrect frontier occupation can still
    change the energy and forces. Use the raw, unshifted matrix before and
    after the final unassisted step. Do not alter the iteration map.
    """
    standard = mf.check_convergence

    def require_density(env):
        mf.population_error = None
        if not standard(env):
            return False
        _, _, predicted = response(mf, env["fock"], overlap)
        norm = float(np.linalg.norm(residual(lower, predicted, env["dm"])))
        mf.population_error = norm
        print("density fixed-point error", norm, flush=True)
        return norm < (1e-4 if env.get("scf_conv") else 5e-7)

    return require_density


def calculate(z, x, protocol, gradient, dm0, checkpoint):
    from dftd3.interface import DispersionModel, RationalDampingParam
    from pyscf import dft, gto, lib, scf

    if lib.num_threads() != 1:
        raise ValueError("Use one CPU thread")
    cfg = protocol["settings"]
    mol = gto.M(
        atom=[(int(a), r) for a, r in zip(z, x, strict=True)],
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
    width = KB * protocol["electronic_kelvin"] / qm.HARTREE
    mf = scf.addons.smearing_(mf, sigma=width, method="fermi")
    mf.conv_tol = protocol["free_tolerance"]
    mf.conv_tol_grad = protocol["gradient_tolerance"]
    mf.max_cycle = protocol["max_steps"]
    mf.chkfile = None
    s = mf.get_ovlp()
    lower = np.linalg.cholesky(s)
    mf.check_convergence = convergence(mf, lower, s)
    mf.diis_space = 14
    if dm0 is not None and (
        dm0.shape != s.shape
        or not np.isfinite(dm0).all()
        or not np.allclose(dm0.T, dm0, atol=1e-9, rtol=0)
    ):
        raise ValueError("Invalid initial density")
    history = []
    start = time.monotonic()

    def observe(e):
        i = len(history) + 1
        fields = [i, float(mf.e_free), float(e["norm_gorb"]), mf.population_error]
        history.append(fields)
        print(i, *fields[1:], round(time.monotonic() - start, 1), flush=True)
        tmp = checkpoint.with_suffix(".partial.npy")
        np.save(tmp, e["dm"], allow_pickle=False)
        tmp.replace(checkpoint)

    mf.callback = observe
    energy = float(mf.kernel(dm0=dm0))
    if not mf.converged or not history:
        raise ValueError("Density did not reach SCF convergence")
    dm = mf.make_rdm1()
    h = mf.get_hcore()
    veff = mf.get_veff(mol, dm)
    fock = h + veff
    eps, occ2, dm2 = response(mf, fock, s)
    n = int(z.sum() // 2)
    occ = mf.mo_occ
    free, entropy = float(mf.e_free), float(mf.entropy)
    errors = dict(
        energy_ha=abs(float(mf.energy_tot(dm, h, veff)) - energy),
        free_ha=abs(free - (energy - width * entropy)),
        particle=abs(float(occ.sum()) - int(z.sum())),
        orbital=float(np.linalg.norm(mf.get_grad(mf.mo_coeff, occ, fock))),
        occupation=float(np.max(abs(occ - occ2))),
        density=float(np.linalg.norm(residual(lower, dm2, dm))),
    )
    print("Recomputed Fermi populations", errors, flush=True)
    if not (
        errors["energy_ha"] < 1e-8
        and errors["free_ha"] < 1e-10
        and errors["particle"] < 1e-7
        and errors["orbital"] < 1e-4
        and errors["occupation"] < 1e-4
        and errors["density"] < 1e-4
        and np.all(np.diff(occ) < 1e-8)
        and np.isfinite(free)
        and entropy >= 0
    ):
        raise ValueError(f"Failed independent Fermi checks {errors}")
    disp = DispersionModel(z, mol.atom_coords()).get_dispersion(
        RationalDampingParam(method="pbe", atm=False), grad=gradient
    )
    info = dict(
        free_energy_ev=float((free + disp["energy"]) * qm.HARTREE),
        energy_ev=float((energy + disp["energy"]) * qm.HARTREE),
        dispersion_ev=float(disp["energy"] * qm.HARTREE),
        entropy_kb=entropy,
        gap_ev=float((eps[n] - eps[n - 1]) * qm.HARTREE),
        frontier_occupation=occ[n - 2 : n + 2].tolist(),
        errors=errors,
        inner_iterations=history,
        ao=mol.nao_nr(),
    )
    if gradient:
        gr = mf.nuc_grad_method()
        gr.grid_response = True
        force = -qm.HARTREE / qm.BOHR * (gr.kernel() + disp["gradient"])
        net = float(np.linalg.norm(force.sum(0)))
        if not net < 0.005:
            raise ValueError(f"Unbalanced gradients {net}")
        info.update(forces_ev_a=force.tolist(), net_force_ev_a=net)
    return info, dm


def compute(key, src, dest, guess):
    source = src / "inputs" / (key + ".json")
    sha = qm.digest(source)
    if sha != json.loads((src / "inputs/index.json").read_bytes())["files"][key]:
        raise ValueError("Changed fragment")
    obj = json.loads(source.read_bytes())
    topo = obj["topology"]
    z = np.array(topo["numbers"], np.int32)
    x = np.array(obj["coordinates_angstrom"])
    h, _, b = topo["center"]
    if (
        len(z) != (30 if key == SMALL else 115)
        or z.sum() % 2
        or not np.isin(z, [6, 1]).all()
        or x.shape != (len(z), 3)
        or not np.isfinite(x).all()
        or (z[h], z[b]) != (1, 6)
    ):
        raise ValueError("Invalid geometry")
    axis = x[h] - x[b]
    axis /= np.linalg.norm(axis)
    temperature = 3000 if key == SMALL else 300
    cfg = qm.config(argparse.Namespace(method="pbe", basis="def2-svp", grid=1))
    rec = dict(
        version="thermal-rks-density-v3",
        source=sha,
        settings=cfg,
        script=qm.digest(Path(__file__)),
        setup=qm.digest(Path(original.__file__)),
        electronic_kelvin=temperature,
        free_tolerance=1e-10,
        gradient_tolerance=3e-7,
        max_steps=80,
        kb_ev_k=KB,
        bohr_a=qm.BOHR,
        hartree_ev=qm.HARTREE,
        guess=qm.digest(guess) if guess else None,
    )
    folder = dest / (key + f"-{temperature}K")
    folder.mkdir(exist_ok=True, parents=True)
    dm = np.load(guess, allow_pickle=False) if guess else None
    obs = {}
    for name, delta in (("base", 0.0), ("minus", -STEP), ("plus", STEP)):
        file = folder / (name + ".json")
        density = folder / (name + "-density.npy")
        latest = folder / (name + "-latest.npy")
        recipe = dict(protocol=rec, offset=delta, site=h)
        if file.exists():
            result = json.loads(file.read_bytes())
            if result["recipe"] != recipe or result["density"] != qm.digest(density):
                raise ValueError("Changed thermal result")
        else:
            if latest.exists():
                raise ValueError("Retry in a new directory with a recorded starting density")
            print(key, name, temperature, "K", flush=True)
            shifted = x.copy()
            shifted[h] += delta * axis
            result, final = calculate(z, shifted, rec, not delta, dm, latest)
            np.save(density, final, allow_pickle=False)
            if not delta:
                result["projected_force_ev_a"] = float(result["forces_ev_a"][h] @ axis)
            result.update(density=qm.digest(density), recipe=recipe)
            original.save(file, result)
        obs[name] = result
        if not delta:
            dm = np.load(density, allow_pickle=False)
    summary = dict(
        projected_force_ev_a=obs["base"]["projected_force_ev_a"],
        sha256=qm.digest(folder / "base.json"),
        step_angstrom=STEP,
    )
    for kind in ("free_energy_ev", "energy_ev"):
        summary[kind + "_fd"] = (obs["minus"][kind] - obs["plus"][kind]) / (2 * STEP)
    summary["error_ev_a"] = abs(summary["projected_force_ev_a"] - summary["free_energy_ev_fd"])
    print(key, summary, flush=True)
    if not summary["error_ev_a"] < 0.005:
        raise ValueError("Incorrect free energy derivative")
    original.save(folder / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=(SMALL, *LARGE))
    p.add_argument("--src", type=Path, default=Path("runs/electrons"))
    p.add_argument("--dest", type=Path, default=Path("runs/thermal-stationary"))
    p.add_argument("--guess", type=Path)
    a = p.parse_args()
    compute(a.key, a.src, a.dest, a.guess)
