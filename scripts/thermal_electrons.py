"""Check sensitivity to fractional electronic occupations in fixed support fragments.

Keep these calculations separate from the integer-occupation benchmark. Energies
used for displacements are Mermin free energies, including the same D3(BJ) term.
"""

import argparse
import json
import time
from pathlib import Path

import cluster_energy as qm
import numpy as np
from scipy.constants import physical_constants

KB = physical_constants["Boltzmann constant in eV/K"][0]
SMALL = "h15558-1-damped"
LARGE = tuple(f"h{n}-3-{s}" for n in (15558, 15703) for s in ("opened", "damped"))
STEP = 0.002


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.with_suffix(".partial")
    file.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    file.replace(path)


def calculate(z, x, protocol, gradient, dm0, checkpoint):
    from dftd3.interface import DispersionModel, RationalDampingParam
    from pyscf import dft, gto, lib, scf

    if lib.num_threads() != 1:
        raise ValueError("A single CPU thread is expected")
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
    mf.diis_space = 14
    begin = time.monotonic()
    history = []

    def collect(e):
        step = len(history) + 1
        row = (step, float(mf.e_free), float(e["norm_gorb"]))
        history.append(row)
        if step == 1 or step % 4 == 0:
            print(
                step,
                round(row[1], 11),
                round(row[2], 7),
                round(time.monotonic() - begin, 1),
                flush=True,
            )
            tmp = checkpoint.with_suffix(".partial.npy")
            np.save(tmp, e["dm"], allow_pickle=False)
            tmp.replace(checkpoint)

    mf.callback = collect
    energy = float(mf.kernel(dm0=dm0))
    if not mf.converged or not history:
        raise ValueError("Fractional occupation calculation did not converge")
    dm = mf.make_rdm1()
    h = mf.get_hcore()
    veff = mf.get_veff(mol, dm)
    fock = h + veff
    residual = float(np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock)))
    entropy = float(mf.entropy)
    free = float(mf.e_free)
    expected = energy - width * entropy
    check = float(mf.energy_tot(dm, h, veff))
    occ = mf.mo_occ.copy()
    n = int(z.sum() // 2)
    v, u = mf.eig(fock, mf.get_ovlp())
    occ2 = mf.get_occ(v, u)
    errors = dict(
        energy_ha=abs(check - energy),
        free_ha=abs(expected - free),
        particle=abs(float(occ.sum()) - int(z.sum())),
        orbital=residual,
        occupation=float(np.max(abs(occ - occ2))),
    )
    if not (
        errors["energy_ha"] < 1e-8
        and errors["free_ha"] < 1e-10
        and errors["particle"] < 1e-7
        and errors["orbital"] < 1e-4
        and errors["occupation"] < 1e-4
        and np.all(np.diff(occ) < 1e-8)
        and np.isfinite(free)
        and entropy >= 0
    ):
        raise ValueError(f"Unverified finite temperature state {errors}")
    print("SCF", len(history), "checks", errors, flush=True)
    disp = DispersionModel(z, mol.atom_coords()).get_dispersion(
        RationalDampingParam(method="pbe", atm=False), grad=gradient
    )
    result = dict(
        free_energy_ev=float((free + disp["energy"]) * qm.HARTREE),
        energy_ev=float((energy + disp["energy"]) * qm.HARTREE),
        dispersion_ev=float(disp["energy"] * qm.HARTREE),
        entropy_kb=entropy,
        gap_ev=float((v[n] - v[n - 1]) * qm.HARTREE),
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
            raise ValueError(f"Net force {net}")
        result.update(forces_ev_a=force.tolist(), net_force_ev_a=net)
    return result, dm


def compute(src, dest, key, temperature, fd=False):
    input_path = src / "inputs" / (key + ".json")
    digest = qm.digest(input_path)
    if digest != json.loads((src / "inputs/index.json").read_bytes())["files"][key]:
        raise ValueError("Changed input coordinates")
    data = json.loads(input_path.read_bytes())
    topo = data["topology"]
    z = np.array(topo["numbers"], np.int32)
    x = np.asarray(data["coordinates_angstrom"])
    if (
        len(z) != (30 if key == SMALL else 115)
        or z.sum() % 2
        or not np.isin(z, [6, 1]).all()
        or x.shape != (len(z), 3)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Bad input")
    h, _, b = topo["center"]
    axis = x[h] - x[b]
    axis /= np.linalg.norm(axis)
    cfg = qm.config(argparse.Namespace(method="pbe", basis="def2-svp", grid=1))
    protocol = dict(
        version="thermal-rks-v1",
        source=digest,
        settings=cfg,
        script=qm.digest(Path(__file__)),
        electronic_kelvin=temperature,
        free_tolerance=1e-10,
        gradient_tolerance=8e-6,
        max_steps=75,
        kb_ev_k=KB,
        bohr_a=qm.BOHR,
        hartree_ev=qm.HARTREE,
    )
    folder = dest / (key + f"-{temperature}K")
    folder.mkdir(exist_ok=True, parents=True)
    center = folder / "base.json"
    dm = None
    observations = {}
    for tag, delta in [("base", 0.0), ("minus", -STEP), ("plus", STEP)] if fd else [("base", 0.0)]:
        output = folder / (tag + ".json")
        cache = folder / (tag + "-density.npy")
        checkpoint = folder / (tag + "-latest.npy")
        recipe = dict(protocol=protocol, offset=delta, site=h)
        if output.exists():
            result = json.loads(output.read_bytes())
            if result["recipe"] != recipe or result["density"] != qm.digest(cache):
                raise ValueError("Inconsistent receipt")
        else:
            if checkpoint.exists():
                raise ValueError("Use a fresh folder for retries after a failed iteration")
            displaced = x.copy()
            displaced[h] += delta * axis
            print("Start", key, temperature, tag, flush=True)
            result, final = calculate(z, displaced, protocol, not delta, dm, checkpoint)
            np.save(cache, final, allow_pickle=False)
            if not delta:
                result["projected_force_ev_a"] = float(np.dot(result["forces_ev_a"][h], axis))
            result.update(recipe=recipe, density=qm.digest(cache))
            save(output, result)
        observations[tag] = result
        if not delta:
            dm = np.load(cache, allow_pickle=False)
    base = observations["base"]
    result = dict(
        projected_force_ev_a=base["projected_force_ev_a"],
        occupation=base["frontier_occupation"],
        gap_ev=base["gap_ev"],
        sha256=qm.digest(center),
    )
    if fd:
        for kind in ("free_energy_ev", "energy_ev"):
            result[kind + "_fd"] = (observations["minus"][kind] - observations["plus"][kind]) / (
                2 * STEP
            )
        difference = abs(base["projected_force_ev_a"] - result["free_energy_ev_fd"])
        if not difference < 0.005:
            raise ValueError(f"Free energy gradient mismatch {difference}")
        result.update(step_angstrom=STEP, error_ev_a=difference)
    print(key, temperature, result, flush=True)
    save(folder / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, default=Path("runs/electrons"))
    p.add_argument("--dest", type=Path, default=Path("runs/thermal-electrons"))
    p.add_argument("--keys", nargs="+", choices=LARGE)
    p.add_argument("--differences", action="store_true")
    args = p.parse_args()
    if not args.keys:
        compute(args.src, args.dest, SMALL, 3000, True)
    else:
        compute(args.src, args.dest, SMALL, 3000, True)
        for key in args.keys:
            compute(args.src, args.dest, key, 300, args.differences)
