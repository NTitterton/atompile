"""Independent second-order rescue for the largest capped contacts, with a reference check."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import cluster_energy as qm
import numpy as np

PROTOCOL = dict(
    version="newton-scf-1",
    guess_grid=0,
    guess_shift_hartree=0.35,
    guess_steps=12,
    max_macro=14,
    max_inner=8,
    convergence=1e-10,
    gradient_tolerance=5e-6,
    residual_limit=1e-4,
)
CONTROL = "h15558-1-damped"


def solve(z, xyz, cfg):
    from dftd3.interface import DispersionModel, RationalDampingParam
    from pyscf import dft, gto, lib

    if lib.num_threads() != 1:
        raise ValueError("Expected a single electronic thread")
    mol = gto.M(
        atom=[(int(i), x) for i, x in zip(z, xyz, strict=True)],
        unit="Angstrom",
        basis=cfg["basis"],
        verbose=0,
        spin=0,
        charge=0,
        max_memory=cfg["memory_mb"],
    )

    def solver(grid):
        obj = dft.RKS(mol).density_fit(auxbasis=cfg["auxbasis"])
        obj.xc = cfg["functional"]
        obj.grids.level = grid
        obj.chkfile = None
        return obj

    tick = time.monotonic()
    guess = solver(PROTOCOL["guess_grid"])
    guess.level_shift = PROTOCOL["guess_shift_hartree"]
    guess.max_cycle = PROTOCOL["guess_steps"]
    guess.conv_tol = 1e-7
    guess.callback = lambda env: print(
        "Guess",
        env["cycle"] + 1,
        round(env["e_tot"], 9),
        round(time.monotonic() - tick, 1),
        flush=True,
    )
    guess.kernel()
    coeff, occ = guess.mo_coeff, guess.mo_occ
    if not np.isfinite(coeff).all() or not np.isin(occ, [0, 2]).all() or sum(occ) != z.sum():
        raise ValueError("Invalid starting orbitals")
    del guess
    gc.collect()

    base = solver(cfg["grid"])
    mf = base.newton()
    mf.max_cycle = PROTOCOL["max_macro"]
    mf.max_cycle_inner = PROTOCOL["max_inner"]
    mf.conv_tol = PROTOCOL["convergence"]
    mf.conv_tol_grad = PROTOCOL["gradient_tolerance"]
    mf.chkfile = None
    history = {}

    def track(env):
        if "imacro" in env and "norm_gorb" in env:
            n = env["imacro"] + 1
            history[n] = dict(
                cycle=n, energy_hartree=float(env["e_tot"]), gradient=float(env["norm_gorb"])
            )
            print(
                "Newton",
                n,
                round(env["e_tot"], 11),
                round(env["norm_gorb"], 9),
                round(time.monotonic() - tick, 1),
                flush=True,
            )

    mf.callback = track
    e = float(mf.kernel(mo_coeff=coeff, mo_occ=occ))
    if not mf.converged or not history or not np.isfinite(e):
        raise ValueError("Second-order SCF did not converge")
    base.mo_coeff, base.mo_occ, base.mo_energy = mf.mo_coeff, mf.mo_occ, mf.mo_energy
    base.converged = True
    base.e_tot = e
    del mf
    gc.collect()

    # Independently check the final, unshifted energy, occupations and first derivatives.
    dm = base.make_rdm1()
    core = base.get_hcore()
    potential = base.get_veff(mol, dm)
    orbit = float(np.linalg.norm(base.get_grad(base.mo_coeff, base.mo_occ, core + potential)))
    difference = float(abs(base.energy_tot(dm, core, potential) - e))
    gap = float(min(base.mo_energy[base.mo_occ == 0]) - max(base.mo_energy[base.mo_occ == 2]))
    if not orbit <= PROTOCOL["residual_limit"] or not gap > 0 or not difference <= 1e-8:
        raise ValueError(f"Unshifted SCF check failed {orbit=} {gap=} {difference=}")
    disp = DispersionModel(z, mol.atom_coords()).get_dispersion(
        RationalDampingParam(method="pbe", atm=False), grad=True
    )
    gradient = base.nuc_grad_method()
    gradient.grid_response = True
    f = -qm.HARTREE / qm.BOHR * (gradient.kernel() + disp["gradient"])
    return dict(
        energy_ev=float((e + disp["energy"]) * qm.HARTREE),
        orbital_residual=orbit,
        energy_check_hartree=difference,
        ao=mol.nao_nr(),
        cycles=max(history),
        history=list(history.values()),
        points=len(base.grids.weights),
        gap_ev=float(gap * qm.HARTREE),
        dispersion_ev=float(disp["energy"] * qm.HARTREE),
        dispersion_force_ev_a=(-qm.HARTREE / qm.BOHR * disp["gradient"]).tolist(),
    ), f


def compute(root, dest, key, check=False):
    src = root / "inputs" / (key + ".json")
    index = json.loads((root / "inputs/index.json").read_bytes())
    sha = qm.digest(src)
    if index["files"][key] != sha or (not check and "-3-" not in key):
        raise ValueError("Unexpected cluster")
    entry = json.loads(src.read_bytes())
    t = entry["topology"]
    z = np.array(t["numbers"], np.int32)
    x = np.array(entry["coordinates_angstrom"])
    if (
        (len(z) != 30 if check else len(z) != 115)
        or not np.isin(z, [1, 6]).all()
        or z.sum() % 2
        or x.shape != (len(z), 3)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Bad geometry or valence")
    h, _, near = t["center"]
    unit = x[h] - x[near]
    unit /= np.linalg.norm(unit)
    if check:
        x[h] -= 0.15 * unit
    cfg = qm.config(argparse.Namespace(method="pbe", basis="def2-svp", grid=1))
    recipe = dict(
        key=key,
        source=sha,
        settings=cfg,
        offset_angstrom=-0.15 if check else 0.0,
        script=qm.digest(Path(__file__)),
        bohr_angstrom=qm.BOHR,
        hartree_ev=qm.HARTREE,
        retry=dict(**PROTOCOL, config_script=qm.digest(Path(qm.__file__))),
    )
    control = dest / "control.json"
    file = control if check else dest / "pbe-def2-svp-1" / (key + ".json")
    if not check:
        passed = json.loads(control.read_bytes())
        if (
            passed["recipe"]["script"] != recipe["script"]
            or passed["recipe"]["retry"] != recipe["retry"]
            or not passed["control"]["max_force_error_ev_a"] <= 1e-4
        ):
            raise ValueError("Complete the control first")
    if file.exists():
        if json.loads(file.read_bytes())["recipe"] != recipe:
            raise ValueError("Changed second-order protocol")
        return
    tick = time.monotonic()
    print("Starting", key, "atoms", len(z), flush=True)
    stats, forces = solve(z, x, cfg)
    net = float(np.linalg.norm(forces.sum(axis=0)))
    if not net < 0.005 or not np.isfinite(forces).all():
        raise ValueError("Force check failed")
    result = dict(
        recipe=recipe,
        **stats,
        forces_ev_a=forces.tolist(),
        net_force_ev_a=net,
        projected_h_ev_a=float(forces[h] @ unit),
        seconds=round(time.monotonic() - tick, 2),
    )
    if check:
        reference = root / "line-pbe-def2-svp-1" / CONTROL / "-150.json"
        original = json.loads(reference.read_bytes())
        d = float(np.max(abs(forces - original["forces_ev_a"])))
        delta = float(abs(stats["energy_ev"] - original["energy_ev"]))
        if not d <= 1e-4 or not delta <= 1e-6 or original["recipe"]["source"] != sha:
            raise ValueError(f"Mismatch vs independent rescue {d=} {delta=}")
        result["control"] = dict(
            reference=qm.digest(reference),
            max_force_error_ev_a=d,
            energy_error_ev=delta,
        )
        print(result["control"], flush=True)
    else:
        result["control_sha256"] = qm.digest(control)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)
    print(
        key,
        "converged",
        stats["cycles"],
        "orbital residual",
        stats["orbital_residual"],
        "force",
        result["projected_h_ev_a"],
        "elapsed",
        result["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--dest", type=Path, default=Path("runs/electrons-newton"))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--control", action="store_true")
    g.add_argument(
        "--keys",
        nargs="+",
        choices=[f"h{k}-3-{state}" for k in (15558, 15703) for state in ("damped", "opened")],
    )
    a = p.parse_args()
    if a.control:
        compute(a.root, a.dest, CONTROL, True)
    else:
        for key in a.keys:
            compute(a.root, a.dest, key)
