"""Single-point forces on verified, fixed hydrocarbon clusters in an isolated environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.constants import physical_constants

BOHR = physical_constants["Bohr radius"][0] * 1.0e10
HARTREE = physical_constants["Hartree energy in eV"][0]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def single_xtb(z, xyz, cfg, gradient):
    from tblite.interface import Calculator

    calc = Calculator("GFN2-xTB", z, xyz / BOHR, charge=0.0, uhf=0)
    calc.set("verbosity", 0)
    calc.set("accuracy", cfg["accuracy"])
    calc.set("max-iter", cfg["max_cycle"])
    result = calc.singlepoint()
    e = float(result.get("energy"))
    forces = -HARTREE / BOHR * result.get("gradient") if gradient else None
    return dict(energy_ev=e * HARTREE), forces


def single_dft(z, xyz, cfg, gradient):
    from dftd3.interface import DispersionModel, RationalDampingParam
    from pyscf import dft, gto, lib

    if lib.num_threads() != 1:
        raise ValueError("One thread per job")
    atoms = [(int(i), v) for i, v in zip(z, xyz, strict=True)]
    mol = gto.M(
        atom=atoms,
        unit="Angstrom",
        basis=cfg["basis"],
        verbose=0,
        charge=0,
        spin=0,
        max_memory=cfg["memory_mb"],
    )
    calc = dft.RKS(mol).density_fit(auxbasis=cfg["auxbasis"])
    calc.xc = cfg["functional"]
    calc.grids.level = cfg["grid"]
    calc.max_cycle = cfg["max_cycle"]
    calc.conv_tol = cfg["conv_tol"]
    calc.chkfile = None
    start = time.monotonic()

    def monitor(state):
        if state["cycle"] % 5 == 0:
            print(
                "SCF",
                state["cycle"] + 1,
                round(state["e_tot"], 8),
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )

    calc.callback = monitor
    e = calc.kernel()
    if not calc.converged or not np.isfinite(e):
        raise ValueError("Unconverged SCF")
    gap = min(calc.mo_energy[calc.mo_occ == 0]) - max(calc.mo_energy[calc.mo_occ == 2])
    params = RationalDampingParam(method="pbe", atm=False)
    disp = DispersionModel(z, mol.atom_coords()).get_dispersion(params, grad=gradient)
    corr = float(disp["energy"])
    result = dict(
        energy_ev=float((e + corr) * HARTREE),
        dispersion_ev=corr * HARTREE,
        ao=mol.nao_nr(),
        cycles=calc.cycles,
        points=len(calc.grids.weights),
        gap_ev=float(gap * HARTREE),
    )
    print("SCF converged", result, flush=True)
    if not gradient:
        return result, None
    g = calc.nuc_grad_method()
    g.grid_response = True
    deriv = g.kernel()
    force = -HARTREE / BOHR * (deriv + disp["gradient"])
    result["dispersion_force_ev_a"] = (-HARTREE / BOHR * disp["gradient"]).tolist()
    return result, force


def config(args):
    method = args.method
    cfg = dict(method=method, spin=0, charge=0, max_cycle=150)
    packages = ["numpy", "scipy"]
    if method == "xtb":
        cfg.update(model="GFN2-xTB", accuracy=0.1)
        packages += ["tblite"]
    else:
        cfg.update(
            model="RKS PBE-D3(BJ)",
            functional="pbe,pbe",
            basis=args.basis,
            auxbasis="def2-universal-jfit",
            grid=args.grid,
            conv_tol=1e-9,
            atm=False,
            grid_response=True,
            memory_mb=1800,
        )
        packages += ["pyscf", "dftd3"]
    cfg["packages"] = {k: importlib.metadata.version(k) for k in packages}
    return cfg


def compute(args):
    src = args.root / "inputs"
    manifest = json.loads((src / "index.json").read_bytes())
    cfg = config(args)
    sub = args.dest or args.root / (
        "xtb" if args.method == "xtb" else f"pbe-{args.basis}-{args.grid}"
    )
    sub.mkdir(exist_ok=True, parents=True)
    for key in args.keys:
        if key not in manifest["files"]:
            raise ValueError("Unknown cluster")
        path = src / (key + ".json")
        sha = digest(path)
        if sha != manifest["files"][key]:
            raise ValueError("Cluster modified")
        data = json.loads(path.read_bytes())
        spec = data["topology"]
        z = np.array(spec["numbers"], dtype=np.int32)
        xyz = np.array(data["coordinates_angstrom"])
        h, _, near = spec["center"]
        direction = xyz[h] - xyz[near]
        direction /= np.linalg.norm(direction)
        method = single_xtb if args.method == "xtb" else single_dft
        if (
            not np.isin(z, [1, 6]).all()
            or len(z) > 160
            or z.sum() % 2
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("Unexpected electron count or elements")
        for shift in [0.0, -0.002, 0.002] if args.differences else [0.0]:
            name = key + ("" if not shift else "-plus" if shift > 0 else "-minus")
            out = sub / (name + ".json")
            recipe = dict(
                key=key,
                settings=cfg,
                source=sha,
                script=digest(Path(__file__)),
                offset_angstrom=shift,
                bohr_angstrom=BOHR,
                hartree_ev=HARTREE,
            )
            if out.exists():
                if json.loads(out.read_bytes())["recipe"] != recipe:
                    raise ValueError("Changed electronic calculation")
                print("Reusing", name, flush=True)
                continue
            begin = time.monotonic()
            x = xyz.copy()
            x[h] += shift * direction
            print("Starting", name, len(x), cfg, flush=True)
            stats, force = method(z, x, cfg, not shift)
            if not np.isfinite(stats["energy_ev"]):
                raise ValueError("Invalid electronic result")
            if not shift:
                if force.shape != x.shape or not np.isfinite(force).all():
                    raise ValueError("Invalid gradient")
                stats.update(
                    forces_ev_a=force.tolist(),
                    projected_h_ev_a=float(force[h] @ direction),
                    net_force_ev_a=float(np.linalg.norm(force.sum(0))),
                )
            result = dict(recipe=recipe, seconds=round(time.monotonic() - begin, 3), **stats)
            tmp = out.with_suffix(f".{os.getpid()}.partial")
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            tmp.replace(out)
            print(
                name,
                "force",
                stats.get("projected_h_ev_a"),
                "elapsed",
                result["seconds"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("pbe", "xtb"))
    p.add_argument("keys", nargs="+")
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--dest", type=Path)
    p.add_argument("--differences", action="store_true")
    p.add_argument("--grid", type=int, choices=[0, 1, 2, 3], default=1)
    p.add_argument("--basis", choices=("def2-svp", "def2-tzvp"), default="def2-svp")
    compute(p.parse_args())
