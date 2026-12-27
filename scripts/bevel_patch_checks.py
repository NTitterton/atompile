"""Additional diagnostics after observing sign changes and two large slope residuals."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import bevel_patches as base
import numpy as np

COUNTERPOISE = ("tooth-1", "tooth-2", "tooth-3", "basis", "grid")
STEPS = (0.001, 0.002, 0.004, 0.008)
DIAGNOSTICS = {"xtb": "tooth-6", "aimnet": "core-5"}


def fragment(root, key):
    cfg = base.settings()
    source = root / "inputs" / (key + ".json")
    plan = json.loads((root / "inputs/index.json").read_bytes())
    pin = base.digest(source)
    if (
        plan["protocol"] != base.PIN
        or plan["source"]["array_sha256"] != cfg["sha256"]
        or pin != plan["files"][key]
    ):
        raise ValueError("Different fragment input")
    spec = json.loads(source.read_bytes())
    return base.records(spec), dict(
        protocol=base.PIN, origin=pin, key=key, extra=base.digest(Path(__file__))
    )


def save(path, receipt, call):
    if path.is_file():
        record = json.loads(path.read_bytes())
        if record["recipe"] != receipt:
            raise ValueError("Changed supplemental settings")
        return record
    print(path.name, flush=True)
    start = time.monotonic()
    result = call()
    record = dict(recipe=receipt, seconds=round(time.monotonic() - start, 3), **result)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
    return record


def difference(root, method):
    """Preserve the original failure and change only displacement or SCF accuracy."""
    key = DIAGNOSTICS[method]
    (z, x, axis, ids), source = fragment(root, key)
    normal = base.recipe(SimpleNamespace(method=method))
    if method == "aimnet":
        from nanollm.bevel.force_cpu import Predictor

        net = Predictor()
        for calc in net.m.models:
            calc.set_lrcoulomb_method("simple")
    else:
        net = None
    for tag in (method,) if net else (method, "xtb-tight"):
        model = dict(normal)
        if tag == "xtb-tight":
            model["settings"] = dict(model["settings"], accuracy=0.01)
        for offset in (0, *[d * h for h in STEPS for d in (-1, 1)]):
            value = float(offset)

            def evaluate(value=value, model=model):
                energy, gradients, aux = base.evaluate(
                    method, model, z, base.coordinates(x, axis, ids, value), not value, net
                )
                if not value:
                    aux["force_ev_a"] = gradients.tolist()
                return dict(energy_ev=energy, **aux)

            receipt = dict(source, method=model, step=value)
            save(root / "slopes" / f"{tag}-{round(1000 * value):+d}.json", receipt, evaluate)


def monomer(z, x, keep, cfg, hartree):
    """Use the entire dimer basis, fitting basis and numerical quadrature for each half."""
    from pyscf import dft, gto, lib

    if lib.num_threads() != 1 or keep.all() or not keep.any() or z[keep].sum() % 2:
        raise ValueError("Expected a closed-shell half and a single thread")

    def form(active):
        labels = [
            ("" if yes else "ghost-") + ("C" if site == 6 else "H")
            for site, yes in zip(z, active, strict=True)
        ]
        return gto.M(
            atom=list(zip(labels, x.tolist(), strict=True)),
            unit="Angstrom",
            basis=cfg["basis"],
            charge=0,
            spin=0,
            max_memory=cfg["memory_mb"],
            verbose=0,
        )

    physical = form(np.ones_like(keep))
    ghost = form(keep)
    if (
        not np.array_equal(ghost.atom_charges(), z * keep)
        or ghost.nelectron != int(z[keep].sum())
        or ghost.nao_nr() != physical.nao_nr()
        or not np.array_equal(ghost.atom_coords(), physical.atom_coords())
    ):
        raise ValueError("Ghost atoms changed the basis, coordinates or electron count")
    calc = dft.RKS(ghost).density_fit(auxbasis=cfg["auxbasis"])
    # Ghost centers must keep the complete grid of the dimer including the
    # quadrature on the other fragment. There is no density pruning.
    grid = dft.gen_grid.Grids(physical)
    grid.level = cfg["grid"]
    grid.build(with_non0tab=True)
    calc.grids = grid
    calc.small_rho_cutoff = 0
    calc.xc = cfg["functional"]
    calc.max_cycle = cfg["max_cycle"]
    calc.conv_tol = cfg["conv_tol"]
    calc.chkfile = None
    e = calc.kernel()
    gap = float(min(calc.mo_energy[calc.mo_occ == 0]) - max(calc.mo_energy[calc.mo_occ == 2]))
    aux = calc.with_df.auxmol
    if (
        not calc.converged
        or not math.isfinite(e)
        or not gap > 0
        or not np.all(aux.aoslice_by_atom()[:, 3] > aux.aoslice_by_atom()[:, 2])
    ):
        raise ValueError("Unconverged ghost calculation, missing auxiliary basis or invalid gap")
    print("SCF converged", e * hartree, calc.cycles, "cycles", flush=True)
    return dict(
        electronic_ev=e * hartree,
        gap_ev=gap * hartree,
        cycles=calc.cycles,
        points=len(calc.grids.weights),
        ao=ghost.nao_nr(),
        aux=aux.nao_nr(),
        electrons=ghost.nelectron,
    )


def designation(task):
    if task not in COUNTERPOISE:
        raise ValueError("No counterpoise check for this patch")
    key = task if task.startswith("tooth-") else "tooth-2"
    basis = "def2-tzvp" if task == "basis" else "def2-svp"
    grid = 2 if task == "grid" else 1
    return key, basis, grid


def counterpoise(root, task):
    key, basis, grid = designation(task)
    (z, x, axis, ids), source = fragment(root, key)
    spec = json.loads((root / "inputs" / (key + ".json")).read_bytes())
    moving = np.isin(np.arange(len(z)), ids)
    if any(moving[a] != moving[b] for a, b in spec["topology"]["edges"]):
        raise ValueError("Two fragments must be covalently disjoint")
    parent = base.recipe(SimpleNamespace(method="pbe", basis=basis, grid=grid))
    cfg = parent["settings"]
    step = base.settings()["spacing_angstrom"]
    for side, keep in (("input", ~moving), ("output", moving)):
        for label, h in (("minus", -step), ("plus", step)):
            loc = base.coordinates(x, axis, ids, h)
            record = dict(source, model=parent, step=h, real=side)
            save(
                root / "counterpoise" / f"{task}-{side}-{label}.json",
                record,
                lambda loc=loc, keep=keep: monomer(z, loc, keep, cfg, parent["hartree"]),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", nargs="+", choices=(*COUNTERPOISE, *DIAGNOSTICS))
    p.add_argument("--root", type=Path, default=base.ROOT)
    args = p.parse_args()
    for task in args.task:
        if task in DIAGNOSTICS:
            difference(args.root, task)
        else:
            counterpoise(args.root, task)


if __name__ == "__main__":
    main()
