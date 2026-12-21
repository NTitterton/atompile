"""Compute a starting density with damped Pulay mixing of Kohn-Sham matrices."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import thermal_density as density

qm = density.qm


def mix(previous, residuals, weight):
    """Minimize the combined matrix residual with coefficients constrained to sum to one."""
    if len(previous) != len(residuals) or not previous or not 0 < weight <= 1:
        raise ValueError("Invalid mixing history")
    if len(previous) == 1:
        return previous[0] + weight * residuals[0]
    errors = np.array(residuals)
    gram = errors @ errors.T
    scale = gram.diagonal().clip(1e-34) ** 0.5
    matrix = gram / np.outer(scale, scale)
    # Solve the constrained problem with scaled residuals. Keep the affine sum equal to one.
    b = 1 / scale
    coeff = np.linalg.solve(matrix + 1e-11 * np.eye(len(gram)), b) * b
    coeff /= sum(coeff)
    return coeff @ np.array(previous) + weight * (coeff @ errors)


def initial(mf, guess, steps, history=14, weight=0.45):
    s = mf.get_ovlp()
    lower = np.linalg.cholesky(s)
    h = mf.get_hcore()
    if guess is None:
        guess = mf.get_init_guess()
    if (
        guess.shape != s.shape
        or not np.isfinite(guess).all()
        or not np.allclose(guess, guess.T, atol=1e-9, rtol=0)
    ):
        raise ValueError("Bad starting density")
    field = h + mf.get_veff(mf.mol, guess)
    states, errors = [], []
    trace = []
    tick = time.monotonic()
    for i in range(steps):
        _, _, dm = density.response(mf, field, s)
        out = h + mf.get_veff(mf.mol, dm)
        _, _, next_dm = density.response(mf, out, s)
        delta = float(np.linalg.norm(density.residual(lower, next_dm, dm)))
        difference = (out - field).ravel()
        norm = float(np.linalg.norm(difference))
        print(
            i + 1,
            "change",
            norm,
            "density",
            delta,
            "seconds",
            round(time.monotonic() - tick, 2),
            flush=True,
        )
        if not np.isfinite(delta + norm):
            raise ValueError("Invalid fixed-point error")
        trace.append(dict(step=i + 1, potential=norm, density=delta))
        if delta < 2e-10 and norm < 2e-10:
            return dm, trace
        states = (states + [field.ravel()])[-history:]
        errors = (errors + [difference])[-history:]
        field = mix(states, errors, weight).reshape(h.shape)
    raise ValueError("No fixed point")


def solve(root, key, guess, dest, offset):
    from pyscf import dft, gto, lib, scf

    if lib.num_threads() != 1:
        raise ValueError("Use a single electronic thread")
    file = root / "inputs" / f"{key}.json"
    sha = qm.digest(file)
    if sha != json.loads((root / "inputs/index.json").read_bytes())["files"][key]:
        raise ValueError("Changed source coordinates")
    rec = json.loads(file.read_bytes())
    t = rec["topology"]
    z = np.asarray(t["numbers"], np.int32)
    h, _, b = t["center"]
    x = np.asarray(rec["coordinates_angstrom"])
    axis = x[h] - x[b]
    x[h] += axis * offset / np.linalg.norm(axis)
    temp = 3000 if key == density.SMALL else 300
    cfg = qm.config(argparse.Namespace(method="pbe", basis="def2-svp", grid=1))
    mol = gto.M(
        atom=[(int(e), r) for e, r in zip(z, x, strict=True)],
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
    mf.chkfile = None
    mf = scf.addons.smearing_(mf, sigma=density.KB * temp / qm.HARTREE, method="fermi")
    inputs = dict(
        source=sha,
        key=key,
        offset=offset,
        kelvin=temp,
        settings=cfg,
        initial=qm.digest(guess) if guess else None,
        script=qm.digest(Path(__file__)),
        helper=qm.digest(Path(density.__file__)),
        profile=qm.digest(Path(qm.__file__)),
        version="potential-start-v1",
    )
    if dest.exists() or dest.suffix != ".npy" or dest.with_suffix(".json").exists():
        raise ValueError("Use a new .npy destination")
    seed = np.load(guess, allow_pickle=False) if guess else None
    if guess and qm.digest(guess) != inputs["initial"]:
        raise ValueError("Starting density changed during read")
    result, trace = initial(mf, seed, 80)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as file:
        np.save(file, result, allow_pickle=False)
    density.original.save(
        dest.with_suffix(".json"), dict(inputs=inputs, steps=trace, density=qm.digest(dest))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=(density.SMALL, *density.LARGE))
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--guess", type=Path)
    p.add_argument("--offset", type=float, default=0.0, choices=(0.0, -density.STEP, density.STEP))
    a = p.parse_args()
    solve(a.root, a.key, a.guess, a.dest, a.offset)
