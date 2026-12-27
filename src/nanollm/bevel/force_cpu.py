"""Independent single-point forces in the separate CPU validator environment."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest
from nanollm import neural, neural_contract
from nanollm.bevel import forcecheck as fc
from nanollm.bevel import geometry, relaxed


def provenance():
    owners = importlib.metadata.packages_distributions()["nvalchemiops"]
    if len(owners) != 1:
        raise ValueError("Unclear long-range implementation")
    return dict(
        version="assembly-cpu-forces-v2",
        charge_update_dtype="float64",
        protocol=fc.PIN,
        inputs={
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(fc.__file__),
                Path(neural.__file__),
                Path(neural_contract.__file__),
                neural_contract.CODE,
                Path(geometry.__file__),
                Path(relaxed.__file__),
            ]
        },
        weights=neural.HASHES,
        packages={
            name: importlib.metadata.version(name)
            for name in ("aimnet", "torch", "numpy", "warp-lang", *owners)
        },
        arch=platform.machine(),
        compiler=subprocess.check_output(
            [os.environ.get("CC", "cc"), "--version"], text=True
        ).splitlines()[0],
        flags=list(neural_contract.OPTIONS),
    )


class Predictor:
    def __init__(self):
        cfg = fc.settings()["potential"]
        if torch.get_num_threads() != 1:
            raise ValueError("Use OMP_NUM_THREADS=1")
        if (
            cfg["revision"] != neural.REVISION
            or cfg["model"] != neural.MODEL
            or cfg["calculator"] != importlib.metadata.version("aimnet")
        ):
            raise ValueError("Wrong model or library")
        self.m = neural.Ensemble(device=cfg["device"], members=len(cfg["members"]))
        self.cfg = cfg
        self.damping(cfg["dsf_alpha"])

    def damping(self, alpha):
        for m in self.m.models:
            m.set_lrcoulomb_method("dsf", cutoff=self.cfg["dsf_cutoff_angstrom"], dsf_alpha=alpha)
            if m.dftd3_cutoff != self.cfg["d3_cutoff_angstrom"] or m.coulomb_method != "dsf":
                raise ValueError("Different long-range options")

    def __call__(self, x, z, *, stock=False):
        if x.shape != (len(z), 3) or not np.isfinite(x).all() or not np.isin(z, [1, 6]).all():
            raise ValueError("Expected finite C/H coordinates")
        predictions = []
        for m in self.m.models:
            data = dict(
                coord=torch.tensor(x[None], dtype=torch.float32),
                numbers=torch.tensor(z[None], dtype=torch.int64),
                charge=torch.zeros(1),
            )
            with nullcontext() if stock else neural_contract.bounded(m):
                values = m(data, forces=True)
            predictions.append(
                (
                    values["energy"].item(),
                    values["forces"].detach().numpy()[0].copy(),
                    values["charges"].detach().numpy()[0].copy(),
                )
            )
            del values, data
        e = np.array([p[0] for p in predictions])
        f = np.stack([p[1] for p in predictions])
        q = np.stack([p[2] for p in predictions])
        if q.shape != (4, len(z)) or not np.isfinite(q).all():
            raise ValueError("Incomplete charges")
        if f.shape != (4, len(z), 3) or not np.isfinite(e).all() or not np.isfinite(f).all():
            raise ValueError("Incomplete prediction")
        return e, f, q


def peak(x):
    return float(np.max(np.abs(x)))


def calibration(model, db):
    """Only the designated cold control enters the code and rigid body checks."""
    cfg = fc.settings()["checks"]
    r = next(r for r in relaxed.frames(db, offset=1144) if r.info["state_id"] == cfg["cold_id"])
    if r.info["stage"] != "cold":
        raise ValueError("Calibration must be disjoint from warm poses")
    x, z = r.positions.copy(), geometry.assembly().numbers.copy()
    small = []
    for n in cfg["native_prefixes"]:
        e1, f1, q1 = model(x[:n], z[:n], stock=True)
        e2, f2, q2 = model(x[:n], z[:n])
        small.append(
            dict(count=n, energy_ev=peak(e1 - e2), force_ev_a=peak(f1 - f2), charge_e=peak(q1 - q2))
        )
        print(small[-1], flush=True)
    e, f, q = model(x, z)
    fc.validate(e, f, q)
    side = fc.resultant(f)
    print("Resultants", side, flush=True)
    rot = np.eye(3)[[1, 2, 0]]
    transformed = x[::-1] @ rot + [0.125, -0.25, 0.5]
    et, ft, qt = model(transformed, z[::-1].copy())
    ft = ft[:, ::-1] @ rot.T
    dy = cfg["translation_step_angstrom"]
    upper, lower = x.copy(), x.copy()
    upper[fc.output(), 1] += dy
    lower[fc.output(), 1] -= dy
    plus, _, _ = model(upper, z)
    minus, _, _ = model(lower, z)
    slope = (minus - plus) / (2 * dy)
    analytic = side[:, 1] / fc.NN
    tests = dict(
        max_stock_ev=max(d["energy_ev"] for d in small),
        max_stock_ev_a=max(d["force_ev_a"] for d in small),
        max_transform_ev=peak(et - e),
        max_transform_ev_a=peak(ft - f),
        max_transform_side_nn=float(np.linalg.norm(fc.resultant(ft) - side, axis=1).max()),
        max_imbalance_nn=max(fc.imbalance(f), fc.imbalance(ft)),
        max_slope_ev_a=peak(analytic - slope),
    )
    print("Verification", tests, flush=True)
    sensitivity = []
    for alpha in cfg["dsf_sensitivity"]:
        model.damping(alpha)
        _, fa, _ = model(x, z)
        sensitivity.append(
            dict(
                alpha=alpha,
                side_nn=fc.resultant(fa).tolist(),
                max_change_nn=float(np.linalg.norm(fc.resultant(fa) - side, axis=1).max()),
            )
        )
    model.damping(model.cfg["dsf_alpha"])
    return dict(
        state=r.info,
        source=provenance(),
        small=small,
        measurements=tests,
        failed=[k for k, v in tests.items() if v > cfg[k]],
        energy_ev=e.tolist(),
        net_charge_e=q.sum(axis=1, dtype=np.float64).tolist(),
        peak_charge_e=np.abs(q).max(axis=1).tolist(),
        transform_charge_e=peak(q - qt[:, ::-1]),
        side_nn=side.tolist(),
        sensitivity=sensitivity,
        analytic_ev_a=analytic.tolist(),
        slope_ev_a=slope.tolist(),
        sha256=fc.array_hash(e, f, q),
    )
