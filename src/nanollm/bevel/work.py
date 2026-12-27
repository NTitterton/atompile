"""Separate force work on a straight displacement from integration of kinetic energy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Position:
    x: np.ndarray
    v: np.ndarray
    force: np.ndarray
    energy: np.ndarray
    row: np.ndarray


def projected(force, dx):
    """Work in eV for each member if the Cartesian forces were held fixed."""
    return np.einsum("mij,ij->m", force, dx, dtype="f8")


def quadrature(samples, drop, divisions):
    """Trapezoids from exactly nested sets, plus Simpson estimates for even sizes."""
    values = np.asarray(samples, float)
    if (
        values.shape != (max(divisions) + 1, len(drop))
        or not np.isfinite(values).all()
        or not np.isfinite(drop).all()
        or any(n < 1 or (len(values) - 1) % n for n in divisions)
    ):
        raise ValueError("Invalid or incomplete work samples")
    out = []
    for n in divisions:
        g = values[:: (len(values) - 1) // n]
        error = drop - (g[1:] + g[:-1]).mean(axis=0) / 2
        row = dict(intervals=n, trapezoid_error_ev=error.tolist(), mean_ev=float(error.mean()))
        if n % 2 == 0:
            simpson = drop - (g[2::2] + 4 * g[1::2] + g[:-1:2]).mean(axis=0) / 6
            row.update(simpson_error_ev=simpson.tolist(), simpson_mean_ev=float(simpson.mean()))
        out.append(row)
    return out


def step(system, a, b):
    """Compute residuals in eV. Positive means the accounted work exceeds the energy gain."""
    dx = b.x - a.x
    mean_force = (a.force + b.force) * 0.5
    w = projected(mean_force, dx)
    d = a.energy - b.energy - w
    external = (b.row[7] - a.row[7]) - (b.row[10] - a.row[10])
    kinetic = float(external + w.mean() - (b.row[6] - a.row[6]))
    residual = float(b.row[11] - a.row[11])
    if not np.isfinite([residual, kinetic, *d]).all() or abs(residual - d.mean() - kinetic) > 1e-7:
        raise ValueError("Unexplained change in work residual")
    free = ~system.fixed
    h = system.dt
    m = system.mass[free]
    old, new = (p.force.mean(0)[free] for p in (a, b))
    predicted = (h * h / 8) * ((old - new) * (old + new)).sum(1) / m
    dv = (b.v[free] - a.v[free]) * (a.v[free] + b.v[free])
    measured = (0.5 * (old + new) * dx[free]).sum(1) - 0.5 * m * dv.sum(1)
    peak = float(np.abs(predicted - measured).max())
    if not np.isfinite(peak) or peak > 1e-7:
        raise ValueError("Kinetic increment inconsistent with the two kicks")
    return dict(
        change_ev=residual,
        member_defect_ev=d.tolist(),
        potential_ev=float(d.mean()),
        kinetic_ev=kinetic,
        free_kick_ev=float(predicted.sum()),
        constrained_ev=float(kinetic - measured.sum()),
        peak_identity_error_ev=peak,
    )


def summary(rows):
    if not rows:
        raise ValueError("Empty work audit")

    def total(k):
        return float(sum(row[k] for row in rows))

    def peak(k):
        return float(max(abs(row[k]) for row in rows))

    d = np.array([row["member_defect_ev"] for row in rows])
    return dict(
        steps=len(rows),
        residual_ev=total("change_ev"),
        potential_ev=total("potential_ev"),
        kinetic_ev=total("kinetic_ev"),
        free_kick_ev=total("free_kick_ev"),
        constrained_ev=total("constrained_ev"),
        peak_identity_error_ev=peak("peak_identity_error_ev"),
        peak_change_ev=peak("change_ev"),
        peak_potential_ev=peak("potential_ev"),
        peak_kinetic_ev=peak("kinetic_ev"),
        member_sum_ev=d.sum(0).tolist(),
        member_peak_ev=np.max(abs(d), 0).tolist(),
    )
