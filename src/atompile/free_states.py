"""Reconstruct the measured free-rim work from finished-order atomic states."""

from __future__ import annotations

import numpy as np

from . import gear_states
from .brake import EV_TO_PN_NM


def field(z, x, sector):
    if (
        type(sector) is not int
        or not 0 <= sector < 8
        or z.ndim != 1
        or x.shape != (len(z), 3)
        or not np.isin(z, [1, 6]).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid carbon gear or sector")
    radius = np.hypot(x[:, 0], x[:, 1])
    hub = (radius <= 10) & (z == 6)
    j = np.floor(np.arctan2(x[:, 1], x[:, 0]) / (np.pi / 4)).astype(int) % 8
    rim = (radius >= 40) & (z == 6) & (j == sector)
    if not (rim.any() and hub.any()):
        raise ValueError("Empty support or load")
    f = np.zeros_like(x, dtype=float)
    f[rim] = np.cross([0.0, 0.0, 1.0], x[rim]) / np.sum(x[rim, :2] ** 2)
    gear_states.close(float(np.cross(x, f).sum(0)[2]), 1.0, 1e-12)
    return hub, f


def compare(z, x, sector, row, yf, baseline):
    """Derive the shift, applied moment, forces and support reactions from atom arrays."""
    hub, f = field(z, x, sector)
    if yf.shape != (len(z), 6) or not np.isfinite(yf).all():
        raise ValueError("Invalid free-rim state")
    y, force = yf[:, :3], yf[:, 3:]
    if (
        baseline.shape != x.shape
        or not np.isfinite(baseline).all()
        or not np.array_equal(y[hub], x[hub])
        or not np.array_equal(baseline[hub], x[hub])
    ):
        raise ValueError("Changed hub positions")
    applied = f * (row["nominal_pN_nm"] / EV_TO_PN_NM)
    mobile = (force + applied)[~hub]
    moment = np.cross(y, applied).sum(axis=0)
    support = -force[hub]
    balance = applied.sum(axis=0) + support.sum(axis=0)
    couple = moment + np.cross(y[hub], support).sum(axis=0)

    def length(a):
        return float(np.sqrt(np.sum(a * a)))

    def travel(a, b):
        return float(np.sqrt(np.max(np.sum((a - b) ** 2, axis=1))))

    shift = float(np.einsum("ij,ij->", f, y - baseline))
    actual = dict(
        shift=shift,
        axial_pN_nm=float(moment[2]) * EV_TO_PN_NM,
        max_departure_A=travel(y, baseline),
        max_relaxation_A=travel(y, x),
        free_norm_eV_A=length(mobile),
        internal_net_eV_A=length(force.sum(0)),
        internal_moment_eV=length(np.cross(y, force).sum(axis=0)),
        balance_eV_A=length(balance),
        moment_error_pN_nm=length(couple) * EV_TO_PN_NM,
    )
    for k, v in actual.items():
        gear_states.close(row[k], v, 1e-12 if k == "shift" else 5e-8)
    for target, value in zip(
        row["external_force_pN"], applied.sum(0) * 10 * EV_TO_PN_NM, strict=True
    ):
        gear_states.close(target, float(value), 1e-9)
    work = float(np.sum(applied * (y - baseline)))
    gear_states.close(work, shift * row["nominal_pN_nm"] / EV_TO_PN_NM, 1e-12)
    return dict(
        shift=shift,
        work_eV=work,
        sites=len(z),
        hub=int(hub.sum()),
        loaded=int(f.any(1).sum()),
        residual_work_eV=float(np.sum(mobile * (y - baseline)[~hub])),
    )
