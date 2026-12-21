"""Reduce an angle-resolved scan without discarding its worst observed load case."""

from dataclasses import dataclass

import numpy as np

from .lammps import PROBES

EV_PER_ANGSTROM_TO_NN = 1.602176634
EV_TO_PN_NM = 160.2176634


@dataclass(frozen=True)
class Metrics:
    support_nn: float
    peak_torque_pn_nm: float
    barrier_mev: float
    weakest_binding_ev: float
    centering_mev: float
    coaxial_torque_pn_nm: float

    @property
    def retained(self):
        return self.weakest_binding_ev > 0 and self.centering_mev > 0


def metrics(data: np.ndarray, probes=PROBES) -> Metrics:
    """Energy is relative to separated rigid components. Torque is about the shaft COM."""
    if (
        data.ndim != 3
        or data.shape[0] != len(probes)
        or data.shape[1] < 2
        or data.shape[2] != 5
        or not np.isfinite(data).all()
    ):
        raise ValueError("Expected [probe, angle, (energy, Fx, Fy, Fz, torque)]")
    xy = np.asarray(probes)[1:, :2]
    if np.any(np.linalg.norm(xy, axis=1) == 0):
        raise ValueError("Expected nonzero radial displacement after first probe")
    unit = xy / np.linalg.norm(xy, axis=1, keepdims=True)
    inward = -np.einsum("pi,pai->pa", unit, data[1:, :, 1:3])
    energy = data[:, :, 0]
    twist = np.abs(data[:, :, 4])
    # Probe 1 differs from probe 0 only by transverse translation.
    return Metrics(
        support_nn=float(inward.min() * EV_PER_ANGSTROM_TO_NN),
        peak_torque_pn_nm=float(twist.max() * EV_TO_PN_NM),
        barrier_mev=float(np.ptp(energy, axis=1).max() * 1000),
        weakest_binding_ev=float(-energy.max()),
        centering_mev=float((energy[1].mean() - energy[0].mean()) * 1000),
        coaxial_torque_pn_nm=float(twist[0].max() * EV_TO_PN_NM),
    )
