"""Compress verified motion for self-contained offline playback."""

import base64
import math

import numpy as np
from scipy.spatial import cKDTree

from nanollm.mechanics import EV_TO_PN_NM

from .dynamics import COLUMNS, INERTIA_CONVERSION


def compact(matrix):
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite data")
    return base64.b64encode(matrix.astype("<f4").tobytes()).decode("ascii")


def sites(rotor, source=None):
    atoms = rotor.atoms
    # Approximate occlusion for rendering only, from neighbors fixed in each rotor.
    distances = cKDTree(atoms.xyz).query(atoms.xyz, k=45)[0][:, 1:]
    shade = np.clip(1.2 - np.exp(-(distances**2) / 10).sum(1) * 0.033, 0.5, 1.0)
    species = atoms.numbers.copy()
    if source is not None:
        if source.shape != (len(atoms),) or not np.all(species[source == -1] == 1):
            raise ValueError("Inconsistent hydrogen cap labels")
        # A negative rendering label distinguishes only the newly added hydrogen.
        species[source == -1] = -1
    return dict(
        count=len(atoms),
        radius=rotor.radius,
        data=compact(np.column_stack((atoms.xyz, species, shade))),
    )


def samples(trace, mesh, meta, bins=512, extra=()):
    if trace.ndim != 2 or trace.shape[1] != len(COLUMNS):
        raise ValueError("Unexpected trajectory schema")
    n = meta["steps"]
    dt = meta["dt_ps"]
    if n + 1 != len(trace) or not np.allclose(trace[:, 0], np.arange(n + 1) * dt):
        raise ValueError("Unexpected clock")
    inertia = mesh.follower.inertia * INERTIA_CONVERSION
    load = abs(meta["load_pn_nm"]) / EV_TO_PN_NM
    rate = mesh.driver.period * mesh.ratio / meta["pitch_ps"]
    decay = math.exp(-dt * load / rate / inertia)
    half = trace[:-1, 3] + dt * trace[:-1, 7] / (2 * inertia)
    work = np.r_[0, np.cumsum(0.5 * inertia * half**2 * (1 - decay**2))]
    if not np.isclose(work[-1], meta["load_work_ev"], atol=1e-8, rtol=1e-9):
        raise ValueError("Inconsistent accumulated load work")
    edges = np.linspace(0, n + 1, min(len(trace), bins) + 1, dtype=int)
    # Include evenly spaced states and all local maxima by bin. Never filter a collision out.
    peak = [i + trace[i:j, 9].argmax() for i, j in zip(edges[:-1], edges[1:], strict=True)]
    choices = np.unique(
        np.r_[edges[:-1], peak, n, trace[:, 8].argmin(), np.abs(trace[:, 4]).argmax(), extra]
    ).astype(int)
    table = np.column_stack((trace[choices][:, [0, 1, 2, 4, 9, 8]], work[choices]))
    if (
        not np.isclose(table[:, 4].max(), meta["peak_reaction_nn"])
        or not np.isclose(table[:, 5].min(), meta["min_r_over_sigma"])
        or not np.isclose(np.abs(table[:, 3]).max(), meta["peak_phase_teeth"])
    ):
        raise ValueError("Telemetry extrema changed")
    return table
