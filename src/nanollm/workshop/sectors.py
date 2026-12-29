"""Infinitesimal sector loads for a mass-preserving body design game.

The uncalibrated springs match body_response. Only the hub is held here.
Each column applies one unit of axial moment to a separate arc of the rim.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import body_response as spring
from .body_cuts import radii


def sectors(x, offset=0):
    """Counterclockwise half-open bins, starting at +x, offset in half bins."""
    if type(offset) is not int or offset not in (0, 1):
        raise ValueError("Invalid angular origin")
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite carbon coordinates")
    bins = np.arctan2(x[:, 1], x[:, 0]) * (4 / np.pi)
    return np.floor(bins - 0.5 * offset).astype(int) % 8


def loads(x, shifted=True):
    if type(shifted) is not bool:
        raise ValueError("Expected a boolean for rotated sectors")
    x = np.asarray(x, float)
    sectors(x)
    r = radii(x)
    rim = r >= spring.OUTER
    if not rim.any():
        raise ValueError("No rim")
    forces = np.zeros((len(x), 3, 16 if shifted else 8))
    count = []
    for offset in range(1 + int(shifted)):
        bins = sectors(x, offset)
        for j in range(8):
            selected = rim & (bins == j)
            if not selected.any():
                raise ValueError("Empty sector")
            tangent = spring.modes(x[selected])
            forces[selected, :, j + 8 * offset] = tangent / np.sum(tangent**2)
            count.append(int(selected.sum()))
    if not np.allclose(np.einsum("ij,ijk->k", spring.modes(x), forces), 1, rtol=0, atol=1e-12):
        raise ValueError("Wrong torque")
    return count, forces


def equilibrium(x, first, second, targets):
    """One common symmetric system and one right hand side per load.

    Compare support reactions to applied forces and moments in all axes.
    Cross-work checks include reciprocity and the diagonal energy identity.
    """
    x = np.asarray(x, float)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or not np.isfinite(x).all()
        or targets.ndim != 3
        or targets.shape[:2] != x.shape
        or not 1 <= targets.shape[2] <= 16
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Invalid sector inputs")
    hub = radii(x) <= spring.INNER
    if not hub.any() or hub.all() or targets[hub].any():
        raise ValueError("Invalid hub or applied hub force")
    if not len(first) or not len(second):
        raise ValueError("Expected both spring types")
    d = spring.rigidity(x, np.vstack((first, second)))
    w = np.r_[np.ones(len(first)), np.full(len(second), spring.WEIGHT)]
    d = (sparse.diags(np.sqrt(w)) @ d).tocsr()
    free = np.repeat(~hub, 3)
    a = d[:, free]
    hessian = (a.T @ a).tocsc()
    rhs = targets.reshape(len(free), -1)
    try:
        solver = splu(
            hessian,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        pivot = float(solver.U.diagonal().min())
        if not np.isfinite(pivot) or pivot < 1e-11:
            raise ValueError("Unrestrained mode")
        u = np.zeros_like(rhs, dtype=float)
        u[free] = solver.solve(rhs[free])
    except RuntimeError as exc:
        raise ValueError("Unrestrained mode") from exc
    # Correct the solve in extension space. Assembling the normal matrix can
    # lose precision on extremely compliant drawings (e.g. opening.0476).
    # Use the same single refinement for every drawing and load.
    before = d @ u
    work0 = rhs.T @ u
    initial_error = float(np.max(np.abs(before.T @ before - work0)))
    if not np.isfinite(initial_error):
        raise ValueError("Nonfinite initial solution")
    correction = solver.solve(rhs[free] - (d.T @ before)[free])
    u[free] += correction
    extension = d @ u
    grad = d.T @ extension
    work = rhs.T @ u
    compliance = np.diag(work)
    all_forces = np.where(free[:, None], rhs, grad).reshape(targets.shape)
    moment = np.cross(x[:, None, :], all_forces.transpose(0, 2, 1)).sum(axis=0)

    def norm(m):
        return float(np.abs(m).max())

    check = dict(
        equilibrium=norm(grad[free] - rhs[free]),
        force=norm(all_forces.sum(axis=0)),
        moment=norm(moment),
        reciprocity=norm(work - work.T),
        work=norm(extension.T @ extension - work),
    )
    if (
        not np.isfinite(compliance).all()
        or not (compliance > 1e-12).all()
        or any(not np.isfinite(v) or v > 1e-9 for v in check.values())
    ):
        raise ValueError("Unbalanced sector solution")
    return 1 / compliance, dict(min_pivot=pivot, initial_work=initial_error, **check)


def measure(part, shifted=True):
    sites, first, second = spring.edges(part.atoms.numbers, part.bonds)
    x = part.atoms.xyz[sites]
    sizes, forces = loads(x, shifted)
    k, checks = equilibrium(x, first, second, forces)
    return dict(
        hub=int((radii(x) <= spring.INNER).sum()),
        rim=sizes,
        direct=len(first),
        second=len(second),
        stiffness_A2=k.tolist(),
        checks=checks,
    )
