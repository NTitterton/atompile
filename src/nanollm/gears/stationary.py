"""Minimize a fixed AIREBO system with a sparse change of variables.

Use a spring graph to scale displacements, never to score an energy. All
function values and forces, including those on fixed sites, come from LAMMPS.
"""

from __future__ import annotations

import ctypes as ct
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

from nanollm.lammps import initialization, write_data

SHARED = Path(".local/build/force") / (
    "liblammps.dylib" if sys.platform == "darwin" else "liblammps.so"
)


class Library:
    """Serial C interface. Atom IDs are contiguous and map directly to input rows."""

    def __init__(self, path):
        lib = ct.CDLL(str(path.resolve()))
        addr = ct.c_void_p
        string = ct.c_char_p
        i = ct.c_int
        calls = {
            "open_no_mpi": (addr, i, ct.POINTER(string), addr),
            "version": (i, addr),
            "close": (None, addr),
            "commands_string": (None, addr, string),
            "get_natoms": (ct.c_double, addr),
            "get_thermo": (ct.c_double, addr, string),
            "gather_atoms": (None, addr, string, i, i, addr),
            "scatter_atoms": (None, addr, string, i, i, addr),
            "has_error": (i, addr),
            "get_last_error_message": (i, addr, string, i),
        }
        for name, (output, *args) in calls.items():
            fn = getattr(lib, "lammps_" + name)
            fn.restype = output
            fn.argtypes = args
        self.lib = lib

    def check(self):
        if self.lib.lammps_has_error(self.handle):
            msg = ct.create_string_buffer(4096)
            self.lib.lammps_get_last_error_message(self.handle, msg, len(msg))
            raise RuntimeError(msg.value.decode(errors="replace"))

    def __enter__(self):
        args = [b"nanollm", b"-log", b"none", b"-screen", b"none", b"-nocite"]
        self.handle = self.lib.lammps_open_no_mpi(len(args), (ct.c_char_p * len(args))(*args), None)
        if not self.handle:
            raise RuntimeError("Unable to initialize LAMMPS")
        self.check()
        self.version = self.lib.lammps_version(self.handle)
        return self

    def __exit__(self, *args):
        self.lib.lammps_close(self.handle)
        self.handle = None

    def _run(self, commands):
        self.lib.lammps_commands_string(self.handle, commands.encode())
        self.check()

    def setup(self, root, parts):
        # Exactly the isolated nonperiodic system in the offline FIRE/CG run.
        if not re.fullmatch(r"[\w./ -]+", str(root)):
            raise ValueError("Invalid temporary path")
        commands = initialization(len(parts[0])).replace(
            "boundary f f f", "atom_modify map array sort 0 0.0\nboundary f f f"
        )
        for filename in ("CH.airebo", "bearing.data"):
            commands = commands.replace(filename, '"' + str(root / filename) + '"')
        self._run(
            commands
            + "thermo 1\nthermo_style custom step pe\nthermo_modify norm no\nrun 0 post no\n"
        )
        self.n = sum(map(len, parts))
        if self.lib.lammps_get_natoms(self.handle) != self.n:
            raise ValueError("Unexpected atom count")
        self.initial = np.vstack([a.xyz for a in parts])
        if not np.allclose(self._array(b"x"), self.initial, rtol=0, atol=1e-10):
            raise ValueError("Wrong atom mapping")

    def _array(self, key):
        data = np.empty((self.n, 3), dtype=np.float64)
        self.lib.lammps_gather_atoms(self.handle, key, 1, 3, data.ctypes.data)
        self.check()
        if not np.isfinite(data).all():
            raise ValueError("Non-finite state")
        return data

    def compute(self, pos):
        x = np.ascontiguousarray(pos, dtype=np.float64)
        if (
            x.shape != (self.n, 3)
            or not np.isfinite(x).all()
            or np.max(np.abs(x - self.initial)) > 6
        ):
            raise ValueError("Excessive displacement or invalid coordinates")
        self.lib.lammps_scatter_atoms(self.handle, b"x", 1, 3, x.ctypes.data)
        self.check()
        # No integration fix. One force evaluation with normal neighbor checks.
        self._run("run 1 pre no post no\n")
        if self.lib.lammps_get_natoms(self.handle) != self.n or not np.array_equal(
            self._array(b"x"), x
        ):
            raise ValueError("Atoms moved during static measurement")
        energy = self.lib.lammps_get_thermo(self.handle, b"pe")
        self.check()
        if not np.isfinite(energy):
            raise ValueError("Non-finite energy")
        return energy, self._array(b"f")


@contextmanager
def forces(sim, parts, path=SHARED):
    if sim.field != "airebo" or len(parts) != 2:
        raise ValueError("Expected an AIREBO pair")
    with tempfile.TemporaryDirectory() as folder, Library(path) as engine:
        root = Path(folder).resolve()
        write_data(root, parts)
        shutil.copyfile(sim.potential, root / "CH.airebo")
        engine.setup(root, parts)
        yield engine


def springs(xyz, bonds, stiff, mask):
    """Harmonic coordinate metric. The two short contacts are highly anisotropic."""
    n = len(xyz)
    if mask.shape != (n,) or mask.dtype != np.bool_ or not mask.any() or mask.all():
        raise ValueError("Missing mobile sites or support")

    def pairs(rows):
        if not len(rows):
            return sparse.csr_matrix((0, n))
        a, b = np.asarray(rows).T
        if np.any(a == b) or min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= n:
            raise ValueError("Invalid endpoints")
        i = np.arange(len(a))
        return sparse.coo_matrix(
            (np.repeat([1.0, -1.0], len(a)), (np.r_[i, i], np.r_[a, b])), (len(a), n)
        ).tocsr()

    edge = pairs(bonds)
    lap = edge.T @ edge
    metric = sparse.kron(12 * lap + 0.02 * sparse.eye(n), sparse.eye(3), format="csc")
    if len(stiff):
        special = pairs(stiff)
        vectors = special @ xyz
        if np.min(np.linalg.norm(vectors, axis=1)) < 0.5:
            raise ValueError("Collapsed pair")
        unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        projection = sparse.block_diag([u[None, :] for u in unit], format="csr")
        directed = projection @ sparse.kron(special, sparse.eye(3))
        metric = metric + 4200 * (directed.T @ directed)
    mobile = np.repeat(~mask, 3)
    return metric[mobile][:, mobile].tocsc()


class Transform:
    """Map reduced displacements to Cartesian coordinates and pull gradients back."""

    def __init__(self, metric):
        fac = splu(
            metric,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        diag = fac.U.diagonal()
        if not np.array_equal(fac.perm_r, fac.perm_c) or not np.all(diag > 0):
            raise ValueError("Expected a positive definite metric")
        self.order = fac.perm_r
        self.inverse = np.argsort(self.order)
        self.scale = diag**-0.5
        self.l = splu(fac.L, permc_spec="NATURAL", diag_pivot_thresh=0.0)
        # Also catch a permutation or triangular-solve change at runtime.
        check = np.random.default_rng(5148).standard_normal(len(diag))
        if not np.allclose(self.pull(metric @ self.step(check)), check, atol=1e-8, rtol=1e-8):
            raise ValueError("Failed spring factorization")

    def step(self, variables):
        return self.l.solve(variables * self.scale, trans="T")[self.order]

    def pull(self, gradient):
        return self.l.solve(gradient[self.inverse]) * self.scale


def solve(compute, start, mask, change, *, limit=1200, target=0.01, notify=None):
    """Run L-BFGS in transformed coordinates. Convergence requires the Cartesian norm."""
    if not 1 <= limit <= 10000 or not 1e-6 <= target <= 0.1 or not np.isfinite(start).all():
        raise ValueError("Invalid relaxation settings")
    mobile = ~mask
    xyz = start.copy()
    n = int(mobile.sum()) * 3
    history = []
    best = None
    current = None

    def objective(z):
        nonlocal current, best
        xyz[mobile] = start[mobile] + change.step(z).reshape(-1, 3)
        energy, f = compute(xyz)
        g = -f[mobile].ravel()
        residual = float(np.linalg.norm(g))
        if not np.isfinite(energy + residual):
            raise ValueError("Non-finite energy or force")
        current = (energy, residual)
        if best is None or energy < best[0]:
            best = (energy, residual, xyz.copy(), f.copy())
        history.append([float(energy), residual])
        if notify and (len(history) == 1 or len(history) % 100 == 0):
            notify(len(history), current)
        return energy, change.pull(g)

    def stop(z):
        if current[1] <= target:
            raise StopIteration

    result = minimize(
        objective,
        np.zeros(n),
        method="L-BFGS-B",
        jac=True,
        callback=stop,
        options=dict(maxiter=limit, maxls=36, maxcor=16, ftol=2e-15, gtol=1e-7),
    )
    energy, norm, pos, force = best
    if np.max(np.abs(pos[mask] - start[mask])) > 1e-10 or len(history) != result.nfev:
        raise ValueError("Invalid optimization trace")
    stats = dict(
        criterion=str(result.message),
        iterations=int(result.nit),
        evaluations=int(result.nfev),
        energy_drop_ev=float(history[0][0] - energy),
        initial_norm_ev_a=history[0][1],
        residual_fnorm_ev_a=norm,
        target_fnorm_ev_a=target,
        converged=bool(norm <= target),
    )
    return stats, pos, force, np.asarray(history)
