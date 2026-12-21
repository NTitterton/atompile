"""Take a new motor decision every picosecond on the recorded 4:1 assembly."""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from atompile.snapshot import Snapshot

from . import governor as gv
from .governor_geometry import Assembly

# No action, reading after t=0, or outcome is needed to start a new trajectory.
INITIAL = (
    "id",
    "index",
    "speed",
    "seating",
    "dt_ps",
    "load_pn_nm",
    "interval_ps",
    "initial_phase_teeth",
    "target_driver_rad_ps",
    "ratio",
    "bias_torque_pn_nm",
    "gain",
    "span_angstrom",
    "axial_angstrom",
    "clock",
    "contact_scale",
    "pitch_ps",
    "support_nn",
    "driver_inertia_ev_ps2",
    "follower_inertia_ev_ps2",
    "mass_ev_ps2_a2",
    "spring_ev_a2",
    "damping_ev_ps_a2",
    "drag_ev_ps",
    "stroke_angstrom",
    "ideal_work_ev",
)
C = Path(__file__).with_name("interactive.c")


@lru_cache(maxsize=1)
def kernel():
    """Compile only our packaged C sources, without changing the installation or dataset."""
    cc = shutil.which(os.environ.get("CC", "cc"))
    if cc is None:
        raise RuntimeError("Install a C11 compiler or set CC to one compiler executable")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "drive.so"
        subprocess.run(
            [
                str(Path(cc).absolute()),
                "-O3",
                "-std=c11",
                "-fPIC",
                "-shared",
                str(C.resolve()),
                "-lm",
                "-o",
                str(lib),
            ],
            check=True,
            cwd=tmp,
        )
        impl = ctypes.CDLL(str(lib))
    ptr = ctypes.c_void_p
    count = ctypes.c_int
    matrix = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    impl.command_open.argtypes = [count, matrix, count, matrix, vector, vector]
    impl.command_open.restype = ptr
    impl.command_step.argtypes = [ptr, count, ctypes.c_double, matrix]
    impl.command_step.restype = count
    impl.command_free.argtypes = [ptr]
    impl.command_free.restype = None
    return impl


def settings(q):
    dt = q["dt_ps"]
    if (
        dt not in (0.01, 0.005)
        or q["interval_ps"] != 1
        or q["ratio"] != 0.25
        or q["pitch_ps"] != 150
        or q["gain"] != 1.4
        or q["load_pn_nm"] not in (-1620, 1620)
        or q["support_nn"] != 8
        or q["speed"] not in ("at-rest", "moving")
        or q["seating"] not in ("free", "loaded")
        or type(q["index"]) is not int
        or q["index"] not in range(9)
        or q["mass_ev_ps2_a2"] <= 0
        or q["follower_inertia_ev_ps2"] <= 0
        or q["clock"] not in (0, 25, 27, 31)
        or q["target_driver_rad_ps"] == 0
        or abs(q["initial_phase_teeth"]) > 0.3
        or not 120 < q["span_angstrom"] < 123
        or not 2 < q["axial_angstrom"] < 5
        or not 0.98 <= q["contact_scale"] <= 1.02
    ):
        raise ValueError("Unknown launch settings")
    cold = q["speed"] == "at-rest"
    a, b = math.tau / 8, math.tau / 32
    u = math.copysign(a / 150, q["load_pn_nm"])
    v = -u * q["ratio"]
    if (
        u != q["target_driver_rad_ps"]
        or q["bias_torque_pn_nm"] != q["load_pn_nm"] * 0.25 * q["gain"]
    ):
        raise ValueError("Target or load sign mismatch")
    ib = q["follower_inertia_ev_ps2"]
    mass = q["mass_ev_ps2_a2"]
    ctrl = gv.Governor(1, 25, 0)
    stride = round(1 / dt)
    params = np.asarray(
        [
            q["span_angstrom"],
            q["axial_angstrom"],
            q["contact_scale"],
            a,
            b,
            math.pi + b * (q["clock"] + 0.5),
            q["initial_phase_teeth"],
            dt,
            q["driver_inertia_ev_ps2"],
            ib,
            math.exp(-dt * q["drag_ev_ps"] / ib),
            q["bias_torque_pn_nm"] / gv.EV_TO_PN_NM,
            0 if cold else u,
            0 if cold else v,
            mass,
            q["spring_ev_a2"],
            math.exp(-dt * q["damping_ev_ps_a2"] / mass),
            q["stroke_angstrom"],
            u,
            v,
            q["gain"],
            ctrl.speed,
            ctrl.relative,
        ],
        dtype=np.float64,
    )
    if params.shape != (23,) or not np.isfinite(params).all():
        raise ValueError("Invalid command parameters")
    cfg = dict(
        q,
        controller=dict(interval_ps=1, speed=25, relative=0),
        request=dict(support_nn=8),
        requested_steps=stride * 4800,
        cold=cold,
    )
    return params, cfg, stride


def _gain(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (float, int, np.integer, np.floating))
        or not 0 <= value <= gv.CAP
    ):
        raise ValueError("Pass a numeric gain in [0, 1.5]")
    return float(value)


class Motor:
    """One live trajectory. Call close or use as a context manager to free contact buffers."""

    def __init__(self, assembly, record):
        self._handle = None
        self._lock = Lock()
        params, cfg, stride = settings(record)
        driver, follower = assembly.pair(cfg)
        a, b = driver.packed(), follower.packed()
        n = cfg["requested_steps"]
        self._table = np.empty((n + 1, len(gv.COLUMNS)), dtype=np.float64)
        if (
            a.shape != (8236, 4)
            or b.shape != (126108, 4)
            or self._table.shape != (n + 1, 18)
            or not 1 <= n <= gv.LIMIT
        ):
            raise ValueError("Unexpected site or trace dimensions")
        self._api = kernel()
        self._handle = self._api.command_open(len(a), a, len(b), b, params, self._table[0])
        if not self._handle:
            raise ValueError("Failed to initialize the loaded contact")
        self._params = params
        self._cfg = cfg
        self._stride = stride
        self._steps = 0
        self._actions = []
        self._result = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()

    def __copy__(self):
        raise TypeError("Create a fresh motor for a new launch")

    def __reduce__(self):
        raise TypeError("Do not serialize live integration state")

    def close(self):
        with self._lock:
            if self._handle:
                self._api.command_free(self._handle)
                self._handle = None

    def _observe(self):
        row = self._table[self._steps]
        return dict(zip(gv.COLUMNS[:-1], map(float, row[:-1]), strict=True))

    @property
    def observation(self):
        with self._lock:
            return self._observe()

    @property
    def steps(self):
        return self._steps

    @property
    def result(self):
        return (
            None
            if self._result is None
            else dict(self._result, failures=list(self._result["failures"]))
        )

    @property
    def done(self):
        return self._result is not None

    @property
    def actions(self):
        return tuple(self._actions)

    def reference(self):
        """The recorded speed feedback on the current state, even after an intervention."""
        speed = self.observation["driver_rad_ps"] / self._cfg["target_driver_rad_ps"]
        return float(np.clip(1.4 + 25 * (1 - speed), 0, gv.CAP))

    def trace(self):
        with self._lock:
            return self._table[: self._steps + 1].copy()

    def step(self, gain):
        """Advance to the next reading or physical stop. Return only the new state."""
        action = _gain(gain)
        with self._lock:
            if self.done or not self._handle:
                raise RuntimeError("The launch is over or closed")
            start = self._steps
            end = start + self._stride
            if end > self._cfg["requested_steps"]:
                raise RuntimeError("Invalid episode clock")
            rows = self._table[start + 1 : end + 1]
            got = self._api.command_step(self._handle, len(rows), action, rows)
            if not 1 <= got <= len(rows):
                self._api.command_free(self._handle)
                self._handle = None
                raise RuntimeError(f"Integration stopped with kernel status {got}")
            self._table[start, -1] = action
            self._actions.append(action)
            self._steps += got
            last = self._table[self._steps]
            if (
                self._steps == self._cfg["requested_steps"]
                or got != len(rows)
                or abs(last[13]) > 0.45
                or last[12] < 0.62
                or abs(last[14]) > self._cfg["stroke_angstrom"]
            ):
                # Pad commands that were never applied after an early physical stop.
                length = self._cfg["requested_steps"] // self._stride
                profile = np.pad(np.asarray(self._actions), (0, length - len(self._actions)))
                cfg = dict(self._cfg, profile_sha256=gv.signature(profile))
                self._result = gv.metrics(self._table[: self._steps + 1], cfg, profile)
            return self._observe()


class Bench:
    """Open only the geometry and initial settings. Outcomes and saved samples stay closed."""

    def __init__(self, folder, *, sha256):
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError("Provide the trusted dataset manifest SHA-256")
        snapshot = Snapshot(folder, sha256=sha256)
        self._assembly = Assembly(folder, sha256=sha256)
        self.sha256 = sha256
        rows = tuple(
            q
            for batch in snapshot.batches("episodes", "train", columns=INITIAL)
            for q in batch.to_pylist()
        )
        if len(rows) != len({q["id"] for q in rows}) or not rows:
            raise ValueError("Repeated launch or empty dataset")
        for q in rows:
            settings(q)
            self._assembly.pair(q)
        self._records = {q["id"]: q for q in rows}

    def requests(self, **filters):
        if not set(filters) <= set(INITIAL):
            raise ValueError("Unknown initial condition")
        return [
            dict(q) for q in self._records.values() if all(q[k] == v for k, v in filters.items())
        ]

    def launch(self, key):
        return Motor(self._assembly, self._records[key])
