"""A torque-driven 8–16–32 reduction with one shared idler and a sliding output."""

from __future__ import annotations

import ctypes
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from nanollm.gears.dynamics import INERTIA_CONVERSION
from nanollm.gears.parts import Rotor, packing
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from . import dynamics, radial

LIBRARY = Path(__file__).with_name("_free_idler.so")
COLUMNS = (
    "time_ps",
    "a_rad",
    "b_rad",
    "c_rad",
    "wa",
    "wb",
    "wc",
    "x",
    "v",
    "work",
    "heat",
) + dynamics.COLUMNS[7:]


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


@dataclass(frozen=True)
class Start:
    load: float = 1620
    pitch: float = 150
    start: int = 0
    dx1: float = 0.0
    dz1: float = 0.0
    dx2: float = 0.0
    dz2: float = 0.0
    scale: float = 1.0
    cold: bool = False
    support: float = 8.0

    def __post_init__(self):
        if (
            type(self.start) is not int
            or type(self.cold) is not bool
            or not 0 <= self.start < 8
            or not all(finite(x) for k, x in asdict(self).items() if k != "cold")
            or not 100 <= abs(self.load) <= 2000
            or not 15 <= self.pitch <= 180
            or self.support != 8
            or max(abs(self.dx1), abs(self.dx2)) > 0.25
            or max(abs(self.dz1), abs(self.dz2)) > 0.9
            or not 0.99 <= self.scale <= 1.01
        ):
            raise ValueError("Invalid 4:1 command or installation")


@dataclass(frozen=True)
class Layout:
    edits: tuple[int, int, int] = (60, 60, 57)
    spans: tuple[float, float] = (79.75, 140.7)
    shifts: tuple[float, float] = (6.0, 4.0)
    clocks: tuple[int, int] = (0, 3)
    wheel: str = "S32"

    def __post_init__(self):
        if (
            not isinstance(self.edits, tuple)
            or len(self.edits) != 3
            or any(type(x) is not int or x < 0 for x in self.edits)
            or any(
                not isinstance(t, tuple) or len(t) != 2
                for t in (self.spans, self.shifts, self.clocks)
            )
            or any(not finite(x) for x in (*self.spans, *self.shifts))
            or not 75 <= self.spans[0] <= 90
            or not 135 <= self.spans[1] <= 150
            or any(abs(x) > 8 for x in self.shifts)
            or any(
                type(x) is not int or not 0 <= x < n
                for x, n in zip(self.clocks, (16, 32), strict=True)
            )
            or self.wheel not in ("none", "S16", "S32")
        ):
            raise ValueError("Invalid idler layout")


@dataclass(frozen=True)
class Machine:
    layout: Layout
    train: dynamics.Train
    disk: Rotor | None
    gap: float | None

    @property
    def inertia(self):
        a, b, c = (r.inertia for r in self.train.rotors)
        if self.disk is not None:
            a += self.disk.inertia
        return tuple(v * INERTIA_CONVERSION for v in (a, b, c))

    @property
    def size(self):
        return sum(len(r.atoms) for r in self.train.rotors) + (
            0 if self.disk is None else len(self.disk.atoms)
        )

    def place(self, angles, travel=0.0):
        """Place every site, including the co-rotating passive flywheel, in Å."""
        if not finite(travel) or abs(travel) > 2 * radial.STROKE or len(angles) != 3:
            raise ValueError("Invalid output displacement or angles")
        a, b, c = self.train.placed(angles)
        active = (a, b, c.shifted((travel, 0.0, 0.0)))
        if self.disk is None:
            return active
        return (*active, self.disk.placed(angles[0], (0.0, 0.0, -100.0)))


def assemble(rotors, disk, layout, start):
    if (
        tuple(r.teeth for r in rotors) != (8, 16, 32)
        or ("none" if disk is None else f"S{disk.teeth}") != layout.wheel
    ):
        raise ValueError("Use an 8–16–32 train with a matching flywheel")
    d = layout.spans[0] + start.dx1
    e = layout.spans[1] + start.dx2
    h = layout.shifts[0] + start.dz1
    z = layout.shifts[1] + start.dz2
    if d + e - 2 * radial.STROKE <= rotors[0].radius + rotors[2].radius + 3 * 3.4 * start.scale:
        raise ValueError("Outer rotors may contact")
    gap = None
    if disk is not None:
        active = min(
            float(r.atoms.xyz[:, 2].min()) + k for r, k in zip(rotors, (0.0, h, h + z), strict=True)
        )
        gap = active - (float(disk.atoms.xyz[:, 2].max()) - 100.0)
        if not gap > 3 * 3.4 * 1.05:
            raise ValueError("Flywheel could touch the gear train")
    pa, pb, pc = (r.period for r in rotors)
    j, k = layout.clocks
    a = start.start * pa
    b = math.pi + pb * (0.5 + j - start.start)
    c = math.pi + pc * (0.5 + k - b / pb)
    train = dynamics.Train((*layout.edits, j, k), rotors, start, (d, h, e, z), (a, b, c))
    return Machine(layout, train, disk, gap)


@lru_cache(maxsize=1)
def integrator():
    fn = ctypes.CDLL(str(LIBRARY)).free_idler
    arr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    vec = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int, arr] * 3 + [vec, ctypes.c_int, arr]
    fn.restype = ctypes.c_int
    return fn


def setup(machine, pitches, dt, gain, stiffness, zeta):
    if (
        not all(finite(x) for x in (dt, gain, stiffness, zeta))
        or not 0.001 <= dt <= 0.02
        or not 0.1 <= gain <= 1.5
        or not 5 <= stiffness <= 2000
        or not 0 <= zeta <= 2
        or type(pitches) is not int
        or not 1 <= pitches <= 96
    ):
        raise ValueError("Use a bounded 4:1 drive and one to 96 pitches")
    train = machine.train
    req = train.duty
    duration = req.pitch * pitches
    n = 2 * math.ceil(duration / (2 * dt))
    if not 1 <= n <= 6_000_000:
        raise ValueError("Outside integration budget")
    dt = duration / n
    ia, ib, ic = machine.inertia
    if min(ia, ib, ic) <= 0:
        raise ValueError("Zero rotational inertia")
    a, b, c = train.periods
    ideal = [math.copysign(x / req.pitch, req.load) for x in (a, b, c)]
    ideal[1] *= -1
    load = req.load / EV_TO_PN_NM
    torque = req.load * (c / a) * gain
    drag = abs(load / ideal[-1])
    mass = (
        float(np.where(train.rotors[2].atoms.numbers == 1, 1.008, 12.011).sum())
        * INERTIA_CONVERSION
    )
    k = stiffness / radial.TO_NEWTON_PER_METER
    damp = 2 * zeta * math.sqrt(k * mass)
    return dict(
        layout=asdict(machine.layout),
        atoms=machine.size,
        request=asdict(req),
        mounts=train.mounts,
        flywheel_gap_angstrom=machine.gap,
        pitches=pitches,
        requested_steps=n,
        dt_ps=dt,
        stiffness_n_m=stiffness,
        damping_ratio=zeta,
        spring_ev_a2=k,
        damping_ev_ps_a2=damp,
        stroke_angstrom=radial.STROKE,
        mass_ev_ps2_a2=mass,
        inertias_ev_ps2=(ia, ib, ic),
        gain=gain,
        torque_pn_nm=torque,
        drag_ev_ps=drag,
        target_rates_rad_ps=ideal,
        ideal_work_ev=duration * abs(load * ideal[-1]),
    )


def integrate(machine, cfg, seat, *, steps=None):
    t = machine.train
    n = cfg["requested_steps"] if steps is None else steps
    dt = cfg["dt_ps"]
    if (
        len(seat) != 2
        or any(not math.isfinite(x) or abs(x) > 0.35 for x in seat)
        or type(n) is not int
        or not 1 <= n <= cfg["requested_steps"] <= 6_000_000
    ):
        raise ValueError("Invalid initial phase or number of steps")
    mass = cfg["mass_ev_ps2_a2"]
    rates = (0.0, 0.0, 0.0) if t.duty.cold else cfg["target_rates_rad_ps"]
    params = np.array(
        [
            *t.mounts,
            t.duty.scale,
            *t.periods,
            *t.angles,
            *seat,
            dt,
            *machine.inertia,
            math.exp(-dt * cfg["drag_ev_ps"] / machine.inertia[-1]),
            cfg["torque_pn_nm"] / EV_TO_PN_NM,
            *rates,
            mass,
            cfg["spring_ev_a2"],
            math.exp(-dt * cfg["damping_ev_ps_a2"] / mass),
            radial.STROKE,
        ],
        dtype=np.float64,
    )
    if params.shape != (26,) or not np.isfinite(params).all():
        raise ValueError("Invalid motor parameters")
    buf = np.empty((n + 1, len(COLUMNS)), dtype=np.float64)
    inputs = [x for r in t.rotors for x in (len(r.atoms), packing(r.atoms))]
    length = integrator()(*inputs, params, n, buf)
    if not 1 <= length <= n + 1 or not np.isfinite(buf[:length]).all():
        raise ValueError(f"Free idler kernel stopped with code {length}")
    return buf[:length]


def diagnostics(train, cfg, tr):
    """Radial output force accelerates its support mass. The intermediate shaft takes both contacts."""
    turns = (tr[:, 1:4] - train.angles) / train.periods
    u, v = turns[:, 0] + turns[:, 1], turns[:, 1] + turns[:, 2]
    ab, bc = tr[:, 12:15], tr[:, 19:22]
    slide = cfg["spring_ev_a2"] * tr[:, 7] + cfg["damping_ev_ps_a2"] * tr[:, 8]
    norms = np.column_stack(
        (
            np.linalg.norm(ab, axis=1),
            np.linalg.norm(ab - bc, axis=1),
            np.sqrt(slide**2 + bc[:, 1] ** 2 + bc[:, 2] ** 2),
        )
    )
    return np.column_stack((u, v, v - u)), norms * EV_PER_ANGSTROM_TO_NN


def grade(r):
    def ratio(v):
        return v is not None and abs(v - 1) <= 0.05

    checks = dict(
        completed=r["status"] == "completed",
        ratio=all(map(ratio, r["ratios"])),
        throughput=0.8 <= r["throughput"] <= 1.2,
        settled=0.9 <= r["late_throughput"] <= 1.1,
        support=r["peak_reaction_nn"] <= r["request"]["support"],
        clearance=r["min_r_over_sigma"] >= 0.68,
        phase=r["peak_phase_teeth"] <= 0.30,
        energy=(
            r["energy_error_fraction"] <= 0.005
            and r["delivery_fraction"] is not None
            and 0 <= r["delivery_fraction"] <= 1 + 2 * r["energy_error_fraction"] + 1e-8
        ),
    )
    return [key for key, ok in checks.items() if not ok]


def summarize(machine, cfg, tr):
    t = machine.train
    n = len(tr) - 1
    if (
        tr.ndim != 2
        or tr.shape[1] != len(COLUMNS)
        or n < 1
        or n > cfg["requested_steps"]
        or not np.isfinite(tr).all()
        or not np.allclose(tr[:, 0], np.arange(n + 1) * cfg["dt_ps"], rtol=0, atol=1e-10)
        or np.any(tr[0, 7:11] != 0)
        or (np.diff(tr[:, 9:11], axis=0) < 0).any()
    ):
        raise ValueError("Invalid free idler trajectory")
    peak = np.zeros(3)
    peak_at = np.zeros(3, dtype=np.int64)
    errors = np.zeros(3)
    gap = np.full(2, np.inf)
    status = "completed"
    for begin in range(0, len(tr), 65536):
        piece = tr[begin : begin + 65536]
        phase, reaction = diagnostics(t, cfg, piece)
        maxima = reaction.max(axis=0)
        peak_at = np.where(maxima > peak, begin + np.argmax(reaction, axis=0), peak_at)
        peak = np.maximum(peak, maxima)
        errors = np.maximum(errors, np.abs(phase).max(axis=0))
        clearance = piece[:, [17, 24]]
        gap = np.minimum(gap, clearance.min(axis=0))
        stop = np.select(
            [
                np.max(abs(phase[:, :2]), axis=1) > 0.45,
                clearance.min(axis=1) < 0.62,
                abs(piece[:, 7]) > radial.STROKE,
            ],
            [1, 2, 3],
            default=0,
        )
        if np.any(stop[:-1]) or (stop[-1] and begin + len(piece) != len(tr)):
            raise ValueError("Motion continued after disengagement")
        status = ("completed", "slipped", "collision", "travel")[stop[-1]]
    if n != cfg["requested_steps"] and status == "completed":
        raise ValueError("Missing final motion")
    ends = tr[[0, -1]]
    # All mechanical storage terms enter the same balance and the net drawdown charge.
    inertia = np.asarray(machine.inertia)
    kinetic = 0.5 * ends[:, 4:7] ** 2 * inertia
    changes = dict(
        rotation_ev=(kinetic[1] - kinetic[0]).tolist(),
        contact_ev=(ends[1, [11, 18]] - ends[0, [11, 18]]).tolist(),
        slide_ev=0.5 * cfg["mass_ev_ps2_a2"] * float(tr[-1, 8]) ** 2,
        spring_ev=0.5 * cfg["spring_ev_a2"] * float(tr[-1, 7]) ** 2,
    )
    delta = math.fsum(
        (*changes["rotation_ev"], *changes["contact_ev"], changes["slide_ev"], changes["spring_ev"])
    )
    torque = cfg["torque_pn_nm"] / EV_TO_PN_NM
    net = float(torque * (tr[-1, 1] - tr[0, 1]))
    positive = float(np.maximum(0.0, torque * np.diff(tr[:, 1])).sum())
    load, heat = map(float, tr[-1, 9:11])
    residual = net - load - heat - delta
    error = abs(residual) / max(positive, load + heat, abs(delta), 1e-8)
    cost = positive + max(0.0, -delta)
    fraction = load / cost if cost > 1e-10 and status == "completed" else None
    travel = (tr[-1, 1:4] - tr[0, 1:4]) / t.periods
    rates = cfg["target_rates_rad_ps"]
    ratios = [
        float(sgn * v / travel[0]) if abs(travel[0]) > 1e-9 else None
        for sgn, v in zip((-1, 1), travel[1:], strict=True)
    ]
    mid = n // 2
    result = dict(
        **cfg,
        status=status,
        steps=n,
        elapsed_ps=float(tr[-1, 0]),
        ratios=ratios,
        travel_pitches=travel.tolist(),
        output_turns=float(travel[-1] / 32),
        throughput=float(travel[-1] * t.periods[-1] / (rates[-1] * tr[-1, 0])),
        late_throughput=float((tr[-1, 3] - tr[mid, 3]) / (rates[-1] * (tr[-1, 0] - tr[mid, 0]))),
        halfway_rad=float(tr[mid, 3]),
        peak_reaction_nn=float(peak.max()),
        peaks_nn=peak.tolist(),
        peak_steps=peak_at.tolist(),
        clearances=gap.tolist(),
        min_r_over_sigma=float(gap.min()),
        peak_phase_teeth=float(errors.max()),
        tracking=errors.tolist(),
        range_angstrom=[float(tr[:, 7].min()), float(tr[:, 7].max())],
        initial=tr[0].tolist(),
        final=tr[-1].tolist(),
        kinetic_ev=kinetic.tolist(),
        positive_work_ev=positive,
        net_work_ev=net,
        load_work_ev=load,
        mount_heat_ev=heat,
        changes=changes,
        delta_energy_ev=delta,
        energy_error_ev=residual,
        energy_error_fraction=error,
        delivery_fraction=fraction,
    )
    failed = grade(result)
    return dict(
        **result, failures=failed, admissible=not failed, credit=fraction if not failed else 0.0
    )


def run(machine, *, pitches=32, dt=0.005, gain=1.0, stiffness=100.0, zeta=0.3, record=False):
    cfg = setup(machine, pitches, dt, gain, stiffness, zeta)
    try:
        seat = machine.train.seat()
    except dynamics.Unseated as exc:
        return dict(
            **cfg,
            status="unseated",
            reason=str(exc),
            steps=0,
            admissible=False,
            failures=["unseated"],
            credit=0.0,
        ), None
    tr = integrate(machine, cfg, seat)
    return dict(**summarize(machine, cfg, tr), seated_phases=seat), tr if record else None
