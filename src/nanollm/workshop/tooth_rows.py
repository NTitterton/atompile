"""Expand a cut into actual carbon rows and run both S8–H16 drive tests.

Mask bits are ordered by carve.TYPES. They are never language-model cut IDs.
The same retained atoms, caps, rotor numbering and mounting go to both solvers.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from atompile import torque as audit
from nanollm.gears import carve, duty, dynamics, joint, parts, tandem, turn_live
from nanollm.gears.mount_report import verify_trial
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.rival import game
from nanollm.transmission import torque

DRIVES = ("speed", "torque")
STARTS = ("moving_forward", "moving_reverse", "cold_forward", "cold_reverse")


def recipe(bits):
    if type(bits) is not int or not 0 <= bits < 1 << len(carve.TYPES):
        raise ValueError("Expected a ten-bit row mask")
    return tuple(row for index, row in enumerate(carve.TYPES) if bits & (1 << index))


@lru_cache(maxsize=2)
def material(side):
    if side not in joint.KEYS:
        raise ValueError("Expected S8 or H16")
    rotor = joint.parts_bank()[joint.KEYS.index(side)][0].part
    graph = carve.neighbors(rotor)
    return rotor, graph, carve.identify(rotor, *graph)


@dataclass(frozen=True, slots=True)
class Inventory:
    # Unique masks in ascending order. Each legacy cut maps to its canonical mask.
    masks: tuple[int, ...]
    legacy: dict[int, int]
    duplicates: dict[int, int]
    rejected: dict[int, str]

    @property
    def new(self):
        old = set(self.legacy.values())
        return tuple(x for x in self.masks if x not in old)

    def summary(self):
        return dict(
            shapes=len(self.masks),
            original=len(self.legacy),
            new=len(self.new),
            equivalent=len(self.duplicates),
            rejected=dict(Counter(self.rejected.values())),
        )


@lru_cache(maxsize=2)
def inventory(side):
    """Keep only signatures here. Generate the atom arrays on demand."""
    inputs = material(side)
    shapes, duplicates, rejected = {}, {}, {}
    for bits in range(1 << len(carve.TYPES)):
        try:
            item = carve.cut(*inputs, recipe(bits))
        except carve.Reject as exc:
            rejected[bits] = str(exc)
            continue
        first = shapes.setdefault(item.removed.tobytes(), bits)
        if first != bits:
            duplicates[bits] = first
    legacy = {}
    for code, old in joint.parts_bank()[joint.KEYS.index(side)].items():
        mask = shapes[old.removed.tobytes()]
        other = carve.cut(*inputs, recipe(mask))
        for a, b in (
            (old.retained, other.retained),
            (old.caps, other.caps),
            (old.removed, other.removed),
            (old.part.atoms.numbers, other.part.atoms.numbers),
            (old.part.atoms.xyz, other.part.atoms.xyz),
            (old.part.bonds, other.part.bonds),
        ):
            if not np.array_equal(a, b):
                raise ValueError("Original cut and canonical mask do not agree")
        legacy[code] = mask
    if len(set(legacy.values())) != len(legacy):
        raise ValueError("The original menu contains duplicate carbon cuts")
    return Inventory(tuple(shapes.values()), legacy, duplicates, rejected)


@lru_cache(maxsize=48, typed=True)
def variant(side, mask):
    """Reject invalid and redundant instructions rather than silently replacing them."""
    index = inventory(side)
    if type(mask) is not int or mask not in index.masks:
        raise ValueError(f"Use a canonical {side} row mask")
    return carve.cut(*material(side), recipe(mask))


@dataclass(frozen=True, slots=True)
class Design:
    s8: int
    h16: int
    span: float
    axial: float
    clock: int

    def __post_init__(self):
        spec = game.settings()["design"]
        if any(
            type(m) is not int or m not in inventory(side).masks
            for m, side in zip(self.masks, joint.KEYS, strict=True)
        ):
            raise ValueError("Expected two canonical masks in S8, H16 order")
        if not (
            type(self.clock) is int
            and self.clock in range(spec["clock"])
            and game.bounded(self.span, spec["span"])
            and game.bounded(self.axial, spec["axial"])
        ):
            raise ValueError("Invalid two-drive mounting")

    @classmethod
    def from_build(cls, b: game.Build):
        if not isinstance(b, game.Build):
            raise TypeError("Expected a Rivals build with model cut IDs")
        return cls(
            inventory("S8").legacy[b.driver],
            inventory("H16").legacy[b.follower],
            b.span,
            b.axial,
            b.clock,
        )

    @property
    def masks(self):
        return self.s8, self.h16

    @property
    def vector(self):
        return [self.s8, self.h16, float(self.span), float(self.axial), self.clock]

    def assembly(self):
        left, right = (
            variant(side, m).part for side, m in zip(joint.KEYS, self.masks, strict=True)
        )
        return parts.Mesh(left, right), tandem.Mount(self.span, self.axial, self.clock)

    def with_mount(self, other):
        return Design(*self.masks, other.span, other.axial, other.clock)


def setup(design, case, mode):
    pair, mount = design.assembly()
    req = duty.Duty(
        (case["load_pn_nm"],),
        case["pitch_ps"],
        mode["dt"],
        game.settings()["duty"]["support"],
        case["start"],
        case["span_delta"],
        case["axial_delta"],
        case["scale"],
    )
    return pair, mount, req


def speed_mesh(pair, mount, req):
    """Only shift the register and starting tooth here. evaluate adds the errors."""
    mesh, _, _, clock = duty.prepare(pair, mount, req)
    return mesh, tandem.Mount(mount.span, mount.axial, clock)


def launch(design, case, mode, drive, *, inspect=None):
    pair, mount, req = setup(design, case, mode)
    if drive == "torque":
        result, trace = torque.run(
            pair, mount, req, pitches=mode["pitches"], cold=case["cold"], record=inspect is not None
        )
        if inspect is not None:
            mesh, *_ = duty.prepare(pair, mount, req)
            inspect(mesh, req, result, trace)
        return result
    if drive != "speed":
        raise ValueError("Unknown drive")
    mesh, shifted = speed_mesh(pair, mount, req)
    brief = SimpleNamespace(**game.settings()["duty"])
    result = tandem.evaluate(mesh, shifted, brief, case, pitches=mode["pitches"], dt=mode["dt"])
    failed = turn_live.failures(result, brief)
    return dict(**result, failed=failed, credit=0.0 if failed else result["delivery_fraction"])


def speed_grid(case, mode):
    """Recompute the integrator grid, including its order of operations."""
    pitch = case["pitch_ps"]
    ramp = pitch if case["cold"] else 0.0
    duration = pitch * mode["pitches"] + 0.5 * ramp
    steps = math.ceil(duration / mode["dt"])
    return steps, duration / steps


def verify_speed(row, move, case, mode, brief):
    if row["status"] == "unseated":
        verify_trial(row, move, case, mode, brief)
        return
    steps, dt = speed_grid(case, mode)
    if row["dt_ps"] != dt or row["elapsed_ps"] != row["steps"] * dt:
        raise ValueError("Different integrator time grid")
    # The pinned tandem grader and mount verifier factor out the pitch. That
    # rounds differently for some 48-pitch ramps. Insist on identical step
    # counts and adapt only the verifier's view of the already checked dt.
    # Never rewrite a measurement or a receipt.
    factored = case["pitch_ps"] * (mode["pitches"] + 0.5 * case["cold"])
    if math.ceil(factored / mode["dt"]) != steps:
        raise ValueError("Different integrator and grader step counts")
    verify_trial({**row, "dt_ps": factored / steps}, move, case, mode, brief)


def check(design, case, mode, drive, row):
    """Rebuild the inputs and check the stored scalar results independently."""
    pair, mount, req = setup(design, case, mode)
    mesh, span, axial, clock = duty.prepare(pair, mount, req)
    if (
        row["status"] not in ("completed", "unseated", "slipped", "collision")
        or type(row["steps"]) is not int
        or row["steps"] < 0
        or type(row["admissible"]) is not bool
        or any(type(v) is float and not math.isfinite(v) for v in row.values())
        or row["status"] == "unseated"
        and row.get("reason") not in duty.UNSEATED
        or row["status"] != "unseated"
        and min(row["min_r_over_sigma"], row["peak_reaction_nn"], row["peak_phase_teeth"]) < 0
    ):
        raise ValueError("Invalid physical reading")
    if drive == "speed":
        brief = game.settings()["duty"]
        verify_speed(row, design.vector, case, mode, brief)
        faults = turn_live.failures(row, SimpleNamespace(**brief))
        if (
            row["failed"] != faults
            or row["admissible"] == bool(faults)
            or row["credit"] != (0.0 if faults else row["delivery_fraction"])
            or row["status"] != "unseated"
            and row["mesh"] != mesh.key
        ):
            raise ValueError("Inconsistent prescribed-speed result")
        return
    if drive != "torque":
        raise ValueError("Unknown drive")
    loads = req.loads[0]
    target = math.copysign(mesh.driver.period / req.pitch_ps, loads)
    n = mode["pitches"]
    duration = n * req.pitch_ps
    steps = 2 * math.ceil(0.5 * duration / req.dt_ps)
    expected = dict(
        version="constant-torque-v1",
        request={**asdict(req), "loads": [loads]},
        span_angstrom=span,
        axial_angstrom=axial,
        clock=clock,
        cold=case["cold"],
        gain=1.0,
        ratio=0.5,
        pitches=n,
        requested_steps=steps,
        torque_pn_nm=loads / 2,
        dt_ps=duration / steps,
        target_driver_rad_ps=target,
    )
    if (
        any(row[k] != v for k, v in expected.items())
        or row["cold"] is not case["cold"]
        or row["steps"] > steps
        or row["status"] == "completed"
        and row["steps"] != steps
    ):
        raise ValueError("Unpaired torque or mounting")
    for part, name in ((mesh.driver, "driver"), (mesh.follower, "follower")):
        audit.close(row[name + "_inertia_ev_ps2"], part.inertia * dynamics.INERTIA_CONVERSION)
    audit.close(row["drag_ev_ps"], abs(loads / (target * 0.5)) / EV_TO_PN_NM)
    audit.close(row["ideal_work_ev"], n * abs(loads) * math.pi / (8 * EV_TO_PN_NM))
    audit.verify(
        {
            **row,
            **{k: row.get(k) for k in (*audit.RESULTS, "reason")},
            "condition": "rest" if case["cold"] else "warm",
            "pitch_ps": req.pitch_ps,
            "support_nn": req.support_nn,
            "load_pn_nm": loads,
            "applied_torque_pn_nm": loads / 2,
        }
    )


def score(records):
    """A scalar for each installation, with work used only to resolve ties."""
    a, b = (records[k] for k in DRIVES)
    if len(a) != 4 or len(b) != 4 or set(records) != set(DRIVES):
        raise ValueError("Expected the same four launches with each drive")
    passed = sum(int(r["admissible"]) for r in a + b)
    work = math.fsum(x["credit"] * y["credit"] for x, y in zip(a, b, strict=True)) / 4
    return int(passed == 8) * 0.5 + passed / 16, work


def verify(design, stress, mode, records):
    for key in DRIVES:
        for case, row in zip(stress.trials(), records[key], strict=True):
            check(design, case, mode, key, row)
    return score(records)


def evaluate(pool, design, stress, mode, *, inspect=None):
    pending = {
        d: [pool.submit(launch, design, c, mode, d, inspect=inspect) for c in stress.trials()]
        for d in DRIVES
    }
    records = {d: [f.result() for f in batch] for d, batch in pending.items()}
    verify(design, stress, mode, records)
    return records
