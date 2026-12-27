"""A constrained, multi-token language for real simulator feedback and gear edits."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from nanollm.gears import joint

from . import features as ft
from . import game as g

FAULTS = (
    "pass",
    "unseated",
    "slipped",
    "collision",
    "work_balance",
    "clearance",
    "support",
    "ratio",
    "phase",
)
FIELDS = ("fault", "driver", "follower", "span", "axial", "clock")


def diagnosis(group):
    """Most frequent first failed check. Ties use the order in FAULTS."""
    if len(group) != 4:
        raise ValueError("Expected all four parent measurements")
    failures = Counter(v["failed"][0] for v in group if v["failed"])
    if set(failures) - set(FAULTS[1:]):
        raise ValueError("Unknown first failure")
    return max(range(1, len(FAULTS)), key=lambda i: failures[FAULTS[i]]) if failures else 0


def domains():
    a, b, x, y, k = ft.discrete_axes()
    return (tuple(range(len(FAULTS))), a, b, tuple(range(len(x))), tuple(range(len(y))), k)


@dataclass(frozen=True, slots=True)
class Edit:
    """The two cut fields name actual recipes, the final three fields name increments."""

    fault: int
    driver: int
    follower: int
    span: int
    axial: int
    clock: int

    def __post_init__(self):
        if any(
            type(i) is not int or i not in axis
            for i, axis in zip(self.values, domains(), strict=True)
        ):
            raise ValueError("Out-of-domain repair field")

    @property
    def values(self):
        return (self.fault, self.driver, self.follower, self.span, self.axial, self.clock)

    def __str__(self):
        return "".join(f"{v:03d}" for v in self.values)

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, str) or re.fullmatch(r"[0-9]{18}", raw) is None:
            raise ValueError("Expected six contiguous three-digit fields")
        return cls(*(int(raw[i : i + 3]) for i in range(0, 18, 3)))

    @classmethod
    def from_tokens(cls, fault, tokens):
        if len(tokens) != 5 or any(
            type(v) is not int or v < 0 or v >= len(axis)
            for v, axis in zip(tokens, domains()[1:], strict=True)
        ):
            raise ValueError("Unknown token in sampled edit")
        return cls(fault, *(axis[v] for axis, v in zip(domains()[1:], tokens, strict=True)))

    def indices(self):
        return [axis.index(v) for axis, v in zip(domains()[1:], self.values[1:], strict=True)]

    def apply(self, build, *, noise=(0.0, 0.0)):
        return ft.action(build, self.indices(), noise)


def rotor(side, code):
    v = joint.parts_bank()[side][code]
    q = v.part
    return (
        f"{code:03d} {','.join(v.recipe) or 'intact'} {len(q.atoms)} sites "
        f"{len(v.caps)} new H, radius {q.radius:.2f} A, inertia {q.inertia / 1e6:.3f} M amu A^2"
    )


def contact(parent, stress, records):
    """Cold forward at seating. Preserve cap IDs in the reconstructed rotor indices."""
    row = records[2]
    if row["status"] == "unseated":
        return None
    mesh, mount = g.placement(parent, stress)
    case = stress.trials()[2]
    span = mount.span + case["span_delta"]
    axial = mount.axial + case["axial_delta"]
    phase = row["initial_phase_teeth"]
    if (
        not np.isfinite(phase)
        or abs(phase) > 0.35
        or not row["cold_start"]
        or row["load_pn_nm"] <= 0
    ):
        raise ValueError("Expected the cold forward launch")
    pose = mesh.poses(0, mount.clock + phase, span, axial)
    left, right = mesh.place(pose)
    d, j = cKDTree(right.xyz).query(left.xyz)
    i = int(np.argmin(d))
    k = int(j[i])
    return dict(
        left=i,
        right=k,
        driver_z=int(left.numbers[i]),
        follower_z=int(right.numbers[k]),
        delta_angstrom=(right.xyz[k] - left.xyz[i]).tolist(),
        distance_angstrom=float(d[i]),
    )


def gap(parent, stress, records):
    q = contact(parent, stress, records)
    if q is None:
        return "Cold contact unavailable."
    names = {1: "H", 6: "C"}
    vector = " ".join(f"{v:+.4f}" for v in q["delta_angstrom"])
    return (
        f"Closest cold-start pair {names[q['driver_z']]}{q['left']} to {names[q['follower_z']]}{q['right']}. "
        f"Vector in A {vector}, distance {q['distance_angstrom']:.4f}."
    )


def reading(label, r):
    if r["status"] == "unseated":
        return label + " unseated"

    def form(k, p):
        if r[k] is None:
            return "-"
        text = f"{r[k]:.{p}f}"
        # Near a threshold preserve the side of the decision after printing.
        for threshold in {
            "peak_reaction_nn": [8.0],
            "min_r_over_sigma": [0.68],
            "ratio_fraction": [0.95, 1.05],
            "energy_error_fraction": [0.005],
            "peak_phase_teeth": [0.3],
        }.get(k, []):
            if float(text) == threshold and r[k] != threshold:
                return repr(float(r[k]))
        return text

    fields = (
        ("ratio_fraction", 5),
        ("peak_phase_teeth", 4),
        ("peak_reaction_nn", 4),
        ("min_r_over_sigma", 5),
        ("energy_error_fraction", 7),
        ("delivery_fraction", 5),
    )
    return " ".join(
        [label, r["status"], "ok" if r["accurate"] else "bad", *(form(k, n) for k, n in fields)]
    )


def describe(parent, stress, records):
    """The blind control omits the contact calculation and every simulator outcome."""
    if records is None:
        results = ["No measurements supplied. Predict the first failure."]
    elif len(records) == 4:
        results = [
            gap(parent, stress, records),
            "mode state work_check ratio peak_phase support_nN min_r/sigma work_error delivery",
            *(
                reading(label, r)
                for label, r in zip(("warm+", "warm-", "cold+", "cold-"), records, strict=True)
            ),
        ]
    else:
        raise ValueError("Incomplete simulator feedback")
    case = stress.trials()[0]
    x, y = ft.discrete_axes()[2:4]

    def line(axis):
        return " ".join(f"{v:g}" for v in axis)

    return "\n".join(
        [
            "Repair a rigid hydrocarbon gear pair under viscous load. Improve both delivery and reliability.",
            f"S8 driver {rotor(0, parent.driver)}",
            f"H16 follower {rotor(1, parent.follower)}",
            f"Span {parent.span:.6f} A, axial {parent.axial:.6f} A, register {parent.clock}.",
            f"Trial errors {case['span_delta']:+.4f} {case['axial_delta']:+.4f} A, sigma x{case['scale']:.5f}, start {stress.start}.",
            f"Load +/-{case['load_pn_nm']:.1f} pN nm, {case['pitch_ps']:.3f} ps per pitch. Simulated 16 pitches.",
            *results,
            "A pass requires completion, work check ok, min_r/sigma >=.68, support <=8, ratio 0.95 to 1.05 and phase <=.30.",
            "Maximize half mean plus half worst delivery across four launches. Failed launches get zero.",
            "Return six contiguous three-digit fields. First give the most frequent first failure among failures. Earliest code breaks ties.",
            "0 all pass, 1 unseated, 2 slipped, 3 collision, 4 work, 5 gap, 6 support, 7 ratio, 8 phase.",
            "Then driver and follower cut IDs. Last give zero-based indices of span increment, axial increment and register increment mod 16.",
            "Cuts include 000 intact, 028 both tips, 059 both flanks and upper and lower rows, 060 all surface rows.",
            "Span increments in A " + line(x),
            "Axial increments in A " + line(y),
            "Clip spacing to 79..83.6 A and axial to -6.9..6.9 A.",
            "Valid cuts for either rotor " + " ".join(f"{v:03d}" for v in domains()[1]),
            "Reply with exactly 18 decimal digits. No spaces, labels, punctuation or explanation.",
        ]
    )


def tool_turn(parent, stress, records):
    return dict(
        input=describe(parent, stress, records),
        diagnosis=diagnosis(records),
        parent=parent.program,
        stress=stress.vector,
    )


def example(record, lane, seed):
    """Preserve supervision, losing edits, applied continuous jitter and actual outcomes."""
    n = g.settings()["training"]["children"]
    first = lane * n
    b = g.Build(*record["parents"][lane])
    stress = g.Installation(*record["challenge"]["selected"][lane])
    parent = record["opening"][lane]
    result = tool_turn(b, stress, parent)
    fault = result["diagnosis"]
    hold = Edit(fault, b.driver, b.follower, 0, 0, 0)
    proposals = [hold, *[Edit.from_tokens(fault, t) for t in record["tokens"][lane]]]
    replies = [parent, *record["replies"][first : first + n]]
    applied = [b.program, *record["children"][first : first + n]]
    grades = [g.grade(r, training=True) for r in replies]
    saved = record["values"][lane]
    winner = saved.index(max(saved))
    if (
        winner != record["winners"][lane]
        or len(proposals) != n + 1
        or len(saved) != len(grades)
        or not np.allclose(grades, saved, rtol=1e-11, atol=1e-13)
        or applied[winner] != record["next_parents"][lane]
    ):
        raise ValueError("Inconsistent simulator feedback")
    for a, move in zip(proposals, applied, strict=True):
        core = a.apply(b)
        if (core.driver, core.follower, core.clock) != (move[0], move[1], move[4]):
            raise ValueError("Different sampled edit")
    # The continuous offsets are external to the language model. Recreate the
    # deterministic stream so replay includes them, even for clipped moves.
    rng = np.random.default_rng([seed, 2, record["round"]])
    shape = (len(g.openings()), n)
    rng.random((5, *shape))
    offsets = [(0.0, 0.0), *rng.standard_normal((*shape, 2))[lane].tolist()]
    if [a.apply(b, noise=z).program for a, z in zip(proposals, offsets, strict=True)] != applied:
        raise ValueError("Changed installation noise")
    return dict(
        seed=seed,
        lane=lane,
        step=record["round"],
        **result,
        output=str(proposals[winner]),
        choice=winner,
        actions=[str(a) for a in proposals],
        commanded=[a.apply(b).program for a in proposals],
        jitter_z=[list(x) for x in offsets],
        installed=applied,
        mean_credit=[g.report(r)["mean_credit"] for r in replies],
        scores=[g.grade(r) for r in replies],
        rewards=record["values"][lane],
        passed=[sum(z["admissible"] for z in r) for r in replies],
    )


def rollout(pool, parent, stress, raw, *, mode=None):
    """The interpreter accepts only Edit codes, never a command or model-supplied coordinates."""
    action = Edit.parse(raw)
    new = action.apply(parent)
    score = g.matches(pool, [new], [stress], mode or g.settings()["training"])[0]
    return new, score
