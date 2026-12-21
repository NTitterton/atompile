"""Paired launches of the 4:1 reducer, with separate design games for three menus."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pyarrow as pa

from atompile.snapshot import Snapshot
from nanollm.bevel.game import Payoffs, action
from nanollm.gears import mount_game
from nanollm.gears.tournament import fingerprint

F, INT, S, B = pa.float64(), pa.int32(), pa.string(), pa.bool_()
FEATURES = ("span_a", "height_a", "stagger", "parking", "register")
INSTALLATION = ("tooth", "dx_a", "dz_a", "scale")
ARMS = ("parallel", "opposed", "index")
TRIPLES = tuple(combinations(range(9), 3))
KEYS = [
    ("study", S),
    ("arm", S),
    ("case", INT),
    ("installation", S),
    ("build", S),
    ("pair_id", S),
    ("orientation", S),
    *[(k, F) for k in FEATURES[:-1]],
    ("register", INT),
    ("tooth", INT),
    ("dx_a", F),
    ("dz_a", F),
    ("scale", F),
    ("pitches", INT),
    ("dt_ps", F),
]
PAIRS = pa.schema(
    [
        *KEYS,
        ("forward", F),
        ("reverse", F),
        ("forward_pass", B),
        ("reverse_pass", B),
        ("floor", F),
        ("utility", F),
    ]
)
METRICS = [
    "initial_phase_teeth",
    "elapsed_ps",
    "delivery_fraction",
    "load_work_ev",
    "positive_work_ev",
    "delta_energy_ev",
    "mount_heat_ev",
    "energy_error_fraction",
    "driver_turns",
    "follower_turns",
    "ratio_fraction",
    "throughput",
    "late_throughput",
    "peak_motor_pn_nm",
    "peak_reaction_nn",
    "min_r_over_sigma",
    "peak_phase_teeth",
    "min_travel_angstrom",
    "max_travel_angstrom",
]
STARTS = pa.schema(
    [
        *KEYS,
        ("order", INT),
        ("load_pn_nm", INT),
        ("status", S),
        ("passed", B),
        ("failures", pa.list_(S)),
        ("credit", F),
        ("steps", INT),
        ("initial_angle_rad", F),
        *[(k, F) for k in METRICS],
        ("peak_at_output_pitch", F),
        ("action_sha256", S),
        ("record_json", S),
    ]
)


def builds(arm):
    if arm == "index":
        # Include the reference to check its 18 launches, then exclude it from play.
        return [("parallel", 121.55, 3.5, 0.5, 0.0, k) for k in range(32)]
    if arm not in ARMS[:2]:
        raise ValueError("Choose parallel, opposed or index")
    return sorted(
        (arm, d, h, s, p, 0)
        for d, h, s in product((121.25, 121.55, 121.85), (0.0, 3.5, 6.0), (0.46, 0.5, 0.54))
        for p in (-s / 2, 0.0, 0.25)
    )


def keys(study, policy, case, installation, pitches, dt):
    if study == "bidirectional":
        arm, d, h, s, p = policy
        spec = arm, float(d), float(h), float(s), float(p), 0
    elif study == "tooth-index":
        arm = "index"
        (k,) = policy
        spec = builds(arm)[action(k, 32)]
    else:
        raise ValueError("Unknown 4:1 study")
    b = fingerprint(spec)
    t = fingerprint(installation)
    return dict(
        study=study,
        arm=arm,
        case=case,
        installation=t,
        build=b,
        pair_id=fingerprint([b, t, pitches, dt]),
        orientation=spec[0],
        **dict(zip(FEATURES, spec[1:], strict=True)),
        **dict(zip(INSTALLATION, installation, strict=True)),
        pitches=pitches,
        dt_ps=dt,
    )


def matrix(rows, arm):
    """Use training only. Each physical build gets one forward and one reverse result."""
    menu = builds(arm)
    n = len(menu)
    credit = np.full((n, 9, 2), np.nan)
    passed = np.zeros_like(credit, dtype=bool)
    cases = {}
    for r in rows:
        if r["arm"] != arm:
            continue
        spec = (r["orientation"], *(r[k] for k in FEATURES))
        i, j = menu.index(spec), action(r["case"], 9)
        z = tuple(r[k] for k in INSTALLATION)
        expected = keys(
            "tooth-index" if arm == "index" else "bidirectional",
            spec[-1:] if arm == "index" else spec[:-1],
            j,
            z,
            32,
            0.01,
        )
        a, b = r["forward"], r["reverse"]
        if (
            any(r[k] != v for k, v in expected.items())
            or cases.setdefault(j, z) != z
            or not np.isnan(credit[i, j, 0])
            or r["floor"] != min(a, b)
            or r["utility"] != 0.75 * min(a, b) + 0.125 * (a + b)
            or not all(type(r[k]) is bool for k in ("forward_pass", "reverse_pass"))
        ):
            raise ValueError("Duplicate or inconsistent cold start")
        credit[i, j] = a, b
        passed[i, j] = r["forward_pass"], r["reverse_pass"]
    if (
        len(set(cases.values())) != 9
        or not np.isfinite(credit).all()
        or np.any(credit[~passed] != 0)
        or np.min(credit) < 0
        or np.max(credit) > 1.01
        or not np.isfinite(np.array(list(cases.values()))).all()
    ):
        raise ValueError("Incomplete or invalid training panel")
    first = int(arm == "index")
    return (
        np.array([s[1:] for s in menu[first:]], float),
        np.array([cases[i] for i in range(9)], float),
        credit[first:],
        passed[first:],
    )


class ColdGame(Payoffs):
    """One player chooses the hardware. The other emphasizes three installations."""

    rounds = 16384

    @classmethod
    def open(cls, folder, *, sha256, arm):
        if not sha256:
            raise ValueError("Pin the cold-start manifest")
        db = Snapshot(folder, sha256=sha256)
        rows = []
        for b in db.batches("pairs", "train"):
            if not b.schema.equals(PAIRS):
                raise ValueError("Wrong paired starts schema")
            rows.extend(b.to_pylist())
        return cls(rows, arm)

    def __init__(self, rows, arm):
        self.arm = arm
        self.designs, self.cases, self.credit, self.passed = matrix(rows, arm)
        self.pairs = np.array(TRIPLES, dtype=np.int32)
        self.utility = 0.75 * self.credit.min(axis=2) + 0.25 * self.credit.mean(axis=2)
        self.game = 0.5 * (
            self.utility.mean(axis=1, keepdims=True) + self.utility[:, TRIPLES].mean(axis=2)
        )
        for x in (
            self.designs,
            self.cases,
            self.credit,
            self.passed,
            self.pairs,
            self.utility,
            self.game,
        ):
            x.setflags(write=False)

    def self_play(self, *, rounds=None, rate=1.0):
        if rounds is None:
            rounds = self.rounds
        if (
            type(rounds) is not int
            or rounds < 1
            or type(rate) not in (int, float)
            or not 0 < rate <= 1
        ):
            raise ValueError("Use positive rounds and a learning rate in (0, 1]")
        p, q, _ = mount_game.equilibrium(self.game, rounds, rate)
        return p, q

    def play(self, designer, tester, rng):
        i = action(designer, len(self.designs))
        j = action(tester, len(TRIPLES))
        triple = TRIPLES[j]
        k = int(rng.choice(triple) if rng.random() < 0.5 else rng.integers(9))
        return float(self.utility[i, k]), dict(
            case=k,
            pair=triple,
            passed=tuple(map(bool, self.passed[i, k])),
            forward=float(self.credit[i, k, 0]),
            reverse=float(self.credit[i, k, 1]),
        )
