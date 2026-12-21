"""Paired adjustment of a known S16-S32 installation driven by a steady torque."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from atompile import coupled as audit
from atompile.fetch import digest
from nanollm.gears import duty, large, parts, tournament

from . import coupled, radial

PLAN = Path("configs/commission.json")
LOCK = "3624a8e615c11c6aec22996940f0fec6f6d7885e9c397fbb36d8f6ab4da664fa"
ROOT = Path("runs/commission")
ROLES = ("supervision", "play", "validation", "test")
CODES = tuple(f"{i}{j}{k}" for i, j, k in product(range(3), range(3), range(2)))
read = large.read
fingerprint = tournament.fingerprint


def plan():
    if digest(PLAN) != LOCK:
        raise ValueError("Changed commissioning plan")
    return read(PLAN)


def windows(p, role):
    """One independent draw per window. Use the same draw for all alternatives."""
    r = p[role]
    w = p["window"]
    cases = []
    for i, load in enumerate(x for x in r["loads"] for _ in range(r["per_load"])):
        rng = np.random.default_rng([p["seed"], ROLES.index(role), i])
        x, z, s = rng.uniform(-1, 1, 3)
        cases.append(
            dict(
                role=role,
                window=i,
                load=load,
                start=int(rng.integers(w["starts"])),
                span=round(float(p["center"][0] + x * w["span_error"]), 6),
                axial=round(float(p["center"][1] + z * w["axial_error"]), 6),
                scale=round(float(1 + s * w["contact_scale_error"]), 6),
                repeated=i % r["per_load"] in r.get("repeat", []),
            )
        )
    return cases


def program(p, case, code):
    if code not in CODES:
        raise ValueError("Unknown installation correction")
    i, j, k = map(int, code)
    return [
        p["driver_edit"],
        p["follower_edits"][k],
        round(case["span"] + p["span_shift_angstrom"][i], 6),
        round(case["axial"] + p["axial_shift_angstrom"][j], 6),
        p["center"][2],
    ]


@dataclass(frozen=True)
class Point:
    loads: tuple[float]
    dt_ps: float
    scale: float
    pitch_ps: float
    support_nn: float
    start: int = 0
    span_delta: float = 0.0
    axial_delta: float = 0.0


def settings():
    p = plan()
    base = Path(__file__).parents[2]
    files = [
        Path(x)
        for x in (
            __file__,
            duty.__file__,
            large.__file__,
            large.retrofit.__file__,
            coupled.__file__,
            radial.__file__,
            audit.__file__,
            audit.torque.__file__,
            Path(coupled.__file__).with_suffix(".c"),
            coupled.LIBRARY,
        )
    ]
    return dict(
        plan=p,
        windows={r: windows(p, r) for r in ROLES},
        experiment=tournament.version(p),
        reference=digest(parts.REFERENCE),
        files={str(f.relative_to(base)): digest(f) for f in files},
    )


def schedule(spec, test):
    for role in ("test",) if test else ROLES:
        for case in spec["windows"][role]:
            i = case["window"]
            if not test:
                yield role, i, "read", spec["plan"]["control"]
                if role == "test":
                    continue
            for mode in ("warm", "half", "cold") if case["repeated"] else ("warm",):
                for code in CODES:
                    yield role, i, mode, code


def request(spec, key):
    role, i, mode, code = key
    p = spec["plan"]
    op = p["conditions"]
    case = spec["windows"][role][i]
    if (
        case["role"] != role
        or case["window"] != i
        or mode not in ("read", "warm", "half", "cold")
        or mode == "read"
        and code != p["control"]
        or mode in ("half", "cold")
        and not case["repeated"]
    ):
        raise ValueError("Unknown commissioning trial")
    point = Point(
        (case["load"],),
        op["dt_ps"] / (2 if mode == "half" else 1),
        case["scale"],
        op["pitch_ps"],
        op["support_nn"],
    )
    pitches = 8 if mode == "read" else p[role]["pitches"]
    return program(p, case, code), case["start"], point, pitches


def simulate(spec, key):
    move, start, point, pitches = request(spec, key)
    p = spec["plan"]
    mesh, mount = large.build(p, move, start)
    return coupled.run(
        mesh,
        mount,
        point,
        stiffness=p["conditions"]["stiffness_n_m"],
        zeta=p["conditions"]["damping_ratio"],
        cold=key[2] == "cold",
        pitches=pitches,
    )[0]


def verify(spec, key, d):
    move, start, point, pitches = request(spec, key)
    op = spec["plan"]["conditions"]
    n = round(pitches * point.pitch_ps / point.dt_ps)
    if (
        d["request"] != dict(asdict(point), loads=list(point.loads))
        or d["pitches"] != pitches
        or d["dt_ps"] != point.dt_ps
        or d["requested_steps"] != n
        or not 0 <= d["steps"] <= n
        or d["torque_pn_nm"] != point.loads[0] * 0.5
        or d["gain"] != 1
        or d["ratio"] != 0.5
        or d["cold"] != (key[2] == "cold")
        or d["clock"] != (move[4] - start) % 32
        or d["span_angstrom"] != move[2]
        or d["axial_angstrom"] != move[3]
        or d["stiffness_n_m"] != op["stiffness_n_m"]
        or d["damping_ratio"] != op["damping_ratio"]
    ):
        raise ValueError("Mismatched motor or installation")
    fields = {k: d.get(k) for k in (*audit.CONFIG, *audit.RESULTS, "reason")}
    audit.verify(
        dict(
            d,
            **fields,
            applied_torque_pn_nm=d["torque_pn_nm"],
            clamped=False,
            condition="rest" if d["cold"] else "warm",
            pitch_ps=point.pitch_ps,
            load_pn_nm=point.loads[0],
            support_nn=point.support_nn,
        ),
        teeth=(16, 32),
    )


def utility(d):
    return 0.85 * d["credit"] + 0.15 * min(d["delivery_fraction"], 1.0) if d["admissible"] else 0.0


def filename(root, key):
    role, i, mode, code = key
    return root / "trials" / role / f"{i:03}-{mode}-{code}.json"


def result(root, key, spec, stamp, seal=None):
    data = read(filename(root, key))
    d = data["result"]
    if (
        data["key"] != list(key)
        or data["recipe"] != stamp
        or data["seal"] != seal
        or data["sha256"] != fingerprint(d)
    ):
        raise ValueError("Incorrect trial receipt")
    verify(spec, key, d)
    return d


def collect(root=ROOT, *, workers=1, verify_only=False, test=False, limit=None):
    if not 1 <= workers <= 16 or limit is not None and limit < 1:
        raise ValueError("Invalid worker count or limit")
    spec = settings()
    ref = root / "recipe.json"
    if (verify_only or test) and not ref.exists():
        raise FileNotFoundError(ref)
    tournament.save(ref, spec)
    stamp = digest(ref)
    seal = None
    if test:
        from .commission_choices import locked

        seal = locked(root, spec, stamp)
    jobs = list(schedule(spec, test))
    if len(jobs) != (1728 if test else 4928) or len(set(jobs)) != len(jobs):
        raise ValueError("Incomplete commissioning schedule")
    if not verify_only:
        for code in ("110", "111"):
            large.build(
                spec["plan"], program(spec["plan"], spec["windows"]["supervision"][0], code), 0
            )

    def run(key):
        path = filename(root, key)
        if not verify_only and not path.exists():
            d = simulate(spec, key)
            verify(spec, key, d)
            tournament.save(
                path, dict(key=list(key), recipe=stamp, seal=seal, sha256=fingerprint(d), result=d)
            )
        return result(root, key, spec, stamp, seal)

    steps = passed = 0
    jobs = jobs[:limit]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, d in enumerate(pool.map(run, jobs), 1):
            steps += d["steps"]
            passed += d["admissible"]
            if count in (1, 12, len(jobs)) or not count % 64:
                print(
                    count, "of", len(jobs), "trials", steps, "steps", passed, "passes", flush=True
                )
    if test and not limit and len(list((root / "trials").glob("*/*.json"))) != 6656:
        raise ValueError("Unexpected trial count")
