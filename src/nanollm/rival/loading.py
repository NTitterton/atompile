"""One registered static load experiment on the Rivals finalists."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy

from atompile.fetch import digest
from nanollm import lammps, mechanics
from nanollm.bevel import elastic
from nanollm.gears import stationary, tournament, transfer
from nanollm.gears.tournament import fingerprint

from . import game as g
from . import seat_checks as checks
from . import seating as seat

CONFIG = g.ROOT / "configs/static-load.json"
PIN = "9320099b54d53a581d90a3f94569e8a0cb13f64a59347d78c897bec69651c495"
DATA = Path("runs/static-load")
CANDIDATES = Path("reports/rivals-candidates.json")
FINALISTS = Path("reports/rivals-selection.json")


@lru_cache(maxsize=1)
def cfg():
    if digest(CONFIG) != PIN:
        raise ValueError("Different static load settings")
    value = json.loads(CONFIG.read_bytes())
    if value["potential"] != lammps.POTENTIAL_SHA256 or value["rivals"] != g.PIN:
        raise ValueError("Different field or game")
    return value


def identity():
    modules = (g, seat, checks, stationary, lammps, mechanics, elastic, g.joint)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return dict(
        settings=PIN,
        source={
            **transfer.source_hashes(),
            **{
                k: v
                for k, v in tournament.version(g.PIN)["source"].items()
                if not k.endswith(".so")
            },
            **{p.name: digest(p) for p in files},
        },
    )


def host():
    return dict(
        contacts=transfer.compiled(),
        library=digest(stationary.SHARED),
        numpy=np.__version__,
        scipy=scipy.__version__,
        version=cfg()["version_lammps"],
    )


def finalists(sha256, candidates=CANDIDATES, selection=FINALISTS):
    if not sha256 or digest(selection) != sha256:
        raise ValueError("Supply the published SHA-256 of the Rivals choices")
    roster = json.loads(candidates.read_bytes())
    winners = json.loads(selection.read_bytes())
    if (
        roster["plan"] != g.PIN
        or winners["plan"] != g.PIN
        or fingerprint(roster) != winners["pool"]
    ):
        raise ValueError("Choices refer to another study")
    groups = roster["groups"]
    if groups["original"] != [c.program for c in g.openings()]:
        raise ValueError("Expected the original six starts")
    for name, moves in groups.items():
        scores = winners["grade"][name]
        if (
            len(moves) != 6
            or len(scores) != 6
            or not np.isfinite(scores).all()
            or moves[int(np.argmax(scores))] != winners["winners"][name]
        ):
            raise ValueError("Inconsistent validation selection")
    return winners["winners"]


def cases():
    c = cfg()["installations"]
    rng = np.random.default_rng(c["seed"])
    # Every starting tooth appears once. Pitch and diameter stay nominal.
    return [
        g.Installation(i, float(dx), float(dz), float(dl), 0.0, 0.0)
        for i, (dx, dz, dl) in enumerate(rng.uniform(-1, 1, size=(c["count"], 3)))
    ]


def schedule(chosen):
    seeds = g.settings()["training"]["seeds"]
    categories = {
        arm: ["original"] if arm == "original" else [f"{arm}-{s}" for s in seeds]
        for arm in cfg()["arms"]
    }
    designs = []
    index = {}
    for group in categories.values():
        for tag in group:
            live = g.Build(*chosen[tag])
            for k, b in (("chosen", live), ("intact", live.intact())):
                if b not in designs:
                    designs.append(b)
                index.setdefault(tag, {})[k] = designs.index(b)
    slots = []
    stress = cases()
    config = cfg()["installations"]
    for radius, n in ((config["core_a"], len(stress)), (config["alternate_a"], config["repeat"])):
        for i in range(n):
            for s in config["directions"]:
                for j in range(len(designs)):
                    slots.append(dict(core=radius, installation=i, sign=s, candidate=j))
    return dict(
        arms=categories,
        indices=index,
        designs=[b.program for b in designs],
        challenges=[asdict(s) for s in stress],
        jobs=slots,
    )


def plan(key):
    study = schedule(finalists(key))
    return dict(schema=identity(), selection=key, study=study)


def arguments(study, job):
    return (
        g.Build(*study["designs"][job["candidate"]]),
        g.Installation(**study["challenges"][job["installation"]]),
        job["sign"],
        job["core"],
    )


def opening():
    return (g.openings()[1], g.Installation(0, 0.0, 0.0, 0.0, 0.0, 0.0), 1, 10)


def location(args):
    b, installation, sign, radius = args
    return dict(build=b.program, installation=asdict(installation), sign=sign, core_a=radius)


def start(args):
    try:
        frame = seat.prepare(*args)
    except ValueError as ex:
        if str(ex) not in seat.UNSEATED:
            raise
        return None, dict(status="unseated", reason=str(ex), failed=["unseated"], accepted=False)
    edges = seat.contacts(frame, frame.x)
    faults = checks.exclusions(edges)
    if faults:
        return frame, dict(status="contact", gap=edges, failed=faults, accepted=False)
    return frame, None


def compare(saved, calc):
    """Allow roundoff only. A changed failure, program or count is an error."""
    if isinstance(calc, dict):
        if not isinstance(saved, dict) or saved.keys() != calc.keys():
            raise ValueError("Changed measurement fields")
        for k, v in calc.items():
            compare(saved[k], v)
    elif isinstance(calc, list):
        if not isinstance(saved, list) or len(calc) != len(saved):
            raise ValueError("Changed measurement lengths")
        for a, b in zip(saved, calc, strict=True):
            compare(a, b)
    elif isinstance(calc, float):
        if type(saved) not in (float, int) or not math.isclose(
            calc, saved, rel_tol=1.0e-9, abs_tol=1.0e-7
        ):
            raise ValueError("Different physical reading")
    elif type(calc) is not type(saved) or saved != calc:
        raise ValueError("Different record")


def install(sim, frame, arrays, h):
    with stationary.forces(sim, frame.placed(arrays["loaded"])) as engine:
        if engine.version != cfg()["version_lammps"]:
            raise ValueError("Different LAMMPS version")
        arrays["probe"] = checks.probe(frame, arrays["loaded"], engine.compute, h)


def evidence(frame):
    return dict(
        phase=frame.phase,
        supports=int(frame.fixed.sum()),
        sites=len(frame.fixed),
        load_pn_nm=frame.load,
        rigid=frame.rigid,
    )


def calculate(args):
    frame, blocked = start(args)
    if frame is None:
        return dict(result=blocked), {}
    before = evidence(frame)
    if blocked is not None:
        return dict(initial=before, result=blocked), dict(start=frame.x)
    sim = lammps.Simulator.local()
    with stationary.forces(sim, frame.atoms) as engine:
        if engine.version != cfg()["version_lammps"]:
            raise ValueError("Different LAMMPS version")
        solver, arrays = seat.optimize(frame, engine.compute, **cfg()["solver"])
    install(sim, frame, arrays, cfg()["probe_rad"])
    return measured(frame, solver, arrays), arrays


def measured(frame, solver, arrays):
    stats = checks.validate(frame, cfg(), solver, arrays)
    return dict(initial=evidence(frame), solver=solver, result=dict(status="measured", **stats))


def audit(args, record, arrays):
    frame, blocked = start(args)
    if frame is None:
        if arrays:
            raise ValueError("Unexpected atoms for engagement failure")
        compare(record, dict(result=blocked))
        return None
    if blocked is not None:
        if set(arrays) != {"start"} or not np.allclose(
            frame.x, arrays["start"], rtol=0, atol=2.0e-9
        ):
            raise ValueError("Changed excluded geometry")
        compare(record, dict(initial=evidence(frame), result=blocked))
    else:
        compare(record, measured(frame, record["solver"], arrays))
    return frame


def reevaluate(frame, arrays):
    """Fresh AIREBO calculation at both endpoints and both angular displacements."""
    if "loaded" not in arrays:
        return None
    sim = lammps.Simulator.local()
    hist = arrays["history"]
    changes = []
    for x, f, i in (("start", "force", 0), ("loaded", "final_force", hist[:, 2].argmin())):
        with stationary.forces(sim, frame.placed(arrays[x])) as engine:
            if engine.version != cfg()["version_lammps"]:
                raise ValueError("Different LAMMPS version")
            value, forces = engine.compute(arrays[x])
            changes.append((abs(value - float(hist[i, 0])), float(np.max(abs(forces - arrays[f])))))
            if x == "loaded":
                probe = checks.probe(frame, arrays[x], engine.compute, cfg()["probe_rad"])
    err = np.abs(probe - arrays["probe"]).max(axis=0)
    values = dict(
        energy_ev=max(changes[0][0], changes[1][0], float(err[0])),
        force_ev_a=max(v[1] for v in changes),
        moment_pn_nm=float(err[1]),
    )
    if not (
        values["energy_ev"] < 1.0e-5
        and values["force_ev_a"] < 1.0e-5
        and values["moment_pn_nm"] < 1.0e-3
    ):
        raise ValueError("Disagreement in independent replay")
    return values
