"""Check the 195 earlier equilibria and recover the eight-sector response."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atompile import shared_load as api
from atompile.fetch import digest

from . import response_points as points
from .tooth_scan import write_once as write_once

SPEC = Path("configs/shared-load.json")
PIN = "2fc54446c2c858e870635c4bb9dbcce0ec8e96b9566d6ceaf97fb367d8dc5422"
PLAN = Path("reports/shared-load-plan.json")
OUT = Path("reports/shared-load.json")
RAW = Path("reports/shared-load.json.gz")
LIMIT = 8_000_000


def validate(path, sha):
    if (
        not sha
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > LIMIT
        or digest(path) != sha
    ):
        raise ValueError("Different source")
    return json.loads(path.read_bytes())


def settings():
    cfg = validate(SPEC, PIN)
    if (
        any(digest(Path(k)) != v or Path(k).is_symlink() for k, v in cfg["inputs"].items())
        or tuple(cfg["layouts"]) != api.LAYOUTS
        or tuple(cfg["bodies"]) != api.BODIES
        or cfg["reference_pN_nm"] != 1000
        or cfg["design_amplitude_pN_nm"] != 500
        or cfg["signs"] != [1, -1]
        or cfg["positions"] != 8
        or cfg["weights_denominator"] != api.COUNT
        or (cfg["lower_mdeg"], cfg["upper_mdeg"]) != api.rim_arcs.BAND
    ):
        raise ValueError("Wrong experiment settings")
    return cfg


def solve(root, reverse=False):
    settings()
    stock = api.rim_responses.e.sector_tables.Stock.restore(
        points.p.archive.rotors().slice(0, 3).to_pylist()
    )
    entries = list(points.arcs())
    result = {}
    states = {}
    for item in reversed(entries) if reverse else entries:
        key = item.trial["id"]
        rotor = api.rim_responses.e.drawing(stock, item.trial)
        paths = item.files
        if reverse:
            paths = [Path(q.parts[0]) / "second" / Path(*q.parts[2:]) for q in paths]
        arrays = points.p.TestRun(item.trial, item.scalar, paths).states(root.resolve(strict=True))
        stream = api.rim_responses.checked(item.trial, rotor, item.scalar, arrays)
        result[key] = api.projected(item.trial, stream, reverse)
        states[key] = {r["step"]: r["state_sha256"] for r in item.scalar}
        if result[key]["layouts"].keys() != set(api.LAYOUTS) or len(states[key]) != 65:
            raise ValueError("Missing shares or states")
        print("Projected", key, flush=True)
    return dict(
        version="shared-load-plan-1",
        rules=PIN,
        script=digest(Path(__file__)),
        projection=digest(Path(api.__file__)),
        sources=states,
        drawings=result,
    )


def check(sha):
    settings()
    q = validate(PLAN, sha)
    if (
        q["rules"] != PIN
        or q["script"] != digest(Path(__file__))
        or q["projection"] != digest(Path(api.__file__))
        or set(q["sources"]) != set(api.BODIES)
        or set(q["drawings"]) != set(api.BODIES)
    ):
        raise ValueError("Different sharing plan")
    verified = points.p.report("rim-arcs")
    for k, d in q["drawings"].items():
        if q["sources"][k] != {
            r["step"]: r["state_sha256"]
            for r in next(s for s in points.arcs() if s.trial["id"] == k).scalar
        }:
            raise ValueError("Changed underlying angles")
        matrix = None
        for name, amp in (("small", 500), ("full", 1000)):
            x, _ = api.response(d["components"], amp)
            if matrix is None:
                matrix = x
            if not np.allclose(x, d[name]["matrix_mdeg"], rtol=1e-12, atol=1e-9):
                raise ValueError("Different readings")
            for j in api.ANGLES:
                old = verified["grades"][k]["arcs"][str(j)]["stiffness"]["pairs"][str(amp)]
                api.gear_states.close(api.CONVERT * 1000 / x[j, j], old["secant_pN_nm"], 1e-5)
        reproduced = api.solutions(matrix, np.asarray(d["net_pN"]), True)
        for name, chosen in reproduced["layouts"].items():
            if chosen["shares"] != d["layouts"][name]["shares"]:
                raise ValueError("Changed layout")
            for field in ("deflection_mdeg", "largest_mdeg", "magnitude_pN"):
                api.gear_states.close(chosen[field], d["layouts"][name][field], 1e-8)
    return q
