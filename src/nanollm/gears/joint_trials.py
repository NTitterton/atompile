"""New installation errors and full-turn measurements for joint design."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from functools import lru_cache

import numpy as np

from . import joint, surface, tandem, turn_live
from . import joint_motion as jm
from .mount_report import verify_trial

STAGES = ("train", "validation", "test", "refine")
SIZES = (160, 48, 112, 16)
FINAL = frozenset(("test", "refine"))
PITCHES = 16
ERRORS = (
    "span_microangstrom",
    "axial_microangstrom",
    "load_deviation_ppm",
    "diameter_deviation_ppm",
)


def protocol():
    """Read the same study and operating settings from a checkout or the installed wheel."""
    result = []
    for path, pin in ((joint.CONFIG, joint.PIN), (turn_live.RECIPES, turn_live.TESTS)):
        blob = (jm.ROOT / path).read_bytes()
        if hashlib.sha256(blob).hexdigest() != pin:
            raise ValueError("Changed settings")
        result.append(json.loads(blob))
    return tuple(result)


def indices(records, stage, study):
    if stage not in STAGES:
        raise ValueError("Unknown stage")
    lo, hi = study["split"][stage]
    out = [i for i, r in enumerate(records) if lo <= r["position"] <= hi]
    if len(out) != SIZES[STAGES.index(stage)] or len({records[i]["id"] for i in out}) != len(out):
        raise ValueError("Unexpected prompt partition")
    return out


def errors(identifier, study):
    """Integers make perturbations independent of host and evaluation order."""
    params = study["installation"]

    def draw(k):
        n = params[k]
        return joint.integer(params["seed"], identifier, k) % (2 * n + 1) - n

    return {k: draw(k) for k in ERRORS}


def brief(row):
    b = turn_live.MovingBrief(**json.loads(row["details"]))
    if b.mesh != joint.PAIR or b.mesh != row["mesh"]:
        raise ValueError("Expected the S8-H16 gear pair")
    return b


def cases(row, study, recipe):
    b = brief(row)
    e = errors(row["id"], study)
    result = {}
    for dt, name, case in turn_live.scenarios(b, recipe, refined=False):
        if dt != study["installation"]["dt_ps"] or name in result:
            raise ValueError("Incompatible reference step or conditions")
        params = dict(case)
        params.update(
            span_delta=case.get("span_delta", 0) + e["span_microangstrom"] * 1e-6,
            axial_delta=case.get("axial_delta", 0) + e["axial_microangstrom"] * 1e-6,
            load_pn_nm=case.get("load_pn_nm", b.load) * (1 + e["load_deviation_ppm"] * 1e-6),
            scale=case.get("scale", 1) * (1 + e["diameter_deviation_ppm"] * 1e-6),
        )
        result[name] = params
    if tuple(result) != jm.ta.CASES:
        raise ValueError("Wrong stress suite")
    return result


def timestep(stage, study):
    if stage not in STAGES:
        raise ValueError("Unknown stage")
    return study["installation"]["refine_dt_ps" if stage == "refine" else "dt_ps"]


def location(b, code):
    """Read original physical locations without requiring a copy of the full v1 archive."""
    if code not in jm.ta.CODES or b.mesh != joint.PAIR:
        raise ValueError("Unknown mounting")
    i, j, k = b.point(code)
    span = float(round(surface.LOW[b.mesh] + i * 0.25, 4))
    return tandem.Mount(span, float(surface.AXIAL[j]), surface.CLOCKS[k])


@lru_cache(maxsize=joint.N)
def geometry(program):
    if type(program) is not int or not 0 <= program < joint.N:
        raise ValueError("Invalid program")
    return joint.pair(jm.catalog()[program])


def extra(book, selection):
    """Physical search controls plus original teeth on new axes and new teeth on old axes."""
    if type(selection) is not int or selection not in joint.LIBRARIES["suggested"]:
        raise ValueError("Expected one frozen suggested design")
    return [
        *(tuple(q) for q in book["best"]),
        (0, book["codes"][selection]),
        (selection, book["codes"][0]),
    ]


def choices(book, selection=None):
    main = list(enumerate(book["codes"]))
    if selection is not None:
        main += extra(book, selection)
    return list(dict.fromkeys(main))


def validate(z, b, code, program, case, dt):
    """Independently recalculate assembly, travel, energy, flags and credit."""
    mount = location(b, code)
    cuts = jm.catalog()[program]
    if z["status"] not in {"unseated", "collision", "slipped", "completed"}:
        raise ValueError("Unexpected integration status")
    if z["status"] != "unseated" and (
        z["mesh"] != geometry(program).key
        or not all(math.isfinite(t) for t in z.values() if type(t) is float)
        or min(z["peak_reaction_nn"], z["min_r_over_sigma"], z["peak_phase_teeth"]) < 0
    ):
        raise ValueError("Changed rotor or invalid reading")
    verify_trial(
        z,
        [*cuts, mount.span, mount.axial, mount.clock],
        case,
        dict(dt=dt, pitches=PITCHES),
        asdict(b),
        follower_teeth=16,
    )
    failed = turn_live.failures(z, b)
    expected = 0.0 if failed else z["delivery_fraction"]
    if z["failed"] != failed or bool(failed) == z["admissible"] or z["credit"] != expected:
        raise ValueError("Inconsistent grade or reason")


def simulate(b, code, program, case, dt):
    measurement = tandem.evaluate(
        geometry(program), location(b, code), b, case, pitches=PITCHES, dt=dt
    )
    failed = turn_live.failures(measurement, b)
    result = dict(
        **measurement, failed=failed, credit=0.0 if failed else measurement["delivery_fraction"]
    )
    validate(result, b, code, program, case, dt)
    return result


def utility(value):
    """Expected value against the worst pure condition for a fixed proposal."""
    d = np.asarray(value)
    if d.shape[-1:] != (4,) or not np.isfinite(d).all() or (d < 0).any() or (d > 1.01000001).any():
        raise ValueError("Expected four finite credited work fractions")
    return 0.5 * (d.mean(-1) + d.min(-1))


def game(value):
    d = np.asarray(value)
    utility(d)
    return 0.5 * (d + d.mean(-1, keepdims=True))
