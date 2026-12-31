"""Displacement and potential energy of a held pair relative to separated rotors."""

from __future__ import annotations

import base64
import math
from itertools import product

import numpy as np

from . import held_peaks as held
from . import mesh_state as force

PIN = "6e5a9a4cfbacc854ea070dfca4c2c5af84425c6c13d1beb30e7f4d80bdb18aed"
SPANS = (150, 200)
KEYS = tuple(product(held.score.NAMES, SPANS))
METRICS = ("follower_max_carbon_A", "follower_rms_carbon_A", "driver_max_carbon_A", "excess_eV")
CUTOFF = float(3 * force.SIGMA[0])


def distance(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or a.shape[1] != 3 or b.shape != a.shape or not len(a):
        raise ValueError("Different numbers of atoms")
    dr = np.linalg.norm(a - b, axis=1)
    if not np.isfinite(dr).all():
        raise ValueError("Nonfinite displacement")
    return dr


def site(dr, z, i):
    return dict(site=int(i), number=int(z[i]), shift_A=float(dr[i]))


def movement(body, x, y, anchor_tolerance):
    dr = distance(x, y)
    if len(dr) != len(body.z) or dr[body.hub].max() > anchor_tolerance:
        raise ValueError("Different drawing or moved hub")
    c = np.flatnonzero(body.z == 6)
    peak = site(dr, body.z, c[dr[c].argmax()])
    return dict(
        max_carbon_A=peak["shift_A"],
        carbon_site=peak["site"],
        rms_carbon_A=math.sqrt(float(np.mean(dr[c] ** 2))),
        largest=site(dr, body.z, dr.argmax()),
    )


def clearance(x, n):
    if x.ndim != 2 or x.shape[1] != 3 or not 0 < n < len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid pair of gear shapes")
    gap = float(x[n:, 0].min() - x[:n, 0].max())
    if gap <= CUTOFF:
        raise ValueError("Possible interaction between separated gears")
    return gap


def unpack(shapes, key, row):
    """Original local axes are at (0, 0, 0) and (span, 0, 0)."""
    if key not in KEYS or row["key"] != list(key):
        raise ValueError("Unknown or reordered rotor reference")
    name, span = key
    frame = held.loaded_gears.Assembly(shapes["S8"], shapes[name], np.array([span, 0.0, 0.0]))
    raw = base64.b64decode(row["binary"], validate=True)
    arr = held.gear_states.array(len(frame.z), raw, row["sha256"])
    xyz = arr[:, :3].copy()
    clamp = np.r_[frame.driver.hub, frame.follower.hub]
    if not np.array_equal(frame.initial[clamp], xyz[clamp]):
        raise ValueError("Separated reference moved a hub")
    clearance(xyz, len(frame.driver.z))
    return frame, arr


def pieces(frame, array):
    n = len(frame.driver.z)
    return array[:n, :3].copy(), array[n:, :3].copy() - frame.axis


def reference(shapes, rows, cfg):
    limits = cfg["reference"]
    if (
        tuple(limits["shafts_A"]) != SPANS
        or limits["rotations_rad"] != [0, 0]
        or limits["axial_A"] != 0
        or limits["anchor_radius_A"] != 10
    ):
        raise ValueError("Changed hub settings")
    points = {}
    records = {}
    data = {}
    issues = []
    for key, item in zip(KEYS, rows, strict=True):
        frame, arr = unpack(shapes, key, item)
        n = len(frame.driver.z)
        x, y = pieces(frame, arr)
        points[key] = (x, y)
        records[key] = item
        name, span = key
        flags = []
        opt = item["solver"]
        if (
            not opt["solved"]
            or opt["turn_rad"] != 0
            or opt["drop_eV"] < 0
            or abs(opt["initial_eV"] - opt["drop_eV"] - item["energy_eV"])
            > limits["max_fresh_energy_eV"]
        ):
            flags.append("solution")
        if not CUTOFF < item["min_separation_A"] <= clearance(arr[:, :3], n) + 1e-10:
            flags.append("clearance")
        for field in ("fresh_energy_eV", "fresh_force_eV_A"):
            if not 0 <= item[field] <= limits["max_" + field]:
                flags.append(field)
        residual = 0.0
        entry = {}
        for label, body, z, f in (
            ("driver", frame.driver, x, arr[:n, 3:].copy()),
            ("follower", frame.follower, y, arr[n:, 3:].copy()),
        ):
            props = force.characterize(body, z, f, fixed=True)
            gross = force.norm(f.sum(axis=0))
            moment = force.norm(np.cross(z, f).sum(axis=0))
            residual = math.hypot(residual, props["mobile_eV_A"])
            if gross > limits["max_force_eV_A"] or moment > limits["max_moment_eV"]:
                flags.append(label + "_balance")
            for field in ("lost", "inner"):
                if props["connectivity"][field]:
                    flags.append(label + "_" + field)
            entry[label] = dict(
                measurements=props,
                net_eV_A=gross,
                moment_eV=moment,
                from_cad=movement(body, body.x, z, cfg["measurement"]["max_clamp_error_A"]),
            )
        if residual > limits["max_mobile_eV_A"]:
            flags.append("residual")
        issues.extend([[name, span, label] for label in flags])
        data.setdefault(name, {})[str(span)] = dict(
            **entry,
            residual_eV_A=residual,
            sha256=item["sha256"],
            evaluations=opt["evaluations"],
            flags=flags,
            internal_eV=item["energy_eV"],
            settling_eV=opt["drop_eV"],
        )
    tests = {}
    for name in held.score.NAMES:
        a, b = [(name, s) for s in SPANS]
        tests[name] = dict(
            driver_A=float(max(distance(points[a][0], points[b][0]))),
            follower_A=float(max(distance(points[a][1], points[b][1]))),
            energy_eV=abs(records[a]["energy_eV"] - records[b]["energy_eV"]),
        )
        for k, v in tests[name].items():
            if (
                not v
                <= limits[
                    "max_energy_disagreement_eV"
                    if k == "energy_eV"
                    else "max_position_disagreement_A"
                ]
            ):
                issues.append([name, "distance", k])
    driver = max(
        float(max(distance(points[u][0], points[v][0]))) for u, v in product(KEYS, repeat=2)
    )
    if driver > limits["max_position_disagreement_A"]:
        issues.append(["driver", "repeat", "site"])
    return dict(issues=issues, measured=data, spacings=tests, driver_A=driver), points


def rotated(x, theta):
    c, s = math.cos(theta), math.sin(theta)
    return x @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def pose(points, row):
    key = row["drawing"], SPANS[0]
    x, y = points[key]
    return np.vstack(
        (
            rotated(x, row["driver_rad"]),
            rotated(y, row["follower_rad"]) + np.asarray(held.score.AXIS),
        )
    )


def displacements(state, points, cfg):
    """Use the recorded atom order. Retain all clamped sites in both RMS denominators."""
    if not state.row["valid"] or state.stage != "relaxed":
        raise ValueError("Expected a valid held state")
    tol = cfg["measurement"]["max_clamp_error_A"]
    frame = state.assembly
    n = len(frame.driver.z)
    final = state.values[:, :3]

    def compare(x):
        return dict(
            driver=movement(frame.driver, x[:n], final[:n], tol),
            follower=movement(frame.follower, x[n:], final[n:], tol),
        )

    return dict(cad=compare(frame.initial), isolated=compare(pose(points, state.row)))


def base_row(row):
    fields = (
        "id",
        "source",
        "position",
        "direction",
        "alignment",
        "drawing",
        "stop",
        "flags",
        "relaxed_sha256",
    )
    return {f: row[f] for f in fields}


def calculation(state, isolated, data, near, cfg):
    """Audit held energy and the net force on the follower at both long spacings."""
    row = state.row
    limits = cfg["measurement"]
    if [trial["span_A"] for trial in isolated] != list(SPANS):
        raise ValueError("Different separation list")
    values = []
    issues = []
    contact = state.analysis["contact"]
    for trial in isolated:
        span = trial["span_A"]
        if trial["separation_A"] <= CUTOFF:
            raise ValueError("Cross contact outside the fixture")
        internal = trial["energy_eV"]
        closure = abs(state.energy_eV - internal - contact["energy_eV"])
        difference = np.asarray(state.analysis["follower"]["force_eV_A"]) - np.asarray(
            trial["follower_eV_A"]
        )
        force_error = force.NN * force.norm(difference - np.asarray(contact["force_eV_A"]))
        reference = data["measured"][row["drawing"]][str(span)]["internal_eV"]
        if not closure <= limits["max_closure_eV"]:
            issues.append(f"energy_{span}")
        if not force_error <= limits["max_force_error_nN"]:
            issues.append(f"force_{span}")
        values.append(
            dict(closure_eV=closure, error_nN=force_error, excess_eV=internal - reference)
        )
    if abs(isolated[0]["energy_eV"] - isolated[1]["energy_eV"]) > limits["max_closure_eV"]:
        issues.append("spacings")
    metrics = (
        None
        if issues
        else dict(
            follower_max_carbon_A=near["isolated"]["follower"]["max_carbon_A"],
            follower_rms_carbon_A=near["isolated"]["follower"]["rms_carbon_A"],
            driver_max_carbon_A=near["isolated"]["driver"]["max_carbon_A"],
            excess_eV=values[0]["excess_eV"],
        )
    )
    return dict(
        **base_row(row),
        checks=issues,
        metrics=metrics,
        motion=near,
        separated=isolated,
        diagnostics=values,
    )


def excluded(row):
    if row["valid"] or not row["flags"]:
        raise ValueError("Unexplained omission")
    return dict(**base_row(row), checks=[], metrics=None)


def paired(contacts, rows):
    results = {}
    omissions = []
    for i, (row, obs, k) in enumerate(zip(contacts, rows, held.score.poses(), strict=True)):
        if (
            row["id"] != i
            or tuple(row[f] for f in ("source", "position", "direction", "alignment", "drawing"))
            != k
            or any(obs[f] != v for f, v in base_row(row).items())
            or (obs["metrics"] is None) != (bool(row["flags"]) or bool(obs["checks"]))
        ):
            raise ValueError("Unmatched measurement, pose or status")
        v = obs["metrics"]
        results[k] = v
        if v is None:
            omissions.append(dict(id=i, flags=row["flags"], checks=obs["checks"]))
        elif set(v) != set(METRICS) or not all(math.isfinite(q) for q in v.values()):
            raise ValueError("Invalid displacement or energy")

    def value(name, method, j, d, target, metric):
        v = results[name, j, d, method, target]
        return v[metric] if v is not None else None

    def pairs(metric, name, method):
        return held.score.pairs(
            [
                (
                    [j, d],
                    *(value(name, method, j, d, target, metric) for target in held.score.NAMES),
                )
                for j, d in product(range(held.score.POSITIONS), held.score.DIRECTIONS)
            ]
        )

    report = {
        metric: {
            name: {method: pairs(metric, name, method) for method in held.score.METHODS}
            for name in held.score.NAMES
        }
        for metric in METRICS
    }
    kept = [q for q in rows if q["metrics"] is not None]
    diag = [d for row in rows for d in row.get("diagnostics", [])]
    return dict(
        poses=len(results),
        valid=len(kept),
        omissions=omissions,
        paired=report,
        negative=[q["id"] for q in kept if q["metrics"]["excess_eV"] < 0],
        summary={k: held.score.summary([q["metrics"][k] for q in kept]) for k in METRICS},
        closure_eV=held.score.summary([d["closure_eV"] for d in diag]),
        error_nN=held.score.summary([d["error_nN"] for d in diag]),
        peaks={
            label: {
                gear: held.score.summary(
                    [r["motion"][label][gear]["largest"]["shift_A"] for r in kept]
                )
                for gear in ("driver", "follower")
            }
            for label in ("cad", "isolated")
        },
    )
