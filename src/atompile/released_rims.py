"""Follow measured follower coordinates into a second isolated relaxation."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import close_carbons as c
from .fetch import digest

h, d = c.h, c.d
CFG = Path("configs/released-rims.json")
PIN = "c53ba882ea97cb9de7bb394443c25104f670096d36f7d04e48d3fdd6b3c4f30b"
REPORT = Path("reports/released-rims.json")
RAW = d.archive(REPORT)
SIZE = 32_000_000
SITES = ((1585, 4124), (3437, 4072))


def protocol():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed release scope")
    cfg = json.loads(CFG.read_bytes())
    if (
        cfg["poses"] != {"000-m": [3437, 4072], "029-m": None, "157-m": [1585, 4124]}
        or cfg["sources"][str(c.CFG)] != c.PIN
    ):
        raise ValueError("Different diagnostic poses")
    for key, pin in cfg["sources"].items():
        path = Path(key)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Different input " + key)
    return cfg


def align(body, x, expected, tolerance):
    """Fit only the axial angle using the hub. Do not fit translation or rim deformation."""
    if x.shape != body.x.shape or not np.isfinite(x).all() or not math.isfinite(expected):
        raise ValueError("Missing positions or angle")
    a, b = body.x[body.hub], x[body.hub]
    dot = float(np.sum(a[:, :2] * b[:, :2]))
    angle = math.atan2(c.ms.moment(a, b), dot)
    error = abs(math.remainder(angle - expected, math.tau))
    if not len(a) or error > tolerance["angle_rad"]:
        raise ValueError("Different recovered angle")
    co, sn = math.cos(angle), math.sin(angle)
    start = x @ np.asarray([[co, -sn, 0], [sn, co, 0], [0, 0, 1]])
    offset = float(np.max(np.linalg.norm(start[body.hub] - a, axis=1)))
    if offset > tolerance["hub_A"]:
        raise ValueError("Changed hub or origin")
    start[body.hub] = a
    return start, dict(radians=angle, error_rad=error, hub_discrepancy_A=offset)


def positions(shapes, row, state, control, expected, cfg):
    name = row["drawing"]
    key = row["key"][:5]
    if (
        row["status"] != "usable"
        or row["load_pN_nm"] != -925
        or key not in cfg["poses"]
        or row["key"] != h.q.code(row["index"], -1) + "-" + name
        or row["turn"] != row["index"] / 16
    ):
        raise ValueError("Changed selection")
    current = c.compare_pose(shapes, row, state)
    if d.encode(current) != d.encode(expected):
        raise ValueError("Different signed measurement")
    w = shapes[name]
    old, info = c.control(w, control, c.protocol()["limits"])
    if info["reasons"]:
        raise ValueError("Invalid isolated reference")
    before = set(c.mapping(c.find(w, old)))
    after = set(c.mapping(current["pairs"]["follower"]))
    extra = cfg["poses"][key]
    if len(before) != 7 or after != (before | ({tuple(extra)} if extra else set())):
        raise ValueError("Different loaded proximity pattern")
    data = h.gear_states.array(h.q.SITES, h.gear_states.packed(state), row["state_sha256"])
    centered = data[len(shapes["S8"].z) :, :3] - h.mesh.OUTPUT
    yaw = math.pi + math.pi / 8 * (0.5 - row["turn"] + 5 + row["final_lag"])
    start, meta = align(w, centered, yaw, cfg["tolerance"])
    if set(c.mapping(c.find(w, start))) != after:
        raise ValueError("Rigid alignment changed the pair list")
    identity = dict(
        key=row["key"],
        initial=row["state_sha256"],
        reference=control["state_sha256"],
        start_sha256=hashlib.sha256(start.astype("<f8").tobytes()).hexdigest(),
        alignment=meta,
    )
    return identity, start, old


def schedule(db, prior, cfg):
    shapes = c.inputs(db)
    stamps = cfg["sources"]
    report = d.read(c.REPORT, stamps[str(c.REPORT)])
    saved = d.read(c.RAW, stamps[str(c.RAW)], c.LIMIT, packed=True)
    if d.stamp(saved) != report["payload_sha256"]:
        raise ValueError("Different baseline")
    poses = {item["key"]: item for item in saved["poses"]}
    requests = [r for r in h.sequence(db) if r["key"][:5] in cfg["poses"]]
    draws = sorted(set(shapes) - {"S8"})
    want = {step + "-" + wheel for step in cfg["poses"] for wheel in draws}
    if len(requests) != 18 or {r["key"] for r in requests} != want:
        raise ValueError("Missing selected pose")
    a = c.history(shapes, prior, requests)
    b = ((r, r) for r in requests if r["offset"] is not None)
    result = {}
    for handle, split, source in ((prior, "practice", a), (db, h.PART, b)):
        for row, state in c.stream(handle, split, source):
            key = row["key"]
            name = row["drawing"]
            ref = saved["controls"][name]["control"]
            head, x, y = positions(shapes, row, state, ref, poses[key], cfg)
            if key in result:
                raise ValueError("Repeated initial state")
            result[key] = head, shapes[name], x, y, ref["energy_eV"]
    if set(result) != want:
        raise ValueError("Incomplete load history")
    return result


def outcome(info, move, shift, tolerance):
    if not math.isfinite(move) or not math.isfinite(shift) or move < 0:
        raise ValueError("Missing release measurements")
    if info["reasons"]:
        return "unresolved"
    return (
        "returned"
        if move <= tolerance["displacement_A"] and abs(shift) <= tolerance["energy_eV"]
        else "different"
    )


def trial(case, saved, cfg):
    head, body, start, baseline, e0 = case
    if head != saved["start"]:
        raise ValueError("Different release request")
    if saved["stop"] is not None:
        if not isinstance(saved["stop"], str) or not saved["stop"] or saved["result"] is not None:
            raise ValueError("Contradictory stopped release")
        return dict(**head, status="unresolved", stop=saved["stop"])
    result = saved["result"]
    x, info = c.control(body, result, c.protocol()["limits"])
    distance = np.linalg.norm(x - baseline, axis=1)
    index = int(np.argmax(distance))
    move = float(distance[index])
    shift = info["energy_eV"] - e0
    changes = []
    for i, j in SITES:

        def measure(y, i=i, j=j):
            return float(np.linalg.norm(y[i] - y[j]))

        changes.append(
            dict(
                sites=[i, j],
                loaded_A=measure(start),
                isolated_A=measure(baseline),
                released_A=measure(x),
            )
        )
    pairs = c.find(body, x)
    previous = set(c.mapping(c.find(body, baseline)))
    now = set(c.mapping(pairs))
    return dict(
        **head,
        status=outcome(info, move, shift, cfg["tolerance"]),
        stop=None,
        quality=info,
        maximum_A=move,
        site=index,
        element=int(body.z[index]),
        rms_A=math.sqrt(float(np.mean(distance**2))),
        above_tolerance=int(np.sum(distance > cfg["tolerance"]["displacement_A"])),
        delta_eV=shift,
        diagnostics=changes,
        pairs=pairs,
        additions=[list(v) for v in sorted(now - previous)],
        absent=[list(v) for v in sorted(previous - now)],
    )


def summarize(plan, records, cfg):
    if len(records) != 18 or set(records) != set(plan):
        raise ValueError("Need all 18 releases")
    observations = {k: trial(plan[k], records[k], cfg) for k in sorted(records)}
    counts = {
        s: dict(
            Counter(v["status"] for name, v in observations.items() if name.startswith(s + "-"))
        )
        for s in sorted(cfg["poses"])
    }
    if any(sum(cases.values()) != 6 for cases in counts.values()):
        raise ValueError("Need six per load")
    return dict(protocol=PIN, counts=counts, results=observations, payload=d.stamp(records))
