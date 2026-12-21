"""Rank 8–16–32 layouts by static loads, phase, clearance and variation around one turn."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import idler_equilibrium as eq
import idler_fields as f
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

NAME = "idler-screen"
RECORDS = NAME + ".csv.gz"
METHODS = ("ordinary", "loads", "smooth")
FEATURES = (
    "phase",
    "jump",
    "clearance",
    "force_nn",
    "range_ev",
    "rms_hold",
    "residual",
    "risk",
    "roughness",
)


def check(link, values):
    present = values[..., 0] == 1
    tilt = eq.tilt(link, eq.LOADS)[:, None]
    cost = values[..., 4] + values[..., 1] * tilt
    gradient = eq.gradient(link, values[..., 4:], tilt)
    if np.any(values[..., 2][present] != cost[present]) or np.any(
        values[..., 3][present] != gradient[present]
    ):
        raise ValueError("Inconsistent virtual work")
    return values


def summary(a, b, load):
    mask = (a[:, 0] == 1) & (b[:, 0] == 1)
    missed = len(mask) - int(mask.sum())
    if missed:
        return dict(missing=missed, **dict.fromkeys(FEATURES))
    u, v = a[:, 1], b[:, 1]
    phase = np.column_stack((u, v, v - u))
    forces = np.stack((a[:, 5:8], a[:, 5:8] - b[:, 5:8], b[:, 5:8]))
    work = abs(load) * math.tau / (32 * EV_TO_PN_NM)
    torque = (a[:, 9] + b[:, 8]) * (math.tau / 16)
    r = dict(
        missing=0,
        phase=float(abs(phase).max()),
        jump=float(abs(phase - np.roll(phase, 1, axis=0)).max()),
        clearance=float(np.minimum(a[:, -1], b[:, -1]).min()),
        force_nn=float(np.linalg.norm(forces, axis=-1).max() * EV_PER_ANGSTROM_TO_NN),
        range_ev=float(np.ptp(a[:, 2] + b[:, 2])),
        rms_hold=float(np.sqrt((torque**2).mean()) / work),
        residual=float(max(abs(a[:, 3]).max(), abs(b[:, 3]).max())),
    )
    return attributes(r, work)


def attributes(r, work):
    # The first three terms reach one at the corresponding dynamic limits.
    r["risk"] = max(
        r["phase"] / 0.30, r["force_nn"] / 8.0, (0.80 - r["clearance"]) / 0.12, r["residual"] / 0.10
    )
    r["roughness"] = (r["jump"] / 0.20 + r["range_ev"] / work + r["rms_hold"]) / 3
    return r


def rank(rows):
    if len(rows) != len(eq.LOADS) or any(r["missing"] for r in rows):
        return {}
    normal = rows[0]
    risk = max(r["risk"] for r in rows)
    rough = max(r["roughness"] for r in rows)
    return dict(
        ordinary=normal["risk"] + 0.4 * normal["roughness"],
        loads=risk + 0.4 * rough,
        smooth=rough + 2 * max(0, risk - 0.85),
    )


def pairs():
    indexed = list(enumerate(f.menu()))
    for code in f.CUTS:
        left = [(i, e) for i, e in indexed if e.link == "ab" and e.last == code]
        right = [(j, e) for j, e in indexed if e.link == "bc" and e.first == code]
        for (i, a), (j, b) in itertools.product(left, right):
            yield i, j, f.join(a, b)


def choose(scores):
    picks = []
    used = set()
    for name in METHODS:
        for code in f.CUTS:
            eligible = [
                (round(s[name], 10), i, j, layout)
                for i, j, layout, s in scores
                if layout.edits[1] == code and s and (i, j) not in used
            ]
            if not eligible:
                raise ValueError("No complete layout remaining for this idler")
            value, i, j, layout = min(eligible)
            picks.append(dict(left=i, right=j, layout=asdict(layout), method=name, score=value))
            used.add((i, j))
    return picks


def screen(values):
    rows = []
    scores = []
    for i, j, layout in pairs():
        data = []
        for k, n in enumerate(eq.LOADS):
            x = summary(values[i][k], values[j][k], int(n))
            data.append(x)
            rows.append(
                dict(
                    left=i,
                    right=j,
                    load=int(n),
                    a=layout.edits[0],
                    b=layout.edits[1],
                    c=layout.edits[2],
                    span_ab=layout.spans[0],
                    span_bc=layout.spans[1],
                    axial_ab=layout.shifts[0],
                    axial_bc=layout.shifts[1],
                    **x,
                )
            )
        scores.append((i, j, layout, rank(data)))
    return rows, scores


def export(rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("ascii")


def audit(rows, scores):
    return dict(
        layouts=len(scores),
        cells=len(rows),
        loads=list(map(int, eq.LOADS)),
        complete=sum(bool(s) for *_, s in scores),
        missing_samples=sum(r["missing"] for r in rows),
        complete_by_idler=dict(Counter(str(layout.edits[1]) for _, _, layout, s in scores if s)),
        inside_all_static_limits=sum(
            bool(s) and all(x["risk"] <= 1.0 for x in rows[3 * k : 3 * k + 3])
            for k, (*_, s) in enumerate(scores)
        ),
        choices=choose(scores),
    )


def write(root, surfaces, out):
    f.check(surfaces)
    eq.check(root)
    indices = list(f.menu())
    sources = [digest(surfaces / f"{i:03d}.npy") for i in range(len(indices))]
    values = [check(e.link, eq.read(root, i, sources[i])) for i, e in enumerate(indices)]
    rows, scores = screen(values)
    payload = export(rows)
    doc = dict(
        fields=digest(surfaces / "header.json"),
        method=eq.method(),
        input_sha256=hashlib.sha256("".join(sources).encode()).hexdigest(),
        script=digest(Path(__file__)),
        logical_sha256=hashlib.sha256(payload).hexdigest(),
        **audit(rows, scores),
    )
    out.mkdir(exist_ok=True, parents=True)
    with (
        (out / RECORDS).open("wb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="") as g,
    ):
        g.write(payload)
    atomic_json(out / (NAME + ".json"), doc)
    return doc


def replay(out):
    doc = json.loads((out / (NAME + ".json")).read_bytes())
    with gzip.open(out / RECORDS, "rb") as stream:
        payload = stream.read()
    if (
        doc["method"] != eq.method()
        or doc["script"] != digest(Path(__file__))
        or doc["logical_sha256"] != hashlib.sha256(payload).hexdigest()
    ):
        raise ValueError("Wrong method or static measurements")
    rows = []
    scores = []
    r = csv.DictReader(io.StringIO(payload.decode("ascii")))
    for i, j, layout in pairs():
        data = []
        for load in eq.LOADS:
            a = next(r, None)
            if not a or [
                float(a[k])
                for k in (
                    "left",
                    "right",
                    "load",
                    "a",
                    "b",
                    "c",
                    "span_ab",
                    "span_bc",
                    "axial_ab",
                    "axial_bc",
                )
            ] != [i, j, load, *layout.edits, *layout.spans, *layout.shifts]:
                raise ValueError("Changed order or design")
            missing = int(a["missing"])
            if not 0 <= missing <= 32 * f.SAMPLES or any(
                (a[k] == "") != (missing > 0) for k in FEATURES
            ):
                raise ValueError("Incomplete screen")
            values = {k: float(a[k]) if a[k] else None for k in FEATURES}
            if not missing and not all(math.isfinite(v) for v in values.values()):
                raise ValueError("Nonfinite static estimate")
            if not missing:
                work = float(abs(load)) * math.tau / (32 * EV_TO_PN_NM)
                if any(x < 0 for x in values.values()) or attributes(values.copy(), work) != values:
                    raise ValueError("Wrong mechanical score")
            data.append(dict(missing=missing, **values))
        rows.extend(data)
        scores.append((i, j, layout, rank(data)))
    if next(r, None) or any(
        doc[k] != v for k, v in json.loads(json.dumps(audit(rows, scores))).items()
    ):
        raise ValueError("Changed selection")
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=eq.RUNS)
    p.add_argument("--fields", type=Path, default=f.RUNS)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not a.verify:
        if any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.root, a.fields)):
            p.error("Keep summaries separate from the contact data")
        write(a.root, a.fields, a.out)
    result = replay(a.out)
    print(
        result["complete"],
        "of",
        result["layouts"],
        "complete,",
        result["inside_all_static_limits"],
        "inside limits",
    )
    for r in result["choices"]:
        print(r["method"], r["left"], r["right"], r["score"])
