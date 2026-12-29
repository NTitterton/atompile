"""Pack the equal-mass H16 assignment editor with its actual 512 stationary responses."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np

from atompile import resources, tooth_counts
from atompile.fetch import digest
from nanollm.workshop import tooth_scan as scan

m, p, t = scan.m, scan.p, scan.t
OUTPUT = Path("examples/assembly/patterns.html")
REPORT = Path("reports/tooth-counts.json")
CENSUS = "d29c2d316c1ea2220544eeec2a7099e8d0247be5f7a325fe2c3ca1422764aea2"
SCALE = 500


def encode(x, kind):
    a = np.asarray(x, dtype=kind)
    if not np.array_equal(a, x):
        raise ValueError("Cannot pack drawing")
    return base64.b64encode(a.tobytes()).decode("ascii")


def points(items):
    a = np.array([v[0] for v in items], dtype=np.int64)
    xyz = np.array([v[1] for v in items], dtype=np.float64)
    if not np.isin(a, (1, 6)).all() or xyz.shape != (len(a), 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected hydrocarbon drawing")
    q = np.rint(xyz * SCALE)
    if not np.allclose(q / SCALE, xyz, atol=0.0010001, rtol=0):
        raise ValueError("Outside coordinate error bound")
    return encode(np.column_stack((a, q)), "<i2")


def sites(atoms):
    return list(zip(atoms.numbers, map(tuple, atoms.xyz), strict=True))


def geometry():
    """Index by the full-precision coordinates first, then quantize for display."""
    partition = p.partition()
    bands = [[sites(b[k]) for k in m.MASKS] for b in partition[1]]

    def full(name):
        body = p.assembly(name)[0].follower
        return body, sites(body.atoms)

    initial, original = full("0" * 16)
    moved = {v for choices in bands for v in choices[0]}
    fixed = [q for q in original if q not in moved]
    if len(fixed) != 9170 or len(set(fixed)) != len(fixed):
        raise ValueError("Different core")
    inside = None
    fringe = [[] for _ in bands]
    for digit in range(4):
        body, atoms = full(str(digit) * 16)
        ordered = fixed + [v for choices in bands for v in choices[digit]]
        address = {key: i for i, key in enumerate(ordered)}
        if len(address) != len(atoms) or set(address) != set(atoms):
            raise ValueError("Cannot reconstruct uniform cut")
        core = []
        edits = [[] for _ in bands]
        for a, b in body.bonds:
            i, j = sorted((address[atoms[a]], address[atoms[b]]))
            if j < len(fixed):
                core.append([i, j])
            else:
                tooth = (j - len(fixed)) // 12
                if i >= len(fixed) and tooth != (i - len(fixed)) // 12:
                    raise ValueError("Cross-tooth bond")
                edits[tooth].append([i, j])
        if inside is None:
            inside = sorted(core)
        if len(inside) != 13581 or sorted(core) != inside:
            raise ValueError("Different fixed bonds")
        for i, links in enumerate(edits):
            fringe[i].append(sorted(links))

    shift = m.total_shift(m.design([m.MASKS[0]] * 16))
    change = m.moments(partition) / m.c.mass(initial.atoms)
    return fixed, bands, inside, fringe, shift, change


def verify_drawing(parts, name, entry):
    """Decode an arbitrary assembled graph and compare against the original order."""
    fixed, bands, inside, fringe, shift, change = parts
    codes = list(map(int, name))
    body = p.assembly(name)[0].follower
    atoms = sites(body.atoms)
    lookup = {v: i for i, v in enumerate(atoms)}
    combined = fixed + [v for i, k in enumerate(codes) for v in bands[i][k]]
    if len(set(combined)) != 9362 or set(combined) != set(atoms):
        raise ValueError("Different drawing")
    location = np.array([lookup[v] for v in combined])
    edges = inside + [e for i, k in enumerate(codes) for e in fringe[i][k]]
    links = np.sort(location[np.asarray(edges)], axis=1)
    if sorted(map(tuple, links)) != sorted(map(tuple, np.sort(body.bonds, axis=1))):
        raise ValueError("Changed bonds")
    dist = np.linalg.norm(shift + change[np.arange(16), codes].sum(0))
    if abs(dist - entry["total_change_A"]) > 2e-11 or entry["mass_mDa"] != m.MASS:
        raise ValueError("Changed center of mass")
    return float(dist)


def payload():
    if digest(REPORT) != CENSUS:
        raise ValueError("Changed census")
    study = m.s.read(REPORT)
    plan = p.restore(scan.PICK)
    values = t.restore()
    parts = geometry()
    fixed, bands, inside, fringe, shift, change = parts
    teeth = []
    data = []
    for r in values:
        teeth.append(r["teeth"])
        data.extend(v for column in r["ticks"] for v in column)
    if (
        len(data) != 31232
        or not all(type(v) is int for v in data)
        or len(values) != 256
        or max(abs(v) for v in data) ** 2 * 512 >= 2**53
    ):
        raise ValueError("Need exact Javascript integer sums")
    cases = {}
    for name, entry in plan["drawings"].items():
        if name == p.ORIGINAL:
            continue
        x = p.entries(values, name)
        if sum(k * k for k in x) != entry["score"]["squared_ticks"]:
            raise ValueError("Different search scores")
        cases[name] = dict(
            loss=entry["score"]["squared_ticks"],
            shift=verify_drawing(parts, name, entry["drawing"]),
        )
    choice = plan["best"]["16"]["name"]
    anchor = plan["best"]["1"]["name"]
    geom = m.s.read(t.INVENTORY)["balance"]
    worst = p.label(geom["combined"]["worst"])
    if (
        len(cases) != 20
        or study["input"] != scan.PICK
        or study["implementation"] != digest(Path(tooth_counts.__file__))
        or geom["maximum"] != t.settings()["max_shift_A"]
        or geom["tooth_upper_A"] >= geom["maximum"]
        or geom["interior_upper_A"] >= geom["maximum"]
    ):
        raise ValueError("Changed inventory")
    options = [
        [dict(x=points(items), edges=fringe[i][k]) for k, items in enumerate(group)]
        for i, group in enumerate(bands)
    ]
    return dict(
        scale=SCALE,
        fixed=points(fixed),
        bonds=encode(inside, "<u2"),
        options=options,
        shift=shift.tolist(),
        delta=change.tolist(),
        limit=geom["maximum"],
        mass=m.MASS,
        teeth=teeth,
        ticks=encode(data, "<i4"),
        divisor=t.settings()["drive_ticks_per_pN_nm"],
        winner=choice,
        control=anchor,
        worst=worst,
        presets=plan["motion"],
        cases=cases,
        masks=list(m.MASKS),
        family=study["cutoff_exclusive"]["over_3pct"],
        counts={k: v["eligible"] for k, v in study["counts"].items()},
        sources={
            q.name: digest(q) for q in (t.SPEC, t.INVENTORY, t.SUMMARY, t.TERMS, p.PICKS, REPORT)
        },
    )


def build():
    src = Path(__file__).with_suffix(".html").read_text()
    raw = json.dumps(payload(), separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    if "<" in raw or src.count("{{TEETH}}") != 1 or src.count("{{CREDIT}}") != 1:
        raise ValueError("Unexpected data")
    return src.replace("{{TEETH}}", raw).replace(
        "{{CREDIT}}", html.escape(resources.MOORE_NOTICE.read_text())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    page = build().encode()
    if args.verify:
        if args.out.read_bytes() != page:
            raise ValueError("Different surface comparison")
    else:
        with args.out.open("xb") as f:
            f.write(page)
    print(len(page), digest(args.out))


if __name__ == "__main__":
    main()
