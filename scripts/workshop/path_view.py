"""Compare the ten load-path designs using every atomic coordinate and bond."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from atompile import resources
from atompile.fetch import digest

if __package__:
    from . import path_trials as trials
else:
    import path_trials as trials

s, op = trials.s, trials.op
PIN = "f6304b5c2d283a233d3ac35655468ac83e7b323609bc9c981c79570e8e27f912"
FILE = Path("examples/assembly/paths.html")
SUMMARY = Path("reports/path-openings.json")


def analyze(lattice, deleted):
    """Measure connected regions before recapping. Ignore hydrogens in the centroids."""
    ids = np.asarray(deleted)
    n = len(lattice.z)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or ids.min() < 0
        or ids.max() >= n
        or np.any(ids[1:] <= ids[:-1])
        or not lattice.allowed[ids].all()
    ):
        raise ValueError("Need ordered editable carbon sites")
    active = coo_matrix((np.ones(len(lattice.u)), (lattice.u, lattice.v)), shape=(n, n)).tocsr()[
        ids
    ][:, ids]
    k, region = connected_components(active, directed=False)
    xyz = lattice.xyz
    z = xyz[:, 2]
    dz = z[lattice.child] - z[lattice.parent]
    faces = [
        set(lattice.parent[(dz * sign > 0) & (z[lattice.parent] * sign > 0)]) for sign in (-1, 1)
    ]
    parts = []
    for i in range(k):
        sites = ids[region == i]
        center = xyz[sites].mean(0)
        if np.linalg.norm(center[:2]) < 1e-6:
            raise ValueError("Centroid lies on the axis")
        angle = float(np.rad2deg(np.arctan2(center[1], center[0])) % 360)
        parts.append(
            dict(
                sites=sites.tolist(),
                centroid_A=center.tolist(),
                angle_deg=angle,
                radius_A=float(np.linalg.norm(center[:2])),
                faces=[bool(set(sites) & surface) for surface in faces],
            )
        )
    parts.sort(key=lambda r: r["angle_deg"])
    angles = [r["angle_deg"] for r in parts]
    gaps = np.diff(angles + [angles[0] + 360])
    if (
        not np.isclose(gaps.sum(), 360, atol=1e-9, rtol=0)
        or sorted(j for part in parts for j in part["sites"]) != ids.tolist()
    ):
        raise ValueError("Lost a carbon or a gap")
    return dict(regions=parts, gaps_deg=gaps.tolist(), spanning=sum(all(p["faces"]) for p in parts))


def packed(x, kind):
    a = np.asarray(x)
    if not np.isfinite(a).all() or (
        kind[0] != "f" and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() > np.iinfo(kind).max)
    ):
        raise ValueError("Unrepresentable site or edge")
    b = a.astype("<" + kind)
    if not np.array_equal(a, b):
        raise ValueError("Lost coordinate precision")
    return base64.b64encode(b.tobytes()).decode("ascii")


def record(lattice, v):
    """Instead of a second point cloud keep only missing sites and added H caps."""
    base = lattice.base
    part = v.part
    retained = v.retained
    if not np.array_equal(np.setdiff1d(np.arange(len(lattice.z)), v.removed), retained):
        raise ValueError("Inconsistent site mask")
    origin = np.full(len(lattice.z), -1, dtype=int)
    origin[retained] = np.arange(len(retained))
    cap_ids = origin[v.caps[:, 0]]
    caps = part.atoms.xyz[len(retained) :]
    bonds = origin[base.bonds]
    rebuilt = np.vstack(
        (
            bonds[(bonds >= 0).all(1)],
            np.column_stack((cap_ids, len(retained) + np.arange(len(caps)))),
        )
    )
    if (
        len(caps) != len(cap_ids)
        or (cap_ids < 0).any()
        or not np.array_equal(np.r_[lattice.z[retained], np.ones(len(caps))], part.atoms.numbers)
        or not np.array_equal(np.vstack((lattice.xyz[retained], caps)), part.atoms.xyz)
        or not np.array_equal(rebuilt, part.bonds)
    ):
        raise ValueError("Reconstruction changed site identities")
    return dict(
        missing=packed(v.removed, "u2"),
        caps=packed(caps, "f8"),
        neighbors=packed(cap_ids, "u2"),
        atoms=len(part.atoms),
        bonds=len(part.bonds),
    )


def views(plan, with_scores):
    trials.api.verify(plan)
    parent = op.locked(s.OLD)
    scores = None
    if with_scores:
        scores = trials.summary(plan, PIN, parent, op.archive(s.RAW, None, False))
        if op.encode(scores) != s.RESULT.read_bytes():
            raise ValueError("Unexpected load or release outcomes")
    driver, lattice = s.c.stock()
    base = lattice.base
    if s.c.mass(driver.atoms) + s.c.mass(base.atoms) != trials.api.REFERENCE:
        raise ValueError("Unexpected starting gear mass")
    geometry = dict(
        xyz=packed(lattice.xyz, "f8"),
        element=packed(lattice.z, "u1"),
        links=packed(base.bonds, "u2"),
    )
    items = {}
    groups = {}
    for saving in trials.api.TARGETS:
        for arm in trials.api.METHODS:
            key = arm + str(saving)
            tag = plan["slots"][arm][str(saving)]["tag"]
            row = plan["nominees"][tag]
            drawing = lattice.build(row["removed"])
            if (
                s.c.stamp(row["removed"]) != tag
                or s.c.mass(driver.atoms) + s.c.mass(drawing.part.atoms) != row["mass_mDa"]
                or drawing.removed[lattice.z[drawing.removed] == 6].tolist() != row["removed"]
            ):
                raise ValueError("Unexpected carbon inventory or mass")
            stats = analyze(lattice, row["removed"])
            groups[key] = dict(tag=tag, **stats)
            verdict = scores["methods"][arm]["nominees"][str(saving)] if with_scores else None
            items[key] = dict(
                tag=tag,
                seed=row["seed"],
                id=row["id"],
                mass=row["mass_mDa"],
                stiffness=row["k_A2"],
                shifted=plan["rotated_A2"][tag],
                result=verdict,
                **record(lattice, drawing),
                **stats,
            )
    return dict(
        version="load-path-shapes-1", plan=PIN, analyzer=digest(Path(__file__)), drawings=groups
    ), dict(plan=PIN, source=digest(s.RESULT) if with_scores else None, base=geometry, items=items)


def build(payload):
    t = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    if "<" in data or t.count("{{DATA}}") != 1 or t.count("{{NOTICE}}") != 1:
        raise ValueError("Unexpected page contents")
    return t.replace("{{DATA}}", data).replace(
        "{{NOTICE}}", html.escape(resources.MOORE_NOTICE.read_text())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FILE)
    parser.add_argument("--scores", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.out.is_symlink() or SUMMARY.is_symlink() or args.out.resolve() == SUMMARY.resolve():
        parser.error("Use distinct ordinary files")
    plan = trials.design.locked(PIN)
    summary, payload = views(plan, args.scores)
    if args.verify or SUMMARY.exists():
        if json.loads(SUMMARY.read_text()) != summary:
            raise ValueError("Different openings")
    else:
        with SUMMARY.open("x") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write("\n")
    page = build(payload)
    if args.verify:
        if args.out.read_text() != page:
            raise ValueError("Different drawings")
    else:
        with args.out.open("x") as f:
            f.write(page)
    print(len(payload["items"]), digest(args.out), digest(SUMMARY))


if __name__ == "__main__":
    main()
