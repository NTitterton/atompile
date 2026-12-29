"""A compact physical drawing for each state of the five-chain repair."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile import resources
from atompile.fetch import digest

if __package__:
    from . import five_chains as study
else:
    import five_chains as study

fc, c = study.fc, study.n.c
PLAN = "e34800c0d16cab024756bb52f6f1958a49d6e9dd7411c6027094708ee051ae99"
FILE = Path("examples/assembly/chains.html")
SCALE = 500
TAGS = list(fc.masks())


def index(drawing):
    """Use stock indices for original sites and directed cut edges for caps."""
    keys = [(int(i), -1) for i in drawing.retained] + [
        tuple(map(int, edge)) for edge in drawing.caps
    ]
    atoms = drawing.part.atoms
    if len(keys) != len(set(keys)) or len(keys) != len(atoms):
        raise ValueError("Unstable site key")
    bonds = {tuple(sorted((keys[a], keys[b]))) for a, b in drawing.part.bonds}
    points = {
        key: (int(z), *map(float, x))
        for key, z, x in zip(keys, atoms.numbers, atoms.xyz, strict=True)
    }
    if len(bonds) != len(drawing.part.bonds) or any(points[k][0] != 1 for k in keys if k[1] >= 0):
        raise ValueError("Wrong bonds or caps")
    return points, bonds


def union(lattice, chains, parent, repair):
    """A positive tag inserts a site, a negative tag removes a cap."""
    first, a = index(parent)
    last, b = index(repair)
    sites = {**first, **last}
    for k in first.keys() & last.keys():
        if first[k] != last[k]:
            raise ValueError("A shared atom moved")
    group = {s: i + 1 for i, chain in enumerate(chains) for s in chain}
    origin = dict(zip(lattice.child, lattice.parent, strict=True))
    keys = sorted(sites)

    def change(key):
        i, j = key
        if key not in first:
            # New cap, restored carbon or an original hydrogen on it.
            return group[i if j >= 0 or sites[key][0] == 6 else origin[i]]
        if key not in last:
            if j < 0:
                raise ValueError("Expected a disappearing cap")
            return -group[j]
        return 0

    tags = np.array([change(k) for k in keys], dtype=int)
    nums = np.array([sites[k][0] for k in keys], dtype=int)
    xyz = np.array([sites[k][1:] for k in keys])
    ids = {k: i for i, k in enumerate(keys)}
    bonds = np.array(sorted((ids[p], ids[q]) for p, q in a | b), dtype=int)
    groups = []
    for i, chain in enumerate(chains, 1):
        ix = np.flatnonzero((tags == i) & (nums == 6))
        if [keys[j][0] for j in ix] != chain or not np.all(nums[tags == -i] == 1):
            raise ValueError("Changed chain")
        counts = [int(((tags == i) & (nums == 1)).sum()), int((tags == -i).sum())]
        if counts != [len(chain) + 2, len(chain)]:
            raise ValueError("Wrong cap balance")
        groups.append(dict(sites=chain, indices=ix.tolist(), hydrogens=counts))
    return keys, tags, nums, xyz, bonds, groups


def select(data, bits):
    keys, tags, z, xyz, edges, _ = data
    mask = np.array([True] + [bool(bits & (1 << i)) for i in range(len(fc.ORDER))])
    keep = mask[abs(tags)] == (tags >= 0)
    active = edges[keep[edges].all(1)]
    degree = np.bincount(active.ravel(), minlength=len(keep))
    if not np.array_equal(degree, np.where(keep, np.where(z == 6, 4, 1), 0)):
        raise ValueError("Open valence")
    points = {keys[j]: (int(z[j]), *map(float, xyz[j])) for j in np.flatnonzero(keep)}
    return points, {(keys[a], keys[b]) for a, b in active}, c.Atoms(z[keep], xyz[keep])


def encode(values, kind):
    a = np.asarray(values)
    v = a.astype(kind)
    if not np.all(a == v):
        raise ValueError("Outside drawing bounds")
    return base64.b64encode(v.tobytes()).decode("ascii")


def observations(plan, preview):
    if preview:
        return {
            k: v
            for k, v in study.r.read(study.n.LOADS)["judgments"].items()
            if k in plan["finalists"]
        }
    paths = study.FILES
    args = SimpleNamespace(
        phase="grade", choices=PLAN, loads=digest(paths["measure"]), audit=digest(paths["audit"])
    )
    grade = study.run(args)
    if grade != study.r.read(paths["grade"]):
        raise ValueError("Changed chain grades")
    return study.r.read(paths["measure"])["judgments"]


def payload(preview=False):
    plan = study.s.read(study.FILES["plan"], PLAN)
    if plan != study.plan():
        raise ValueError("Different five-chain plan")
    driver, lattice = c.stock()
    mass = c.mass(driver.atoms)
    loads = observations(plan, preview)

    def drawing(bits):
        uid = plan["masks"][TAGS[bits]]
        return lattice.build(np.asarray(plan["finalists"][uid]["body"]["body_carbons"]))

    data = union(lattice, list(plan["chains"].values()), drawing(0), drawing(31))
    keys, tags, z, x, edges, groups = data
    rows = []
    for i, tag in enumerate(TAGS):
        points, bonds, atoms = select(data, i)
        pair = mass + c.mass(atoms)
        shift = float(np.linalg.norm((c.carve.centered(atoms)[1] - lattice.center)[:2]))
        row = dict(
            tag=tag,
            pair_mDa=pair,
            carbons=int((atoms.numbers == 6).sum()),
            hydrogens=int((atoms.numbers == 1).sum()),
            shift_A=round(shift, 8),
        )
        rows.append(row)
        if tag in plan["excluded"]:
            if shift <= c.MAX_DRIFT or plan["excluded"][tag] != "imbalance":
                raise ValueError("Unexpected exclusion")
            row.update(status="excluded")
            continue
        uid = plan["masks"][tag]
        entry = plan["finalists"][uid]
        if (
            (points, bonds) != index(drawing(i))
            or shift > c.MAX_DRIFT
            or abs(shift - entry["center_change_A"]) > 1e-10
            or pair != entry["body"]["pair_mDa"]
        ):
            raise ValueError("Reconstruction differs from the nominee")
        row.update(uid=uid, status="pending")
        if uid in loads:
            obs = loads[uid]
            row.update(status=obs["status"])
            if obs["status"] != "unresolved":
                row.update(
                    angles=obs["loaded_mdeg"],
                    returns=obs["return_mdeg"],
                    sites=obs["return_site_A"],
                )
    return dict(
        version="chains-1",
        scale=SCALE,
        driver_mDa=mass,
        reference_mDa=mass + c.mass(lattice.base.atoms),
        limit_A=c.MAX_DRIFT,
        groups=groups,
        rows=rows,
        xyz=encode(np.rint(x * SCALE), "<i2"),
        tags=encode(tags, "i1"),
        numbers=encode(z, "u1"),
        bonds=encode(edges, "<u2"),
    )


def build(data):
    tpl = Path(__file__).with_suffix(".html").read_text()
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False)
    if "<" in raw or tpl.count("{{DATA}}") != 1 or tpl.count("{{NOTICE}}") != 1:
        raise ValueError("Unexpected page")
    return tpl.replace("{{DATA}}", raw).replace(
        "{{NOTICE}}", html.escape(resources.MOORE_NOTICE.read_text())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=FILE)
    p.add_argument("--selection-only", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.selection_only and args.out.resolve() == FILE.resolve():
        p.error("Use a separate file for the unscored preview")
    page = build(payload(args.selection_only))
    if args.verify:
        if args.out.read_text() != page:
            raise ValueError("Different page")
    else:
        with args.out.open("x") as out:
            out.write(page)
    print(args.out, digest(args.out))


if __name__ == "__main__":
    main()
