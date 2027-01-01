"""Pack the two ungraded panels and interchangeable carbon pairs, including exact cap sites.

Only the public drawings and stock parts are used. No outcomes or predictions.
A fresh build needs the original Rotor data used in the workshop.
"""

from __future__ import annotations

import argparse
import base64
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from atompile import brake_design as b
from atompile import cut_prompt as p
from atompile import tooth_motion
from atompile import tooth_recipe as t
from atompile.fetch import digest

PINS = {
    "reports/brake-drawings.json": "61abe7ecb644efef9c8f6e20e9394f69a83baaeb1a47bfbc1ad191f671ee479d",
    "configs/five-brake-design.json": "88e38c32909588462cb477232395b84e634227105076731ef29aa8575a393a27",
    "reports/tooth-recipe.json": "459ea1f4ce91238e63c66e24e1d3de9f46efc355d7fee7361b5bb1740169f395",
    "site/renderer.js": "71a5d5d2a455e49aef30cab9699eb93d3c51d5949a20d1913710259553e88450",
    "src/atompile/cut_prompt.py": "24d1ca902389d0a30df2a344332b10807fefa1ff393c510de4f43efce4566e05",
    "src/atompile/tooth_recipe.py": "e5a918bf41cf6d9118b5295f8c65db0f9a95a88ad7b077ea8f930fe863168064",
    "src/atompile/tooth_motion.py": "81696ec712a61eb201ffeffbad591c3d3c74f1eba27915556f2a3a85783fbd44",
    "src/atompile/brake_design.py": "c451446024d4fd4c6acb532fc01e72f29cb040e6cd8c8f3b83d85c2ed2998976",
    "src/nanollm/gears/parts.py": "507aa4a64a356f23eebd72da16e82fa21d5b14b0a34bc418b24836518e107750",
    "third_party/Diamond_Machine_Parts.LICENSE": "43ff979cc21be8d41bd92072ef0e5b81b44432f9cd932869659436d6e643c5af",
}
OUTPUT = Path("site/blanks.js")
REPORT = Path("reports/gallery-two-cuts.json")
NOTICE = "third_party/Diamond_Machine_Parts.LICENSE"
PREFIX = b"window.nanoBlanks = "
MAX = 980000
SPLITS = ("test", "repeat")
STAGES = ((11338, 320), (9362, 386))


def check():
    for path, expected in PINS.items():
        f = Path(path)
        if f.is_symlink() or not f.is_file() or digest(f) != expected:
            raise ValueError("Changed stock source " + path)


def questions(source):
    if (
        source["version"] != "brake-drawings-1"
        or source["protocol"] != b.PIN
        or set(source["drafts"]) != set(p.SIZES)
    ):
        raise ValueError("Different panel")
    out = {}
    pairs = list(combinations(range(16), 2))
    seen = set()
    for split in SPLITS:
        drafts = source["drafts"][split]
        n = p.SIZES[split]
        if (
            len(drafts) != n
            or len(set(drafts)) != n
            or sorted(map(p.holes, drafts)) != sorted(pairs * (n // 120))
        ):
            raise ValueError("Different set of blanks")
        words = {w for draft in drafts for w in b.choices(draft)}
        if len(words) != b.DRAWINGS[split] or seen.intersection(words):
            raise ValueError("Wrong number of answer wheels")
        seen.update(words)
        out[split] = [dict(id=p.ident(split, i), drawing=w) for i, w in enumerate(drafts)]
    return out


def tips(band):
    rows = []
    seen = set()
    for row in band:
        choices = [set(map(int, v)) for v in row]
        all_sites = set.union(*choices)
        pairs = [sorted(all_sites - v) for v in choices]
        if (
            len(all_sites) != 26
            or any(len(pair) != 2 for pair in pairs)
            or len(set.union(*map(set, pairs))) != 8
            or len(set.intersection(*choices)) != 18
            or seen & all_sites
        ):
            raise ValueError("Expected four disjoint retained pairs")
        seen.update(all_sites)
        rows.append(pairs)
    if len(rows) != 16:
        raise ValueError("Incomplete ring")
    return rows


def orientation(j):
    tooth, mount, clock = tooth_motion.indices(j)
    # Full turn count. The second half of the panel returns the small gear
    # to the starting register while the large gear has turned by 180 degrees.
    alpha = j * (2 * np.pi / 8)
    beta = np.pi + (0.5 + 5 - j) * (2 * np.pi / 16)
    if tooth != j % 8 or clock != (mount - tooth) % 16 or clock != (5 - j) % 16:
        raise ValueError("Bad launch register")
    return dict(
        opening=j,
        driver=tooth,
        clock=clock,
        rotation=[[float(np.cos(a)), float(np.sin(a))] for a in (alpha, beta)],
    )


def pack(part):
    def encode(x, dtype):
        a = np.ascontiguousarray(x, dtype=dtype)
        if not np.array_equal(a, x):
            raise ValueError("Loss in packed coordinates")
        return base64.b64encode(a.tobytes()).decode("ascii")

    return dict(
        z=encode(part.numbers, "u1"),
        xyz=encode(part.xyz, "<f8"),
        bonds=encode(part.bonds, "<u2"),
        sha256=part.signature(),
    )


def unpack(raw):
    def arr(name, dtype):
        return np.frombuffer(base64.b64decode(raw[name], validate=True), dtype)

    part = t.Structure(
        arr("z", "u1"), arr("xyz", "<f8").reshape(-1, 3), arr("bonds", "<u2").reshape(-1, 2)
    )
    if part.signature() != raw["sha256"]:
        raise ValueError("Different packed stock")
    return part


def stages(lab, word):
    """Record cap positions by the original directed carbon bond, for both passes."""
    origin = np.arange(len(lab.stock.numbers))
    parent = lab.stock
    choose = lab.band[np.arange(16), t.digits(word)].ravel()
    for level, carbon in enumerate((choose, lab.core)):
        cut = np.flatnonzero(np.isin(origin, carbon))
        child, remap = t.remove(parent, cut)
        count, insert = STAGES[level]
        if (
            len(cut) != len(carbon)
            or len(child.numbers) != count
            or np.sum(remap >= 0) != count - insert
            or (remap[origin < 0] < 0).any()
        ):
            raise ValueError("Unexpected cross-stage edit")
        u, v = parent.bonds.T
        frontier = (remap[u] < 0) ^ (remap[v] < 0)
        left, right = u[frontier], v[frontier]
        pairs = np.stack(
            (np.where(remap[left] < 0, right, left), np.where(remap[left] < 0, left, right)), axis=1
        )
        pairs = pairs[np.lexsort(pairs[:, ::-1].T)]
        if (
            len(pairs) != insert
            or (origin[pairs] < 0).any()
            or not np.array_equal(remap[pairs[:, 0]], child.bonds[-insert:, 0])
        ):
            raise ValueError("Wrong cap order")
        yield [
            (int(a), int(b), *xyz.tolist())
            for (a, b), xyz in zip(origin[pairs], child.xyz[-insert:], strict=True)
        ]
        origin = np.concatenate((origin[remap >= 0], np.full(insert, -1)))
        parent = child


def caps(lab):
    lookup = {}
    for code in "0123":
        for edges in stages(lab, code * 16):
            for a, v, *point in edges:
                if lookup.setdefault((a, v), point) != point:
                    raise ValueError("Different cap at same bond")
    return [[a, v, *pt] for (a, v), pt in sorted(lookup.items())]


def recover(stock, ring, core, lookup, word):
    """Check the browser's fixed stock order with the precise caps it receives."""
    origin = np.arange(len(stock.numbers))
    parent = stock
    for level, sites in enumerate((ring[np.arange(16), t.digits(word)].ravel(), core)):
        z, xyz, e = parent.numbers, parent.xyz, parent.bonds
        keep = ~np.isin(origin, sites)
        if (~keep).sum() != len(sites) or (z[~keep] != 6).any():
            raise ValueError("Invalid cuts")
        for u, v in (e.T, e.T[::-1]):
            hyd = z[u] == 1
            keep[u[hyd]] = keep[v[hyd]]
        opened = e[keep[e].sum(axis=1) == 1].copy()
        flip = ~keep[opened[:, 0]]
        opened[flip] = opened[flip, ::-1]
        opened = opened[np.lexsort(opened[:, ::-1].T)]
        pos = np.array([lookup[tuple(ids)] for ids in origin[opened]])
        remap = np.cumsum(keep) - 1
        n = keep.sum()
        total, extra = STAGES[level]
        if n + len(pos) != total or len(pos) != extra or not np.isfinite(pos).all():
            raise ValueError("Changed hydrogen cap")
        tail = np.stack([remap[opened[:, 0]], n + np.arange(extra)], axis=1)
        parent = t.Structure(
            np.r_[z[keep], np.ones(extra, dtype=z.dtype)],
            np.vstack((xyz[keep], pos)),
            np.vstack((remap[e[keep[e].all(axis=1)]], tail)),
        )
        origin = np.r_[origin[keep], np.full(extra, -1)]
    return parent


def verify_parts(data, lab):
    s = unpack(data["stock"])
    driver = unpack(data["driver"])
    lookup = {(a, b): v for a, b, *v in data["caps"]}
    ring, core = np.array(data["ring"]), np.array(data["core"])
    if (
        s.signature() != t.H16
        or driver.signature() != t.S8
        or len(lookup) != len(data["caps"])
        or not np.array_equal(ring, lab.band)
        or not np.array_equal(core, lab.core)
        or data["tips"] != tips(ring)
    ):
        raise ValueError("Bad base geometry or cut table")
    targets = dict(lab.references)
    for panel in data["panels"].values():
        for example in (panel[0], panel[-1]):
            for name in b.choices(example["drawing"]):
                targets.setdefault(name, lab.follower(name).signature())
    for name, sha in targets.items():
        part = recover(s, ring, core, lookup, name)
        if part.signature() != sha or part.mass_mDa + driver.mass_mDa != t.MASS:
            raise ValueError("Mismatched atoms, bonds or caps at " + name)
    return len(targets)


def build():
    from nanollm.workshop import inspection_archive as ia

    check()
    lab, *_ = ia.stock()
    refs = lab.verify()
    qs = questions(b.read(b.PLAN, PINS[str(b.PLAN)]))
    data = dict(
        version=1,
        panels=qs,
        recipe=t.PIN,
        source=PINS[str(b.PLAN)],
        pair_mDa=t.MASS,
        ring=lab.band.tolist(),
        core=lab.core.tolist(),
        stock=pack(lab.stock),
        driver=pack(lab.driver),
        caps=caps(lab),
        tips=tips(lab.band),
        stages=STAGES,
        positions=[orientation(i) for i in range(16)],
        cad_notice=Path(NOTICE).read_text(),
    )
    out = b.encode(data)
    raw = PREFIX + out + b";\n"
    if b"<" in raw or len(raw) > MAX:
        raise ValueError("Unexpected size or syntax")
    checks = verify_parts(json.loads(out), lab)
    from hashlib import sha256

    receipt = dict(
        version=1,
        program=digest(Path(__file__)),
        sources=PINS,
        bytes=len(raw),
        sha256=sha256(raw).hexdigest(),
        transferred=len(qs["repeat"]),
        random=len(qs["test"]),
        controls=refs,
        checks=checks,
        caps=len(data["caps"]),
        alternatives=16,
        openings=len(data["positions"]),
        atoms=len(lab.driver.xyz) + STAGES[-1][0],
    )
    return raw, b.encode(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    raw, report = build()
    for path, body in ((OUTPUT, raw), (REPORT, report)):
        if args.verify:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != body:
                raise ValueError("Changed " + path.name)
        else:
            with path.open("xb") as f:
                f.write(body)
    print(OUTPUT, len(raw), "bytes", json.loads(report)["checks"], "verified wheels")


if __name__ == "__main__":
    main()
