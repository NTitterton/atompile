"""Build the complete offline tree of H16 split cuts and their spring forecasts."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from atompile import split_gears as m
from atompile.fetch import digest
from nanollm.workshop import split_archive as archive

if __package__:
    from . import gallery_lineages as earlier
else:
    import gallery_lineages as earlier

wheels = earlier.wheels
s, e = m.s, m.e
OUTPUT = Path("site/splits.js")
REPORT = Path("reports/gallery-splits.json")
PREFIX = b"window.nanoSplits = "
LIMIT = 3_600_000
SEARCH = "8e0fd46b5975ade2ae225203af2272d10a0da50d127f38f468160ce004ea15f8"
PREVIOUS = "9169b8f34a7b3244c897b08571503b8e39e6d2318a1b4f49c5f8647b3e92287c"
RULES = "ffe74ec0954bbde4fcd1ad1d5fc702d44f4aa6995e5d22e4df6a620791faeb2a"
PARENT = "a6bcf6a4ebae65da3215a517fa8eda4861823bcfa8847a8f5d733d6992413151"
GEOMETRY = "6ee467cce316c182b8df9fd0680883408dc2997d8e39f854a0bee838720d4a8e"


def context():
    """Redraw the proposal tree before visiting its atoms. No later grades are needed."""
    data, stock = earlier.parent()
    report = s.locked(SEARCH)
    book, base, roots = s.prepared(report["menus"])
    raw = s.read(s.RAW, report["archive"], s.LIMIT, True)
    old = e.read(e.RESULT, PREVIOUS, s.SIZE)
    cfg = s.read(s.CONFIG, RULES, 18000)
    checked = {
        **earlier.PINS,
        **cfg["sources"],
        str(e.RESULT): PREVIOUS,
        str(s.CONFIG): RULES,
        str(s.MENU): report["menus"],
        str(s.SEARCH): SEARCH,
        str(s.RAW): report["archive"],
        str(archive.GEOMETRY): GEOMETRY,
        str(Path("scripts/workshop/gallery_lineages.py")): PARENT,
    }
    wheels.checked(checked)
    if (
        base.original != stock.original
        or base.features != stock.features
        or book["protocol"] != s.PIN
        or report["trials"] != m.COUNT
        or report["unique"] != m.DISTINCT
    ):
        raise ValueError("Different stock or trial count")
    portable, _, _ = archive.reference.stock(dict(recipe=m.recipe.load()))
    library = m.factory(
        portable, m.prior.repairs.paths(stock.features), m.parents(old), m.edits(raw)
    )
    return data, stock, report, raw, roots, library, checked


def layout(data, stock, report, raw, roots, library):
    """Exact pose and bond order for every new wheel, including shared visits."""
    driver, body = earlier.engine.p.c.stock()
    arrays = wheels.unpack(data["stock"])
    rim = {i for group in data["rim"] for i in group}
    if (
        wheels.verify_driver(wheels.Mesh(driver, body.base)) != data["driver_sha256"]
        or wheels.rim_groups(body) != data["rim"]
    ):
        raise ValueError("Different input wheel or load sites")
    caps = {(x, y): p for x, y, p in data["caps"]}
    was = set(caps)
    positions = {}
    shapes = []
    stepped = 0

    def observe(ids, loss, row):
        key = row["carbon_sha256"]
        slots = (row["center_change_A"], row["caps"], row["k_A2"])
        if key != e.cut.edge.stamp(ids) or not rim.isdisjoint(ids):
            raise ValueError("Unexpected deleted carbons")
        if key in positions:
            old = positions[key]
            entry = shapes[old]
            if tuple(entry[2:5]) != slots or entry[5] != loss:
                raise ValueError("Inconsistent duplicate")
            entry[6] += 1
            return old
        variant = body.build(ids)
        expected = stock.counts if loss == -1 else s.formula(loss)[:3]
        if (
            earlier.engine.p.composition(variant.part) != expected
            or variant.checks["center_change_angstrom"] != slots[0]
            or len(variant.caps) != slots[1]
        ):
            raise ValueError("Changed formula, caps or center shift")
        frame = wheels.c.pose(wheels.Mesh(driver, variant.part))
        sha = wheels.fingerprint(*frame)
        for edge, point in zip(
            variant.caps.tolist(), frame[1][len(variant.retained) :], strict=True
        ):
            if caps.setdefault(tuple(edge), point.tolist()) != point.tolist():
                raise ValueError("Coordinate depends on a different edit")
        w = wheels.reconstruct(arrays, caps, ids, sha)
        if len(w[0]) != sum(expected[:2]) or len(w[2]) != sum(expected[1:]):
            raise ValueError("Unexpected atoms or bonds")
        num = positions[key] = len(shapes)
        shapes.append([key, sha, *slots, loss, 1])
        if num % 512 == 0:
            print("checked", num + 1, "geometries", flush=True)
        return num

    parents = {}
    for root, meta in roots.items():
        row = meta["root"]
        k = meta["calibration"]["parent"]["k_A2"]
        parents[root] = dict(
            index=observe(row["removed"], -1, dict(row, k_A2=k)),
            absent=row["removed"],
            angles=[meta["calibration"]["parent"]["angles_mdeg"][t] for t in e.TAGS],
        )
    branches = []
    for root, n in m.BRANCHES:
        name = s.key(root, n)
        chart = report["panels"][name]
        if chart["start"] != library.starts[root]["carbon_sha256"]:
            raise ValueError("Different parent")
        visited = {chart["start"]: 0}
        items = []
        offsets = []
        for level, block in enumerate(raw[name]):
            if level != block["round"]:
                raise ValueError("Out of order")
            offsets.append(len(items) + 1)
            for row in block["rows"]:
                key = row["carbon_sha256"]
                ids = library.removed(root, n, key)
                sig = observe(ids, n, row)
                margin = row["margin"]
                address = visited[row["parent"]]
                if key in visited or address >= offsets[-1]:
                    raise ValueError("Invalid path")
                items.append(
                    [
                        address,
                        sig,
                        row["remove"],
                        row["fill"],
                        margin["parent"],
                        margin["reference"],
                    ]
                )
                visited[key] = len(items)
                stepped += 1
        choices = {}
        for method, pick in chart["choices"].items():
            g, j = pick["address"]
            address = offsets[g] + j
            if visited[pick["carbon_sha256"]] != address:
                raise ValueError("Changed nomination")
            choices[method] = [address, report["tickets"][name][method]]
        if chart["trials"] != len(items):
            raise ValueError("Missing proposal")
        branches.append(dict(root=root, loss=n, starts=offsets, rows=items, nominations=choices))
    if (
        len(shapes) != m.DISTINCT + len(s.STARTS)
        or len(branches) != len(m.BRANCHES)
        or stepped != m.COUNT
        or sum(x[6] for x in shapes if x[5] >= 0) != m.COUNT
    ):
        raise ValueError("Different search inventory")
    extra = [[*k, caps[k]] for k in sorted(set(caps) - was)]
    ref = next(iter(roots.values()))["calibration"]["reference"]
    return dict(
        version="gallery-splits-1",
        driver=data["driver_sha256"],
        extra=extra,
        visits=stepped,
        distinct=m.DISTINCT,
        shapes=shapes,
        parents=parents,
        branches=branches,
        reference=dict(angles=[ref["angles_mdeg"][t] for t in e.TAGS], k=ref["k_A2"]),
        torque_pN_nm=e.cut.TORQUE,
        tags=list(e.TAGS),
        scale=e.cut.SCALE,
        formulas=[list(stock.counts) + [e.MASS], *[list(s.formula(n)) for n in s.OFFSETS]],
    )


def build():
    data, stock, report, raw, roots, lab, sources = context()
    board = layout(data, stock, report, raw, roots, lab)
    board["sources"] = sources
    payload = PREFIX + wheels.c.encode(board).strip() + b";\n"
    if len(payload) > LIMIT or b"<" in payload:
        raise ValueError("Unexpected gallery data")
    note = dict(
        version=1,
        program=digest(Path(__file__)),
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
        sources=sources,
        driver=board["driver"],
        roots=len(roots),
        branches=len(board["branches"]),
        visits=board["visits"],
        distinct=board["distinct"],
        nominees=len(report["jobs"]),
        extra_caps=len(board["extra"]),
        tickets=sum(len(x["nominations"]) for x in board["branches"]),
    )
    return payload, wheels.c.encode(note)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    payload, report = build()
    wheels.c.prior.movie.once(OUTPUT, payload, args.verify)
    wheels.c.prior.movie.once(REPORT, report, args.verify)
    print(digest(OUTPUT), digest(REPORT), len(payload), flush=True)


if __name__ == "__main__":
    main()
