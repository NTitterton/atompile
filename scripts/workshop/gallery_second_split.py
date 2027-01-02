"""Join exact carbon edits, player forecasts and measured results in the offline explorer."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from atompile import second_gears as m
from atompile import second_replay as repeat
from atompile.fetch import digest
from nanollm.workshop import second_archive as archive

if __package__:
    from . import gallery_split_results as parent
else:
    import gallery_split_results as parent

s, e = m.s, m.e
earlier = parent.gallery.earlier
wheels = earlier.wheels
OUTPUT = Path("site/second-records.js")
REPORT = Path("reports/gallery-second-split.json")
PREFIX = b"window.nanoSecond = "
LIMIT = 2_200_000


def layout(data, report, raw, root, library, vote):
    """Exact pose and bond order for every new wheel, including the starting wheel."""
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
            raise ValueError("Repeated wheel")
        variant = body.build(ids)
        expected = s.s.formula(1)[:3] if loss == -1 else s.formula(loss)[:3]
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

    anchor = root["root"]
    cal = root["calibration"]
    base = observe(anchor["removed"], -1, dict(anchor, k_A2=cal["k_A2"]))
    parents = {
        s.START: dict(
            index=base, absent=anchor["removed"], angles=[cal["angles_mdeg"][t] for t in e.TAGS]
        )
    }
    branches = []
    for source, n in m.BRANCHES:
        name = s.key(source, n)
        chart = report["panels"][name]
        visited = {anchor["carbon_sha256"]: 0}
        items = []
        offsets = []
        for level, block in enumerate(raw[name]):
            if block["round"] != level:
                raise ValueError("Out of order")
            offsets.append(len(items) + 1)
            for row in block["rows"]:
                key = row["carbon_sha256"]
                ids = library.removed(source, n, key)
                sig = observe(ids, n, row)
                address = visited[row["parent"]]
                if key in visited or address >= offsets[-1]:
                    raise ValueError("Invalid path")
                items.append([address, sig, row["remove"], row["fill"], row["margin"]])
                visited[key] = len(items)
                stepped += 1
        choices = {}
        for method, design in vote["tickets"][name].items():
            job = report["jobs"][design]
            generation, turn = job["visit"]
            i = offsets[generation] + turn
            if visited[job["carbon_sha256"]] != i:
                raise ValueError("Different nominee")
            choices[method] = [i, design]
        branches.append(
            dict(
                root=source,
                loss=n,
                starts=offsets,
                rows=items,
                nominations=choices,
                candidates=chart["finalists"],
            )
        )
    if len(shapes) != stepped + 1 or stepped != report["unique"] or stepped != report["trials"]:
        raise ValueError("Changed search size")
    extra = [[*k, caps[k]] for k in sorted(set(caps) - was)]
    return dict(
        version="second-gallery-1",
        driver=data["driver_sha256"],
        extra=extra,
        visits=stepped,
        shapes=shapes,
        parents=parents,
        branches=branches,
        torque_pN_nm=e.cut.TORQUE,
        tags=list(e.TAGS),
        scale=e.cut.SCALE,
        losses=list(s.LOSSES),
        formulas=[list(s.s.formula(1)), *[list(s.formula(n)) for n in s.LOSSES]],
    )


def forecasts(board, vote):
    f = vote["forecasts"]
    result = {}
    for g in board["branches"]:
        orders = vote["orders"][s.key(g["root"], g["loss"])]
        if orders["spring"] != g["candidates"]:
            raise ValueError("Different shortlist")
        for i, name in enumerate(g["candidates"]):
            j = f["names"].index(name)
            positions = [
                k
                for k, t in enumerate(g["rows"], 1)
                if "second-" + board["shapes"][t[1]][0][:12] == name
            ]
            if len(positions) != 1 or name in result:
                raise ValueError("Not a unique drawing")
            result[name] = dict(
                rank=i + 1,
                loss=g["loss"],
                visit=positions[0],
                orders={a: orders[a].index(name) + 1 for a in m.contest.MODELS},
                probabilities={a: f["probabilities"][a][j] for a in m.contest.MODELS},
            )
    if len(result) != vote["cases"] or set(result) != set(f["names"]):
        raise ValueError("Changed ballot")
    return result


def measured(board, d):
    run = d["drive"]
    panel = repeat.motion.panel(repeat.nominees(d), d["forces"], s.START)
    selected = panel["selected"]
    if run["panel"] != panel or run["reference_result"] != d["earlier"]["results"][s.START]:
        raise ValueError("Changed drive entrant")
    output = {}
    for name in (s.START, *d["forces"]["jobs"]):
        static = d["parents" if name == s.START else "forces"]
        drawing = static["drawings"][name]
        levels = dict(middle=parent.directions(static["results"][name], 1070, drawing["mass_mDa"]))
        output[name] = dict(carbon_sha256=drawing["carbon_sha256"], levels=levels, motion=None)
    for name, path, report in (
        (s.START, repeat.motion.prior.RAW, d["earlier"]),
        (selected, repeat.motion.RAW, run),
    ):
        if path.is_symlink() or digest(path) != report["archive"]:
            raise ValueError("Different motion archive")
        with gzip.open(path) as f:
            content = f.read(12_000_001)
            if len(content) > 12_000_000:
                raise ValueError("Unexpected motion archive size")
            traces = json.loads(content)[name]
        state = report["results"][name]
        info = parent.timing(state["motion"])
        info["intervals"] = parent.interval_table(name, traces, info, state["mass_mDa"])
        info["mean_eV"] = state["motion"]["mean_eV"]
        output[name]["motion"] = info
    return dict(
        wheels=output, selected=selected, search=run["search"], cases=forecasts(board, d["votes"])
    )


def build(search, votes, forces, motion, geometry):
    d, h, _ = archive.plans()
    if (h["search"], h["votes"], h["forces"], h["drive"]) != (search, votes, forces, motion):
        raise ValueError("Different reports")
    src = archive.sources()
    check = {
        **earlier.PINS,
        **{str(src[v + ".json"]): h[k] for k, v in m.PLANS.items()},
        str(s.RAW): d["search"]["archive"],
        str(repeat.motion.RAW): d["drive"]["archive"],
        str(repeat.motion.prior.RAW): d["earlier"]["archive"],
        str(archive.GEOMETRY): geometry,
    }
    for p in (
        "site/carbon.js",
        "site/split.js",
        "site/second-design.js",
        "scripts/workshop/gallery_split_results.py",
        "src/atompile/second_gears.py",
        "src/atompile/second_replay.py",
    ):
        check[p] = digest(Path(p))
    wheels.checked(check)
    geo = json.loads(archive.GEOMETRY.read_bytes())
    if (
        geo["search"] != search
        or geo["unique"] != d["search"]["unique"]
        or geo["reader"] != digest(Path(m.__file__))
    ):
        raise ValueError("Wrong geometry proof")
    data, stock = earlier.parent()
    raw = e.read(s.RAW, d["search"]["archive"], s.LIMIT, True)
    template, _, _ = archive.reference.stock(d)
    lab = m.factory(
        template, m.prior.repairs.paths(stock.features), m.parents(d["parents"]), m.edits(raw)
    )
    refreshed = repeat.search(d, h, lab, raw)
    root = dict(root=d["parents"]["drawings"][s.START], calibration=repeat.calibration(d))
    board = layout(data, refreshed, raw, root, lab, d["votes"])
    grades = measured(board, d)
    board["sources"] = check
    grades["sources"] = {str(v): digest(v) for v in (s.RESULT, repeat.motion.OUT, s.CHOICES)}
    payload = PREFIX + wheels.c.encode(dict(board=board, grades=grades)).strip() + b";\n"
    if len(payload) > LIMIT or b"<" in payload:
        raise ValueError("Unexpected gallery bytes")
    note = dict(
        version=1,
        program=digest(Path(__file__)),
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
        sources=check,
        visits=board["visits"],
        caps=len(board["extra"]),
        tickets=18,
        cases=len(grades["cases"]),
        signed=8 * len(grades["wheels"]),
        selected=grades["selected"],
        starts=64,
    )
    return payload, wheels.c.encode(note)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for phrase in ("search", "votes", "forces", "motion", "geometry"):
        p.add_argument("--" + phrase, required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    raw, note = build(a.search, a.votes, a.forces, a.motion, a.geometry)
    wheels.c.prior.movie.once(OUTPUT, raw, a.verify)
    wheels.c.prior.movie.once(REPORT, note, a.verify)
    print(digest(OUTPUT), digest(REPORT), len(raw), flush=True)


if __name__ == "__main__":
    main()
