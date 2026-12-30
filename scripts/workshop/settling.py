"""Trace two pushes at the same sector pair and compare the same atoms at each release."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np

from atompile import free_states, resources
from atompile import gear_recovery as api
from atompile.fetch import digest

if __package__:
    from . import return_view as enc
else:
    import return_view as enc

PAGE = Path("examples/assembly/settling.html")
PINS = {
    "service-loads": "3dbf5a7fbbdee93cea0ba767eb64ab6ae5b222ab664fd4c574808a44400f9272",
    "prepared-gears": "60093fed52321e8b4a31addb858522d83af7bb47333b700df08bf27c2d0df4e8",
}
GEAR = "4835ab90a956524039d39da00cb2226fb5c9ca9854c978b8dacf7be32af8d621"
PROBE = "04-"
PAIR = (6200, 6155)
MESSAGE = "Expected two consecutive negative pulses on the same atom indices"


def direct(root):
    """Read original simulation arrays before the public table export."""
    from nanollm.workshop import recovery_archive as g

    docs = {r["name"]: json.loads(r["content"]) for r in g.documents(partial=True)}
    name = docs["preparation"]["bodies"]["primary"]
    _, body = g.f.c.stock()
    built = body.build(docs["paths"]["nominees"][name]["removed"]).part
    stock = {name: g.g.rotor(name, built, docs["before"]["bodies"][name]["mass_mDa"])}
    for key, raw in (
        ("untreated", g.baseline(docs)),
        ("prepared", g.raw_data("prepared-gears", g.p.report("prepared-gears"))),
    ):
        wanted = {level: {name: rows[name]} for level, rows in raw.items()}
        selections = [t for t in g.trials(key, wanted, stock) if t["level"] == "high"]
        (trial,) = selections
        items = g.arrays(root, g.g.table(selections, g.g.TRIALS), stock)
        yield {v.name: v for v in g.st.checked({**trial, "study": "service"}, stock[name], items)}


def archived(db):
    stock = api.st.inventory(db)
    for key in ("untreated", "prepared"):
        (row,) = (v for v in api.trials(db, key) if v["level"] == "high" and v["gear"] == GEAR)
        yield {v.name: v for v in api.points(db, row, stock=stock)}


def grades():
    results = []
    for name, pin in PINS.items():
        path = Path("reports") / (name + ".json")
        if digest(path) != pin:
            raise ValueError("Different pulse summary")
        doc = json.loads(path.read_bytes())
        if name == "service-loads":
            result = doc["bodies"][GEAR]
        else:
            result = doc["results"]["primary"]
            if result["name"] != GEAR or doc["prior"] != PINS["service-loads"]:
                raise ValueError(MESSAGE)
        results.append(result["levels"]["high"]["directions"][PROBE])
    return results


def local_sites(edges, z):
    """Select two hydrogen sites, their attached carbons and the carbons' other neighbors."""
    neighbors = [set() for _ in z]
    for i, j in edges:
        neighbors[i].add(j)
        neighbors[j].add(i)
    sites = set()
    for i in PAIR:
        (parent,) = neighbors[i]
        if z[i] != 1 or z[parent] != 6:
            raise ValueError("Different cap")
        sites.update(neighbors[parent])
        sites.add(parent)
    return sorted(sites)


def coordinates(point):
    return point.data[:, :3]


def gap(x):
    i, j = PAIR
    return float(np.linalg.norm(x[i] - x[j]))


def record(point, sites):
    x = coordinates(point)
    return dict(key=point.record["state_sha256"], gap=gap(x), xyz=x[sites].tolist())


def motion(first, last, z, sector):
    diff = coordinates(last) - coordinates(first)
    d = np.linalg.norm(diff, axis=1)
    beyond = d > 0.01
    i = int(d.argmax())
    j = int(np.where(z == 6, d, -1).argmax())
    squares = np.bincount(sector, weights=d * d, minlength=8)
    total = float(np.sum(d * d))
    # The displayed mask always comes from full precision, even for sub-pixel motion.
    classes = np.searchsorted([0.01, 0.05, 0.1], d, side="left")
    return dict(
        motion=enc.motion(diff),
        classes=enc.pack(classes, "u1"),
        peak=i,
        maximum=float(d[i]),
        carbon=j,
        carbon_max=float(d[j]),
        outside=int(beyond.sum()),
        carbons=int(np.sum(beyond & (z == 6))),
        sectors=np.bincount(sector[beyond], minlength=8).tolist(),
        energy=last.record["energy_eV"] - first.record["energy_eV"],
        axial=float(np.sum(diff[:, 2] ** 2) / total) if total else None,
        squared=(squares / total).tolist() if total else None,
    )


def pulse(points, origin, sites, z, sector, expected, cumulative):
    zero, on, off = (points[k] for k in ("zero", PROBE, PROBE + ".off"))
    if (
        zero.record["nominal_pN_nm"] != 0
        or on.record["nominal_pN_nm"] != -1265
        or off.record["nominal_pN_nm"] != 0
        or on.shares != [500000000, 0, 0, 0] * 2
        or any(p.gear != origin.gear for p in (zero, on, off))
    ):
        raise ValueError(MESSAGE)
    frames = {}
    for key, point in (("load", on), ("release", off)):
        view = dict(**record(point, sites), step=motion(zero, point, z, sector))
        if cumulative:
            view["absolute"] = motion(origin, point, z, sector)
        frames[key] = view
    back = frames["release"]["step"]
    angle = float(-np.degrees(on.record["shift"]) * 1000)
    passed = bool(20 <= angle <= 40 and back["maximum"] <= 0.01 and abs(back["energy"]) <= 1e-5)
    if (
        abs(angle - expected["along_mdeg"]) > 1e-10
        or abs(back["maximum"] - expected["back"]["max_A"]) > 1e-12
        or abs(back["energy"] - expected["back"]["change_eV"]) > 1e-12
        or passed is not expected["passed"]
    ):
        raise ValueError("Different release or load")
    return dict(
        zero=record(zero, sites),
        angle=angle,
        passed=passed,
        actual=expected["actual_pN_nm"],
        **frames,
    )


def read(dataset):
    first, second = dataset
    original = first["zero"]
    released = first[PROBE + ".off"]
    prepared = second["zero"]
    rotor = original.gear
    if (
        rotor["gear"] != GEAR
        or released.record["state_sha256"] != prepared.record["state_sha256"]
        or not np.array_equal(released.data, prepared.data)
        or released.record["energy_eV"] != prepared.record["energy_eV"]
    ):
        raise ValueError(MESSAGE)
    z, x = api.st.atoms.numbers_and_positions(rotor)
    sector = np.floor(np.arctan2(x[:, 1], x[:, 0]) / (np.pi / 4)).astype(int) % 8
    flags = (z == 6).astype(int) + 2 * sector
    for k in (0, 4):
        _, f = free_states.field(z, x, k)
        flags += 16 * f.any(1).astype(int)
    bonds = rotor["bond_index"]
    sites = local_sites(bonds, z)
    cycles = [
        pulse(p, original, sites, z, sector, t, i == 1)
        for i, (p, t) in enumerate(zip((first, second), grades(), strict=True))
    ]
    ids = np.argsort(-np.linalg.norm(coordinates(released) - coordinates(original), axis=1))[:2]
    if tuple(ids) != PAIR:
        raise ValueError("Changed peak sites")
    return dict(
        gear=GEAR,
        reports=PINS,
        mass=rotor["pair_mDa"],
        n=len(z),
        edges=len(bonds),
        base=enc.integers(coordinates(original), 500),
        flags=enc.pack(flags, "u1"),
        bonds=enc.pack(bonds, "<u2"),
        sites=sites,
        pair=list(PAIR),
        cycles=cycles,
    )


def build(doc):
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if template.count("{{DATA}}") != 1 or template.count("{{NOTICE}}") != 1 or "<" in payload:
        raise ValueError("Unsafe rendering input")
    return (
        template.replace("{{DATA}}", payload)
        .replace("{{NOTICE}}", html.escape(resources.MOORE_NOTICE.read_text()))
        .encode()
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument(
        "--states", type=Path, help="Parent directory of service-loads and prepared-gears"
    )
    source.add_argument("--tables", type=Path, default=api.DIRECTORY)
    cli.add_argument("--manifest", help="Optional trusted Gear Recovery digest")
    cli.add_argument("--out", type=Path, default=PAGE)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.states and args.manifest:
        cli.error("--manifest applies only to --tables")
    points = (
        direct(args.states)
        if args.states
        else archived(api.evidence(args.tables, sha256=args.manifest))
    )
    page = build(read(points))
    out = args.out
    if out.is_symlink():
        raise ValueError("Expected regular file")
    if args.verify:
        if out.read_bytes() != page:
            raise ValueError("Different atom or drawing")
    else:
        with out.open("xb") as f:
            f.write(page)
    print(digest(out), out.stat().st_size)


if __name__ == "__main__":
    main()
