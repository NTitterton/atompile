"""Make a portable catalog of S8/H16 geometries and measured outcomes."""

from __future__ import annotations

import base64
import html
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from atompile import machine_catalog as catalog
from atompile import resources
from atompile.fetch import digest
from nanollm.workshop import five_loads as f

FILE = Path("examples/assembly/limits.html")
AXIAL = -5.75
REGISTER = 5
TICKS = 500  # maximum coordinate error 0.001 angstrom


def drawings(lineup):
    for name, rig in f.fleet().items():
        yield ("five-loads", name, "fixed"), rig
    if lineup == "all":
        from nanollm.workshop import compact_drive, small_rim

        small, _ = small_rim.fleet()
        for name, mounts in small.items():
            for mount, rig in mounts.items():
                yield ("small-rim", name, mount), rig
        _, chosen = compact_drive.setup()
        for (name, mount), rig in chosen.items():
            yield ("compact-drive", name, mount), rig


def positions(rig):
    """Return local positions in the nominal register, before launch phase adjustment."""
    mesh, mount = rig.assembly()
    if mount.clock != REGISTER or mount.axial != AXIAL or mount.tracks != 1:
        raise ValueError("Different rig")
    return mesh.place(mesh.poses(0, REGISTER, 0, 0))


def ticks(atoms):
    xyz = np.rint(atoms.xyz * TICKS)
    if (
        not np.isfinite(xyz).all()
        or np.max(np.abs(xyz)) > 32767
        or not np.isin(atoms.numbers, [1, 6]).all()
    ):
        raise ValueError("Unsupported display coordinates")
    return np.column_stack((atoms.numbers, xyz)).astype("<i2")


def raw(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def pack(gears):
    """Store one mask per follower over shared coordinates. Preserve atom multiplicities."""
    sizes = [len(x) for x in gears.values()]
    xyz, unique = np.unique(np.concatenate(list(gears.values())), axis=0, return_inverse=True)
    by_part = np.split(unique.reshape(-1), np.cumsum(sizes)[:-1])
    masks = {}
    for (key, part), offsets in zip(gears.items(), by_part, strict=True):
        marks = np.zeros(len(xyz), dtype=np.uint8)
        marks[offsets] = 1
        if marks.sum() != len(part) or not np.array_equal(xyz[offsets], part):
            raise ValueError("Overlapping display sites")
        masks[key] = raw(np.packbits(marks, bitorder="little"))
    return dict(points=raw(xyz.astype("<i2")), masks=masks)


def artwork(data, lineup):
    assigned = {}
    for row in data["rows"]:
        for source, name in row["sources"].items():
            assigned[(source, name, row["mount"])] = row
    driver = None
    gears = {}
    for key, rig in drawings(lineup):
        row = assigned.pop(key)
        spec = f.describe(rig)
        sha = row["follower"]
        if (
            spec["mass_mDa"] != row["mass_mDa"]
            or spec["follower"] != sha
            or spec["driver"] != catalog.S8
            or spec["driver_atoms"] + spec["follower_atoms"] != row["atoms"]
            or spec["envelope_A"] != row["envelope_A"]
            or rig.vector[2] != row["span_A"]
        ):
            raise ValueError("Study and geometry disagree")
        a, b = positions(rig)
        if driver is None:
            driver = raw(ticks(a))
        if sha not in gears:
            gears[sha] = ticks(b)
    if assigned or len(gears) != data["inventory"]["shapes"]:
        raise ValueError("Unmatched geometry")
    return dict(ticks=TICKS, axial=AXIAL, register=REGISTER, driver=driver, **pack(gears))


def page(data, geometry):
    template = Path(__file__).with_suffix(".html").read_text()
    source = json.dumps(dict(**data, art=geometry), separators=(",", ":"), allow_nan=False)
    if "<" in source or template.count("{{DATA}}") != 1 or template.count("{{NOTICE}}") != 1:
        raise ValueError("Unexpected template or data")
    return template.replace("{{DATA}}", source).replace(
        "{{NOTICE}}", html.escape(resources.MOORE_NOTICE.read_text())
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--lineup", choices=catalog.LINEUPS, default=catalog.LINEUPS[-1])
    p.add_argument("--out", type=Path, default=FILE)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.out.is_symlink():
        p.error("Choose an ordinary file")
    data = catalog.catalog(lineup=args.lineup)
    output = page(data, artwork(data, args.lineup))
    if args.verify:
        if args.out.read_bytes() != output.encode():
            raise ValueError("Different gallery")
    else:
        with args.out.open("xb") as stream:
            stream.write(output.encode())
    print(data["inventory"], args.out.stat().st_size, digest(args.out))


if __name__ == "__main__":
    main()
