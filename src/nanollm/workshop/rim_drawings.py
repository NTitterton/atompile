"""Author the portable representations of the size and mixed-tooth families."""

from __future__ import annotations

import math

import numpy as np
import pyarrow as pa

from atompile import gear_rims as api
from atompile.fetch import digest

from . import body_archive as base
from . import small_rim as d
from . import tooth_scan as scan
from .body_archive import FLOAT, INT, LONG, SITES, TEXT, VECTOR, encoded

m, p, t = scan.m, scan.p, scan.t
SMALL = "dff55d11eb916eb7e419fe14ceeec2d44ea99e083eaf40dfd6994d3cd05f1eb3"
EDITS = pa.schema(dict(mask=INT, index=INT, removed_carbons=SITES))
MOUNT = pa.struct(dict(name=TEXT, span_A=FLOAT, envelope_A=pa.list_(FLOAT, 3)))
LAYOUT = pa.schema(
    dict(
        id=TEXT,
        study=TEXT,
        masks=pa.list_(INT, 16),
        core=TEXT,
        interior=SITES,
        pair_mDa=LONG,
        moment_Da_A2=FLOAT,
        diameter_A=FLOAT,
        sites=INT,
        follower=TEXT,
        mounts=pa.list_(MOUNT),
        roles=pa.list_(TEXT),
        motions=pa.bool_(),
        details_json=TEXT,
    )
)
PART = pa.schema(
    dict(
        id=TEXT,
        follower=TEXT,
        atomic_numbers=pa.list_(INT),
        positions_angstrom=VECTOR,
        bond_index=pa.list_(pa.list_(INT, 2)),
        origin_sites=pa.list_(pa.list_(INT, 3)),
    )
)
COSTS = pa.schema(dict(index=INT, teeth=pa.list_(INT), plus=pa.list_(LONG), minus=pa.list_(LONG)))


def specification():
    if (
        d.digest(d.PLAN) != SMALL
        or t.settings()["body"] != api.BODY
        or tuple(d.settings()["bodies"]) != api.BODIES
    ):
        raise ValueError("Changed starting sets")
    small = d.read(d.PLAN)
    mixed = p.restore(scan.PICK)
    if tuple(d.settings()["minimum_masks"]) != api.REDUCED or m.MASKS != api.MASKS:
        raise ValueError("Different mask families")
    return small, mixed


def layout(name, tag, details, program, body, ids, mounts, roles, move):
    return dict(
        id=name,
        study=tag,
        masks=program,
        core=body,
        interior=ids,
        pair_mDa=details["mass_mDa"],
        moment_Da_A2=details["moment_Da_A2"],
        diameter_A=details["diameters_A"][1],
        sites=details["follower_atoms"],
        follower=details["follower"],
        mounts=[
            dict(name=k, span_A=spec["span_A"], envelope_A=spec["envelope_A"])
            for k, spec in mounts.items()
        ],
        roles=roles,
        motions=move,
        details_json=encoded(details),
    )


def layouts():
    small, mixed = specification()
    result = {}
    group = []
    for uid, details in small["drawings"].items():
        group.append(
            layout(
                uid,
                "size",
                details,
                [details["mask"]] * 16,
                details["name"],
                details["deleted_intact_ids"],
                details["mounts"],
                [],
                True,
            )
        )
    result["size"] = pa.Table.from_pylist(group, schema=LAYOUT)
    group = []
    interior = small["drawings"]["963." + api.BODY]["deleted_intact_ids"]
    for name, info in mixed["drawings"].items():
        if not info["eligible"]:
            raise ValueError("An unresolved geometry would require a separate row")
        v = info["drawing"]
        program = v.get("program", [963] * 16)
        mounts = {"fixed": dict(span_A=t.settings()["span_A"], envelope_A=v["envelope_A"])}
        labels = [
            k for tag in ("motion", "stationary_only") for k, n in mixed[tag].items() if n == name
        ]
        moves = name in mixed["motion"].values()
        group.append(layout(name, "mixed", v, program, api.BODY, interior, mounts, labels, moves))
    result["mixed"] = pa.Table.from_pylist(group, schema=LAYOUT)
    return result


def contact_table():
    if digest(t.SUMMARY) != "9b45119b519bde5d5bafa5d504ec525f0c99d7f1466c44b1a554177a90dad151":
        raise ValueError("Different local costs")
    rows = t.restore()
    data = pa.Table.from_pylist(
        [
            dict(index=r["index"], teeth=r["teeth"], plus=r["ticks"][0], minus=r["ticks"][1])
            for r in rows
        ],
        schema=COSTS,
    )
    if api.local_costs(data.to_pylist()) != [t.factor(row) for row in rows]:
        raise ValueError("Lossy signed torque table")
    return data


def stock():
    origins = base.rotors().slice(0, 3)
    rotor = api.geo.original(origins.to_pylist()[1])
    table = pa.Table.from_pylist(list(api.paths(rotor, api.carve.neighbors(rotor))), schema=EDITS)
    return origins, table


def verify_sources(initial, drawing):
    """Original labels and cap directions must explain every finished position."""
    part = drawing.mesh.follower
    a, b, c = drawing.source.T
    old = a >= 0
    z = initial.atoms.numbers
    x = initial.atoms.xyz
    if (
        len(a) != len(part.atoms)
        or (a[~old] != -1).any()
        or (a[old] >= len(z)).any()
        or (b[old] != -1).any()
        or (c[old] != -1).any()
        or np.any(b[~old] < 0)
        or np.any(c[~old] < 0)
        or np.any(b[~old] >= len(z))
        or np.any(c[~old] >= len(z))
        or len(set(map(tuple, drawing.source))) != len(a)
        or not np.array_equal(part.atoms.numbers[old], z[a[old]])
        or not np.array_equal(part.atoms.xyz[old], x[a[old]])
        or not np.all(part.atoms.numbers[~old] == 1)
        or not np.all(z[b[~old]] == 6)
        or not np.all(z[c[~old]] == 6)
    ):
        raise ValueError("Inconsistent intact-site identity")
    bonds = initial.bonds
    edges = set(zip(*bonds.T, strict=True)) | set(zip(*bonds[:, ::-1].T, strict=True))
    remaining = set(a[old])
    if any(
        i not in remaining or j in remaining or (i, j) not in edges
        for i, j in zip(b[~old], c[~old], strict=True)
    ):
        raise ValueError("Cap does not correspond to an original cut edge")
    direction = x[c[~old]] - x[b[~old]]
    caps = x[b[~old]] + api.carve.LENGTH * direction / np.linalg.norm(direction, axis=1)[:, None]
    if not np.allclose(caps, part.atoms.xyz[~old], atol=2e-11, rtol=0):
        raise ValueError("Different cap placement")
    pair_ids = np.where(old, a, b)
    if any((i, j) not in edges and i != j for i, j in pair_ids[part.bonds]):
        raise ValueError("New carbon bond outside the lattice")


def parts(library):
    seen = set()
    for k, row in library.layouts.items():
        item = library.drawing(k)
        if d.f.signature(item.mesh.follower) != row["follower"]:
            raise ValueError("Physical geometry changed")
        verify_sources(library.original, item)
        if row["follower"] in seen:
            if k != api.REFERENCE:
                raise ValueError("Unexpected repeated geometry")
            continue
        seen.add(row["follower"])
        prop = item.mesh.follower
        yield dict(
            id=k,
            follower=row["follower"],
            atomic_numbers=prop.atoms.numbers.tolist(),
            positions_angstrom=prop.atoms.xyz.tolist(),
            bond_index=prop.bonds.tolist(),
            origin_sites=item.source.tolist(),
        )
    if len(seen) != 60:
        raise ValueError("Unexpected distinct drawing count")


def rebuild(library, costs):
    """Check all five optima from the compressed tables, including mass and inertia."""
    models = api.local_costs(costs.to_pylist())
    picked = d.read(p.PICKS)
    response = {}
    for period in api.search.PERIODS:
        first = next(api.search.ordered(models, period))
        confirm = next(api.search.ordered(models, period, True))
        name = "".join(map(str, api.search.digits(first[2])))
        winner = picked["best"][str(period)]
        expected = math.sqrt(winner["squared_ticks"] / 512) / 1000
        if (
            first != confirm
            or name != winner["name"]
            or first[:2] != (0, winner["squared_ticks"])
            or library.pattern(name).pair_mDa != m.MASS
            or api.rms(models, name) != expected
        ):
            raise ValueError("Lost the constrained optimum")
        response[str(period)] = dict(pattern=name, rms_pN_nm=expected)
    return response


def geometry():
    a, b = stock()
    groups = layouts()
    costs = contact_table()
    lab = api.Rims(
        a.to_pylist(), b.to_pylist(), [q for v in groups.values() for q in v.to_pylist()]
    )
    rebuild(lab, costs)
    yield "rotors", "geometry", a
    yield "edits", "geometry", b
    for key, table in groups.items():
        yield "layouts", key, table
    yield "costs", "mixed", costs
    yield "parts", "geometry", pa.Table.from_pylist(list(parts(lab)), schema=PART)
