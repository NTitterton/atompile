"""Inspect motion at individual sites in the direct and released states of one gear."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np

from atompile import free_states, resources
from atompile import rim_responses as api
from atompile.fetch import digest

DATA = "4484e7d4b6ca0cf3ebbe507b624c02497935391a7d28d6b75c487048b0aa32b7"
TRIAL = "fixed.240317.0420.D"
PAGE = Path("examples/assembly/return.html")
PRIOR = Path("reports/rim-recovery.json")
SEAL = "385cce23b67f8c46f2766e919f9a2e0e0ad57d0d9d2de857abc383e3fef2b268"
STEPS = tuple(f"{j}.{k}" for j in (0, 4) for k in (500, -500, 1000, -1000))


def integers(x, unit):
    v = np.rint(x * unit)
    if not np.isfinite(x).all() or np.max(abs(v)) > 32767:
        raise ValueError("Coordinate overflow")
    return pack(v, "<i2")


def pack(x, dtype):
    a = np.asarray(x)
    b = a.astype(dtype)
    if not np.array_equal(a, b):
        raise ValueError("Integer overflow")
    return base64.b64encode(b.tobytes()).decode("ascii")


def motion(x):
    """Signed differences in units of 0.0001 Å, encoded with zigzag and LEB128."""
    if not np.isfinite(x).all() or np.max(abs(x)) > 3.2767:
        raise ValueError("Delta overflow")
    rounded = np.rint(x * 10000).astype(int).ravel()
    if not rounded.any():
        return None
    payload = bytearray()
    for n in rounded.tolist():
        u = 2 * n if n >= 0 else -2 * n - 1
        while u >= 128:
            payload.append((u & 127) | 128)
            u >>= 7
        payload.append(u)
    return base64.b64encode(payload).decode("ascii")


def zones(distance):
    """Pack the bins determined from the unrounded site displacements, low nibble first."""
    bins = np.searchsorted([0.01, 0.1, 0.4, 1.0], distance, side="left")
    if len(bins) % 2:
        bins = np.append(bins, 0)
    return pack(bins[::2] + 16 * bins[1::2], "u1")


def state(reference, point, sector):
    x = reference.data[:, :3]
    z = reference.rotor["atomic_numbers"]
    initial = reference.rotor["positions_angstrom"]
    _, field = free_states.field(z, initial, sector)
    pushed = field.any(1)
    dif = point.data[:, :3] - x
    distance = np.linalg.norm(dif, axis=1)
    j = int(distance.argmax())
    c = int(np.where(z == 6, distance, -1).argmax())
    theta = np.arctan2(initial[:, 1], initial[:, 0])
    groups = np.floor(theta / (np.pi / 4)).astype(int) % 8
    weights = np.bincount(groups, weights=distance**2, minlength=8)
    total = float(np.sum(distance**2))
    return dict(
        key=point.record["state_sha256"],
        motion=motion(dif),
        bins=zones(distance),
        energy=point.record["energy_eV"] - reference.record["energy_eV"],
        maximum=float(distance[j]),
        peak=j,
        carbon=c,
        carbon_max=float(distance[c]),
        beyond=int((distance > 0.1).sum()),
        affected=int(pushed.sum()),
        pushed_max=float(distance[pushed].max()),
        share=(weights / total).tolist() if total else None,
        axial=float(np.sum(dif[:, 2] ** 2) / total) if total else None,
    )


def read(db):
    if digest(PRIOR) != SEAL or db.sha256 != DATA:
        raise ValueError("Different response or report")
    trial = next(t for t in api.trials(db, "direct") if t["id"] == TRIAL)
    rows = {item[1].record["step"]: item for item in api.releases(db, trial)}
    if set(rows) != set(STEPS):
        raise ValueError("Wrong torque list")
    ref = rows[STEPS[0]][0]
    z = ref.rotor["atomic_numbers"]
    x = ref.rotor["positions_angstrom"]
    bonds = ref.rotor["bond_index"]
    sector = np.floor(np.arctan2(x[:, 1], x[:, 0]) / (np.pi / 4)).astype(int) % 8
    flags = (z == 6).astype(int) + 2 * sector
    for j in (0, 4):
        _, f = free_states.field(z, x, j)
        flags += 16 * f.any(1).astype(int)
    frames = {}
    prior = json.loads(PRIOR.read_bytes())["outcomes"]["direct"]["results"][TRIAL]
    for tag in STEPS:
        a, p, b = rows[tag]
        j, load = map(int, tag.split("."))
        if (
            a.record != ref.record
            or p.record["torque_pN_nm"] != load
            or p.record["sector"] != j
            or b.record["torque_pN_nm"] != 0
        ):
            raise ValueError("Unmatched load")
        released = state(a, b, j)
        passed = released["maximum"] <= 0.01 and abs(released["energy"]) <= 1e-5
        if (
            passed != prior[tag]["passes"][1]
            or abs(released["maximum"] - prior[tag]["max_A"]) > 1e-12
            or abs(released["energy"] - prior[tag]["change_eV"]) > 1e-12
        ):
            raise ValueError("Changed relaxation comparison")
        frames[tag] = dict(held=state(a, p, j), released=released, returned=passed)
    return dict(
        study=DATA,
        report=SEAL,
        id=TRIAL,
        reference=ref.record["state_sha256"],
        n=len(z),
        edges=len(bonds),
        base=integers(ref.data[:, :3], 500),
        flags=pack(flags, "u1"),
        bonds=pack(bonds, "<u2"),
        frames=frames,
    )


def build(doc):
    template = Path(__file__).with_suffix(".html").read_text()
    text = json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False)
    if template.count("{{DATA}}") != 1 or template.count("{{NOTICE}}") != 1 or "<" in text:
        raise ValueError("Unsafe payload")
    return (
        template.replace("{{DATA}}", text)
        .replace("{{NOTICE}}", html.escape(resources.MOORE_NOTICE.read_text()))
        .encode()
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tables", type=Path, default=api.DIRECTORY)
    cli.add_argument("--out", type=Path, default=PAGE)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    payload = read(api.evidence(args.tables, sha256=DATA))
    out = args.out
    if out.is_symlink():
        raise ValueError("Expected regular file")
    if args.verify:
        if out.read_bytes() != build(payload):
            raise ValueError("Different gear or rendering")
    else:
        with out.open("xb") as stream:
            stream.write(build(payload))
    print(digest(out), out.stat().st_size)


if __name__ == "__main__":
    main()
