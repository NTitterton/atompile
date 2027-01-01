"""Build the offline comparison from pinned placement results and local-frame rotors."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np

from atompile import shaft_trials as m
from atompile.fetch import digest

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
view = importlib.import_module("examples.assembly.placements")

FILE = Path("site/fixtures.js")
REVIEW = Path("reports/gallery-mounts.json")
PREFIX = b"window.nanoFixtures = "
LIMIT = 5_000_000
PIN = "ae0df81acdfdbf331b2f38bbdae7c53dd8479af8dd4500d9a53385a7ca3a1197"


def encode(doc):
    return json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def binary(a, dt):
    return base64.b64encode(np.asarray(a, dtype=dt).tobytes()).decode()


def pack(table):
    """Center each shape on its own axis. Store it just once."""
    parts = []
    for row in table.to_pylist():
        parts.append(
            dict(
                key=row["gear"],
                pin=row["sha256"],
                z=binary(row["atomic_numbers"], "u1"),
                xyz=binary(row["positions_angstrom"], "<f8"),
                bonds=binary(row["bond_index"], "<u2"),
            )
        )
    return parts


def geometry():
    from nanollm.workshop import shaft_archive
    from scripts.workshop import common_drive

    env = common_drive.prepare(False)
    return pack(shaft_archive.rotors(env, view.read(view.PLAN, view.RULE)))


def check_parts(parts, cfg):
    specs = {"S8": cfg["driver"], **cfg["followers"]}
    n = links = 0
    if [p["key"] for p in parts] != ["S8", *view.LABELS]:
        raise ValueError("Different gear order")
    for p in parts:
        if set(p) != {"z", "xyz", "bonds", "key", "pin"}:
            raise ValueError("Wrong geometry fields")

        def array(k, dt, p=p):
            return np.frombuffer(base64.b64decode(p[k], validate=True), dtype=dt)

        row = dict(
            atomic_numbers=array("z", "u1"),
            positions_angstrom=array("xyz", "<f8").reshape(-1, 3),
            bond_index=array("bonds", "<u2").reshape(-1, 2),
            sha256=p["pin"],
        )
        gear = m.body(row, specs[p["key"]])
        n += len(gear.x)
        links += len(gear.bonds)
    if n != 48397:
        raise ValueError("Wrong total number of atoms")
    return links


def result(row, mark):
    v = dict(
        passed=not mark["faults"],
        status=mark["status"],
        faults=mark["faults"],
        credit=mark["work_eV"],
    )
    if not row or "startup" not in row:
        return v
    rec = row["startup"]["result"]
    return dict(
        **v,
        ps=rec["elapsed_ps"],
        peak=rec["peak_reaction_nn"],
        turns=rec["follower_turns"],
        speed=rec["throughput"],
        late=rec["late_throughput"],
        phase=rec["peak_phase_teeth"],
        clearance=rec["min_r_over_sigma"],
        work=rec["load_work_ev"],
        trace=row["startup"]["trace"],
    )


def measurements(doc, records, cfg):
    positions, trials = view.check(doc, records, cfg)
    drawings = []
    for name, label in view.LABELS.items():
        groups = [[] for _ in positions]
        for item in records:
            gear, i, j, _ = item["key"]
            if gear != name:
                continue
            a, _, clock = m.readings.motion.indices(j)
            record = item["release"]
            m.seat(record)
            phase = record["angle"]
            driver = a * np.pi / 4
            other = None if phase is None else np.pi + np.pi / 8 * (clock + 0.5 + phase)
            if len(groups[i]) * 2 != j:
                raise ValueError("Different tooth order")
            runs = [result(item["rows"][d], trials[name][i][j, d]) for d in view.DIRECTIONS]
            groups[i].append(dict(position=j, driver=driver, output=other, starts=runs))
        drawings.append(
            dict(
                key=name,
                label=label,
                mass=doc["drawings"][name]["mass_mDa"],
                selected=doc["selection"][name],
                groups=groups,
            )
        )
    return positions, drawings


def bundle(parts):
    if PIN != view.PIN:
        raise ValueError("Use the published calibration choices")
    doc = view.read(view.SCORES, PIN)
    rec = view.read(view.SCORES.with_suffix(".json.gz"), doc["archive"])
    cfg = view.read(view.PLAN, view.RULE)
    bonds = check_parts(parts, cfg)
    grid, wheels = measurements(doc, rec, cfg)
    body = dict(
        version="gallery-mounts-1",
        source=PIN,
        archive=doc["archive"],
        rigs=grid,
        original=grid.index((81.5, -5.75)),
        drawings=wheels,
        parts=parts,
    )
    data = PREFIX + encode(body) + b";\n"
    if len(data) > LIMIT or b"<" in data:
        raise ValueError("Unexpected fixture file")
    proof = dict(
        source=PIN,
        plan=view.RULE,
        archive=doc["archive"],
        builder=digest(Path(__file__)),
        scorer=digest(Path(view.__file__)),
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        atoms=48397,
        bonds=bonds,
        settings=len(grid),
        starts=doc["attempts"],
        choices=doc["selection"],
    )
    return data, proof


def read_parts():
    if FILE.is_symlink() or FILE.stat().st_size > LIMIT:
        raise ValueError("Expected a regular gallery asset")
    b = FILE.read_bytes()
    if not b.startswith(PREFIX) or not b.endswith(b";\n"):
        raise ValueError("Different asset prefix")
    return json.loads(b[len(PREFIX) : -2])["parts"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "verify"))
    args = p.parse_args()
    data, proof = bundle(geometry() if args.mode == "record" else read_parts())
    out = {FILE: data, REVIEW: encode(proof) + b"\n"}
    if any(k.is_symlink() or (args.mode == "record" and k.exists()) for k in out):
        raise ValueError("Use fresh output files")
    for f, body in out.items():
        if args.mode == "record":
            with f.open("xb") as dest:
                dest.write(body)
        if body != f.read_bytes():
            raise ValueError("Changed gallery data")
    print(proof)


if __name__ == "__main__":
    main()
