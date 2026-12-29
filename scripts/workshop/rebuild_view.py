"""Make a network-free inspection of every screen, retained machine and measured grade."""

from __future__ import annotations

import argparse
import base64
import json
import math
import struct
from pathlib import Path

import numpy as np

from atompile import guide, shim_game, shim_results
from atompile import rebuild_game as game
from atompile import rebuild_geometry as geometry
from atompile import rebuild_results as results
from atompile.fetch import digest
from atompile.snapshot import Snapshot

TEMPLATE = Path(__file__).with_suffix(".html")
PAGE = Path("examples/assembly/rebuild.html")
REPORT = Path("reports/rebuild.json")
SEAL = Path("reports/rebuild-final.json")
RECORD = struct.Struct("<BhHH")
XYZ = 400
PHASE = 80000
ABSENT = -32768


def encode(b):
    return base64.b64encode(b).decode("ascii")


def points(variant):
    """Fixed-point local coordinates in units of 1/400 Å. 0 denotes an added H."""
    p = variant.part
    z = p.atoms.numbers
    n = len(variant.retained)
    xyz = np.rint(p.atoms.xyz * XYZ)
    if (
        not np.isfinite(xyz).all()
        or np.max(np.abs(xyz)) > 32767
        or not np.isin(z, (1, 6)).all()
        or np.any(z[n:] != 1)
        or len(z) != n + len(variant.caps)
    ):
        raise ValueError("Out of range for the offline drawing")
    out = np.empty(len(z), dtype=[("z", "u1"), ("xyz", "<i2", 3)])
    out["z"][:n] = z[:n]
    out["z"][n:] = 0
    out["xyz"] = xyz
    return dict(
        points=encode(out.tobytes()),
        removed=len(variant.removed),
        caps=len(variant.caps),
        rows=list(variant.recipe),
    )


def pack(v, faults):
    failure = v["failures"]
    if (
        not isinstance(failure, list)
        or not all(isinstance(k, str) and k for k in failure)
        or type(v["admissible"]) is not bool
        or bool(failure) == v["admissible"]
    ):
        raise ValueError("Missing failure reasons or invalid verdict")
    if failure not in faults:
        faults.append(failure)
    code = faults.index(failure)
    if not faults or faults[0] != [] or code > 255:
        raise ValueError("Unrecognized failure pattern")
    if v["status"] == "unseated" and (v["initial_phase_teeth"] is not None or not code):
        raise ValueError("Invalid unseated launch")
    phase = ABSENT if v["status"] == "unseated" else round(geometry.seated(v) * PHASE)
    brake = supply = 0
    if not code:
        delivered = v["load_work_ev"]
        positive, delta = v["positive_work_ev"], v["delta_energy_ev"]
        if (
            not all(
                type(t) in (float, int) and math.isfinite(t) for t in (delivered, positive, delta)
            )
            or positive < 0
        ):
            raise ValueError("Nonphysical work record")
        energy = positive + max(0.0, -delta)
        if (
            not math.isfinite(delivered + energy)
            or not 0 <= delivered <= 655.35
            or not 0 < energy <= 655.35
        ):
            raise ValueError("Invalid work on a passing launch")
        brake = round(delivered * 100)
        supply = round(energy * 100)
    return RECORD.pack(code, phase, brake, supply)


def ledger(drawings, groups, readings):
    trials = list(readings)
    summary = geometry.verify_starts(drawings, (q for seq in groups.values() for q in seq), trials)
    faults = [[]]
    saved = {}
    for v in trials:
        key = (v["id"], v["candidate"], v["drive"], v["case"])
        saved[key] = pack(v, faults)
    encoded = bytearray()
    offsets = {k: [] for k in results.STAGES}
    for stage in results.STAGES:
        for row in groups[stage]:
            offsets[stage].append(len(encoded) // RECORD.size)
            distinct = {}
            for j in sorted(set(row["candidate"])):
                distinct[j] = b"".join(
                    saved.pop((row["id"], j, d, c))
                    for d in shim_game.STARTS
                    for c in shim_game.CASES
                )
            for j, slot in enumerate(row["candidate"]):
                chunk = distinct[slot]
                if [int(v == 0) for v in chunk[:: RECORD.size]] != row["passed"][j]:
                    raise ValueError("Pass in the wrong position")
                encoded.extend(chunk)
    if saved or len(encoded) != summary["games"] * 56 * RECORD.size:
        raise ValueError("Different number of archived outcomes")
    return dict(
        outcomes=encode(encoded), offsets=offsets, reasons=faults, physical=summary["measurements"]
    )


def choices(row, players, i):
    request = game.request(row["installation"], "start")
    # Full-precision numbers are kept for the downloader. Only the drawing is quantized.
    keys = ("s8_mask", "span", "axial", "clock")
    menu = [[b[k] for k in keys] for b in row["machines"]]
    predictions = {}
    for variant in results.MODES:
        codes = []
        for policy, seed in results.KEYS:
            label = variant, results.key(policy, seed)
            k = int(players.proposed[label][i])
            if policy != "tester":
                kept = int(players.installed[label][i])
                if kept != int(game.retained(row)[k]):
                    raise ValueError("Wrong retained machine")
            codes.append(str(k))
        predictions[variant] = "".join(codes)
    controls = [int(players.proposed["observed", k][i]) for k in game.METHODS]
    if any(b["h16_mask"] != 963 for b in row["machines"]):
        raise ValueError("Changed follower")
    return dict(
        x=request["normalized"], s=request["installation"], m=menu, c=controls, **predictions
    )


def summary(panel):
    paired = panel["differences"]["league-supervised"]["score"]
    return dict(
        n=panel["sites"],
        retries=panel["retries"],
        starts=panel["policy_starts"],
        paired=paired,
        policies={k: [v["score"], v["fraction_all"]] for k, v in panel["policies"].items()},
    )


def payload(folder, sha256):
    db = Snapshot(folder, sha256=sha256)
    groups, players = results.read(db)
    commit = digest(SEAL)
    reference = json.loads(REPORT.read_bytes())
    verified = results.report(groups, players)
    if reference["retention"] != commit or any(reference[k] != v for k, v in verified.items()):
        raise ValueError("Mismatch between game tables and reports")
    drawings = geometry.Drawings.from_tables(db)
    data = ledger(drawings, groups, shim_results.rows(db, "measurements", "test"))
    return dict(
        **data,
        rotors={
            f"{side}-{mask}": points(v)
            for (side, mask), v in drawings.parts_by_mask.items()
            if (side, mask) != ("H16", 0)
        },
        sites=[choices(row, players, i) for i, row in enumerate(groups["screen"])],
        summary={k: summary(v) for k, v in verified["panels"].items()},
        manifest=sha256,
        commit=commit,
        xyz=XYZ,
        phase=PHASE,
        absent=ABSENT,
        stride=RECORD.size,
        seeds=results.SEEDS,
        keys=results.KEYS,
        controls=game.METHODS,
        initial=next((i for i, v in enumerate(players.eligible) if v), 0),
    )


def render(data):
    src = TEMPLATE.read_text()
    marker = "__REBUILD_JSON__"
    if src.count(marker) != 1:
        raise ValueError("Expected one Rebuild data block")
    inline = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    page = src.replace(marker, inline)
    if len(page.encode()) > 1_000_000:
        raise ValueError("Rebuild page exceeds 1 MB")
    return page


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=game.DIRECTORY)
    p.add_argument("--output", type=Path, default=PAGE)
    p.add_argument("--sha256")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    pin = args.sha256 or guide.read()["editions"]["rebuild"]["manifest"]
    data = payload(args.archive, pin)
    page = render(data)
    if args.verify or args.output.exists():
        if args.output.read_text() != page:
            raise ValueError("Changed Rebuild viewer")
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(page)
    print(
        args.output,
        len(page.encode()),
        "bytes",
        data["physical"],
        "starts",
        len(data["reasons"]),
        "patterns",
    )


if __name__ == "__main__":
    main()
