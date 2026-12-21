"""Export explicit three-part connectivity, mounted coordinates and a coupled history."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears.parts import REFERENCE

from . import dynamics as dyn
from . import play

PARTS = ("driver", "idler", "output")
GEOMETRY = {"geometry.npz", "train.xyz", "train.mol"}


def record_hash(data):
    """Match the original bytes written with atompile.fetch.atomic_json."""
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    return hashlib.sha256(text.encode()).hexdigest()


def select(report, method):
    doc = play.load(report)
    if doc.get("version") != "idler-v1":
        raise ValueError("Need a completed idler comparison")
    s = doc["selection"]
    recipe = dict(plan=play.plan(), sources=play.provenance(), reference=digest(REFERENCE))
    if record_hash(s) != doc["locked"] or record_hash(recipe) != s["recipe"]:
        raise ValueError("Changed selection, protocol, simulator or CAD")
    name = s["representatives"].get(method, method)
    if name not in s["programs"]:
        raise ValueError("Unknown idler result")
    return tuple(s["programs"][name]), dict(report=digest(report), lock=doc["locked"], label=name)


def operating_point(args, origin):
    settings = {
        k: v for k in ("load", "pitch", "start", "cold") if (v := getattr(args, k)) is not None
    }
    controls = {k: v for k in ("dt", "pitches") if (v := getattr(args, k)) is not None}
    if args.case is None:
        if args.stage is not None:
            raise ValueError("--stage requires --case")
        return dyn.Duty(**settings), controls, origin
    if settings or controls:
        raise ValueError("--case fixes load, pitch, start, ramp and integration settings")
    stage = args.stage or "test"
    cfg = play.plan()["test"]
    cases = play.panel(cfg, stage)
    if not 0 <= args.case < len(cases):
        raise ValueError(f"Choose a {stage} case from 0 to {len(cases) - 1}")
    provenance = dict(origin or {}, stage=stage, case=args.case, plan=digest(play.PLAN))
    return cases[args.case], cfg["cycle" if stage == "test" else stage], provenance


def geometry(domain, train, angles):
    placed = train.placed(angles)
    sizes = np.array([len(item) for item in placed], np.int32)
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    edges = np.vstack([r.bonds + d for r, d in zip(train.rotors, offsets, strict=True)])
    variants = [
        domain.parts[key][i] for key, i in zip(("S8", "S16", "S16"), train.program[:3], strict=True)
    ]
    sources = np.concatenate(
        [np.r_[v.retained, np.full(len(v.caps), -1, dtype=np.int64)] for v in variants]
    )
    z = np.concatenate([a.numbers for a in placed])
    labels = np.repeat(np.arange(3), sizes)
    if (
        not np.isin(z, [1, 6]).all()
        or sources.shape != z.shape
        or not (z[sources < 0] == 1).all()
        or edges.min() < 0
        or edges.max() >= len(z)
        or (labels[edges[:, 0]] != labels[edges[:, 1]]).any()
    ):
        raise ValueError("Invalid chain geometry")
    return dict(
        atomic_numbers=z,
        positions_angstrom=np.vstack([a.xyz for a in placed]),
        body_angstrom=np.vstack([r.atoms.xyz for r in train.rotors]),
        bonds=edges,
        centers_angstrom=np.asarray(train.centers),
        part_sizes=sizes,
        source_index=sources,
        initial_angles_rad=np.asarray(angles),
    )


def write_atoms(folder, arrays):
    z = arrays["atomic_numbers"]
    edges = arrays["bonds"]
    np.savez_compressed(folder / "geometry.npz", **arrays)
    with (
        (folder / "train.xyz").open("w", encoding="ascii") as xyz,
        (folder / "train.mol").open("w", encoding="ascii") as mol,
    ):
        xyz.write(
            f"{len(z)}\nAtomPile | angstrom | S8 S16 S16 | atom counts "
            + " ".join(map(str, arrays["part_sizes"]))
            + "\n"
        )
        mol.write(
            "AtomPile shared idler\n  nanoLLM           3D\n\n  0  0  0     0  0            999 V3000\n"
        )
        mol.write(
            f"M  V30 BEGIN CTAB\nM  V30 COUNTS {len(z)} {len(edges)} 0 0 0\nM  V30 BEGIN ATOM\n"
        )
        for i, (number, pt) in enumerate(zip(z, arrays["positions_angstrom"], strict=True), 1):
            row = ("C" if number == 6 else "H") + " " + " ".join(f"{v:.10f}" for v in pt)
            xyz.write(row + "\n")
            mol.write(f"M  V30 {i} {row} 0\n")
        mol.write("M  V30 END ATOM\nM  V30 BEGIN BOND\n")
        for i, (a, b) in enumerate(edges, 1):
            mol.write(f"M  V30 {i} 1 {a + 1} {b + 1}\n")
        mol.write("M  V30 END BOND\nM  V30 END CTAB\nM  END\n")


def verify(domain, folder):
    doc = play.load(folder / "transmission.json")
    if (
        doc["version"] != "coupled-idler-v1"
        or doc["cad"] != digest(REFERENCE)
        or doc["columns"] != list(dyn.COLUMNS)
        or doc["sources"] != play.provenance()
    ):
        raise ValueError("Wrong CAD or integration protocol")
    train = dyn.build(domain, doc["program"], dyn.Duty(**doc["duty"]))
    m = doc["simulation"]
    seated = m["status"] != "unseated"
    names = GEOMETRY | ({"motion.npy"} if seated else set())
    if set(doc["files"]) != names or any(
        digest(folder / name) != doc["files"][name] for name in names
    ):
        raise ValueError("Missing or changed transmission files")
    controls = doc["protocol"]
    play.check_result(m, train.duty, controls)
    trace = None
    if seated:
        trace = np.load(folder / "motion.npy", allow_pickle=False)
        if trace.shape != (m["steps"] + 1, len(dyn.COLUMNS)) or not np.isfinite(trace).all():
            raise ValueError("Incomplete trajectory")
        initial = train.start_angles(m["seated_phases"])
        np.testing.assert_allclose(initial, trace[0, 1:4], atol=1e-10, rtol=0)
        duration = train.duty.pitch * (controls["pitches"] + 0.5 * train.duty.cold)
        n = math.ceil(duration / controls["dt"])
        if {**dyn.summarize(train, trace, n), "seated_phases": m["seated_phases"]} != m:
            raise ValueError("Inconsistent work or motion in exported history")
        phase, reaction = dyn.diagnostics(train, trace)
        take = np.unique(
            np.r_[
                np.linspace(0, len(trace) - 1, 17, dtype=int),
                reaction.argmax(axis=0),
                np.abs(phase).argmax(axis=0),
                trace[:, [13, 20]].argmin(axis=0),
            ]
        )
        response = np.column_stack(train.contact(trace[take, 1:4]))
        np.testing.assert_allclose(trace[take, 7:], response, rtol=1e-9, atol=1e-8)
    else:
        initial = train.angles
    expected = geometry(domain, train, initial)
    with np.load(folder / "geometry.npz", allow_pickle=False) as arrays:
        if set(arrays.files) != set(expected):
            raise ValueError("Incomplete geometric record")
        for name, v in expected.items():
            np.testing.assert_allclose(arrays[name], v, rtol=0.0, atol=1e-10)
    return train, expected, trace, doc


def build(domain, dest, program, duty, *, dt=0.005, pitches=16, origin=None):
    if dest.exists():
        raise FileExistsError("Choose a new transmission directory")
    train = dyn.build(domain, program, duty)
    result, trace = dyn.simulate(train, pitches=pitches, dt=dt)
    info = dict(
        version="coupled-idler-v1",
        program=list(train.program),
        origin=origin,
        duty=asdict(duty),
        mounts=list(train.mounts),
        parts=list(PARTS),
        counts=[len(r.atoms) for r in train.rotors],
        simulation=result,
        positions="ideal" if trace is None else "seated",
        columns=list(dyn.COLUMNS),
        cad=digest(REFERENCE),
        sources=play.provenance(),
        protocol=dict(dt=dt, pitches=pitches),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "staged"
        folder.mkdir()
        angles = train.angles if trace is None else trace[0, 1:4]
        write_atoms(folder, geometry(domain, train, angles))
        if trace is not None:
            np.save(folder / "motion.npy", trace, allow_pickle=False)
        info["files"] = {p.name: digest(p) for p in sorted(folder.iterdir())}
        atomic_json(folder / "transmission.json", info)
        verify(domain, folder)
        folder.rename(dest)
    return info
