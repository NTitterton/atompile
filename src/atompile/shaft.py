"""Power direction, contact planes and portable coordinates for the two-shaft panel."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import backdrive as b
from nanollm.gears import drive_export, dynamics, opposed, parts, reversing, tournament
from nanollm.geometry import Atoms

from .fetch import atomic_json, digest
from .tooth import BOOL, FLOATS, INT, REAL, TEXT, write

ROOT = Path("artifacts/atompile/shaft")
PARTS = Path("artifacts/atompile/assemblies/assembly_parts-reference.parquet")
ARCHIVE = Path("examples/backdrive/observations.json.gz")
EXAMPLES = Path("artifacts/examples/backdrive")
CASES = {
    "reverse": ("staggered", "S16", -450),
    "aligned": ("aligned", "S16", -450),
    "single": ("single", "S16", -450),
    "intact": ("intact", "S16", -450),
    "opposed": ("opposed", "S16", -450),
    "ccw": ("staggered", "S16", 450),
    "forward": ("staggered", "S8", 900),
    "cw": ("staggered", "S8", -900),
}
SUPPORT = pa.struct(
    dict(
        part=TEXT,
        edit=INT,
        track=INT,
        driver=BOOL,
        rotation=pa.list_(pa.list_(REAL, 3), 3),
        translation_angstrom=pa.list_(REAL, 3),
    )
)
TRIAL = pa.schema(
    dict(
        split=TEXT,
        trial_id=TEXT,
        variant=TEXT,
        installation=INT,
        mode=TEXT,
        input=TEXT,
        small_edit=INT,
        large_edit=INT,
        register=INT,
        stagger_teeth=REAL,
        flipped=BOOL,
        span_angstrom=REAL,
        axial_angstrom=REAL,
        start_teeth=REAL,
        sigma_multiplier=REAL,
        pitch_ps=REAL,
        load_pn_nm=REAL,
        support_nn=REAL,
        pitches=INT,
        max_dt_ps=REAL,
        transforms=pa.list_(SUPPORT),
        initial_angles_rad=pa.list_(REAL, 2),
        reference_work_ev=REAL,
        steps=INT,
        status=TEXT,
        admissible=BOOL,
        credit=REAL,
        **{k: REAL for k in FLOATS},
    )
)
TRACE = pa.schema(
    dict(
        split=TEXT,
        trial_id=TEXT,
        step=INT,
        **{k: REAL for k in dynamics.COLUMNS},
        lower_nn=pa.list_(REAL, 3),
        upper_nn=pa.list_(REAL),
    )
)


def basis(n):
    """Probe the exact forward transform at the origin and at the three unit vectors."""
    points = Atoms(np.full(4, 6), np.vstack((np.zeros(3), np.eye(3))))
    return parts.Rotor(f"S{n}", n, points, np.empty((0, 2), dtype=int), "coordinate frame")


def frames(program, t, flipped):
    geometry = opposed.oriented if flipped else b.oriented
    mesh = geometry(parts.Mesh(basis(8), basis(16)), program, t.start)
    if t.input == "S16":
        mesh = b.exchange(mesh)
    edits = {"S8": program.small, "S16": program.large}
    for driver, body in [(True, mesh.driver), (False, mesh.follower)]:
        part = f"S{body.teeth}"
        for track, axes in enumerate(body.atoms.xyz.reshape(-1, 4, 3)):
            rotation = (axes[1:] - axes[0]).T
            if not np.allclose(
                rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-12
            ) or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-12):
                raise ValueError("Copy is not a proper rigid rotation")
            yield dict(
                part=part,
                edit=edits[part],
                track=track,
                driver=driver,
                rotation=rotation.tolist(),
                translation_angstrom=axes[0].tolist(),
            )


def reconstruct(row, catalog, sample=None):
    """Return atomic numbers, positions in Å and zero-based bonds in the exported XYZ order."""
    angles = row["initial_angles_rad"]
    if sample is not None:
        if (
            sample["trial_id"] != row["trial_id"]
            or sample["split"] != row["split"]
            or not 0 <= sample["step"] <= row["steps"]
        ):
            raise ValueError("Motion belongs to a different installation")
        angles = (sample["drive_rad"], sample["output_rad"])
    numbers, coords, bonds = [], [], []
    offset = 0
    for a in row["transforms"]:
        rotor = catalog[a["part"], a["edit"]]
        base = (
            np.asarray(rotor["positions_angstrom"]) @ np.asarray(a["rotation"]).T
            + a["translation_angstrom"]
        )
        xyz = parts.rotate(base, angles[0] if a["driver"] else angles[1])
        if not a["driver"]:
            xyz += [row["span_angstrom"], 0, row["axial_angstrom"]]
        numbers.append(np.asarray(rotor["atomic_numbers"]))
        coords.append(xyz)
        bonds.append(np.asarray(rotor["edges"]) + offset)
        offset += len(xyz)
    return np.concatenate(numbers), np.vstack(coords), np.vstack(bonds)


def catalog(path):
    keys = {("S8", 53), ("S16", 59), ("S8", 0), ("S16", 0)}
    data = {}
    for r in pq.read_table(path, filters=[("edit", "in", [0, 53, 59])]).to_pylist():
        key = (r["part"], r["edit"])
        if key in keys:
            if key in data:
                raise ValueError("Repeated base rotor")
            data[key] = {
                k: np.asarray(r[k]) for k in ("positions_angstrom", "atomic_numbers", "edges")
            }
    if set(data) != keys:
        raise ValueError("Incomplete rotor archive")
    return data


def trial(split, key, variant, case, mode, p, t, flip, m):
    sign = 1 if t.input == "S8" else -1
    period = math.tau / (16 if t.input == "S8" else 8)
    return dict(
        split=split,
        trial_id=key,
        variant=variant,
        installation=case,
        mode=mode,
        input=t.input,
        small_edit=p.small,
        large_edit=p.large,
        register=p.register,
        stagger_teeth=p.stagger,
        flipped=flip,
        span_angstrom=p.span + t.ds,
        axial_angstrom=sign * (p.axial + t.dz),
        start_teeth=t.start,
        sigma_multiplier=t.scale,
        pitch_ps=t.pitch,
        load_pn_nm=t.load,
        support_nn=t.support,
        pitches=t.pitches,
        max_dt_ps=t.dt,
        transforms=list(frames(p, t, flip)),
        initial_angles_rad=[0.0, math.pi + period * (0.5 + m.get("initial_phase_teeth", 0.0))],
        steps=m["steps"],
        status=m["status"],
        admissible=m["admissible"],
        credit=reversing.check(p, t, m),
        reference_work_ev=t.reference_work,
        **{k: m.get(k) for k in FLOATS},
    )


def panel(archive, summary, reference):
    report = reversing.read(summary)
    reversing.check_archive(archive, report)
    with gzip.open(archive, "rt") as stream:
        data = json.load(stream)
    recipe = data["protocol"]
    if (
        recipe["cad"] != reference
        or len(data["rows"]) != 480
        or tournament.fingerprint(recipe) != report["study"]
    ):
        raise ValueError("Different CAD or shaft study")
    for entry in data["rows"]:
        task = entry["task"]
        p, t, flip = reversing.trial(task, recipe)
        name = task["name"]
        case = task["case"]
        mode = task["mode"]
        yield trial(
            "diagnostic",
            f"{name}-{case:02d}-{t.input}-{mode}",
            name,
            case,
            mode,
            p,
            t,
            flip,
            entry["metrics"],
        )


def examples(records, reference):
    fixed = reversing.arms(reversing.read(reversing.PLAN))
    if set(records) != set(CASES):
        raise ValueError("Unexpected force examples")
    for name, (variant, driver, load) in CASES.items():
        r = records[name]
        flip, p = fixed[variant]
        t = b.Trial(driver, load, 50)
        origin = r["source"]
        if (
            r["state"] != "loaded"
            or origin["cad"] != reference
            or origin["program"] != asdict(p)
            or origin["trial"] != asdict(t)
            or origin["flipped"] is not flip
            or origin["variant"] != variant
            or origin["study"] != "shaft-swap-v1"
            or origin["case"] is not None
            or origin["mode"] != "warm"
            or r["trajectory_columns"] != list(dynamics.COLUMNS)
            or r["operation"] != drive_export.operation(t)
        ):
            raise ValueError("Unexpected development operating point")
        yield trial("development", name, variant, None, "warm", p, t, flip, r["simulation"])


def samples(root, name):
    m = np.load(root / "motion.npy", allow_pickle=False)
    v = np.load(root / "track_forces_nn.npy", allow_pickle=False)
    if len(m) != len(v) or v.shape[1] not in (1, 2):
        raise ValueError("Incomplete contact traces")
    for i, (frame, vectors) in enumerate(zip(m, v, strict=True)):
        yield dict(
            split="development",
            trial_id=name,
            step=i,
            **dict(zip(dynamics.COLUMNS, frame.tolist(), strict=True)),
            lower_nn=vectors[0].tolist(),
            upper_nn=vectors[1].tolist() if len(vectors) > 1 else [],
        )


def array_hash(x):
    f = io.BytesIO()
    np.save(f, np.ascontiguousarray(x, dtype="<f8"), allow_pickle=False)
    return hashlib.sha256(f.getbuffer()).hexdigest()


def verify_samples(table, records):
    """Recover every motion and both signed component arrays including shape and byte order."""
    if table.schema != TRACE or set(table["split"].unique().to_pylist()) != {"development"}:
        raise ValueError("Changed force schema or split")
    offset = 0
    for name in CASES:
        r = records[name]
        n = r["simulation"]["steps"] + 1
        block = table.slice(offset, n)
        if set(block["trial_id"].unique().to_pylist()) != {name} or not np.array_equal(
            block["step"].to_numpy(), np.arange(n)
        ):
            raise ValueError("Changed example order or steps")
        raw = np.column_stack([block[k].to_numpy() for k in dynamics.COLUMNS])
        lower = block["lower_nn"].combine_chunks().flatten().to_numpy().reshape(n, 3)
        upper = block["upper_nn"].combine_chunks()
        width = 3 if r["composition"]["tracks"] == 2 else 0
        if upper.null_count or not np.all(upper.value_lengths().to_numpy() == width):
            raise ValueError("Changed upper plane")
        components = lower[:, None, :]
        if width:
            components = np.stack([lower, upper.flatten().to_numpy().reshape(n, 3)], axis=1)
        if (
            array_hash(raw) != r["files"]["motion.npy"]
            or array_hash(components) != r["source"]["plane_sha256"]
            or not np.allclose(
                np.linalg.norm(components.sum(1), axis=1), raw[:, 9], atol=1e-8, rtol=1e-8
            )
        ):
            raise ValueError("Different shaft forces")
        offset += n
    if offset != len(table):
        raise ValueError("Trailing shaft data")


def validate(folder, part_file=PARTS, reference=parts.REFERENCE):
    info = reversing.read(folder / "manifest.json")
    files = (
        "examples.json",
        "observations.json.gz",
        "backdrive.json",
        "diagnostic.parquet",
        "development.parquet",
        "loads.parquet",
    )
    if (
        info["format"] != "atompile-shaft-v1"
        or digest(part_file) != info["parts"]
        or digest(reference) != info["cad"]
        or set(info["files"]) != set(files)
        or any(digest(folder / f) != info["files"][f] for f in files)
    ):
        raise ValueError("Changed shaft inputs")
    records = reversing.read(folder / "examples.json")
    checks = {
        "diagnostic": panel(
            folder / "observations.json.gz", folder / "backdrive.json", info["cad"]
        ),
        "development": examples(records, info["cad"]),
    }
    for split, rows in checks.items():
        table = pq.read_table(folder / (split + ".parquet"))
        if table.schema != TRIAL or len(set(table["trial_id"].to_pylist())) != len(table):
            raise ValueError("Changed shaft schema or repeated installation")
        for r, ref in zip(table.to_pylist(), rows, strict=True):
            transforms = r.pop("transforms")
            expected = ref.pop("transforms")
            if r != ref:
                raise ValueError("Changed shaft trial")
            for x, y in zip(transforms, expected, strict=True):
                for field in ("rotation", "translation_angstrom"):
                    if not np.allclose(x.pop(field), y.pop(field), rtol=0, atol=1e-12):
                        raise ValueError("Changed shaft transform")
                if x != y:
                    raise ValueError("Changed rotor or track")
    verify_samples(pq.read_table(folder / "loads.parquet"), records)
    return info


def compare(row, rotors, mesh, mount, motion=None):
    """Check atom, bond and coordinate order against the whole physical mesh."""
    a, c = mesh.driver, mesh.follower
    z = np.r_[a.atoms.numbers, c.atoms.numbers]
    bonds = np.vstack([a.bonds, c.bonds + len(a.atoms)])
    picks = [None]
    if motion is not None:
        picks.extend(sorted({int(motion[:, 9].argmax()), len(motion) - 1}))
    for j in picks:
        if j is None:
            sample = None
            pose = mesh.poses(0, row["initial_phase_teeth"] or 0, mount.span, mount.axial)
        else:
            sample = dict(
                split=row["split"],
                trial_id=row["trial_id"],
                step=j,
                drive_rad=motion[j, 1],
                output_rad=motion[j, 2],
            )
            pose = (*motion[j, 1:3], mount.span, mount.axial)
        elements, points, edges = reconstruct(row, rotors, sample)
        if (
            not np.array_equal(elements, z)
            or not np.array_equal(edges, bonds)
            or not np.allclose(
                points, np.vstack([x.xyz for x in mesh.place(pose)]), atol=1e-9, rtol=0
            )
        ):
            raise ValueError("Could not recover the same coordinates and graph")


def build(folder=ROOT, examples_root=EXAMPLES, archive=ARCHIVE):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    rotors = catalog(PARTS)
    cad = digest(parts.REFERENCE)
    fixed = reversing.arms(reversing.read(reversing.PLAN))
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        root = Path(tmp) / "shaft"
        root.mkdir()
        (root / "observations.json.gz").write_bytes(archive.read_bytes())
        (root / "backdrive.json").write_bytes(reversing.REPORT.read_bytes())
        records = {}
        for name in CASES:
            records[name] = drive_export.check(examples_root / name)[0]
        atomic_json(root / "examples.json", records)
        setups = {
            (s["case"], s["mode"], s["spec"]["input"]): b.Trial(**s["spec"])
            for s in reversing.schedules(reversing.read(reversing.PLAN))
        }
        testing = list(panel(archive, reversing.REPORT, cad))
        for row in testing:
            flip, p = fixed[row["variant"]]
            t = setups[row["installation"], row["mode"], row["input"]]
            compare(row, rotors, *reversing.placement(p, t, flip))
        writing = list(examples(records, cad))
        for row in writing:
            name = row["trial_id"]
            flip, p = fixed[row["variant"]]
            t = b.Trial(**records[name]["source"]["trial"])
            compare(
                row,
                rotors,
                *reversing.placement(p, t, flip),
                np.load(examples_root / name / "motion.npy", allow_pickle=False),
            )
        write(root / "diagnostic.parquet", testing, TRIAL)
        write(root / "development.parquet", writing, TRIAL)
        write(
            root / "loads.parquet",
            (row for name in CASES for row in samples(examples_root / name, name)),
            TRACE,
        )
        atomic_json(
            root / "manifest.json",
            dict(
                format="atompile-shaft-v1",
                cad=cad,
                parts=digest(PARTS),
                files={f.name: digest(f) for f in sorted(root.iterdir())},
            ),
        )
        result = validate(root)
        root.rename(folder)
        return result


def add_release(package, folder, assembly, reference):
    meta = validate(folder, assembly / "assembly_parts-reference.parquet", reference)
    for split in ("diagnostic", "development"):
        f = split + ".parquet"
        package.table("shaft_motion", split, folder / f, sha256=meta["files"][f])
    package.table(
        "shaft_loads",
        "development",
        folder / "loads.parquet",
        sha256=meta["files"]["loads.parquet"],
    )
    for f in ("manifest.json", "backdrive.json", "observations.json.gz", "examples.json"):
        package.add(folder / f, "provenance/shaft/" + f, sha256=meta["files"].get(f))
