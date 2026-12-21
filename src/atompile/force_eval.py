"""Check a learned molecular potential against the same atoms, positions and displacement paths."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm import neural
from nanollm.sites import signed_label

from . import contact
from .fetch import atomic_json, digest

STEPS = sorted([*contact.OFFSETS, -2, 2])
MODEL = "aimnet2-wb97m-d3"
SCHEMA = pa.schema(
    dict(
        split=pa.string(),
        fragment=pa.string(),
        input_sha256=pa.string(),
        method=pa.string(),
        member=pa.int32(),
        force_ev_a=contact.MAT,
        offsets_angstrom=contact.VEC,
        relative_ev=contact.VEC,
        projected_ev_a=contact.VEC,
    )
)


def predictions(geometry, item):
    f = np.array(item["force_ev_a"])
    e = np.array(item["energy_ev"])
    p = np.array(item["projected_ev_a"])
    mid = STEPS.index(0)
    h = geometry["center"][0]
    if (
        item["input_sha256"] != geometry["input_sha256"]
        or f.shape != (4, len(geometry["atom_numbers"]), 3)
        or e.shape != (4, len(STEPS))
        or p.shape != e.shape
        or not all(np.isfinite(a).all() for a in (f, e, p))
        or np.linalg.norm(f.sum(axis=1), axis=-1).max() > 0.005
        or not np.allclose(f[:, h] @ geometry["direction"], p[:, mid], atol=1e-7, rtol=0)
    ):
        raise ValueError("Wrong prediction geometry or force")
    err = float(np.max(np.abs(p[:, mid] - (e[:, mid - 1] - e[:, mid + 1]) / 0.004)))
    checks = item["checks"]
    if (
        not 0 <= checks["max_transform_force_ev_a"] <= 0.005
        or not 0 <= checks["max_transform_energy_ev"] <= 0.005
        or not 0 <= checks["max_net_force_ev_a"] <= 0.005
        or not err <= 0.02
        or err != checks["max_derivative_error_ev_a"]
    ):
        raise ValueError("Failed ensemble consistency check")
    return [
        dict(
            split=contact.SPLIT,
            fragment=geometry["fragment"],
            input_sha256=item["input_sha256"],
            method=MODEL,
            member=i,
            force_ev_a=f[i].tolist(),
            offsets_angstrom=[d / 1000 for d in STEPS],
            relative_ev=(e[i] - e[i, mid]).tolist(),
            projected_ev_a=p[i].tolist(),
        )
        for i in range(len(f))
    ]


def errors(observed, reference):
    x = np.asarray(observed)
    y = np.asarray(reference)
    if x.shape != y.shape or not x.size or not np.isfinite([x, y]).all():
        raise ValueError("Mismatched measurements")
    return dict(
        values=x.size,
        mae=float(np.mean(np.abs(x - y))),
        rmse=float(np.sqrt(np.mean(np.square(x - y)))),
    )


def sites(f, reference):
    r = errors(f, reference)
    values = np.sort(np.abs(reference), axis=1)
    norm = np.linalg.norm(reference, axis=1)
    ok = (norm > 0.05) & (norm < 30) & (values[:, 1] <= 0.93 * values[:, 2])
    r.update(atoms=len(ok), eligible=int(ok.sum()))
    if np.any(f):
        correct = np.array(
            [signed_label(x) == signed_label(y) for x, y in zip(f, reference, strict=True)]
        )
        r.update(direction_correct=int(correct.sum()), eligible_correct=int(correct[ok].sum()))
    return r


def analyze(frame_rows, scan_rows, inferred):
    """Compare to the base PBE calculation. Pool native sites within each shell only."""
    forces = {}
    proj = {}
    original = {}
    scans = {}
    methods = ["airebo", "xtb", contact.PBE]
    for row in frame_rows:
        name, key = row["method"], row["fragment"]
        if name not in methods:
            continue
        if (name, key) in forces:
            raise ValueError("Duplicate reference forces")
        forces[name, key] = np.array(row["force_ev_a"])
        proj[name, key] = row["projected_ev_a"]
        if name == contact.PBE:
            original[key] = len(row["source_ids"])
    for row in scan_rows:
        x = row["offset_angstrom"]
        step = round(x * 1000)
        if step and step in contact.OFFSETS and abs(x - step / 1000) < 1e-9:
            scans[row["method"], row["fragment"], step] = (
                row["relative_ev"],
                row["projected_ev_a"],
            )
    panel = {}
    tables = {}
    for k in sorted(original):
        group = inferred[k]
        forces[MODEL, k] = np.mean([m["force_ev_a"] for m in group], axis=0)
        predicted = np.array([m["projected_ev_a"] for m in group])
        profile = predicted[:, STEPS.index(0)]
        proj[MODEL, k] = float(profile.mean())
        radial = predicted.mean(axis=0)
        energies = np.mean([m["relative_ev"] for m in group], axis=0)
        for j, step in enumerate(STEPS):
            scans[MODEL, k, step] = (energies[j], radial[j])
        panel[k] = dict(
            projection_ev_a={m: proj[m, k] for m in [*methods, MODEL]},
            member_sd_ev_a=float(profile.std()),
            member_range_ev_a=[float(profile.min()), float(profile.max())],
        )
    for shell in (1, 2, 3):
        keys = sorted(k for k in original if f"-{shell}-" in k)
        if not keys:
            continue
        if len(keys) != 4:
            raise ValueError("Incomplete shell")
        table = tables[str(shell)] = {}

        def arrays(method, keys=keys, shell=shell):
            sites_f = np.concatenate([forces[method, k][: original[k]] for k in keys])
            axial = np.array([proj[method, k] for k in keys])
            curves = np.array(
                [scans[method, k, d] for k in keys for d in contact.OFFSETS if d and shell < 3]
            )
            return sites_f, axial, curves

        f0, p0, c0 = arrays(contact.PBE)
        for name in ("zero", "airebo", "xtb", MODEL):
            if name == "zero":
                f, p, c = map(np.zeros_like, (f0, p0, c0))
            else:
                f, p, c = arrays(name)
            t = table[name] = dict(native_force_ev_a=sites(f, f0), projection_ev_a=errors(p, p0))
            if c.size:
                t.update(
                    displacement_energy_ev=errors(c[:, 0], c0[:, 0]),
                    displacement_force_ev_a=errors(c[:, 1], c0[:, 1]),
                )
    return dict(shells=tables, fragments=panel)


def score(folder, source):
    info = contact.validate(folder)
    data = contact.load(source)
    if (
        data["index"] != info["input_index"]
        or not info.get("profile_code")
        or data["version"] != "ensemble-probe-v1"
        or data["offsets_milliangstrom"] != STEPS
        or data["predictor"] != digest(Path("scripts/cluster_neural.py"))
        or data["interface"] != digest(Path(neural.__file__))
        or data["checkpoints"] != neural.HASHES
        or data["model"] != neural.MODEL
        or data["revision"] != neural.REVISION
        or set(data["fragments"]) != contact.keyset()
    ):
        raise ValueError("Unmatched reference or changed model")
    frames, scans = [
        pq.ParquetFile(folder / (k + ".parquet")).read().to_pylist()
        for k in ("interface_forces", "interface_scans")
    ]
    observations = data.pop("fragments")
    # xTB covers every geometry, including shells without an accepted PBE reference.
    inferred = {
        r["fragment"]: predictions(r, observations[r["fragment"]])
        for r in frames
        if r["method"] == "xtb"
    }
    if set(inferred) != contact.keyset():
        raise ValueError("Missing prediction geometry")
    report = dict(
        **data,
        source_sha256=digest(source),
        reference_sha256=digest(folder / "manifest.json"),
        reference_method=contact.PBE,
        coverage=info["coverage"],
        max_checks={
            name: max(r["checks"][name] for r in observations.values())
            for name in next(iter(observations.values()))["checks"]
        },
        **analyze(frames, scans, inferred),
    )
    return report, [item for k in sorted(inferred) for item in inferred[k]]


def add_release(package, folder, source):
    report, items = score(folder, source)
    with tempfile.TemporaryDirectory(dir=package.path.parent) as tmp:
        path = Path(tmp) / "ensemble.parquet"
        pq.write_table(pa.Table.from_pylist(items, schema=SCHEMA), path, compression="zstd")
        package.table("interface_predictions", contact.SPLIT, path, rows=48)
        report_path = Path(tmp) / "ensemble.json"
        atomic_json(report_path, report)
        package.add(report_path, "provenance/interface-ensemble.json")
