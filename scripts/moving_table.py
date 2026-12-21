"""Verify individual force receipts before condensing them into portable measurement rows."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import moving_measure as measure
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest

TXT = pa.string()
REAL = pa.float64()
XYZ = pa.list_(pa.list_(REAL))
SCHEMA = pa.schema(
    dict(
        split=TXT,
        geometry=pa.int32(),
        method=TXT,
        choice=TXT,
        shift_angstrom=REAL,
        status=TXT,
        energy_ev=REAL,
        force_ev_a=XYZ,
        projected_ev_a=REAL,
        extra_json=TXT,
        result_sha256=TXT,
    )
)
SOURCE = Path("runs/moving-contacts/measurements")
FIELDS = ("energy_ev", "force_ev_a", "projected_ev_a")


def decode(row):
    out = json.loads(row["extra_json"])
    if set(out) & set(FIELDS + ("status",)):
        raise ValueError("Conflicting fields in encoded result")
    out["status"] = row["status"]
    out.update({k: row[k] for k in FIELDS if row[k] is not None})
    if measure.token(out) != row["result_sha256"]:
        raise ValueError("Inconsistent point digest")
    return out


def checked(row, xyz, t, request):
    r = decode(row)
    if (
        row["split"] != "diagnostic"
        or row["choice"] != request["choice"]
        or row["shift_angstrom"] != request["shift_angstrom"]
        or row["geometry"] != request["job"]["id"]
    ):
        raise ValueError("Unexpected split, atom or move")
    if r["status"] == "failed":
        if not {"exception", "reason"} <= r.keys() or any(k in r for k in FIELDS):
            raise ValueError("Undocumented failure")
        return None
    if r["status"] != "computed" or not math.isfinite(r["energy_ev"]):
        raise ValueError("Missing or invalid energy")
    if not request["gradient"]:
        if any(k in r for k in FIELDS[1:]):
            raise ValueError("Unexpected gradient")
        return None
    force = np.asarray(r["force_ev_a"])
    h, _, b = t["center"]
    u = xyz[h] - xyz[b]
    u /= np.linalg.norm(u)
    if (
        force.shape != xyz.shape
        or not np.isfinite(force).all()
        or not math.isclose(float(force[h] @ u), r["projected_ev_a"], abs_tol=1e-10)
    ):
        raise ValueError("Invalid vector field or projection")
    return force


def points(data, jobs, method, pid):
    for j, q in jobs.items():
        if method == "pbe" and not q["pbe"]:
            continue
        for key, delta in measure.offsets(q, data["config"], method).items():
            gradient = key == "stay" if method == "pbe" else key in measure.STEPS
            spec = measure.point_key(pid, q, key, delta, gradient)
            yield j, key, spec


def solver_info(source, method, pin):
    recipes = list((source / method).glob("*/plan.json"))
    if len(recipes) != 1:
        raise ValueError("Select one plan per method")
    path = recipes[0]
    plan = json.loads(path.read_bytes())
    pid = measure.token(plan)
    if (
        plan["method"] != method
        or plan["inputs"] != pin
        or path.parent.name != pid
        or plan["script"] != digest(Path(measure.__file__))
        or plan["engine"] != digest(Path(measure.qm.__file__))
    ):
        raise ValueError("Different solver or job plan")
    return path.parent, plan


def condense(data, x, jobs, method, source, pin, dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError("Choose a new directory for a solver archive")
    root, plan = solver_info(source, method, pin)
    pid = root.name
    pending = []
    counts = Counter()
    residual = []
    net = 0
    peak = 0
    total = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / method
        folder.mkdir()
        table = folder / "points.parquet"
        with pq.ParquetWriter(table, SCHEMA, compression="zstd", compression_level=5) as writer:
            history = {}
            for j, key, spec in points(data, jobs, method, pid):
                address = root / f"{j // 100:03}" / f"{j:05}-{key}.json"
                raw = measure.read(address, spec)
                t = data["reference"][jobs[j]["contact"]]
                other = {k: v for k, v in raw.items() if k not in FIELDS + ("status",)}
                row = dict(
                    split="diagnostic",
                    geometry=j,
                    method=method,
                    choice=key,
                    shift_angstrom=spec["shift_angstrom"],
                    status=raw["status"],
                    extra_json=json.dumps(
                        other, sort_keys=True, allow_nan=False, separators=(",", ":")
                    ),
                    result_sha256=measure.token(raw),
                    **{k: raw.get(k) for k in FIELDS},
                )
                f = checked(row, x[j], t, spec)
                if f is not None:
                    peak = max(peak, float(np.linalg.norm(f, axis=1).max()))
                    net = max(net, float(np.linalg.norm(f.sum(axis=0))))
                if key == "stay":
                    history = {}
                if row["status"] == "computed":
                    history[key] = row
                if key == measure.SMALL[-1] and all(k in history for k in ("stay", *measure.SMALL)):
                    h = data["config"]["finite_difference"]["step_angstrom"]
                    grad = (
                        history["check_toward"]["energy_ev"] - history["check_away"]["energy_ev"]
                    ) / (2 * h)
                    residual.append(abs(grad - history["stay"]["projected_ev_a"]))
                counts[row["status"]] += 1
                total += 1
                pending.append(row)
                if len(pending) >= 512:
                    writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
                    pending.clear()
            if pending:
                writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
        if total != sum(1 for f in root.glob("*/*.json")):
            raise ValueError("Unexpected additional point records")
        ok = pq.ParquetFile(table)
        if not ok.schema_arrow.equals(SCHEMA) or ok.metadata.num_rows != total:
            raise ValueError("Wrong measurement table")
        info = dict(
            points=total,
            status=dict(counts),
            max_force_ev_a=peak,
            max_net_ev_a=net,
            differences=len(residual),
            max_difference_ev_a=max(residual, default=None),
        )
        atomic_json(folder / "receipt.json", dict(sha256=digest(table), plan=plan, summary=info))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        folder.rename(dest)
        print(method, info, flush=True)


def compare(a, b):
    ia, ib = [json.loads((p / "receipt.json").read_bytes()) for p in (a, b)]
    ma, mb = ia["plan"], ib["plan"]
    for p, v in ((a, ia), (b, ib)):
        if digest(p / "points.parquet") != v["sha256"]:
            raise ValueError("Measurement archive changed")
    if (
        any(ma[k] != mb[k] for k in ("method", "inputs", "script", "engine"))
        or ma["solver"]["potential"] != mb["solver"]["potential"]
    ):
        raise ValueError("Different requested calculations")

    def rows(p):
        for batch in pq.ParquetFile(p / "points.parquet").iter_batches(
            batch_size=256, use_threads=False
        ):
            yield from batch.to_pylist()

    points_verified = forces = changed = sets = 0
    worst_energy = worst_force = 0
    for x, y in zip(rows(a), rows(b), strict=True):
        for item in (x, y):
            decode(item)
        if (
            any(x[k] != y[k] for k in ("geometry", "method", "choice", "shift_angstrom", "status"))
            or x["status"] != "computed"
        ):
            raise ValueError("Different or missing results")
        worst_energy = max(worst_energy, abs(x["energy_ev"] - y["energy_ev"]))
        if x["force_ev_a"] is not None or y["force_ev_a"] is not None:
            delta = np.asarray(x["force_ev_a"]) - np.asarray(y["force_ev_a"])
            if delta.shape != (57, 3) or not np.isfinite(delta).all():
                raise ValueError("Invalid force array")
            forces += len(delta)
            worst_force = max(worst_force, float(np.abs(delta).max()))
        if x["choice"] == "stay":
            aa, bb = [], []
        aa.append(x["energy_ev"])
        bb.append(y["energy_ev"])
        if x["choice"] == "toward":
            if len(aa) != 3 or len(bb) != 3:
                raise ValueError("Incomplete choices")
            sets += 1
            changed += int(np.argmin(aa) != np.argmin(bb))
        points_verified += 1
    return dict(
        left=ia,
        right=ib,
        points=points_verified,
        force_vectors=forces,
        choices=sets,
        different_choices=changed,
        max_delta_ev=worst_energy,
        max_abs_component_ev_a=worst_force,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="command", required=True)
    c = s.add_parser("condense")
    c.add_argument("method", choices=measure.METHODS)
    c.add_argument("--inputs", type=Path, default=measure.INPUTS)
    c.add_argument("--source", type=Path, default=SOURCE)
    c.add_argument("--sha256", required=True)
    c.add_argument("--out", type=Path, required=True)
    v = s.add_parser("compare")
    v.add_argument("left", type=Path)
    v.add_argument("right", type=Path)
    v.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.command == "condense":
        if any(a.out.resolve().is_relative_to(z.resolve()) for z in [a.inputs, a.source]):
            p.error("Keep solver output separate")
        condense(*measure.inputs(a.inputs, a.sha256), a.method, a.source, a.sha256, a.out)
    else:
        if any(a.out.resolve().is_relative_to(z.resolve()) for z in [a.left, a.right]):
            p.error("Keep comparisons separate")
        summary = compare(a.left, a.right)
        atomic_json(a.out, summary)
        print({k: v for k, v in summary.items() if k not in ("left", "right")})
