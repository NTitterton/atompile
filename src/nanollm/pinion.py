"""Transfer to an imperfect shaft. Keep the original 270 CAD sites and their bonds."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.spatial.transform import Rotation

from .catalog import choices
from .dataset import DATA_SCHEMA, row
from .evaluation import gap_order
from .features import basis_parts
from .game import score
from .geometry import Atoms, Tube, build
from .lammps import SAMPLES, Simulator, scan_parts
from .mechanics import metrics
from .policy import Policy, descriptors
from .training import League

SOURCE = "Diamondback Blocks/3nm_pinion_bearing.mmp"
SHAFT = Tube("A", 9, 13)


def read_pinion(dest: Path):
    record = pq.read_table(
        dest / "reference.parquet", filters=[("source_path", "=", SOURCE)]
    ).to_pylist()[0]
    z = np.array(record["atomic_numbers"])
    xyz = np.array(record["positions_angstrom"]).round(3)
    if len(z) != SHAFT.size or (z == 6).sum() != 234:
        raise ValueError("Unexpected atom count in reference shaft")
    xyz -= np.average(xyz, axis=0, weights=np.where(z == 6, 12.011, 1.008))
    # Align the longest principal axis with +Z using a proper rotation.
    axis = np.linalg.svd(xyz, full_matrices=False)[2][0]
    if axis[2] < 0:
        axis = -axis
    rotation = Rotation.align_vectors([0, 0, 1], axis)[0]
    return Atoms(z, rotation.apply(xyz)), record["bond_index"]


def assembly(shaft, b):
    return shaft.shifted([0, 0, b.register]), build(b.sleeve)


def pinion_set(dest: Path, work: Path, jobs=2):
    shaft, edges = read_pinion(dest)
    sim = Simulator.local()
    work.mkdir(parents=True, exist_ok=True)

    def one(b):
        path = work / (b.key + ".npy")
        if not path.exists():
            values = scan_parts(sim, assembly(shaft, b), 1, SAMPLES * SHAFT.n)
            np.save(path, values)
        values = np.load(path, allow_pickle=False)
        if values.shape != (4, SAMPLES * SHAFT.n, 5):
            raise ValueError("Unexpected pinion scan")
        return b, values

    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for b, data in pool.map(one, choices(SHAFT)):
            # Keep nominal recipe fields as metadata. The shaft block comes from the CAD file.
            record = row(b, data)
            record["id"] = "pinion_" + b.key
            record["angles_rad"] = (np.arange(len(data[0])) * 2 * np.pi / len(data[0])).tolist()
            record["positions_angstrom"][: len(shaft)] = assembly(shaft, b)[0].xyz.tolist()
            record["atomic_numbers"][: len(shaft)] = shaft.numbers.tolist()
            record["bond_index"] = edges + [e for e in record["bond_index"] if e[0] >= len(shaft)]
            rows.append(record)
            if len(rows) % 10 == 0:
                print(f"{len(rows)} pinion sleeves complete", flush=True)
    pq.write_table(
        pa.Table.from_pylist(rows, schema=DATA_SCHEMA), dest / "pinion.parquet", compression="zstd"
    )


@torch.no_grad()
def evaluate_pinion(dest: Path, checkpoint: Path, output: Path):
    from .dataset import TRACE_NAMES

    policy = Policy.load(checkpoint)
    shaft, _ = read_pinion(dest)
    items = list(choices(SHAFT))
    raw = np.stack([basis_parts(assembly(shaft, b), 1) for b in items])
    x = descriptors(items, raw, policy.coeff.numpy())
    rows = pq.read_table(dest / "pinion.parquet", columns=["id", *TRACE_NAMES]).to_pylist()
    if [r["id"] for r in rows] != ["pinion_" + b.key for b in items]:
        raise ValueError("Pinion order mismatch")
    results = [metrics(np.stack([r[col] for col in TRACE_NAMES], axis=-1)) for r in rows]
    league = League.build(items, x, results)
    logits = league.logits(policy)
    gap = min(range(len(items)), key=lambda i: gap_order(items[i]))
    ids = logits.argsort(descending=True, stable=True)
    method = {
        "policy": ids[:, 0],
        "gap_rule": torch.full_like(ids[:, 0], gap),
        "policy_verify5": ids.gather(1, league.value.gather(1, ids[:, :5]).argmax(1, keepdim=True))[
            :, 0
        ],
        "oracle": league.value.argmax(1),
    }
    report = {
        "source": SOURCE,
        "model": checkpoint.name,
        "summary": {k: league.summary(v) for k, v in method.items()},
        "tasks": [],
    }
    for i, brief in enumerate(league.briefs):
        output_row = {"load_nn": brief.load_nn, "goal": brief.goal}
        for k, arr in method.items():
            j = int(arr[i])
            output_row[k] = {
                "id": rows[j]["id"],
                "support_nn": results[j].support_nn,
                "peak_torque_pn_nm": results[j].peak_torque_pn_nm,
                "feasible": score(brief, items[j], results[j]).feasible,
            }
        report["tasks"].append(output_row)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report["summary"]
