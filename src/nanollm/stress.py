"""Prospective check of test designs with flexible, loaded finite-temperature dynamics."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .catalog import TEST
from .dynamics import LOAD_NN, spin, spin_script
from .geometry import Bearing
from .lammps import Simulator
from .reference import sha256

SEEDS = (1472, 7301, 92531)
TEMPERATURE = 300
FIELDS = (
    "max_offset_angstrom",
    "max_axial_drift_angstrom",
    "max_final_bond_angstrom",
    "tail_momentum_ratio",
    "energy_range_mev_per_atom",
)


def compare(test_report: Path, dest: Path, work: Path, output: Path, jobs=2):
    report = json.loads(test_report.read_text())
    cases = [t for t in report["tasks"] if t["goal"] == "smooth" and t["load_nn"] == LOAD_NN]
    if report["split"] != "test" or {t["shaft"] for t in cases} != TEST or len(cases) != len(TEST):
        raise ValueError("Expected exactly one smooth 4 nN test brief per shaft")
    work.mkdir(exist_ok=True, parents=True)
    sim = Simulator.local()
    index = {
        (t["shaft"], method): Bearing.parse(t[method]["id"])
        for t in cases
        for method in ("self_play", "gap_rule")
    }
    requests = list(dict.fromkeys((b, seed) for b in index.values() for seed in SEEDS))

    def trial(args):
        b, seed = args
        key = hashlib.sha256(spin_script(b, TEMPERATURE, seed).encode()).hexdigest()[:16]
        file = work / f"{b.key}_{seed}_{key}.json"
        if file.exists():
            return json.loads(file.read_text())
        result = spin(sim, b, TEMPERATURE, seed)
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(file)
        return result

    trials = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for key, res in zip(requests, pool.map(trial, requests), strict=True):
            trials[key] = res
            print(f"{len(trials)}/{len(requests)} {key[0].key} seed {key[1]}", flush=True)
    rows = [
        {"shaft": shaft, "method": m, **trials[(b, s)]}
        for (shaft, m), b in index.items()
        for s in SEEDS
    ]
    pq.write_table(pa.Table.from_pylist(rows), dest / "spin.parquet", compression="zstd")
    summary = {
        "test_report_sha256": sha256(test_report),
        "seeds": list(SEEDS),
        "temperature_k": TEMPERATURE,
        "unique_runs": len(trials),
        "load_nn": LOAD_NN,
        "groups": {},
    }
    for name in ("self_play", "gap_rule"):
        values = [r for r in rows if r["method"] == name]
        summary["groups"][name] = {
            "n": len(values),
            "within_0.2_angstrom": sum(r["max_offset_angstrom"] <= 0.2 for r in values),
            "median": {f: float(np.median([r[f] for r in values])) for f in FIELDS},
            "max": {f: max(r[f] for r in values) for f in FIELDS},
        }
    summary["trials"] = [{k: v for k, v in row.items() if not isinstance(v, list)} for row in rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["groups"], indent=2))
