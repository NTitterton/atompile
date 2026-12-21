"""External stress tests, kept separate from policy training and selection."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .dataset import TRACES, traces
from .geometry import Atoms
from .lammps import Simulator, initialization, scan_parts, tables, write_data
from .reference import BEARING

SCAN_STEPS = 1440


def reference_parts(dest: Path):
    reference = pq.read_table(
        dest / "reference.parquet", filters=[("source_path", "=", BEARING + ".mmp")]
    )
    row = reference.to_pylist()[0]
    if row["chunk_names"] != ["OuterSleeve", "InnerSleeve"]:
        raise ValueError("Unexpected chunk ordering")
    mask = np.array(row["chunk"]) == 1
    z = np.array(row["atomic_numbers"])
    # The source bearing axis is Y. Map (x,y,z) to (x,-z,y), a proper rotation.
    q = np.round(np.array(row["positions_angstrom"]), 3)[:, [0, 2, 1]]
    q[:, 1] *= -1
    q -= np.average(q[mask], axis=0, weights=z[mask])
    return Atoms(z[mask], q[mask]), Atoms(z[~mask], q[~mask])


def relax(sim: Simulator, parts):
    script = (
        initialization(len(parts[0]))
        + """thermo 100
thermo_style custom step pe fnorm fmax
thermo_modify norm no format float %.16g
timestep 0.00025
min_style fire
min_modify dmax 0.05
minimize 0 0.001 5000 5000
write_dump all custom minimum.dump id type x y z modify sort id format float %.16g
"""
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_data(root, parts)
        stdout = sim.run(root, script, timeout=900)
        dump = np.loadtxt(root / "minimum.dump", skiprows=9)
    thermo = tables(stdout)[0]
    xyz = dump[:, 2:]
    if not np.isfinite(xyz).all() or not np.array_equal(
        dump[:, 0], np.arange(1, sum(map(len, parts)) + 1)
    ):
        raise ValueError("Incomplete minimization dump")
    a, b = parts
    xyz -= np.average(xyz[: len(a)], axis=0, weights=a.numbers)
    info = {
        "steps": int(thermo[-1, 0]),
        "start_pe_ev": float(thermo[0, 1]),
        "end_pe_ev": float(thermo[-1, 1]),
        "force_norm_ev_a": float(thermo[-1, 2]),
        "max_component_ev_a": float(thermo[-1, 3]),
        "stop": next(
            s.split("=", 1)[1].strip() for s in stdout.splitlines() if "Stopping criterion" in s
        ),
    }
    if info["end_pe_ev"] > info["start_pe_ev"]:
        raise ValueError("Relaxation raised the energy")
    return (Atoms(a.numbers, xyz[: len(a)]), Atoms(b.numbers, xyz[len(a) :])), info


def case_study(dest: Path, work: Path):
    sim = Simulator.local()
    work.mkdir(parents=True, exist_ok=True)
    raw = reference_parts(dest)
    minimum = work / "minimum.npz"
    if minimum.exists():
        with np.load(minimum, allow_pickle=False) as data:
            relaxed = tuple(Atoms(a.numbers, data[str(i)]) for i, a in enumerate(raw))
            info = json.loads(str(data["info"]))
    else:
        relaxed, info = relax(sim, raw)
        np.savez(minimum, **{str(i): a.xyz for i, a in enumerate(relaxed)}, info=json.dumps(info))
    print(info, flush=True)
    rows = []
    for key, parts in (("cad", raw), ("relaxed", relaxed)):
        cache = work / (key + ".npy")
        if not cache.exists():
            np.save(cache, scan_parts(sim, parts, 1, SCAN_STEPS))
        x = np.load(cache, allow_pickle=False)
        if x.shape != (4, SCAN_STEPS, 5):
            raise ValueError("Unexpected case study shape")
        rows.append(
            {
                "state": key,
                "shaft_atoms": len(parts[0]),
                "sleeve_atoms": len(parts[1]),
                "atomic_numbers": np.concatenate([p.numbers for p in parts]).tolist(),
                "positions_angstrom": np.vstack([p.xyz for p in parts]).tolist(),
                **traces(x, 1),
            }
        )
        print(key, "coaxial barrier (meV)", np.ptp(x[0, :, 0]) * 1000, flush=True)
    schema = pa.schema(
        {
            "state": pa.string(),
            "shaft_atoms": pa.int32(),
            "sleeve_atoms": pa.int32(),
            "atomic_numbers": pa.list_(pa.int8()),
            "positions_angstrom": pa.list_(pa.list_(pa.float64(), 3)),
            **TRACES,
        }
    )
    pq.write_table(
        pa.Table.from_pylist(rows, schema=schema), dest / "classic.parquet", compression="zstd"
    )
    (dest / "relaxation.json").write_text(json.dumps(info, indent=2) + "\n")
