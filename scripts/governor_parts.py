"""Extract the actual rotor coordinates and connectivity used for the Governor study."""

from __future__ import annotations

from contextlib import ExitStack

import governor_trace as replay
import numpy as np
import pyarrow.parquet as pq

from nanollm.transmission import governor_geometry as gg


def parts(snapshot, reports):
    settings = replay.study.settings()
    bench = replay.study.base.drive.fw.Bench(snapshot, settings["snapshot"])
    bodies = {}
    saved = {}
    for _, job, entry in replay.paths(replay.inputs(reports)):
        trial = job[1][2]
        clock = entry["run"]["clock"]
        if saved.setdefault(clock, trial.start) != trial.start or (-trial.start) % 32 != clock:
            raise ValueError("Conflicting orientation")
        if clock in bodies:
            continue
        active, whole, _, _, _ = bench.machine(trial)
        a, b = whole.driver, whole.follower
        count = len(active.driver.atoms)
        if not np.array_equal(active.driver.atoms.xyz, a.atoms.xyz[:count]) or not np.array_equal(
            active.driver.atoms.numbers, a.atoms.numbers[:count]
        ):
            raise ValueError("Active sites out of order")
        bodies[clock] = gg.Shaft(a.atoms.numbers, a.atoms.xyz, a.bonds, count)
        common = bodies.setdefault(
            gg.FOLLOWER, gg.Shaft(b.atoms.numbers, b.atoms.xyz, b.bonds, len(b.atoms))
        )
        if any(
            not np.array_equal(x, y)
            for x, y in (
                (common.number, b.atoms.numbers),
                (common.xyz, b.atoms.xyz),
                (common.bonds, b.bonds),
            )
        ):
            raise ValueError("Different output geometry")
    keys = (*gg.CLOCKS, gg.FOLLOWER)
    if set(bodies) != set(keys):
        raise ValueError("Missing orientation")
    return {k: bodies[k] for k in keys}


def store(pkg, scratch, bodies):
    names = ["sites", "bonds"]
    totals = [0, 0]
    with ExitStack() as handles:
        writers = [
            handles.enter_context(
                pq.ParquetWriter(
                    scratch / (k + ".parquet"),
                    sch,
                    compression="zstd",
                    compression_level=6,
                    use_dictionary=["clock", "atomic_number"] if k == "sites" else ["clock"],
                    use_byte_stream_split=["x_angstrom", "y_angstrom", "z_angstrom"]
                    if k == "sites"
                    else False,
                )
            )
            for k, sch in zip(names, (gg.SITES, gg.BONDS), strict=True)
        ]
        for key in (*gg.CLOCKS, gg.FOLLOWER):
            for j, table in enumerate(bodies[key].tables(key)):
                writers[j].write_table(table, row_group_size=len(table))
                totals[j] += len(table)
    for name, count in zip(names, totals, strict=True):
        pkg.table(name, "train", scratch / (name + ".parquet"), rows=count)
    return dict(zip(names, totals, strict=True))


def match(assembly, bodies, *, exact):
    if bodies.keys() != assembly.bodies.keys():
        raise ValueError("Different shaft identities")
    largest = 0.0
    for key, expected in bodies.items():
        other = assembly.bodies[key]
        if (
            expected.active != other.active
            or not np.array_equal(other.number, expected.number)
            or not np.array_equal(other.bonds, expected.bonds)
        ):
            raise ValueError("Different atom order or connectivity")
        largest = max(largest, float(abs(other.xyz - expected.xyz).max()))
    if largest > (0 if exact else 1e-11):
        raise ValueError("Different coordinates")
    return largest
