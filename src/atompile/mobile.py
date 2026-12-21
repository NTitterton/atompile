"""Export matched mobile-atom and rigid trajectories for analysis, outside model selection."""

from __future__ import annotations

import json
import tempfile
from contextlib import ExitStack
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import dynamics, flexible, interface, policy_windows, segment_audit
from nanollm.gears.parts import REFERENCE
from nanollm.gears.segment_run import Plan

from .fetch import atomic_json, digest

TEXT, INT, REAL = pa.string(), pa.int32(), pa.float64()
VECTOR = pa.list_(REAL)
MATRIX = pa.list_(VECTOR)
SPLIT = "diagnostic"
BEAM_STUDIES = {
    "search": "armijo-spring",
    "opened": "open-interface",
    "fast": "open-interface",
    "collision": "open-interface",
}
BASE = dict(split=TEXT, study=TEXT, design=TEXT, pair_sha256=TEXT)
KEY = dict(**BASE, plan=TEXT, stage=TEXT, step=INT)
TOPOLOGY = pa.schema(
    dict(
        **BASE,
        program=pa.list_(TEXT),
        driver_edit=INT,
        follower_edit=INT,
        registration=REAL,
        driver_id=TEXT,
        follower_id=TEXT,
        driver_count=INT,
        atomic_numbers=pa.list_(pa.int8()),
        source_index=pa.list_(INT),
        reference_index=pa.list_(INT),
        bond_index=pa.list_(pa.list_(INT)),
        cap_bond_source=pa.list_(pa.list_(INT)),
        cap_bond_reference=pa.list_(pa.list_(INT)),
        bushing=pa.list_(pa.bool_()),
        constrained=pa.list_(pa.bool_()),
        positions_body_angstrom=MATRIX,
        initial_rigid_angstrom=MATRIX,
        relaxed_angstrom=MATRIX,
        start_ps=REAL,
        span_angstrom=REAL,
        axial_angstrom=REAL,
        load_pn_nm=REAL,
        pitch_ps=REAL,
        drive_rad_ps=REAL,
        output_rad_ps=REAL,
        motion_sha256=TEXT,
    )
)
FRAMES = pa.schema(
    dict(
        **KEY,
        time_ps=REAL,
        positions_angstrom=MATRIX,
        velocities_angstrom_ps=MATRIX,
        forces_ev_angstrom=MATRIX,
        driver_twist_deg=REAL,
        follower_twist_deg=REAL,
        minimum_gap_angstrom=REAL,
        longest_bond_angstrom=REAL,
        over_cutoff=INT,
        extended_bond_ids=pa.list_(INT),
        extended_lengths_angstrom=VECTOR,
        nearby_ch=pa.list_(pa.list_(INT)),
        nearby_ch_angstrom=VECTOR,
        checkpoint_sha256=TEXT,
    )
)
SCALARS = tuple(dict.fromkeys((*flexible.COLUMNS, *flexible.HEAT_COLUMNS)))
STEPS = pa.schema(dict(**KEY, **dict.fromkeys(SCALARS, REAL)))
RIGID = pa.schema(dict(**BASE, step=INT, **dict.fromkeys(dynamics.COLUMNS, REAL)))
SCHEMAS = dict(
    mobile_topology=TOPOLOGY, mobile_frames=FRAMES, mobile_steps=STEPS, rigid_control=RIGID
)


def matrix(value):
    xyz = np.ascontiguousarray(value, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Incomplete coordinates")
    vectors = pa.ListArray.from_arrays(
        np.arange(0, xyz.size + 1, 3, dtype=np.int32), pa.array(xyz.ravel())
    )
    return pa.ListArray.from_arrays(pa.array([0, len(xyz)], type=INT), vectors)


def table(schema, fields):
    """A single complete simulation frame. Never distribute a structure over multiple rows."""
    if set(fields) != set(schema.names):
        raise ValueError("Missing or unknown field")
    cols = [
        matrix(fields[f.name]) if f.type == MATRIX else pa.array([fields[f.name]], type=f.type)
        for f in schema
    ]
    return pa.Table.from_arrays(cols, schema=schema)


def series(schema, tags, values):
    n = len(values["time_ps"])
    cols = {}
    if not set(values) <= set(schema.names) or n < 2:
        raise ValueError("Unknown columns or empty history")
    for f in schema:
        k = f.name
        if k in values:
            if len(values[k]) != n or not np.isfinite(values[k]).all():
                raise ValueError("Unexpected measured column")
            cols[k] = pa.array(values[k], type=f.type)
        elif k == "step":
            cols[k] = pa.array(np.arange(n, dtype=np.int32))
        elif k in tags:
            cols[k] = pa.repeat(pa.scalar(tags[k], type=f.type), n)
        else:
            cols[k] = pa.nulls(n, type=f.type)
    return pa.Table.from_pydict(cols, schema=schema)


def reference_indices(source, n, caps, mapping):
    """Resolve per-rotor indices against the exact parent CAD group if it is an assembly."""
    dest = source.copy()
    edges = caps.copy()
    if mapping is not None:
        offset = 0
        for cut, original in zip((slice(None, n), slice(n, None)), mapping, strict=True):
            indices = source[cut]
            kept = indices >= 0
            dest[cut][kept] = original[indices[kept]]
            count = int((~kept).sum())
            edges[offset : offset + count] = original[caps[offset : offset + count]]
            offset += count
        if offset != len(caps):
            raise ValueError("Unexpected number of hydrogen caps")
    return dest, edges


def distances(frame, x, count):
    """Distances at saved frames only. Keep local edge IDs and non-parent H-C contacts."""
    i, j = frame.bonds.T
    totals = frame.numbers[i] + frame.numbers[j]
    if not np.isin(totals, [7, 12]).all():
        raise ValueError("Unexpected edge type")
    r = np.linalg.norm(x[i] - x[j], axis=1)
    extended = np.flatnonzero(r >= np.where(totals == 12, 2.0, 1.8))
    if len(extended) != count:
        raise ValueError("Mismatched edge count")
    pairs = np.asarray(interface.nonparent(frame, x), dtype=np.int32).reshape(-1, 2)
    nearby = np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1)
    return dict(
        extended_bond_ids=extended.tolist(),
        extended_lengths_angstrom=r[extended].tolist(),
        nearby_ch=pairs.tolist(),
        nearby_ch_angstrom=nearby.tolist(),
    )


def changes(frame, rows):
    """Track affected CAD edges at the sample times without assuming chemical bond order."""
    if not rows or rows[0][0] != 0 or any(left[0] >= right[0] for left, right in pairwise(rows)):
        raise ValueError("Expected a time-ordered trajectory")
    events = {}
    for t, data in rows:
        for idx, length in zip(
            data["extended_bond_ids"], data["extended_lengths_angstrom"], strict=True
        ):
            events.setdefault(idx, []).append((t, length))
    result = []
    for idx, records in sorted(events.items()):
        pair = frame.bonds[idx]
        result.append(
            dict(
                edge=idx,
                indices=pair.tolist(),
                source_indices=frame.source[pair].tolist(),
                elements=frame.numbers[pair].tolist(),
                bushing=frame.bushing[pair].tolist(),
                first_ps=records[0][0],
                last_ps=records[-1][0],
                snapshots=len(records),
                peak_angstrom=max(length for _, length in records),
                at_last_frame=records[-1][0] == rows[-1][0],
            )
        )
    return result


class Sink:
    def __init__(self, writers, name, study):
        self.writers = writers
        self.name = name
        self.study = study
        self.rows = {k: 0 for k in SCHEMAS}

    def write(self, kind, chunk):
        self.writers[kind].write_table(chunk, row_group_size=32768)
        self.rows[kind] += chunk.num_rows

    def geometry(self, root, frame, record, x, trace, relaxed):
        self.frame = frame
        self.base = dict(
            split=SPLIT, study=self.study, design=self.name, pair_sha256=digest(root / "pair.json")
        )
        src_record = record["source"]
        program = src_record["program"]
        if len(program) != 5:
            raise ValueError("Unexpected design provenance")
        origin = src_record.get("study")
        if self.study in ("fast", "collision"):
            if (
                origin != "speed-window"
                or program[:2] != {"tips": [12, 963], "intact": [0, 0]}.get(self.name)
                or program[2:] != [79.75, 6, 0]
            ):
                raise ValueError("Wrong surface masks for speed window")
        elif (origin == "tooth") != (self.study in BEAM_STUDIES) or origin == "speed-window":
            raise ValueError("Unexpected design provenance")
        check_preparation(self.study, relaxed)
        mapping = None
        if self.study in BEAM_STUDIES:
            from nanollm.gears.beam import recover

            beam = recover()
            mapping = (beam.driver_ids, beam.follower_ids)
            if any(
                p.origin != beam.mesh.driver.origin
                for p in (frame.pair.driver, frame.pair.follower)
            ):
                raise ValueError("Unexpected beam assembly")
        with np.load(root / "geometry.npz", allow_pickle=False) as f:
            src = f["source_index"]
            cap = np.vstack((f["driver_caps"], f["follower_caps"]))
            if len(cap) != np.count_nonzero(src < 0):
                raise ValueError("Missing hydrogen provenance")
            ref, edges = reference_indices(src, frame.split, cap, mapping)
            item = dict(
                **self.base,
                program=src_record.get("codes"),
                driver_edit=program[0],
                follower_edit=program[1],
                registration=record["placement"]["clock"],
                driver_id=frame.pair.driver.origin,
                follower_id=frame.pair.follower.origin,
                driver_count=frame.split,
                atomic_numbers=frame.numbers,
                source_index=src.astype(np.int32),
                reference_index=ref.astype(np.int32),
                bond_index=frame.bonds.tolist(),
                cap_bond_source=cap.tolist(),
                cap_bond_reference=edges.tolist(),
                bushing=frame.bushing,
                constrained=frame.fixed,
                positions_body_angstrom=f["body_angstrom"],
                initial_rigid_angstrom=frame.xyz,
                relaxed_angstrom=x,
                start_ps=relaxed["recipe"]["start_ps"],
                span_angstrom=frame.pose[2],
                axial_angstrom=frame.pose[3],
                load_pn_nm=frame.load,
                pitch_ps=frame.pitch,
                drive_rad_ps=frame.speed[0],
                output_rad_ps=frame.speed[1],
                motion_sha256=record["files"]["motion.npy"],
            )
        self.write("mobile_topology", table(TOPOLOGY, item))
        self.write(
            "rigid_control",
            series(RIGID, self.base, segment_audit.columns(trace, dynamics.COLUMNS)),
        )

    def receiver(self, plan, stage):
        self.events = []

        def checkpoint(state, v, obs, sha):
            edges = distances(self.frame, state.x, obs["over_cutoff"])
            self.events.append((state.step * plan.dt, edges))
            item = dict(
                **self.base,
                plan=plan.name,
                stage=stage,
                step=state.step,
                time_ps=state.step * plan.dt,
                positions_angstrom=state.x,
                velocities_angstrom_ps=v,
                forces_ev_angstrom=state.f,
                driver_twist_deg=obs["driver_twist_deg"],
                follower_twist_deg=obs["follower_twist_deg"],
                minimum_gap_angstrom=obs["minimum_gap_angstrom"],
                longest_bond_angstrom=obs["longest_bond_angstrom"],
                over_cutoff=obs["over_cutoff"],
                **edges,
                checkpoint_sha256=sha,
            )
            self.write("mobile_frames", table(FRAMES, item))

        return checkpoint

    def curve(self, plan, stage, data, stats):
        expected = flexible.HEAT_COLUMNS if stage == "bath" else flexible.COLUMNS
        if set(data) != set(expected) or len(data["time_ps"]) != stats["steps"] + 1:
            raise ValueError("Incomplete trajectory")
        if len(self.events) != stats["saved_frames"]:
            raise ValueError("Missing edge measurements")
        stats["extended_edges"] = changes(self.frame, self.events)
        tags = dict(**self.base, plan=plan.name, stage=stage)
        self.write("mobile_steps", series(STEPS, tags, data))


def contrast(left, right):
    keys = (
        "peak_net_contact_nn",
        "peak_mean_0p1ps_contact_nn",
        "mean_contact_nn",
        "output_travel_deg",
        "max_relative_phase_teeth",
    )

    def difference(x, y):
        return {k: x[k] - y[k] for k in keys}

    out = {"rigid": difference(left["rigid"], right["rigid"])}
    for name, stages in left["trials"].items():
        if "driven" in stages and "driven" in right["trials"][name]:
            out[name] = difference(stages["driven"], right["trials"][name]["driven"])
    return out


def build(root, folder, dest, cfg, *, subset=None, limit=None):
    if dest.exists():
        raise FileExistsError("Choose a new mobile segment folder")
    names = cfg["pairs"]
    options = {p["name"]: Plan(**p) for p in cfg["plans"]}
    plans = list(options.values()) if not subset else [options[name] for name in subset]
    if len({p.name for p in plans}) != len(plans) or len(names) != 2 or names[0] == names[1]:
        raise ValueError("Require two different designs with identical integration plans")
    for key in names:
        if not key.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Unsafe pair name")
    dest.parent.mkdir(exist_ok=True, parents=True)
    complete = not subset and limit is None
    results, counts = {}, {}
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".motion-") as temp:
        tmp = Path(temp) / "tables"
        tmp.mkdir()
        with ExitStack() as stack:
            writers = {
                k: stack.enter_context(
                    pq.ParquetWriter(tmp / (k + ".parquet"), schema, compression="zstd")
                )
                for k, schema in SCHEMAS.items()
            }
            for name in names:
                sink = Sink(writers, name, cfg.get("study", "manual"))
                results[name] = segment_audit.study(
                    root / name, folder / name, cfg["start_ps"], plans, sink=sink, limit=limit
                )
                counts[name] = sink.rows
        files = {}
        for key in SCHEMAS:
            path = tmp / (key + ".parquet")
            n = pq.ParquetFile(path).metadata.num_rows
            if n != sum(rows[key] for rows in counts.values()):
                raise ValueError("Missing segment rows")
            files[key] = dict(rows=n, sha256=digest(path), bytes=path.stat().st_size)
        a, b = names
        report = dict(
            version="mobile-v1",
            complete=complete,
            reference=digest(REFERENCE),
            source=cfg,
            plans=[asdict(p) for p in plans],
            limit=limit,
            rows=counts,
            files=files,
            designs=results,
            contrast=dict(left=a, right=b, left_minus_right=contrast(results[a], results[b])),
            exporter_sha256=digest(Path(__file__)),
            interface_sha256=digest(Path(interface.__file__)),
            replay_sha256=digest(Path(segment_audit.__file__)),
        )
        if complete:
            validate(report)
        atomic_json(tmp / "manifest.json", report)
        tmp.rename(dest)
    return report


def check_preparation(study, relaxation):
    if study != "manual" and study not in BEAM_STUDIES and study not in policy_windows.CENTERS:
        raise ValueError("Unexpected study")
    expected = "open-interface" if study in policy_windows.CENTERS else BEAM_STUDIES.get(study)
    if relaxation.get("preparation", {}).get("algorithm") != expected:
        raise ValueError("Incorrect relaxation for the study")
    if expected == "open-interface":
        summary = relaxation["separation"]
        if len(summary["input_pairs"]) != 8 or summary["seed"]["within_cutoff"]:
            raise ValueError("Incorrect interface separation")


def check_window(conf, designs):
    """Check the shared full turn or the interval preceding the first intact collision."""
    settings = conf["protocol"]
    pairs = conf["pairs"]
    rows = conf["screen"]
    stages = [r["pitch_ps"] for r in rows]
    eligible = [all(r["results"][p]["simulation"]["accurate"] for p in pairs) for r in rows]
    if not rows:
        raise ValueError("Missing speed experiments")
    if conf.get("study") == "collision":
        candidates = [
            r
            for r in rows
            if r["results"]["tips"]["simulation"]["admissible"]
            and r["results"]["intact"]["simulation"]["status"] == "collision"
            and 6
            <= r["results"]["intact"]["simulation"]["elapsed_ps"]
            <= r["results"]["tips"]["simulation"]["elapsed_ps"]
        ]
        if not candidates:
            raise ValueError("Missing common collision interval")
        chosen = candidates[0]
        start = chosen["results"]["intact"]["simulation"]["elapsed_ps"] - 6.0
    else:
        chosen = rows[-1]
        if not 0 <= conf["peak_ps"] <= 16 * stages[-1]:
            raise ValueError("Invalid intact reaction time")
        start = max(0, min(16 * stages[-1] - 6, round(conf["peak_ps"]) - 3))
    if (
        settings["version"] != "speed-window-v1"
        or not stages
        or pairs != ["tips", "intact"]
        or settings["masks"] != {"tips": [12, 963], "intact": [0, 0]}
        or settings["plans"] != conf["plans"]
        or stages != settings["pitch_order_ps"][: len(stages)]
        or eligible != [False] * (len(stages) - 1) + [True]
        or conf["selected_ps"] != chosen["pitch_ps"]
        or conf["start_ps"] != start
        or any(designs[p]["pair_sha256"] != chosen["results"][p]["sha256"] for p in pairs)
    ):
        raise ValueError("Inconsistent high-speed window")


def validate(info):
    if info["source"].get("study") in ("fast", "collision"):
        check_window(info["source"], info["designs"])
    if info["source"].get("study") in policy_windows.CENTERS:
        policy_windows.validate(info["source"], info["designs"])
    plans = [Plan(**v) for v in info["source"]["plans"]]
    names = info["source"]["pairs"]
    if (
        info["version"] != "mobile-v1"
        or not info["complete"]
        or info["limit"] is not None
        or info["plans"] != [asdict(p) for p in plans]
        or set(info["files"]) != set(SCHEMAS)
        or set(info["designs"]) != set(names)
        or len(names) != 2
        or len(set(names)) != 2
    ):
        raise ValueError("Incomplete mobile study")
    for name, record in info["designs"].items():
        check_preparation(info["source"].get("study", "manual"), record.get("relaxation", {}))
        steps = 0
        frames = 0
        if set(record["trials"]) != {p.name for p in plans}:
            raise ValueError("Missing plan")
        for plan in plans:
            stages = record["trials"][plan.name]
            expected = {"driven": plan.duration_ps}
            if plan.kelvin:
                expected["bath"] = plan.heat_ps
            if set(expected) != set(stages):
                raise ValueError("Missing thermal preparation or driven stage")
            for k, dt in expected.items():
                stage = stages[k]
                if (
                    not stage["complete"]
                    or stage["steps"] != plan.steps(dt)
                    or stage["saved_frames"] != round(dt / 0.1) + 1
                ):
                    raise ValueError("Incomplete checkpoint sequence")
                frames += stage["saved_frames"]
                steps += stage["steps"] + 1
        counts = info["rows"][name]
        if (
            counts["mobile_steps"] != steps
            or counts["mobile_frames"] != frames
            or counts["mobile_topology"] != 1
        ):
            raise ValueError("Mobile table sizes disagree")
        if counts["rigid_control"] < 2:
            raise ValueError("Missing rigid trajectory")


def add_release(package, folder, reference):
    src = folder / "manifest.json"
    meta = json.loads(src.read_bytes())
    validate(meta)
    study = meta["source"].get("study", "manual")
    if study != "manual" and study not in BEAM_STUDIES and study not in policy_windows.CENTERS:
        raise ValueError("Unexpected study")
    if digest(reference) != meta["reference"]:
        raise ValueError("Different parent CAD")
    for part, schema in SCHEMAS.items():
        f = folder / (part + ".parquet")
        data = pq.ParquetFile(f)
        proof = meta["files"][part]
        labels = data.read(columns=["design", "study", "split", "pair_sha256"]).to_pydict()
        if (
            data.schema_arrow != schema
            or set(labels["study"]) != {study}
            or set(labels["split"]) != {SPLIT}
            or f.stat().st_size != proof["bytes"]
            or set(labels["design"]) != set(meta["designs"])
        ):
            raise ValueError("Unexpected mobile data")
        for name, stats in meta["designs"].items():
            selected = [
                s for n, s in zip(labels["design"], labels["pair_sha256"], strict=True) if n == name
            ]
            if len(selected) != meta["rows"][name][part] or set(selected) != {stats["pair_sha256"]}:
                raise ValueError("Different source machine")
        package.table(
            part, SPLIT, f, key=study + ".parquet", rows=proof["rows"], sha256=proof["sha256"]
        )
    package.add(src, "provenance/mobile-" + study + ".json")
