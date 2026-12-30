"""Construct histories from the already released initial pulses and the two new studies."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import history_states as st
from atompile.fetch import digest

from . import signal_rows as common
from .body_archive import FLOAT, INT, LONG, TEXT, VECTOR, compressed, encoded

h, original, p = st.h, st.prior, common.p
R, C = p.R, p.C
RULES = pa.schema(dict(source=TEXT, limits_json=TEXT, recovery_json=TEXT, plan_json=TEXT))
DRAWINGS = pa.schema(
    dict(
        drawing=TEXT,
        atomic_numbers=pa.list_(INT),
        positions_angstrom=VECTOR,
        bond_index=pa.list_(pa.list_(INT, 2)),
    )
)
TRIALS = pa.schema(
    dict(
        history=TEXT,
        drawing=TEXT,
        study=TEXT,
        gear=TEXT,
        carbon_sha256=TEXT,
        step=TEXT,
        sector=INT,
        torque_pN_nm=INT,
        initial=TEXT,
        trigger=TEXT,
        changed=TEXT,
        first_origin=LONG,
        first_branches=LONG,
        branch_count=INT,
        first_pulse=LONG,
        pulse_count=INT,
        first_path=LONG,
        stop=TEXT,
        header_json=TEXT,
        origin_json=TEXT,
        knots_json=TEXT,
    )
)
PULSES = pa.schema(
    dict(
        history=TEXT,
        drawing=TEXT,
        arm=TEXT,
        index=INT,
        sector=INT,
        torque_pN_nm=INT,
        start_sha256=TEXT,
        state_sha256=TEXT,
        status=TEXT,
        energy_eV=FLOAT,
        along=FLOAT,
        off_axis=FLOAT,
        record_json=TEXT,
    )
)
SAMPLES = pa.schema(
    dict(
        history=TEXT,
        drawing=TEXT,
        index=INT,
        state_sha256=TEXT,
        energy_eV=FLOAT,
        progress=FLOAT,
        maximum_A=FLOAT,
        off_axis=FLOAT,
        tangential_eV_A=FLOAT,
        constraint_eV_A=FLOAT,
        internal_eV=FLOAT,
        forward_eV=FLOAT,
        reverse_eV=FLOAT,
        opposite_eV=FLOAT,
        record_json=TEXT,
    )
)
STATES = pa.schema(
    dict(
        history=TEXT,
        step=TEXT,
        index=INT,
        sector=INT,
        torque_pN_nm=INT,
        energy_eV=FLOAT,
        **common.FIELDS,
    )
)


def inputs():
    recovery = p.report("rim-recovery")
    plan = p.report("shape-change-plan")
    src = {
        str(R / (key + ".json")): digest(R / (key + ".json"))
        for key in ("rim-release-plan", "rim-release-audit", "rim-recovery")
    }
    if (
        plan["study"] != digest(C / "shape-change.json")
        or plan["runner"] != digest(Path("scripts/workshop/shape_change.py"))
        or plan["sources"][h.paths.__name__] != digest(Path(h.paths.__file__))
        or p.report("rim-responses-dataset")["sha256"] != h.ORIGINAL
        or plan["base"] != digest(C / "rim-reversal.json")
        or any(
            json.loads((C / (name + ".json")).read_bytes())["source"] != src
            for name in ("rim-reversal", "shape-change")
        )
    ):
        raise ValueError("Wrong endpoint source")
    limits = json.loads((C / "sector-flex.json").read_bytes())["limits"]
    selected = {key + "." + step: v for (key, step), v in h.pulses.select(recovery).items()}
    if set(plan["trials"]) != set(selected) or len(selected) != h.N:
        raise ValueError("Changed population")
    fixed = dict(
        source=h.ORIGINAL,
        limits_json=encoded(limits),
        recovery_json=encoded(recovery),
        plan_json=encoded(plan),
    )
    return fixed, limits, plan["trials"], selected


def ancestry(items):
    """Check the drawing, A, the trigger and the released B against the first reports."""
    plan = p.report("rim-release-plan")["records"]
    audit = p.report("rim-release-audit")["states"]
    prior = {
        study: p.report("sector-" + source + "-audit")["states"]
        for study, source in (("direct", "flex"), ("restarted", "restarts"))
    }
    for uid, item in items.items():
        key = item["study"] + "." + item["gear"]
        step = item["step"]
        ref = plan[key]
        zero, loads = h.pulses.r.access(prior[item["study"]][item["gear"]]["record"], item["study"])
        origin = dict(
            A=dict(record=zero, audit=None, failure=None),
            push=dict(record=loads[step], audit=None, failure=None),
            B=audit[key][step],
        )
        if (
            uid != key + "." + step
            or ref["carbon"] != item["carbon_sha256"]
            or ref["zero"] != item["initial"]
            or ref["states"][step] != item["trigger"]
            or origin != json.loads(item["origin_json"])
        ):
            raise ValueError("Changed preparation history")


def origins(db, headers, limits, selected):
    """Reread the exact released A, trigger and B arrays once for each source drawing."""
    if db.sha256 != h.ORIGINAL or original.conditions(db)["sector-flex"]["limits"] != limits:
        raise ValueError("Unexpected original archive")
    lattice = original.e.sector_tables.Stock.read(db)
    drawings, starts = {}, {}
    for study in original.PREVIOUS:
        for parent in original.trials(db, study):
            prefix = study + "." + parent["id"] + "."
            names = [key for key in headers if key.startswith(prefix)]
            if not names:
                continue
            rows = list(original.e.subset(db, "readings", parent))
            readings = original.readings(parent, rows)
            releases = {
                b.record["step"]: (a, b, c)
                for a, b, c in original.releases(db, parent, stock=lattice)
            }
            for uid in names:
                tag = uid[len(prefix) :]
                j, n = map(int, tag.split("."))
                triple = releases[tag]
                rotor = triple[0].rotor
                key = h.signals.identity(rotor)
                if key not in drawings:
                    drawings[key] = dict(
                        drawing=key,
                        **{
                            k: np.asarray(rotor[k]).tolist()
                            for k in ("atomic_numbers", "positions_angstrom", "bond_index")
                        },
                    )
                ref = {
                    k: readings[source]
                    for k, source in zip(h.ORIGIN, ("zero", tag, tag + ".off"), strict=True)
                }
                item = dict(
                    history=uid,
                    study=study,
                    gear=parent["id"],
                    carbon_sha256=parent["carbon_sha256"],
                    step=tag,
                    sector=j,
                    torque_pN_nm=n,
                    drawing=key,
                    initial=triple[0].record["state_sha256"],
                    trigger=triple[1].record["state_sha256"],
                    changed=triple[2].record["state_sha256"],
                    origin_json=encoded(ref),
                    header_json=encoded(headers[uid]),
                )
                if uid in starts or h.origin(item, limits)[1] != selected[uid]:
                    raise ValueError("Changed zero or missed transition")
                starts[uid] = (item, tuple(point.data for point in triple))
    if set(starts) != set(headers):
        raise ValueError("Missing initial states")
    ancestry({k: v[0] for k, v in starts.items()})
    return drawings, starts


def metadata():
    fixed, limits, headers, selected = inputs()
    ref = p.report("rim-reversal")
    path = p.report("shape-change")
    if (
        ref["study"] != digest(C / "rim-reversal.json")
        or ref["analysis"] != digest(Path(h.pulses.__file__))
        or ref["source"] != digest(Path("scripts/workshop/reverse_rim.py"))
        or path["plan"] != digest(R / "shape-change-plan.json")
        or digest(R / "rim-reversal.json.gz") != ref["raw"]
        or digest(R / "shape-change.json.gz") != path["samples"]
    ):
        raise ValueError("Wrong reversal or path observations")
    pulses = compressed(R / "rim-reversal.json.gz", 12_000_000)
    curves = compressed(R / "shape-change.json.gz", 9_000_000)
    if set(pulses) != set(curves) or set(curves) != set(headers):
        raise ValueError("Changed matched cases")
    return fixed, limits, headers, selected, pulses, curves


def attach(item, arms, samples, limits, offset):
    branches = list(h.pulse_rows(item, arms, limits))
    rowlist = []
    for row in branches:
        entry = arms[row["arm"]][row["index"]]
        rowlist.append(dict(**row, record_json=encoded(entry)))
    h.knot_checks(samples, json.loads(item["header_json"]))
    stop = samples.get("failure")
    series = {}
    for phase in h.paths.PATHS:
        curve = samples["curves"][phase] if stop is None else []
        series[phase] = (
            [
                dict(**row, record_json=encoded(curve[row["index"]]))
                for row in h.sample_rows(item, curve)
            ]
            if curve
            else []
        )
    sizes = dict(
        origin=3,
        pulse=sum(v["state_sha256"] is not None for v in branches),
        branches=len(branches),
        path=len(series["bent"]),
    )
    info = dict(
        **item,
        stop=stop,
        knots_json=encoded(samples["knots"]) if stop is None else None,
        branch_count=sizes["branches"],
        pulse_count=sizes["pulse"],
        **{"first_" + k: offset[k] for k in sizes},
    )
    offset.update(sizes)
    return info, rowlist, series


def scalars(fixed, limits, headers, drawings, items, arms, curves):
    """Serialise every stop and invalid point as well as the two successful path types."""
    cursor = Counter()
    trials = []
    branches = []
    samples = {name: [] for name in h.paths.PATHS}
    for uid in headers:
        trial, more, series = attach(items[uid], arms[uid], curves[uid], limits, cursor)
        trials.append(trial)
        branches.extend(more)
        for name in samples:
            samples[name].extend(series[name])
    for table, split, rows, schema in [
        ("rules", "settings", [fixed], RULES),
        ("rotors", "geometry", [drawings[k] for k in sorted(drawings)], DRAWINGS),
        ("trials", "histories", trials, TRIALS),
        ("pulses", "branches", branches, PULSES),
        *(("samples", name, values, SAMPLES) for name, values in samples.items() if values),
    ]:
        yield table, split, common.table(rows, schema)


def values(root, relative, n, record):
    if not isinstance(relative, Path) or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid state key")
    path = root / relative
    if path.resolve() != path or not path.is_file() or path.stat().st_size != 48 * n:
        raise ValueError("Unexpected state")
    return st.gear_states.array(n, path.read_bytes(), record["state_sha256"])


def point(item, step, index, sector, load, record, data):
    row = dict(
        history=item["history"],
        drawing=item["drawing"],
        step=step,
        index=index,
        sector=sector,
        torque_pN_nm=load,
        energy_eV=record["energy_eV"],
        state_sha256=record["state_sha256"],
    )
    st.gear_states.array(len(data), data.astype("<f8", copy=False).tobytes(), row["state_sha256"])
    return row, data


def reference(item, triple):
    records = json.loads(item["origin_json"])
    for index, (step, data) in enumerate(zip(h.ORIGIN, triple, strict=True)):
        record = records[step]["record"]
        yield point(item, step, index, item["sector"], record["nominal_pN_nm"], record, data)


def branches(root, item, arms):
    n = json.loads(item["header_json"])["sites"]
    prefix = Path("rim-reversal") / "measure" / item["history"]
    for arm in h.pulses.schedule(item["step"]):
        for index, v in enumerate(arms[arm]):
            obs = v["record"]
            if obs is None:
                continue
            name = f"{v['sector']}.{arm}.{index}.bin"
            data = values(root, prefix / name, n, obs)
            yield point(item, arm, index, v["sector"], v["load"], obs, data)


def array_table(pairs):
    if not pairs:
        raise ValueError("Empty shard")
    small, data = zip(*pairs, strict=True)
    starts = np.cumsum([0, *(len(z) for z in data)], dtype=np.int32)
    values = np.concatenate(data)

    def vector(col):
        content = pa.array(values[:, col : col + 3].ravel(), type=FLOAT)
        return pa.ListArray.from_arrays(starts, pa.FixedSizeListArray.from_arrays(content, 3))

    arrays = []
    for field in STATES:
        if field.name in ("positions_angstrom", "forces_eV_A"):
            arrays.append(vector(0 if field.name == "positions_angstrom" else 3))
        else:
            arrays.append(pa.array([row[field.name] for row in small], type=field.type))
    return pa.Table.from_arrays(arrays, schema=STATES)
