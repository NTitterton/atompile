"""Portable matched cycle panel and actual atom graphs of the four large rotor variants."""

from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import large as lab
from nanollm.gears import moving, retrofit, tournament
from nanollm.synthesis import outcomes

from .fetch import atomic_json, digest

TEXT, COUNT, REAL, FLAG = pa.string(), pa.int32(), pa.float64(), pa.bool_()
PLAN = Path("configs/large.json")
MOTION = pa.schema(
    dict(
        design=TEXT,
        setup=COUNT,
        resolution=TEXT,
        driver_edit=COUNT,
        follower_edit=COUNT,
        start=COUNT,
        clock=COUNT,
        span_angstrom=REAL,
        axial_angstrom=REAL,
        pitch_ps=COUNT,
        load_pn_nm=COUNT,
        dt_ps=REAL,
        requested_pitches=COUNT,
        sigma_multiplier=REAL,
        support_nn=REAL,
        status=TEXT,
        reason=TEXT,
        steps=COUNT,
        accurate=FLAG,
        admissible=FLAG,
        utility=REAL,
        **dict.fromkeys(moving.METRICS, REAL),
        credit=REAL,
        sha256=TEXT,
    )
)
PART = pa.schema(
    dict(
        rotor=TEXT,
        edit=COUNT,
        source=TEXT,
        recipe=pa.list_(TEXT),
        atomic_numbers=pa.list_(pa.int8()),
        positions_angstrom=pa.list_(pa.list_(REAL)),
        bond_index=pa.list_(pa.list_(COUNT)),
        retained=pa.list_(COUNT),
        cap_edges=pa.list_(pa.list_(COUNT)),
        removed=pa.list_(COUNT),
        inertia_amu_a2=REAL,
    )
)
TABLES = {"large_cycles": ("diagnostic", MOTION), "large_parts": ("reference", PART)}


def variants(plan):
    for idx, k in enumerate(plan["pair"].split("-")):
        for i in sorted({p[idx] for p in plan["cuts"].values()}):
            v = retrofit.variants(k)[i]
            yield dict(
                rotor=k,
                edit=i,
                source=v.part.origin,
                recipe=list(v.recipe),
                atomic_numbers=v.part.atoms.numbers.tolist(),
                positions_angstrom=v.part.atoms.xyz.tolist(),
                bond_index=v.part.bonds.tolist(),
                retained=v.retained.tolist(),
                cap_edges=v.caps.tolist(),
                removed=v.removed.tolist(),
                inertia_amu_a2=v.part.inertia,
            )


def credit(m):
    return m["delivery_fraction"] if m["admissible"] else 0.0


def record(row, plan):
    t, m, move = row["task"], row["metrics"], row["move"]
    c = t["case"]
    return dict(
        design=t["arm"],
        setup=t["setup"],
        resolution="fine" if t["fine"] else "regular",
        driver_edit=move[0],
        follower_edit=move[1],
        start=c["start"],
        clock=(move[4] - c["start"]) % 32,
        span_angstrom=move[2] + c["span_delta"],
        axial_angstrom=move[3] + c["axial_delta"],
        pitch_ps=c["pitch_ps"],
        load_pn_nm=c["load_pn_nm"],
        dt_ps=plan["dt"] / (1 + t["fine"]),
        requested_pitches=plan["pitches"],
        sigma_multiplier=c["scale"],
        support_nn=plan["duty"]["support"],
        status=m["status"],
        reason=m.get("reason"),
        steps=m["steps"],
        accurate=m["accurate"],
        admissible=m["admissible"],
        utility=m["utility"],
        **{k: m.get(k) for k in moving.METRICS},
        credit=credit(m),
        sha256=row["digest"],
    )


def recover(row, task, plan, key, lookup):
    move = lookup[task["arm"]]
    pair = retrofit.mesh(plan["pair"], tuple(move[:2]))
    m = {k: row[k] for k in ("status", "steps", "admissible", "accurate", "utility")}
    if row["status"] == "unseated":
        m["reason"] = row["reason"]
    else:
        m.update(mesh=pair.key, cold_start=False)
        for k in (
            "clock",
            "span_angstrom",
            "axial_angstrom",
            "pitch_ps",
            "load_pn_nm",
            "dt_ps",
            "requested_pitches",
            "sigma_multiplier",
            *moving.METRICS,
        ):
            m[k] = row[k]
    original = dict(recipe=key, task=task, move=move, metrics=m, digest=row["sha256"])
    lab.validate(original, key, task, plan, move, pair.key)
    if record(original, plan) != row:
        raise ValueError("Changed large-rotor measurement or condition")
    return original


def estimates(rows, draws):
    result = {k: outcomes.work(r) for k, r in rows.items()}
    for k, selections in rows.items():
        passed = [s for s in selections if s["admissible"]]
        result[k]["mean_peak_nn_on_passes"] = (
            float(np.mean([v["peak_reaction_nn"] for v in passed])) if passed else None
        )
        result[k]["mean_delivery_on_passes"] = (
            float(np.mean([v["delivery_fraction"] for v in passed])) if passed else None
        )
    contrasts = {}
    for x, y in (
        ("compact_both", "wide_stock"),
        ("compact_both", "compact_stock"),
        ("wide_both", "wide_stock"),
    ):
        diff = {}
        for name, f in [("credit", credit), ("pass", lambda m: m["admissible"])]:
            diff[name] = outcomes.paired([f(m) for m in rows[x]], [f(m) for m in rows[y]], draws)
        common = [
            (a, b)
            for a, b in zip(rows[x], rows[y], strict=True)
            if a["admissible"] and b["admissible"]
        ]
        diff["both_pass"] = len(common)
        for i, tag in enumerate(("left", "right")):
            diff["common_delivery_" + tag] = (
                float(np.mean([p[i]["delivery_fraction"] for p in common])) if common else None
            )
        contrasts[x + "_vs_" + y] = diff
    return dict(summary=result, paired=contrasts)


def summarize(plan, key, rows):
    groups = defaultdict(list)
    for row, task in zip(rows, lab.tasks(plan), strict=True):
        if row["task"] != task or row["recipe"] != key:
            raise ValueError("Tasks differ or are out of order")
        groups[task["case"]["pitch_ps"], task["arm"], task["fine"]].append(row["metrics"])
    setups = lab.settings(plan)
    test = outcomes.resample(
        [s["load_pn_nm"] for s in setups], draws=plan["bootstrap"], label="large-cycle-v1"
    )
    indices = [i for i, s in enumerate(setups) if s["slot"] in plan["fine_slots"]]
    arms = lab.arms(plan)
    speeds = {}
    for t in plan["times"]:
        regular = {a: groups[t, a, False] for a in arms}
        speeds[str(t)] = estimates(regular, test)
        comparison = {}
        for arm in arms:
            coarse = [regular[arm][i] for i in indices]
            fine = groups[t, arm, True]
            comparison[arm] = dict(
                regular=outcomes.work(coarse),
                fine=outcomes.work(fine),
                agree=sum(
                    x["admissible"] == y["admissible"] for x, y in zip(coarse, fine, strict=True)
                ),
            )
        speeds[str(t)]["refinement"] = comparison
    pairs = {k: retrofit.mesh(plan["pair"], tuple(c)) for k, c in plan["cuts"].items()}
    return dict(
        version=plan["version"],
        recipe=key,
        programs=arms,
        rows=len(rows),
        steps=sum(r["metrics"]["steps"] for r in rows),
        measured=tournament.fingerprint([r["digest"] for r in rows]),
        parts={
            k: dict(
                atoms=len(p.driver.atoms) + len(p.follower.atoms),
                drive_inertia=p.driver.inertia,
                output_inertia=p.follower.inertia,
            )
            for k, p in pairs.items()
        },
        speeds=speeds,
        primary=speeds["125"]["paired"]["compact_both_vs_wide_stock"]["credit"],
        bootstrap=dict(
            draws=plan["bootstrap"], unit="setup", strata="signed load", percentiles=[5, 95]
        ),
    )


def check(folder):
    info = lab.read(folder / "manifest.json")
    recipe = folder / "recipe.json"
    plan = lab.read(PLAN)
    if (
        lab.read(recipe) != lab.recipe(plan)
        or info["recipe"] != digest(recipe)
        or info["writer"] != digest(Path(__file__))
        or set(info["tables"]) != set(TABLES)
    ):
        raise ValueError("Invalid large-cycle experiment")
    results = {}
    for name, (_, schema) in TABLES.items():
        path = folder / (name + ".parquet")
        data = pq.ParquetFile(path)
        if not data.schema_arrow.equals(schema) or info["tables"][name] != dict(
            rows=data.metadata.num_rows, sha256=digest(path)
        ):
            raise ValueError("Missing or inconsistent large-rotor table")
        results[name] = data.read().to_pylist()
    for rotor, source in zip(results["large_parts"], variants(plan), strict=True):
        if rotor != source:
            raise ValueError("Rotor does not match the graph-checked edit")
    choices = lab.arms(plan)
    records = [
        recover(r, t, plan, info["recipe"], choices)
        for r, t in zip(results["large_cycles"], lab.tasks(plan), strict=True)
    ]
    if summarize(plan, info["recipe"], records) != info["report"]:
        raise ValueError("Incorrect paired cycle analysis")
    return info


def build(src, dest):
    plan = lab.read(PLAN)
    key, rows = lab.collect(src, plan, 1, verify=True)
    report = summarize(plan, key, rows)
    if dest.exists():
        raise FileExistsError("Use a new large-rotor archive")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        data = Path(tmp) / "panel"
        data.mkdir()
        (data / "recipe.json").write_bytes((src / "recipe.json").read_bytes())
        tables = {}
        for name, (_, schema) in TABLES.items():
            file = data / (name + ".parquet")
            values = (
                list(variants(plan)) if name == "large_parts" else [record(r, plan) for r in rows]
            )
            payload = pa.Table.from_pylist(values, schema=schema)
            pq.write_table(payload, file, compression="zstd")
            tables[name] = dict(rows=payload.num_rows, sha256=digest(file))
        atomic_json(
            data / "manifest.json",
            dict(recipe=key, writer=digest(Path(__file__)), tables=tables, report=report),
        )
        check(data)
        data.rename(dest)
    return report


def add_release(package, folder):
    info = check(folder)
    for name, (split, _) in TABLES.items():
        package.table(name, split, folder / (name + ".parquet"), **info["tables"][name])
    for file in ("manifest.json", "recipe.json"):
        package.add(folder / file, "provenance/large/" + file)
