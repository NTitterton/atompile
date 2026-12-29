"""Public tables for one observed transient and for eight-way load sharing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import rim_signals as api
from atompile.fetch import digest

from . import elastic_points as p
from . import shared_load as s
from . import warm_steps as w
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT, VECTOR, compressed, encoded

MOTION = p.R / "warm-rim-plan.json"
FIELDS = dict(drawing=TEXT, state_sha256=TEXT, positions_angstrom=VECTOR, forces_eV_A=VECTOR)
ROTORS = pa.schema(
    dict(
        drawing=TEXT,
        gear=TEXT,
        pair_mDa=LONG,
        atomic_numbers=pa.list_(INT),
        positions_angstrom=VECTOR,
        bond_index=pa.list_(pa.list_(INT, 2)),
    )
)
STARTS = pa.schema(dict(gear=TEXT, record_json=TEXT, **FIELDS))
PLANS = pa.schema(
    dict(
        study=TEXT,
        settings_json=TEXT,
        plan_json=TEXT,
        limits_json=TEXT,
        plan_sha256=TEXT,
        settings_sha256=TEXT,
    )
)
BRANCHES = pa.schema(
    dict(
        case=TEXT,
        gear=TEXT,
        branch=TEXT,
        seed=LONG,
        step_fs=FLOAT,
        load_pN_nm=INT,
        steps=INT,
        start=TEXT,
        initial_state=TEXT,
        end=TEXT,
        endpoint=TEXT,
        failure=TEXT,
        failed_step=INT,
        completed=INT,
        count=INT,
        readout_mdeg=FLOAT,
    )
)
SAMPLES = pa.schema(
    dict(
        case=TEXT,
        branch=TEXT,
        index=INT,
        time_fs=INT,
        reading=BOOL,
        **{k: FLOAT for k in api.rim_traces.COLUMNS},
    )
)
ENDPOINTS = pa.schema(dict(case=TEXT, branch=TEXT, velocities_A_ps=VECTOR, **FIELDS))
CYCLES = pa.schema(dict(gear=TEXT, layout=TEXT, record_json=TEXT))
LOADS = pa.schema(
    dict(
        gear=TEXT,
        layout=TEXT,
        load_pN_nm=INT,
        shares=pa.list_(LONG),
        predicted_mdeg=FLOAT,
        along_mdeg=FLOAT,
        actual_pN_nm=FLOAT,
        readings_mdeg=pa.list_(FLOAT),
        work_eV=FLOAT,
        after_mdeg=FLOAT,
        status=TEXT,
        valid=BOOL,
        in_band=BOOL,
        returns=BOOL,
        passed=BOOL,
    )
)
STATES = pa.schema(dict(gear=TEXT, layout=TEXT, sign_pN_nm=INT, step=TEXT, **FIELDS))


def table(values, schema):
    return pa.Table.from_pylist(list(values), schema=schema)


def protocol():
    cfg, plan = w.validated(MOTION, digest(MOTION))
    share = s.check(digest(s.PLAN))
    limits = p.report("rim-arcs-plan")["limits"]
    return table(
        [
            dict(
                study="transient",
                settings_json=encoded(cfg),
                plan_json=encoded(plan),
                limits_json=None,
                plan_sha256=digest(MOTION),
                settings_sha256=plan["config"],
            ),
            dict(
                study="shared",
                settings_json=encoded(s.settings()),
                plan_json=encoded(share),
                limits_json=encoded(limits),
                plan_sha256=digest(s.PLAN),
                settings_sha256=share["rules"],
            ),
        ],
        PLANS,
    )


def bodies():
    """Recover the four drawings from existing cuts, with no atomic simulation files."""
    cfg = w.p.settings()
    stock = s.api.rim_responses.e.sector_tables.Stock.restore(
        p.archive.rotors().slice(0, 3).to_pylist()
    )
    items = [q.trial for q in s.points.arcs()]
    if tuple(x["id"] for x in items) != s.api.BODIES:
        raise ValueError("Changed rotor order")
    left = cfg["fixtures"][0]
    items.insert(
        0,
        dict(
            study="control",
            body_carbons=[],
            carbon_sha256=s.api.rim_responses.e.gear_bodies.cuts.stamp([]),
            pair_mDa=left["pair_mDa"],
            sites=left["atoms"],
            id="stock",
        ),
    )
    for q in items:
        rot = s.api.rim_responses.e.drawing(stock, q)
        yield dict(
            drawing=api.identity(rot),
            gear=q["id"],
            pair_mDa=q["pair_mDa"],
            atomic_numbers=rot["atomic_numbers"].tolist(),
            positions_angstrom=rot["positions_angstrom"].tolist(),
            bond_index=np.asarray(rot["bond_index"]).tolist(),
        )


def link(body, study, name):
    ref = dict(api.MATCH).get(name, name) if study == "transient" else name
    return next(row for row in body if row["gear"] == ref)


def point(yf, key, sha):
    if yf.shape[1] != 6:
        raise ValueError("Expected a coordinate and a force per site")
    row = dict(
        drawing=key,
        state_sha256=sha,
        positions_angstrom=yf[:, :3].tolist(),
        forces_eV_A=yf[:, 3:].tolist(),
    )
    api.atoms.array(len(yf), api.atoms.packed(row), sha)
    return row


def static(root, rel, rotor, obs):
    path = root / rel
    if not path.resolve().is_relative_to(root) or path.resolve() != path or not path.is_file():
        raise ValueError("Missing or redirected file")
    n = len(rotor["atomic_numbers"])
    if path.stat().st_size != 48 * n:
        raise ValueError("Different atom count")
    sha = obs["state_sha256"]
    return point(api.atoms.array(n, path.read_bytes(), sha), rotor["drawing"], sha)


def starts(root, body, study):
    if study == "transient":
        cfg = w.p.settings()
        docs = w.p.dependencies(cfg)
        for i, item in enumerate(cfg["fixtures"]):
            gear = w.p.recover(cfg, i, root)
            name = item["name"]
            rot = link(body, study, name)
            a = gear.part.atoms
            if (
                api.identity(
                    dict(
                        atomic_numbers=a.numbers,
                        positions_angstrom=a.xyz,
                        bond_index=gear.part.bonds,
                    )
                )
                != rot["drawing"]
                or rot["pair_mDa"] != item["pair_mDa"]
            ):
                raise ValueError("Changed free or constrained drawing")
            key = item["body"]
            if i == 2:
                obs = docs["reinforce-loads"]["trials"][key]["readings"][0]
            else:
                obs = docs[("compliance", "lighter-response")[i]]["readings"][key][0]
            raw = point(gear.zero, rot["drawing"], obs["state_sha256"])
            yield dict(gear=name, record_json=encoded(obs), **raw)
        return
    source = compressed(p.R / "rim-arcs.json.gz", 15_000_000)
    for name in api.NAMES[study]:
        obs = source[name]["zero"]["record"]
        rel = Path("rim-arcs") / "first" / name / "zero.bin"
        raw = static(root, rel, link(body, study, name), obs)
        yield dict(gear=name, record_json=encoded(obs), **raw)


def series(cfg, cases):
    arms = []
    stamps = []
    for case in cases:
        job = case["job"]
        for k in api.rim_traces.order(job):
            if k not in case["arms"]:
                continue
            arm = case["arms"][k]
            v = arm["stop"]
            n = api.warm_rim.parse(arm, cfg, job, k, api.rim_traces.LOADS[k])
            info = {
                z: arm[z]
                for z in (
                    "case",
                    "branch",
                    "load_pN_nm",
                    "steps",
                    "start",
                    "initial_state",
                    "end",
                    "endpoint",
                )
            }
            arms.append(
                dict(
                    **info,
                    gear=job["gear"],
                    seed=job["seed"],
                    step_fs=job["step_fs"],
                    failure=v["reason"] if v else None,
                    failed_step=v["step"] if v else None,
                    completed=n,
                    count=len(arm["samples"]),
                    readout_mdeg=None if k == "heat" else api.warm_rim.reading(arm, cfg),
                )
            )
            for i, values in enumerate(arm["samples"]):
                t = i * cfg["sample_fs"]
                stamps.append(
                    dict(
                        case=job["id"],
                        branch=k,
                        index=i,
                        time_fs=t,
                        reading=k != "heat" and t > cfg["read_after_fs"],
                        **dict(zip(api.rim_traces.COLUMNS, values, strict=True)),
                    )
                )
    return table(arms, BRANCHES), table(stamps, SAMPLES)


def series_inputs():
    cfg, plan = w.validated(MOTION, digest(MOTION))
    read = p.report("warm-rim")
    cases = api.warm_rim.load_cases(p.R / "warm-rim-samples.jsonl.gz", read["samples"])
    results = api.warm_rim.report(cfg, plan, cases)
    if read["plan"] != digest(MOTION) or any(read[k] != v for k, v in results.items()):
        raise ValueError("Different temperature results")
    return cfg, plan, cases


def signals(root, body, cases):
    for case in cases:
        job = case["job"]
        rot = link(body, "transient", job["gear"])
        n = len(rot["atomic_numbers"])
        for k in api.rim_traces.order(job):
            arm = case["arms"].get(k)
            if arm is None:
                continue
            files = w.locations(root / "warm-rim", "measure", job, k)
            if any(p.resolve() != p or not p.is_relative_to(root) for p in files):
                raise ValueError("Redirected trajectory")
            sample, raw = w.reread(*files)
            if sample != arm:
                raise ValueError("Changed trace")
            if arm["stop"] is not None:
                continue
            data = np.frombuffer(raw, dtype="<f8").reshape(n, 9)
            yield dict(
                case=job["id"],
                branch=k,
                drawing=rot["drawing"],
                state_sha256=arm["endpoint"],
                positions_angstrom=data[:, :3].tolist(),
                velocities_A_ps=data[:, 3:6].tolist(),
                forces_eV_A=data[:, 6:].tolist(),
            )


def loads():
    plan = s.check(digest(s.PLAN))
    records = compressed(s.RAW, s.LIMIT)
    grade = api.shared_states.results(plan, records, p.report("rim-arcs-plan")["limits"])
    published = p.report("shared-load")
    if (
        published["raw"] != digest(s.RAW)
        or published["plan"] != digest(s.PLAN)
        or any(published[k] != v for k, v in grade.items())
    ):
        raise ValueError("Different simultaneous forces")
    tasks = (
        dict(gear=g, layout=layout, record_json=encoded(records[g + "." + layout]))
        for g, layout in api.shared_states.KEYS
    )
    return table(tasks, CYCLES), table(api.load_rows(plan, grade, records), LOADS), records


def steady(root, body, records):
    for g, k in api.shared_states.KEYS:
        name = g + "." + k
        folder = Path("shared-load") / "first" / name
        rotor = link(body, "shared", g)
        for sign in api.shared_states.SIGNS:
            key = str(sign)
            arm = records[name]["loads"][key]
            for label, tag, item in (("load", key, arm), ("release", key + ".off", arm["release"])):
                if item is None or item["record"] is None:
                    continue
                row = static(root, folder / (tag + ".bin"), rotor, item["record"])
                yield dict(gear=g, layout=k, sign_pN_nm=sign, step=label, **row)
