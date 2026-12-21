"""Rebuild all full-cycle rewards from an ordered schedule and lossless motion readings."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import cycle_trials as tables
import full_menu as menu
import full_motions as sim
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import robust_package as package
import turn_store as store

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import kinetic
from nanollm.gears import turn_arrays as ta

rt = menu.rt
panel = menu.panel
MOTIONS = package.SCHEMA["motions"]


def read_raw(data, meshes, folder, prior):
    """Validate solver records once per distinct setup, including incomplete trajectories."""
    src = folder / f"full-{data.split}.csv.gz"
    log = folder / f"full-{data.split}.json"
    prev = panel.read(log) if not prior else None
    meta = panel.read(prior / "plan.json") if prior else prev["plan"]
    if sim.plan(data, meta["compiled"], meta["reuse"]) != meta:
        raise ValueError("Incompatible physical schedule")
    if prior:
        if prior.name != meta["context"] or {p.stem for p in prior.glob("*.json")} != set(
            data.tokens
        ) | {"plan"}:
            raise ValueError("Incomplete or incorrect simulation directory")
        raw = {
            k: rt.record(prior, prior.name, k, data.brief(i), meshes[k.mesh])
            for i, k in enumerate(data.moves)
        }
        text = tables.csv_text(tables.encode_readings(raw))
        if tables.decode_readings(text, data.moves) != raw:
            raise ValueError("Motion CSV did not round-trip")
        pin = tables.save(src, text)
    else:
        pin = prev["csv"]
        text = tables.read(src, pin)
        raw = tables.decode_readings(text, data.moves)
        if tables.csv_text(tables.encode_readings(raw)) != text:
            raise ValueError("Changed motion ordering or encodings")
        for i, k in enumerate(data.moves):
            rt.regrade(raw[k], k, data.brief(i), meshes[k.mesh])
    rows = [package.motion(k, raw[k]) for k in data.moves]
    info = dict(
        plan=meta,
        csv=pin,
        steps=sum(r["steps"] for r in rows),
        statuses=dict(Counter(r["status"] for r in rows)),
    )
    return pa.Table.from_pylist(rows, schema=MOTIONS), info


def motion_file(root, split, table):
    """The stable address is the zero-based ordinal in this split, in first-use order."""
    path = store.path(root, split, "motions")
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix(".parquet.partial")
        pq.write_table(table, tmp, compression="zstd", compression_level=6, row_group_size=2048)
        if not pq.read_table(tmp).equals(table):
            raise ValueError("Changed readings")
        tmp.rename(path)
    if not pq.read_table(path).equals(table):
        raise ValueError("Different saved measurement")
    return dict(rows=len(table), sha256=digest(path), bytes=path.stat().st_size)


def measurements(data, table):
    if table.schema != MOTIONS or tuple(table["token"].to_pylist()) != data.tokens:
        raise ValueError("Missing setup or wrong order")
    state = [kinetic.STATES.index(s) for s in table["status"].to_pylist()]
    denom = [math.ceil(k.pitch * (k.pitches + 0.5 * k.cold) / k.dt) for k in data.moves]
    fields = (
        "delivery_fraction",
        "ratio_fraction",
        "peak_phase_teeth",
        "phase_std_teeth",
        "peak_reaction_nn",
        "min_r_over_sigma",
        "energy_error_fraction",
    )
    values = {k: table[k].to_numpy() for k in fields}
    return dict(**values, state=np.asarray(state), completion=table["steps"].to_numpy() / denom)


def gates(v, limit):
    """A second implementation of the referee's pass rule, independent of the objective."""
    error = v["energy_error_fraction"]
    delivery = v["delivery_fraction"]
    return (
        (v["state"] == 0)
        & np.isfinite(delivery)
        & (error <= 0.005)
        & (delivery >= 0)
        & (delivery <= 1 + 2 * error + 1e-8)
        & (v["min_r_over_sigma"] >= 0.68)
        & (v["peak_reaction_nn"] <= limit)
        & (np.abs(v["ratio_fraction"] - 1) <= 0.05)
        & (v["peak_phase_teeth"] <= 0.30)
    )


def grade(data, table):
    """Evaluate the original kinetic referee separately at each requested support and goal."""
    obs = measurements(data, table)
    groups = defaultdict(list)
    for i, b in enumerate(data.briefs):
        groups[b.support, b.goal].append(i)
    passed = np.zeros(data.links.shape, dtype=np.bool_)
    for (support, goal), indices in groups.items():
        links = data.links[indices]
        distinct, back = np.unique(links.reshape(-1), return_inverse=True)
        v = {k: z[distinct] for k, z in obs.items()}
        _, valid, _ = kinetic.assess(v, support, goal)
        if not np.array_equal(gates(v, support), valid):
            raise ValueError("Pass flags disagree with physical limits")
        passed[indices] = valid[back].reshape(links.shape)
    y = np.where(passed, obs["delivery_fraction"][data.links], 0.0)
    return passed, y


def counts(passed, delivery):
    all_ok = passed.all(-1)
    return dict(
        grades=passed.size,
        passes=int(passed.sum()),
        placements=int(all_ok.sum()),
        feasible=int(all_ok.any(-1).sum()),
        any_pass=int(passed.any((-1, -2)).sum()),
        placements_by_pass_count=np.bincount(passed.sum(-1).ravel(), minlength=5).tolist(),
        credited=float(delivery.mean()),
        best_mean=float(delivery.mean(-1).max(-1).mean()),
    )


def build(args):
    store.settings()
    data = menu.load(args.machines, args.split)
    a = Snapshot(args.machines, sha256=menu.settings()[0]["machines"])
    meshes = menu.check(a, data)
    table, report = read_raw(data, meshes, args.out, args.raw)
    report.update(
        protocol=digest(store.POLICY),
        script=digest(Path(__file__)),
        motions=motion_file(args.cache, args.split, table),
        roles={},
    )
    flags, values = grade(data, table)
    ids = [r.id for r in data.records]
    proof = store.report(args.cache, "states")
    if digest(args.cache / "states.json") != digest(menu.REPORTS / "full-states.json"):
        raise ValueError("Unexpected inputs")
    for role in menu.ROLES[args.split]:
        take = [i for i, r in enumerate(data.roles) if r == role]
        subset = [ids[i] for i in take]
        info = proof["roles"][role]["prompts"]
        prompts = store.load(args.cache, role, "prompts", info)
        if (
            subset != prompts["id"].to_pylist()
            or [data.records[i].details for i in take] != prompts["details"].to_pylist()
        ):
            raise ValueError("Requests and labels differ")
        p, y = flags[take], values[take]
        t = ta.pack("cycles", subset, delivery=y, passed=p, motion=data.links[take])
        receipt = store.save(args.cache, role, "cycles", t)
        stats = counts(p, y)
        report["roles"][role] = dict(cycles=receipt, **stats)
        print(role, stats, flush=True)
    path = args.out / f"full-{args.split}.json"
    panel.source.write_once(path, report)
    print(args.split, len(table), "motions", report["steps"], "steps", digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=menu.SPLITS)
    p.add_argument("--raw", type=Path, help="Verified run folder. Omit to check the CSV archive.")
    p.add_argument("--machines", type=Path, default=menu.MACHINES)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--out", type=Path, default=menu.REPORTS)
    args = p.parse_args()
    if any(
        q.resolve().is_relative_to(r.resolve())
        for q in (args.out, args.cache)
        for r in (args.raw, args.machines)
        if r
    ):
        p.error("Keep sources separate")
    pa.set_cpu_count(1)
    build(args)
