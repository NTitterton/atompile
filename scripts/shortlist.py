"""Freeze five model placements, matched random proposals and full-grid screen winners."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cycle_panel as panel
import cycle_results as metrics
import cycle_trials as trials
import numpy as np
import portfolio
import pyarrow as pa
import robust_turns as rt

from atompile.atlas import referenced
from atompile.curriculum import examples
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import bank, screen, transfer
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import MovingBrief

CFG = panel.BASE / "configs/shortlist.json"
SEAL = "shortlist.json"
FEATURES = "shortlist-inputs.csv.gz"
MENU = transfer.GEAR_ACTIONS


def settings(folder):
    cfg = panel.read(CFG)
    spec = cfg["test"]
    info, prior = portfolio.recover(folder)
    old = panel.source.settings()["test"]
    if (
        cfg["v1"] != panel.read(panel.source.ORIGINAL)["full_cycles"]["v1"]
        or cfg["selector"] != digest(folder / portfolio.SEAL)
        or cfg["trial"] != digest(panel.source.TRANSFER)
        or spec["skip"] != old["skip"] + old["take"]
        or spec["cells"] != old["cells"]
        or tuple(sorted(MENU)) != MENU
        or spec["menu"] != len(MENU)
        or spec["width"] != 5
    ):
        raise ValueError("Changed study or model")
    excluded = (
        set(prior)
        | set(panel.read(panel.OLD)["proposals"])
        | {r["id"] for r in panel.read(panel.PANEL)["panel"]}
    )
    if len(excluded) != spec["cells"] * spec["skip"]:
        raise ValueError("Unexpected earlier test panels")
    return cfg, screen.Ranker.from_dict(info["weights"]), excluded


def pools(key, moves, spec):
    n = spec["width"]
    if len(set(moves)) != n or len(moves) != n or not set(moves).issubset(MENU):
        raise ValueError("Need five different valid placements")

    def shuffle(code):
        return hashlib.sha256(f"{spec['salt']}:{key}:{code}".encode()).digest()

    return dict(v1=list(moves), uniform=sorted(MENU, key=shuffle)[:n], all=list(MENU))


def compare(id_, shortlist, spec, rows, ranker):
    menus = pools(id_, shortlist, spec)
    if list(menus) != spec["pools"] or list(rows) != list(MENU):
        raise ValueError("Missing or reordered search menu")
    chosen = {}
    feasible = {}
    for pool, actions in menus.items():
        subset = {k: rows[k] for k in actions}
        if pool != "all":
            chosen.update({f"{pool}.rank{i}": code for i, code in enumerate(actions, 1)})
        picked = ranker.choose(actions, subset)
        for method in spec["rules"]:
            chosen[f"{pool}.{method}"] = picked[method]
        feasible[pool] = sum(r["all_passed"] == 1 for r in subset.values())
    return chosen, feasible


def grades(requests, spec, rows, ranker):
    summary = Counter()
    selections = []
    for req in requests:
        key = req["id"]
        features = rows[key]
        chosen, feasible = compare(key, req["moves"], spec, features, ranker)
        if (
            (features[req["moves"][0]]["all_passed"] == 1) != req["passed"]
            or bool(feasible["v1"]) != req["any_passed"]
            or bool(feasible["all"]) != req["solvable"]
        ):
            raise ValueError("Different short feasibility from v1")
        for name, count in feasible.items():
            summary[f"{name}.available"] += int(count > 0)
        for name, code in chosen.items():
            summary[name] += int(features[code]["all_passed"] == 1)
        selections.append(dict(**req, choices=chosen, feasible=feasible))
    return selections, dict(summary)


def generate(a, cfg, excluded):
    spec = cfg["test"]
    machines = Snapshot(a.machines, sha256=panel.read(panel.source.ORIGINAL)["machines"])
    path = referenced(machines.root, machines.files, panel.DRIVE)
    source = panel.read(panel.STUDY)["heldout"]["drive"]["recipe"]["input_sha256"]
    if digest(path) != source or digest(a.v1) != cfg["v1"]:
        raise ValueError("Unknown test prompts or model outputs")
    records = list(examples([path]))
    selected = list(transfer.select(records, spec["skip"] + spec["take"]))
    if len(records) != 960 or {r.id for i, r in selected if i < spec["skip"]} != excluded:
        raise ValueError("Changed earlier test requests")
    model = panel.read(a.v1)
    passed = panel.forecasts(model, records, v1=True)
    by_id = {r["id"]: r for r in model if r["task"] == "drive"}
    obs = portfolio.observations(a, bank.GEARS["test"])
    requests, rows = [], []
    for i, item in selected:
        if i < spec["skip"]:
            continue
        brief = MovingBrief(**json.loads(item.details))
        pred = by_id[item.id]
        if (
            any(pred[k] not in (0, 1) for k in ("contains_feasible", "feasible5"))
            or pred["group"] != item.group
        ):
            raise ValueError("Changed v1 predictions")
        requests.append(
            dict(
                id=item.id,
                slot=i - spec["skip"],
                brief=json.loads(item.details),
                moves=pred["moves"],
                passed=passed[item.id][1],
                any_passed=bool(pred["feasible5"]),
                solvable=bool(pred["contains_feasible"]),
            )
        )
        features = screen.measurements(brief, MENU, obs[brief.mesh])
        for code, f in features.items():
            rows.append(dict(id=item.id, code=code, **{k: round(v, 12) for k, v in f.items()}))
    return requests, trials.csv_text(rows)


def validate(cfg, ranker, excluded, requests, text):
    spec = cfg["test"]
    index = {}
    for req in requests:
        brief = MovingBrief(**req["brief"])
        key = req["id"]
        if (
            key in excluded
            or key in index
            or len(bytes.fromhex(key)) != 32
            or brief.mesh not in bank.GEARS["test"]
            or set(req) != {"id", "slot", "brief", "moves", "passed", "any_passed", "solvable"}
        ):
            raise ValueError("Invalid test request or overlap")
        index[key] = {}
    for r in trials.rows(text):
        if tuple(r) != ("id", "code", *screen.COLUMNS):
            raise ValueError("Unexpected short feature")
        key, code = r["id"], r["code"]
        if key not in index or code in index[key]:
            raise ValueError("Unexpected feature key or repeated code")
        row = {k: float(r[k]) for k in screen.COLUMNS}
        if (
            not np.isfinite(screen.vector(row)).all()
            or not 0 <= row["all_passed"] <= 1
            or abs(row["all_passed"] * 36 - round(row["all_passed"] * 36)) > 1e-9
        ):
            raise ValueError("Invalid short screen")
        index[key][code] = row
    selections, counts = grades(requests, spec, index, ranker)
    data = dict(
        settings=cfg,
        requests=selections,
        short=counts,
        excluded=fingerprint(sorted(excluded)),
        csv_sha256=hashlib.sha256(text.encode()).hexdigest(),
        test=panel.read(panel.STUDY)["heldout"]["drive"]["recipe"]["input_sha256"],
    )
    metrics.groups(data)
    return data


def freeze(a):
    cfg, ranker, excluded = settings(a.reports)
    requests, text = generate(a, cfg, excluded)
    data = validate(cfg, ranker, excluded, requests, text)
    trials.save(a.reports / FEATURES, text)
    panel.source.write_once(a.reports / SEAL, data)


def recover(folder):
    cfg, ranker, excluded = settings(folder)
    data = panel.read(folder / SEAL)
    requests = [
        {k: v for k, v in r.items() if k not in {"choices", "feasible"}} for r in data["requests"]
    ]
    text = gzip.decompress((folder / FEATURES).read_bytes()).decode()
    if data != validate(cfg, ranker, excluded, requests, text):
        raise ValueError("Modified shortlist or screening inputs")
    return data


def schedule(data, grids):
    cfg = panel.read(panel.source.TRANSFER)
    jobs, assignments = {}, {}
    for r in data["requests"]:
        brief = MovingBrief(**r["brief"])
        for c in sorted(set(r["choices"].values())):
            val = dict(panel.setups(grids[brief.mesh], brief, c, cfg, r["slot"]))
            assignments[r["id"], c] = val
            for key in val.values():
                jobs.setdefault(key, brief)
    return jobs, assignments


def identify(data, jobs, compiled):
    plan = panel.identify(data, jobs, {k: "shortlist" for k in jobs}, compiled)
    plan["code"]["shortlist.py"] = digest(Path(__file__))
    plan["context"] = fingerprint({k: v for k, v in plan.items() if k != "context"})
    return plan


def run(a):
    if a.freeze:
        freeze(a)
    data = recover(a.reports)
    grids = trials.virtual_grids()
    jobs, assignments = schedule(data, grids)
    plan = identify(data, jobs, transfer.compiled())
    print(fingerprint(data), len(assignments), plan["counts"], plan["meshes"], flush=True)
    print(data["short"], flush=True)
    if not a.measure and not a.verify:
        return
    if a.pin != fingerprint(data):
        raise ValueError("Specify the locked placement digest")
    machines = Snapshot(a.machines, sha256=panel.read(panel.source.ORIGINAL)["machines"])
    ref = referenced(machines.root, machines.files, rt.REFERENCE)
    if digest(ref) != panel.CAD:
        raise ValueError("Changed CAD")
    physical = {mesh: rt.Grid(rt.Mesh.parse(mesh, ref), 0) for mesh in grids}
    if schedule(data, physical) != (jobs, assignments):
        raise ValueError("Cannot reproduce physical geometry")
    root = a.out / plan["context"]
    print("Plan", plan["context"], flush=True)
    panel.source.write_once(root / "plan.json", plan)

    def one(k):
        return rt.record(root, plan["context"], k, jobs[k], physical[k.mesh].mesh, create=a.measure)

    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        counts = Counter()
        for i, r in enumerate(executor.map(one, sorted(jobs, key=lambda k: k.token)), 1):
            counts[r["status"]] += 1
            if i % 100 == 0 or i == len(jobs):
                print("shortlist", i, "of", len(jobs), dict(counts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    panel.inputs(p)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("runs/shortlist"))
    action = p.add_mutually_exclusive_group()
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--measure", action="store_true")
    action.add_argument("--verify", action="store_true")
    p.add_argument("--pin")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    args = p.parse_args()
    if any(
        args.out.resolve().is_relative_to(d.resolve())
        for d in (args.machines, args.reports, args.v1)
    ):
        p.error("Choose separate motion storage")
    pa.set_cpu_count(1)
    run(args)
