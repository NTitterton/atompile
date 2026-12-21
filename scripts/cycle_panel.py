"""Simulate first proposals from every paired fit on the next reserved transfer requests."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cycle_labels as source
import pyarrow as pa
import robust_turns as rt

from atompile.atlas import referenced
from atompile.curriculum import examples
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import transfer
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import MovingBrief

BASE = source.ROOT
STUDY = BASE / "reports/cycle-study.json"
REPLAY = BASE / "reports/cycle-replay.json"
PANEL = BASE / "reports/placement-panel.json"
OLD = BASE / "examples/drive/policies.json"
DEFAULT = Path("runs/cycle-panel")
CAD = "43426c26b3f87e520ab5b12c9e9355ee18a4cb226bc3846c5f70a346bac86327"
DRIVE = "data/design/test/drive.parquet"


def read(path):
    return json.loads(path.read_bytes())


def choose(records, spec):
    previous = set(read(OLD)["proposals"])
    more = {r["id"] for r in read(PANEL)["panel"]}
    skip, take = spec["skip"], spec["take"]
    selected = list(transfer.select(records, skip + take))
    seen = {r.id for i, r in selected if i < skip}
    test = [(i - skip, r) for i, r in selected if i >= skip]
    if (
        len(previous) != 72
        or len(more) != 72
        or previous & more
        or seen != previous | more
        or len({r.id for _, r in test}) != spec["cells"] * take
        or any(r.id in seen for _, r in test)
        or len(records) != 960
    ):
        raise ValueError("Wrong panel or overlap with earlier requests")
    return test, fingerprint(sorted(seen))


def policies(spec):
    learn = spec["training"]
    for stage in spec["test"]["policies"]:
        for arm in learn["arms"]:
            for seed in learn["seeds"]:
                yield stage, f"{arm}.{seed}.{stage}"
        if stage == "selected":
            yield stage, "v1"


def forecasts(rows, records, v1=False):
    out = {}
    for r in rows:
        if r["task"] != "drive":
            continue
        key = r["id"]
        if key in out:
            raise ValueError("Repeated test prediction")
        code = r["moves"][0] if v1 else r["code"]
        passed = r["feasible"] if v1 else r["passed"]
        if passed not in (0, 1) or code not in transfer.GEAR_ACTIONS:
            raise ValueError("Bad test action or grade")
        out[key] = (code, bool(passed))
    if set(out) != {r.id for r in records}:
        raise ValueError("Incomplete predictions")
    return out


def prepare(a):
    cfg = source.settings()
    spec = cfg["test"]
    original = read(source.ORIGINAL)
    trials = read(source.TRANSFER)
    summary = read(STUDY)
    replay = read(REPLAY)
    machines = Snapshot(a.machines, sha256=original["machines"])
    ref = referenced(machines.root, machines.files, rt.REFERENCE)
    path = referenced(machines.root, machines.files, DRIVE)
    predictions = a.run / "test-decisions.json.gz"
    if (
        digest(ref) != CAD
        or digest(path) != summary["heldout"]["drive"]["recipe"]["input_sha256"]
        or summary["cfg"]["protocol"] != cfg
        or replay["source"] != digest(STUDY)
        or replay["totals"] != {"decisions": 46208, "choices": 0, "legal": 0, "top5": 0}
        or digest(predictions) != summary["decisions"]["sha256"]
        or digest(a.run / "selection.json") != summary["selection"]
        or digest(a.v1) != original["full_cycles"]["v1"]
        or trials["dt_ps"] != spec["step_ps"]
        or trials["refine_per_cell"] != spec["refined_per_cell"]
        or trials["cases"] != read(rt.CFG)["cases"]
    ):
        raise ValueError(
            "Incomplete verification, changed proposals or mismatched physical conditions"
        )
    records = list(examples([path]))
    selected, previous = choose(records, spec)
    test = json.loads(gzip.decompress(predictions.read_bytes()))
    codes = {
        name: forecasts(read(a.v1) if name == "v1" else test[name], records, name == "v1")
        for _, name in policies(cfg)
    }
    possible = {r["id"]: r["solvable"] for r in test["base"] if r["task"] == "drive"}
    requests = []
    for slot, r in selected:
        choices = {}
        short = {}
        for model, table in codes.items():
            code, passed = table[r.id]
            if passed != short.setdefault(code, passed) or (passed and not possible[r.id]):
                raise ValueError("Changed short grade for identical proposals")
            choices[model] = code
        requests.append(
            dict(
                id=r.id,
                slot=slot,
                brief=json.loads(r.details),
                choices=choices,
                short=short,
                solvable=possible[r.id],
            )
        )
    grids = {mesh: rt.Grid(rt.Mesh.parse(mesh, ref), 0) for mesh in transfer.bank.GEARS["test"]}
    data = dict(
        requests=requests,
        excluded=previous,
        report=digest(STUDY),
        predictions=digest(predictions),
        cad=CAD,
        test=digest(path),
        v1=digest(a.v1),
        settings=cfg,
    )
    return data, grids, trials


def setups(grid, brief, code, trials, slot):
    span, axial, clock = rt.placement(grid, brief, code)
    mesh = grid.mesh
    if mesh.key != brief.mesh or mesh.key not in transfer.bank.GEARS["test"]:
        raise ValueError("Wrong test mesh")
    n = math.lcm(mesh.driver.teeth, mesh.follower.teeth)
    for case, trial, dt in transfer.conditions(trials, brief, slot):
        if trial["start"] != 0:
            raise ValueError("Unsupported initial condition")
        yield (
            case,
            rt.Setup(
                brief.mesh,
                span + trial.get("span_delta", 0.0),
                axial + trial.get("axial_delta", 0.0),
                clock,
                float(trial.get("pitch_ps", brief.pitch)),
                float(trial.get("load_pn_nm", brief.load)),
                trial.get("cold", False),
                trial.get("scale", 1.0),
                n,
                dt,
            ),
        )


def tasks(data, grids, trials):
    first = {}
    jobs = {}
    assignments = {}
    for req in data["requests"]:
        brief = MovingBrief(**req["brief"])
        for stage, model in policies(data["settings"]):
            code = req["choices"][model]
            address = req["id"], code
            if address not in assignments:
                assignments[address] = dict(
                    setups(grids[brief.mesh], brief, code, trials, req["slot"])
                )
            for setup in assignments[address].values():
                jobs.setdefault(setup, brief)
                if stage == "selected" or setup not in first:
                    first[setup] = stage
    return jobs, first, assignments


def identify(data, jobs, first, compiled):
    keys = {k.token: stage for k, stage in first.items()}
    if len(keys) != len(jobs):
        raise ValueError("Setup collision")
    spec = dict(
        requests=fingerprint(data),
        keys=fingerprint(keys),
        solver=transfer.source_hashes(),
        code={p.name: digest(p) for p in (Path(__file__), Path(rt.__file__))},
        compiled=compiled,
    )
    return dict(
        **spec,
        context=fingerprint(spec),
        counts=dict(Counter(first.values())),
        meshes=dict(Counter(k.mesh for k in jobs)),
    )


def run(a):
    data, grids, trials = prepare(a)
    jobs, first, _ = tasks(data, grids, trials)
    plan = identify(data, jobs, first, transfer.compiled())
    print(
        plan["context"], plan["counts"], plan["meshes"], len(jobs), "distinct motions", flush=True
    )
    if a.plan:
        print("Proposals", plan["requests"], "schedule", plan["keys"], flush=True)
        return
    folder = a.output / plan["context"]
    source.write_once(folder / "requests.json", data)
    source.write_once(folder / "plan.json", plan)

    def one(k):
        return rt.record(
            folder, plan["context"], k, jobs[k], grids[k.mesh].mesh, create=not a.verify
        )

    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        for stage in a.stages:
            keys = sorted((k for k in jobs if first[k] == stage), key=lambda k: k.token)
            counts = Counter()
            for j, row in enumerate(executor.map(one, keys), 1):
                counts[row["status"]] += 1
                if j % 100 == 0 or j == len(keys):
                    print(stage, j, "of", len(keys), dict(counts), flush=True)


def inputs(p):
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--run", type=Path, default=source.TARGETS.parent)
    p.add_argument("--v1", type=Path, default=Path("runs/continuation/gpt-oss/test/self_play.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--output", type=Path, default=DEFAULT)
    p.add_argument("--stages", nargs="+", choices=("selected", "sft"), default=["selected", "sft"])
    p.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    if any(a.output.resolve().is_relative_to(x.resolve()) for x in (a.run, a.machines, a.v1)):
        p.error("Choose separate motion storage")
    pa.set_cpu_count(1)
    run(a)
