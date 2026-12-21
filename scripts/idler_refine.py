"""Check finer integration of both idlers and longer operation of the selected layout."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import idler_results as audit
import idler_turns as original

from atompile.fetch import atomic_json, digest

fi = original.fi
fingerprint = original.fingerprint
PLAN = Path("configs/idler-refinement.json")
PIN = "0b6401928963591fd71e8c18464d875b2fcc69cfd7bf560f6e88fde405ddc882"
ROOT = Path("runs/idler-refinement")
STAGES = ("fine", "duration")


def inputs(folder):
    spec = original.read(PLAN)
    parent = folder / audit.RECEIPT
    if digest(PLAN) != PIN or digest(parent) != spec["parent"]:
        raise ValueError("Wrong comparison or parent")
    report = audit.analyze(original.RUNS, folder, folder, "test", True, None)
    cfg = original.protocol()
    last = spec["baseline"]
    if (
        report["validation"]["next"] != last["settings"]
        or cfg["test"]["dt_ps"] != last["dt_ps"]
        or cfg["pitches"] != last["pitches"]
    ):
        raise ValueError("Changed finalists or duration")
    archive = json.loads(gzip.decompress((folder / audit.ARCHIVE).read_bytes()))
    doc = original.read(folder / "idler-screen.json")
    choices = original.menu(cfg, doc)
    prior = archive["test"]
    return spec, cfg, doc, choices, prior


def tasks(bundle, stage):
    spec, cfg, _, layouts, prior = bundle
    plan = spec[stage]
    baseline = spec["baseline"]["dt_ps"][-1]
    earlier = {
        (r["trial"]["case"], r["trial"]["setting"]): r
        for r in prior["rows"]
        if r["trial"]["dt"] == baseline
    }
    selected = [tuple(s) for s in plan["settings"]]
    work = []
    for t in original.schedule(cfg, layouts, "test", selected):
        if t.dt != baseline:
            continue
        prev = earlier[t.case, t.setting]
        original.matches(prev, t)
        if prev["result"]["status"] != "completed":
            raise ValueError("Expected a completed reference")
        item = replace(t, stage=stage, pitches=plan["pitches"], dt=plan["dt_ps"])
        work.append((item, prev))
    if len(work) != len(selected) * 32 or len({t for t, _ in work}) != len(work):
        raise ValueError("Different paired population")
    return work


def header(bundle, stage, order):
    return dict(
        version=PIN,
        stage=stage,
        previous=bundle[-1]["sha256"],
        parent=bundle[0]["parent"],
        simulation=bundle[-1]["plan"]["source"],
        script=digest(Path(__file__)),
        audit=digest(Path(audit.__file__)),
        order=fingerprint([(asdict(t), fingerprint(r)) for t, r in order]),
    )


def prefix(machine, trial, result, trace, previous):
    """Recalculate the archived one-turn result on an unchanged prefix of the extended trace."""
    n = previous["result"]["requested_steps"]
    if trace is None or len(trace) < n + 1:
        raise ValueError("Did not reach the existing endpoint")
    cfg = fi.setup(machine, 32, trial.dt, trial.gain, trial.stiffness, trial.zeta)
    first = fi.summarize(machine, cfg, trace[: n + 1])
    first["seated_phases"] = result["seated_phases"]
    if fingerprint(previous["result"]) != fingerprint(first):
        raise ValueError("Extended run has a different first third")
    return fingerprint(first)


def experiment(stock, trial, previous):
    machine = stock.machine(trial.layout, trial.request)
    result, tr = fi.run(
        machine,
        pitches=trial.pitches,
        dt=trial.dt,
        gain=trial.gain,
        stiffness=trial.stiffness,
        zeta=trial.zeta,
        record=True,
    )
    checked = prefix(machine, trial, result, tr, previous) if trial.stage == "duration" else None
    return dict(
        trial=asdict(trial),
        result=result,
        contact=original.verify_contacts(machine, result, tr),
        earlier=fingerprint(previous),
        prefix=checked,
    )


def check(t, previous, record, stock=None):
    audit.check(t, record, stock)
    r = record["result"]
    old = previous["result"]
    if (
        record["earlier"] != fingerprint(previous)
        or r["initial"] != old["initial"]
        or record["prefix"] != (fingerprint(old) if t.stage == "duration" else None)
        or (
            t.stage == "duration"
            and (
                r["steps"] < old["steps"]
                or any(x < y for x, y in zip(r["peaks_nn"], old["peaks_nn"], strict=True))
                or r["min_r_over_sigma"] > old["min_r_over_sigma"]
                or r["peak_phase_teeth"] < old["peak_phase_teeth"]
                or r["load_work_ev"] < old["load_work_ev"]
                or r["mount_heat_ev"] < old["mount_heat_ev"]
            )
        )
    ):
        raise ValueError("Broken link with the one-turn panel")


def verified(bundle, stage, record, stock=None):
    order = tasks(bundle, stage)
    if (
        header(bundle, stage, order) != record["plan"]
        or fingerprint(record["rows"]) != record["sha256"]
    ):
        raise ValueError("Wrong integration inputs")
    for (t, prev), row in zip(order, record["rows"], strict=True):
        check(t, prev, row, stock)


def run(bundle, stage, root, snapshot, workers, verify):
    order = tasks(bundle, stage)
    plan = header(bundle, stage, order)
    if not verify and plan["simulation"] != original.header(bundle[2]):
        raise ValueError("Continue on the same solver build as the original sample")
    token = fingerprint(plan)
    folder = root / stage / token
    print(stage, token, len(order), "trials", flush=True)
    stock = None if verify else original.fields.Stock(snapshot)

    def one(job):
        t, prev = job
        path = folder / (fingerprint(asdict(t)) + ".json")
        if not (verify or path.exists()):
            row = experiment(stock, t, prev)
            pack = dict(context=token, row=row, sha256=fingerprint(row))
            check(t, prev, json.loads(json.dumps(row, allow_nan=False)))
            atomic_json(path, pack)
        saved = original.read(path)
        if saved["context"] != token or saved["sha256"] != fingerprint(saved["row"]):
            raise ValueError("Modified measurement")
        check(t, prev, saved["row"])
        return saved["row"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = []
        for num, row in enumerate(pool.map(one, order), 1):
            rows.append(row)
            print(num, "of", len(order), "checked", flush=True)
    data = dict(plan=plan, rows=rows, sha256=fingerprint(rows))
    verified(bundle, stage, data)
    path = root / (stage + ".json")
    if not verify and not path.exists():
        atomic_json(path, data)
    if original.read(path) != data:
        raise ValueError("Changed archived measurements")
    print(stage, digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--snapshot", type=Path, default=original.fields.PARENT)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=2)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(inputs(a.reports), a.stage, a.out, a.snapshot, a.workers, a.verify)
