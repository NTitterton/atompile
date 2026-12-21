"""Run free three-gear motion on the twelve screened layouts and the intact control."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import idler_fields as fields
import idler_screen as screen
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.transmission import free_idler as fi

PLAN = Path(__file__).resolve().parents[1] / "configs/free-idler.json"
LOCK = "9e8640c48aa8825a03abcf2e7f744d52299c13ef989274c2646eb66d88c54a97"
RUNS = Path("runs/free-idler")
STAGES = ("nominal", "validation", "test")


def read(path):
    return json.loads(path.read_bytes())


def protocol():
    if digest(PLAN) != LOCK or read(PLAN)["parent"] != fields.REF:
        raise ValueError("Changed drive comparison")
    return read(PLAN)


def layout(spec):
    return fi.Layout(**{k: tuple(v) if isinstance(v, list) else v for k, v in spec.items()})


def menu(cfg, doc):
    control = layout(cfg["control"])
    challengers = [layout(r["layout"]) for r in doc["choices"]]
    if (
        len(set(challengers + [control])) != 13
        or [r.edits[1] for r in challengers] != list(fields.CUTS) * 3
        or any(r.wheel != "S32" or r.clocks != fields.CLOCKS for r in challengers + [control])
    ):
        raise ValueError("Incorrect choice set")
    return [control, *challengers]


def installs(cfg, stage):
    if stage not in STAGES:
        raise ValueError("Invalid evaluation stage")
    if stage == "nominal":
        yield "ordinary", fi.Start()
        return
    limits = cfg["limits"]
    for i in range(16 * cfg[stage]["blocks"]):
        condition = cfg["conditions"][(0, 0, 1, 2)[(i // 4) % 4]]
        draw = np.random.default_rng([cfg[stage]["seed"], i]).uniform(-1, 1, 5)
        dx, dz, ex, ez, ds = map(float, draw)
        yield (
            condition["label"],
            fi.Start(
                load=condition["load"],
                pitch=condition["pitch"],
                cold=condition["cold"],
                start=1 + 2 * (i % 4),
                support=limits["support"],
                dx1=dx * limits["dx"],
                dx2=ex * limits["dx"],
                dz1=dz * limits["dz"],
                dz2=ez * limits["dz"],
                scale=1 + ds * limits["scale"],
            ),
        )


@dataclass(frozen=True)
class Trial:
    stage: str
    setting: int
    case: int
    condition: str
    layout: fi.Layout
    request: fi.Start
    dt: float
    gain: float
    pitches: int
    stiffness: float
    zeta: float


def schedule(cfg, layouts, stage, options):
    for dt, (i, (kind, request)), (index, gain) in product(
        cfg[stage]["dt_ps"], enumerate(installs(cfg, stage)), options
    ):
        if gain not in cfg["gains"] or not 0 <= index < len(layouts):
            raise ValueError("Incorrect motor setting")
        yield Trial(
            stage,
            index,
            i,
            kind,
            layouts[index],
            request,
            dt,
            gain,
            cfg["pitches"],
            cfg["stiffness_n_m"],
            cfg["damping_ratio"],
        )


def choice(record):
    t = record["trial"]
    return (t["setting"], t["gain"])


def rank(record):
    r = record["result"]
    i, g = choice(record)
    travel = r.get("travel_pitches", [0.0])[-1]
    return (
        int(r["admissible"]),
        r["credit"],
        -len(r["failures"]),
        min(1.0, travel / r["pitches"]),
        -g,
        -i,
    )


def qualify(layouts, rows):
    selected = []
    for code in (None, *fields.CUTS):
        bucket = [
            r
            for r in rows
            if (None if choice(r)[0] == 0 else layouts[choice(r)[0]].edits[1]) == code
        ]
        selected.append(choice(max(bucket, key=rank)))
    return selected


def final(candidates, nominal, validation):
    notes = {choice(r): rank(r) for r in nominal}

    def key(c):
        results = [r["result"] for r in validation if choice(r) == c]
        return (
            math.fsum(m["credit"] for m in results) / len(results),
            sum(m["admissible"] for m in results),
            *notes[c],
        )

    return [candidates[0], max(candidates[1:], key=key)]


def next_options(cfg, layouts, stage, history):
    if stage == "nominal":
        return list(product(range(len(layouts)), cfg["gains"]))
    candidates = qualify(layouts, history["nominal"])
    if stage == "validation":
        return candidates
    if stage == "test":
        return final(candidates, history["nominal"], history["validation"])
    raise ValueError("Unknown drive stage")


def header(doc):
    d = Path(fi.__file__).parent
    paths = [
        Path(__file__),
        Path(fields.__file__),
        Path(fi.__file__),
        Path(fi.dynamics.__file__),
        Path(fi.radial.__file__),
        Path(fields.parts.__file__),
        d / "free_idler.c",
        d / "chain.c",
        d.parent / "gears/contact.c",
    ]
    return dict(
        plan=LOCK,
        screen=fingerprint(doc),
        sources={p.name: digest(p) for p in paths},
        kernels={p.name: digest(p) for p in (fields.parts.LIBRARY, fi.LIBRARY)},
    )


def verify_contacts(gear, result, tr):
    if tr is None:
        if result["status"] != "unseated":
            raise ValueError("Expected motion")
        return None
    d, h, e, z = gear.train.mounts
    indices = sorted({0, result["steps"], *result["peak_steps"]})
    largest = 0.0
    poses = []
    for i in indices:
        row = tr[i]
        shifted = replace(gear.train, mounts=(d, h, e + row[7], z))
        ab, bc = shifted.contact(row[1:4])
        full = np.r_[ab, bc]
        np.testing.assert_allclose(full, row[11:25], atol=1e-8, rtol=1e-9)
        largest = max(largest, float(abs(full - row[11:25]).max()))
        poses.append(dict(step=i, state=row.tolist()))
    return dict(max_difference=largest, poses=poses)


def single(stock, t):
    gear = stock.machine(t.layout, t.request)
    result, tr = fi.run(
        gear,
        pitches=t.pitches,
        dt=t.dt,
        gain=t.gain,
        stiffness=t.stiffness,
        zeta=t.zeta,
        record=True,
    )
    return dict(trial=asdict(t), result=result, contact=verify_contacts(gear, result, tr))


def expected(cfg, layouts, stage, history):
    options = next_options(cfg, layouts, stage, history)
    trials = list(schedule(cfg, layouts, stage, options))
    if (
        len(trials) != len(set(trials))
        or len(trials) != {"nominal": 65, "validation": 80, "test": 128}[stage]
    ):
        raise ValueError("Incomplete list of trials")
    return trials


def stage_plan(source, history, trials):
    return dict(
        source=source,
        previous={k: fingerprint(v) for k, v in history.items()},
        trials=fingerprint(list(map(asdict, trials))),
    )


def matches(item, t):
    if fingerprint(item["trial"]) != fingerprint(asdict(t)):
        raise ValueError("Unexpected trial")
    r = item["result"]
    if (
        fingerprint(r["layout"]) != fingerprint(asdict(t.layout))
        or r["request"] != asdict(t.request)
        or [r["dt_ps"], r["pitches"], r["gain"], r["stiffness_n_m"], r["damping_ratio"]]
        != [t.dt, t.pitches, t.gain, t.stiffness, t.zeta]
        or (r["status"] == "unseated") != (item["contact"] is None)
        or r["failures"] != (["unseated"] if r["status"] == "unseated" else fi.grade(r))
        or r["admissible"] != (not r["failures"])
        or r["credit"] != (r["delivery_fraction"] if r["admissible"] else 0.0)
    ):
        raise ValueError("Inconsistent result")


def prior(path, plan, trials):
    data = read(path)
    rows = data["rows"]
    if data["plan"] != plan or data["sha256"] != fingerprint(rows):
        raise ValueError("Prior stage changed")
    for t, item in zip(trials, rows, strict=True):
        matches(item, t)
    return rows


def collect(stock, root, stage, plan, trials, workers):
    sig = fingerprint(plan)

    def do(t):
        target = root / stage / (fingerprint(asdict(t)) + ".json")
        if target.is_file():
            obj = read(target)
        else:
            item = single(stock, t)
            obj = dict(plan=sig, row=item, sha256=fingerprint(item))
            atomic_json(target, obj)
        item = obj["row"]
        if obj["plan"] != sig or obj["sha256"] != fingerprint(item):
            raise ValueError("Different task or modified record")
        matches(item, t)
        return item

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = []
        for i, row in enumerate(pool.map(do, trials)):
            rows.append(row)
            r = row["result"]
            print(
                stage,
                i + 1,
                "of",
                len(trials),
                choice(row),
                r["failures"],
                *[
                    round(r.get(x) or 0, 5)
                    for x in (
                        "throughput",
                        "late_throughput",
                        "peak_reaction_nn",
                        "min_r_over_sigma",
                        "peak_phase_teeth",
                        "credit",
                    )
                ],
                flush=True,
            )
    return dict(plan=plan, rows=rows, sha256=fingerprint(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--snapshot", type=Path, default=fields.PARENT)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--root", type=Path, default=RUNS)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if any(args.root.resolve().is_relative_to(x.resolve()) for x in (args.snapshot, args.reports)):
        p.error("Do not mix run files with inputs")
    cfg = protocol()
    doc = screen.replay(args.reports)
    layouts = menu(cfg, doc)
    source = header(doc)
    history = {}
    for stage in STAGES:
        trials = expected(cfg, layouts, stage, history)
        plan = stage_plan(source, history, trials)
        path = args.root / (stage + ".json")
        if stage == args.stage:
            print(stage, len(trials), "trials", fingerprint(plan), flush=True)
            if args.plan:
                return
            if not path.exists():
                stock = fields.Stock(args.snapshot)
                atomic_json(path, collect(stock, args.root, stage, plan, trials, args.workers))
        history[stage] = prior(path, plan, trials)
        if stage == args.stage:
            print(
                stage,
                fingerprint(history[stage]),
                sum(r["result"]["admissible"] for r in history[stage]),
                "passes",
            )
            return


if __name__ == "__main__":
    main()
