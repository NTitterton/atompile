"""Compare the two drive orders on identical installations, including shaft displacement."""

from __future__ import annotations

import gzip
import json
import math
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile.fetch import atomic_json, digest

from . import backdrive as b
from . import mount_report, opposed, tournament
from .tandem import evaluate

PLAN = Path("configs/backdrive.json")
REPORT = Path("reports/backdrive.json")
ROOT = Path("runs/reversing")
PARTS = ("S16", "S8")
MODES = ("warm", "half", "rest")


def read(path):
    return json.loads(path.read_bytes())


def schedules(plan):
    rng = np.random.default_rng(plan["seed"])
    spread = plan["spread"]
    i = 0
    for pitch in plan["pitch_ps"]:
        for load in plan["load_pn_nm"]:
            repeat = int(rng.integers(4))
            for quarter in range(4):
                a, c, d, e = rng.uniform(-1, 1, 4)
                t = b.Trial(
                    "S16",
                    load,
                    pitch,
                    support=plan["support_nn"],
                    start=round(float(4 * quarter + 2 * (1 + a)), 6),
                    ds=round(float(spread["span"] * c), 6),
                    dz=round(float(spread["axial"] * d), 6),
                    scale=round(float(1 + spread["scale"] * e), 6),
                    dt=plan["dt_ps"],
                )
                modes = dict(warm=t)
                if repeat == quarter:
                    modes.update(half=replace(t, dt=t.dt / 2), rest=replace(t, cold=True))
                for mode, trial in modes.items():
                    for item in [trial, trial.swap()]:
                        yield dict(case=i, cell=i // 4, mode=mode, spec=asdict(item))
                i += 1


def arms(plan):
    baseline = b.Program(**plan["parallel"])
    if (baseline.small, baseline.large, baseline.stagger) != (53, 59, 0.5):
        raise ValueError("Unexpected tooth program")
    result = {
        "single": (False, replace(baseline, stagger=None)),
        "aligned": (False, replace(baseline, stagger=0.0)),
        "staggered": (False, baseline),
        "intact": (False, replace(baseline, small=0, large=0)),
        "opposed": (True, baseline),
    }
    if plan.get("opposed") and plan["opposed"] != plan["parallel"]:
        result["opposed_search"] = (True, b.Program(**plan["opposed"]))
    return result


def recipe(plan):
    reports = {}
    for key, version in (("parallel", "bidirectional"), ("opposed", "opposed")):
        path = Path("reports") / (
            "backdrive-screen.json" if key == "parallel" else "opposed-screen.json"
        )
        data = read(path)
        if (
            digest(path) != plan["screens"][key]
            or data["selected"] != plan[key]
            or data["protocol"]["search"] != version + "-screen-v1"
            or data["protocol"]["cad"] != digest(b.parts.REFERENCE)
        ):
            raise ValueError("Changed development screen or CAD")
        for name, expected in data["protocol"]["methods"].items():
            if digest(Path(__file__).with_name(name)) != expected:
                raise ValueError("Different simulation methods")
        reports[key] = data["observations"]
    return dict(
        plan=plan,
        programs={k: dict(flipped=f, program=asdict(p)) for k, (f, p) in arms(plan).items()},
        schedules=list(schedules(plan)),
        observations=reports,
        simulator=tournament.version(plan["version"]),
        cad=digest(b.parts.REFERENCE),
        sources={
            Path(f).name: digest(Path(f))
            for f in [
                __file__,
                b.__file__,
                opposed.__file__,
                b.retrofit.__file__,
                mount_report.__file__,
            ]
        },
    )


def placement(program, spec, flip):
    """Apply a common rigid translation to both tracks of the loaded shaft."""
    fn = opposed.setup if flip else b.setup
    mesh, mount = fn(program, replace(spec, ds=0.0, dz=0.0))
    return mesh, mount.shift(spec.ds, -spec.dz if spec.input == "S16" else spec.dz)


def simulate(program, spec, flip):
    mesh, mount = placement(program, spec, flip)
    duty = SimpleNamespace(load=spec.load, pitch=spec.pitch, support=spec.support, goal="delivery")
    return evaluate(
        mesh, mount, duty, dict(scale=spec.scale, cold=spec.cold), pitches=spec.pitches, dt=spec.dt
    )


def check(program, spec, m):
    reverse = spec.input == "S16"
    if any(isinstance(v, float) and not math.isfinite(v) for v in m.values()):
        raise ValueError("Nonfinite measurement")
    mount_report.verify_trial(
        m,
        [0, 0, program.span + spec.ds, (program.axial + spec.dz) * (-1 if reverse else 1), 0],
        dict(start=0, scale=spec.scale, cold=spec.cold),
        dict(pitches=spec.pitches, dt=spec.dt),
        dict(pitch=spec.pitch, load=spec.load, support=spec.support, goal="delivery"),
        follower_teeth=8 if reverse else 16,
    )
    if m["status"] != "unseated":
        a, c = ("S16", "S8") if reverse else ("S8", "S16")
        if (
            not m["mesh"].startswith(a)
            or "-" + c not in m["mesh"]
            or abs(m["initial_phase_teeth"]) > 0.35
        ):
            raise ValueError("Mismatched drive order")
    return min(1.0, m["delivery_fraction"]) if m["admissible"] else 0.0


def tasks(protocol):
    for setup in protocol["schedules"]:
        for name in protocol["programs"]:
            yield dict(name=name, **setup)


def trial(task, protocol):
    params = protocol["programs"][task["name"]]
    return b.Program(**params["program"]), b.Trial(**task["spec"]), params["flipped"]


def verify_rows(protocol, rows):
    for item, entry in zip(tasks(protocol), rows, strict=True):
        program, spec, _ = trial(item, protocol)
        if entry["task"] != item or entry["reference_work_ev"] != spec.reference_work:
            raise ValueError("Changed operating specification")
        if check(program, spec, entry["metrics"]) != entry["credit"]:
            raise ValueError("Wrong credited delivery")


def collect(root, protocol, workers, verify):
    path = root / "recipe.json"
    if not verify and not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(path, protocol)
    if read(path) != protocol:
        raise ValueError("Different backdrive protocol")
    sha = digest(path)

    def one(task):
        file = root / (tournament.fingerprint(task) + ".json")
        if not verify and not file.exists():
            p, t, flip = trial(task, protocol)
            result = simulate(p, t, flip)
            payload = dict(
                task=task,
                metrics=result,
                credit=check(p, t, result),
                reference_work_ev=t.reference_work,
            )
            atomic_json(file, dict(recipe=sha, row=payload, digest=tournament.fingerprint(payload)))
        data = read(file)
        if data["recipe"] != sha or data["digest"] != tournament.fingerprint(data["row"]):
            raise ValueError("Changed match")
        return data["row"]

    order = list(tasks(protocol))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = []
        for j, row in enumerate(pool.map(one, order), 1):
            rows.append(row)
            if j % 12 == 0 or j == len(order):
                print(j, "of", len(order), "trials", flush=True)
    verify_rows(protocol, rows)
    return rows


def describe(entries):
    passing = [r["metrics"]["delivery_fraction"] for r in entries if r["metrics"]["admissible"]]
    return dict(
        count=len(entries),
        passed=len(passing),
        credit=float(np.mean([r["credit"] for r in entries])),
        delivery_if_pass=float(np.mean(passing)) if passing else None,
        status=dict(Counter(r["metrics"]["status"] for r in entries)),
    )


def contrast(a, b, indices):
    if len(a) != len(b) or any(
        x["task"]["case"] != y["task"]["case"] for x, y in zip(a, b, strict=True)
    ):
        raise ValueError("Unpaired programs")

    def summary(name):
        def val(row):
            return row[name] if name == "credit" else row["metrics"][name]

        d = np.asarray([float(val(x)) - float(val(y)) for x, y in zip(a, b, strict=True)])
        ci = np.quantile(d[indices].mean(1), [0.025, 0.975])
        return dict(
            delta=float(d.mean()),
            interval=ci.tolist(),
            wins=int(sum(d > 0)),
            losses=int(sum(d < 0)),
        )

    common = [
        (x["metrics"]["delivery_fraction"], y["metrics"]["delivery_fraction"])
        for x, y in zip(a, b, strict=True)
        if x["metrics"]["admissible"] and y["metrics"]["admissible"]
    ]
    return dict(
        credit=summary("credit"),
        admissible=summary("admissible"),
        common=len(common),
        delivery=np.mean(common, axis=0).tolist() if common else None,
    )


def summarize(protocol, rows):
    plan = protocol["plan"]
    verify_rows(protocol, rows)
    names = list(protocol["programs"])
    index = {
        (r["task"]["name"], r["task"]["case"], r["task"]["spec"]["input"], r["task"]["mode"]): r
        for r in rows
    }
    if len(index) != len(rows):
        raise ValueError("Duplicated measurement")
    main = sorted({k[1] for k in index})
    repeats = sorted({k[1] for k in index if k[-1] == "half"})
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draws = plan["draws"]
    samples = np.hstack([rng.choice(main[i : i + 4], (draws, 4)) for i in range(0, len(main), 4)])
    results = {}
    controls = {}
    for name in names:
        results[name] = {}
        both = 0
        for i in main:
            u, v = [index[name, i, src, "warm"] for src in PARTS]
            if u["reference_work_ev"] != v["reference_work_ev"]:
                raise ValueError("Inequivalent work")
            both += int(u["metrics"]["admissible"] and v["metrics"]["admissible"])
        results[name]["both"] = both
        for src in PARTS:
            normal = [index[name, i, src, "warm"] for i in main]
            extra = [index[name, i, src, "half"] for i in repeats]
            jitter = [index[name, i, src, "rest"] for i in repeats]
            paired = [normal[i] for i in repeats]
            results[name][src] = dict(
                warm=describe(normal),
                half=describe(extra),
                rest=describe(jitter),
                subset=describe(paired),
                signs={
                    label: describe([r for r in normal if r["task"]["spec"]["load"] * s > 0])
                    for s, label in ((-1, "negative"), (1, "positive"))
                },
                step_disagreements=sum(
                    u["metrics"]["admissible"] != v["metrics"]["admissible"]
                    for u, v in zip(paired, extra, strict=True)
                ),
            )
    for challenger, baseline in plan["comparisons"]:
        controls[challenger + "_minus_" + baseline] = {
            src: contrast(
                [index[challenger, i, src, "warm"] for i in main],
                [index[baseline, i, src, "warm"] for i in main],
                samples,
            )
            for src in PARTS
        }
    return dict(
        plan=plan,
        study=tournament.fingerprint(protocol),
        observations=tournament.fingerprint(rows),
        steps=sum(r["metrics"]["steps"] for r in rows),
        trials=len(rows),
        setups=len(main),
        repeated=len(repeats),
        results=results,
        comparisons=controls,
    )


def archive(path, protocol, rows):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        out = Path(temp) / "observations.json.gz"
        raw = json.dumps(
            dict(protocol=protocol, rows=rows), allow_nan=False, separators=(",", ":")
        ).encode()
        out.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
        check_archive(out, summarize(protocol, rows))
        out.rename(path)


def check_archive(path, report):
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    protocol = data["protocol"]
    plan = read(PLAN)
    if (
        protocol["plan"] != plan
        or protocol["schedules"] != list(schedules(plan))
        or protocol["programs"]
        != {k: dict(program=asdict(p), flipped=f) for k, (f, p) in arms(plan).items()}
        or summarize(protocol, data["rows"]) != report
    ):
        raise ValueError("Inconsistent stored backdrive comparison")
    return report
