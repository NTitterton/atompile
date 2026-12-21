"""Direct atomistic selection and matched tests after approximate two-track play."""

from __future__ import annotations

import gzip
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import backdrive as b
from . import balance, reversing
from . import response as f
from .tournament import fingerprint, save

STAGES = ("qualification", "selection", "test")


def schedule(cfg, stage):
    s = cfg[stage]
    rng = np.random.default_rng(s["seed"])
    cases = []
    if stage == "test":
        cells = [(a, t) for a in s["loads"] for t in s["pitch"]]
        per = s["per_cell"]
    else:
        cells = s["settings"]
        per = 1
    for cell, (load, pitch) in enumerate(cells):
        extra = set(rng.choice(per, s.get("repeats", 0), replace=False))
        for i in range(per):
            u = rng.random()
            case = dict(
                index=cell * per + i,
                cell=cell,
                load=load,
                pitch=pitch,
                start=round(float((i + u) * 16 / per), 7),
                **{
                    k: round(float(v + rng.uniform(-s[k], s[k])), 7)
                    for k, v in (("ds", 0), ("dz", 0), ("scale", 1))
                },
            )
            for mode in s["modes"] if i in extra else ["warm"]:
                cases.append(dict(**case, mode=mode))
    return cases


def layouts(cfg, stage, previous):
    axes = balance.menu(cfg)
    if stage == "qualification":
        return {
            f"{tag}-{j}": asdict(balance.parameters(move, axes))
            for tag, row in previous.items()
            for j, move in enumerate(row["finalists"])
        }
    if stage == "selection":
        return {tag: previous["programs"][tag] for tag in previous["kept"]}
    return {
        balance.ORIGINAL: asdict(f.BASE),
        **{tag: previous["programs"][key] for tag, key in previous["winners"].items()},
    }


def reading(cfg, p, case, measurements):
    trials = list(balance.trials(case, cfg))
    if len({t.reference_work for t in trials}) != 1:
        raise ValueError("Different rated output work")
    credit = [reversing.check(p, t, m) for t, m in zip(trials, measurements, strict=True)]
    return dict(
        passes=[int(m["admissible"]) for m in measurements],
        credit=credit,
        delivery=[m["delivery_fraction"] if m["admissible"] else 0.0 for m in measurements],
        utility=[m["utility"] for m in measurements],
    )


def evaluate(cfg, stage, root, programs, cases, workers):
    tasks = [(p, case) for p in programs for case in cases]
    values = {k: [] for k in programs}
    files = {}

    def measure(task):
        label, case = task
        path = root / stage / f"{label}-{case['index']:03d}-{case['mode']}.json"
        p = b.Program(**programs[label])
        job = dict(stage=stage, program=programs[label], case=case, duty=cfg["condition"])
        if workers and not path.is_file():
            obs = [reversing.simulate(p, t, False) for t in balance.trials(case, cfg)]
            save(path, dict(job=job, measurements=obs, sha256=fingerprint(obs)))
        record = f.read(path)
        obs = record["measurements"]
        if job != record["job"] or record["sha256"] != fingerprint(obs):
            raise ValueError("Altered direct measurements")
        reading(cfg, p, case, obs)
        return path.name, digest(path), label, obs

    with ThreadPoolExecutor(max_workers=workers or 1) as pool:
        for i, (name, sha, label, obs) in enumerate(pool.map(measure, tasks), 1):
            values[label].append(obs)
            files[name] = sha
            if workers and (i % 10 == 0 or i == len(tasks)):
                print(stage, i, "of", len(tasks), "installations", flush=True)
    return values, files


def scores(cfg, programs, cases, values):
    if set(programs) != set(values):
        raise ValueError("Different set of designs")
    return {
        key: [
            reading(cfg, b.Program(**p), c, obs) for c, obs in zip(cases, values[key], strict=True)
        ]
        for key, p in programs.items()
    }


def performance(rows):
    u = np.array([r["utility"] for r in rows])
    c = np.array([r["credit"] for r in rows])
    a = np.array([r["passes"] for r in rows])
    return dict(
        count=len(rows),
        all_four=int(a.all(1).sum()),
        passes=int(a.sum()),
        by_direction=a.sum(0).tolist(),
        min_credit=float(c.min(1).mean()),
        mean_credit=float(c.mean()),
        utility=float(u.mean()),
    )


def select(cfg, stage, programs, cases, values):
    data = scores(cfg, programs, cases, values)
    summary = {k: performance(v) for k, v in data.items()}

    def key(name):
        row = summary[name]
        return (*(-row[s] for s in ("all_four", "min_credit", "mean_credit", "utility")), name)

    result = dict(programs=programs, summary=summary)
    if stage == "qualification":
        result["kept"] = []
        for arm in cfg["search"]["arms"]:
            for seed in cfg["search"]["seeds"]:
                subset = [k for k in programs if k.startswith(f"{arm}-{seed}-")]
                if len(subset) != cfg["search"]["finalists"]:
                    raise ValueError("Incomplete qualified policy")
                result["kept"].extend(sorted(subset, key=key)[: cfg[stage]["per_seed"]])
    elif stage == "selection":
        result["winners"] = {
            arm: min((k for k in programs if k.startswith(arm + "-")), key=key)
            for arm in cfg["search"]["arms"]
        }
    else:
        raise ValueError("Final cases cannot be used for selection")
    return result


def paired(left, right, indices):
    def contrast(a, b):
        d = a.astype(float) - b.astype(float)
        return dict(
            mean=float(d.mean()),
            interval=np.quantile(d[indices].mean(1), [0.025, 0.975]).tolist(),
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
        )

    x, y = (np.array([r["passes"] for r in arm], bool) for arm in (left, right))
    a, b = (np.array([r["credit"] for r in arm]) for arm in (left, right))
    raw = (np.array([r["delivery"] for r in arm]) for arm in (left, right))
    mask = x & y
    return dict(
        joint=contrast(x.all(1), y.all(1)),
        pass_rate=contrast(x.mean(1), y.mean(1)),
        credit=contrast(a.mean(1), b.mean(1)),
        common=int(mask.sum()),
        common_delivery=[float(v[mask].mean()) for v in raw] if mask.any() else None,
    )


def results(cfg, programs, cases, values):
    settings = cfg["test"]
    if set(settings["arms"]) != set(programs):
        raise ValueError("Missing final arm")
    data = scores(cfg, programs, cases, values)
    grouped = {
        key: {
            mode: [r for c, r in zip(cases, rows, strict=True) if c["mode"] == mode]
            for mode in settings["modes"]
        }
        for key, rows in data.items()
    }
    repeats = [v["index"] for v in cases if v["mode"] == "half"]
    arms = {}
    for label, groups in grouped.items():
        r = {k: performance(rows) for k, rows in groups.items()}
        small = [groups["warm"][j] for j in repeats]
        r["subset"] = performance(small)
        r["step_disagreements"] = sum(
            x != y
            for g, h in zip(small, groups["half"], strict=True)
            for x, y in zip(g["passes"], h["passes"], strict=True)
        )
        r["statuses"] = dict(Counter(obs["status"] for group in values[label] for obs in group))
        r["all_four_at"] = [i for i, v in enumerate(groups["warm"]) if all(v["passes"])]
        arms[label] = r
    samples = settings["draws"]
    rng = np.random.default_rng(settings["bootstrap_seed"])
    n = settings["per_cell"]
    indices = np.hstack(
        [
            i + rng.integers(0, n, size=(samples, n))
            for i in range(0, len(grouped["league"]["warm"]), n)
        ]
    )
    contrasts = {
        a + "_minus_" + c: paired(grouped[a]["warm"], grouped[c]["warm"], indices)
        for a, c in (("league", "original"), ("league", "uniform"), ("uniform", "original"))
    }
    return dict(results=arms, contrasts=contrasts)


def numbers(values):
    all_runs = [x for trials in values.values() for group in trials for x in group]
    return dict(trajectories=len(all_runs), steps=sum(x["steps"] for x in all_runs))


def reproduce(content):
    cfg = content["settings"]
    previous = content["search"]
    stages = {}
    for stage in STAGES:
        programs = layouts(cfg, stage, previous)
        cases = schedule(cfg, stage)
        values = content[stage]
        counts = numbers(values)
        if stage != "test":
            previous = select(cfg, stage, programs, cases, values)
            stages[stage] = dict(**previous, **counts)
        else:
            stages[stage] = dict(
                programs=programs, **results(cfg, programs, cases, values), **counts
            )
    return dict(
        config=cfg,
        source=content["source"],
        archive=fingerprint(content),
        search=content["search"],
        calibration=content["calibration"],
        **stages,
    )


def restore(path, report):
    with gzip.open(path, "rt") as stream:
        content = json.load(stream)
    if reproduce(content) != report:
        raise ValueError("Different two-track comparison")
    return content


def archive(path, content, report):
    if path.exists():
        if restore(path, report) != content:
            raise ValueError("Different archived data")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp) / "measurements.json.gz"
        raw = json.dumps(content, separators=(",", ":"), allow_nan=False).encode()
        out.write_bytes(gzip.compress(raw, mtime=0))
        restore(out, report)
        out.rename(path)


def run(root, cfg, workers=1, report=balance.REPORT, export=None):
    if not 0 <= workers <= 12:
        raise ValueError("Unexpected worker count")
    source = balance.recipe(cfg)
    lock = f.read(root / "search/locked.json")
    if (
        lock["experiment"] != fingerprint(source)
        or lock["calibration"] != digest(root / "search/check.json")
        or any(
            digest(root / "search" / (name + ".json")) != sha for name, sha in lock["games"].items()
        )
    ):
        raise ValueError("Changed search or simulator")
    info = dict(source=source, search=lock, methods=digest(Path(__file__)))
    content = dict(
        settings=cfg,
        source=fingerprint(info),
        search=lock["results"],
        calibration=f.read(root / "search/check.json"),
    )
    previous = lock["results"]
    for stage in STAGES:
        folder = root / stage
        programs = layouts(cfg, stage, previous)
        cases = schedule(cfg, stage)
        plan = dict(
            source=fingerprint(info), previous=fingerprint(previous), cases=cases, programs=programs
        )
        if not workers and not (folder / "setup.json").is_file():
            raise FileNotFoundError(folder / "setup.json")
        save(folder / "setup.json", plan)
        values, files = evaluate(cfg, stage, root, programs, cases, workers)
        content[stage] = values
        if stage != "test":
            choice = select(cfg, stage, programs, cases, values)
            previous = dict(**choice, files=files, plan=fingerprint(plan))
            if not workers and not (folder / "locked.json").is_file():
                raise FileNotFoundError(folder / "locked.json")
            save(folder / "locked.json", previous)
            print(stage, "locked", len(programs), flush=True)
        else:
            summary = reproduce(content)
            if not workers and not report.is_file():
                raise FileNotFoundError(report)
            save(report, summary)
            if export:
                archive(export, content, summary)
            return summary
