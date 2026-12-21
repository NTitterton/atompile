"""Test deployment budgets on a sealed library without using full cycles for selection."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile.curriculum import examples
from atompile.fetch import digest
from nanollm.gears.mount_report import verify_trial
from nanollm.gears.tournament import fingerprint
from nanollm.synthesis import questions, space, teachers

from . import analysis, neighbors, physical, ranking

PLAN = Path("configs/library-budget.json")
CONTROL = Path("configs/library-neighbors.json")
ROOT = Path("runs/library-budget")
PANEL = Path("reports/library.json")
REPORT = Path("reports/library-budget.json")
N = 16


def control_input(r):
    return SimpleNamespace(
        **r.record()["window"], goal=r.goal, support=r.support, request_id=fingerprint(r.record())
    )


def neighbor_control(values):
    by_id = {fingerprint(r.record()): scores for r, scores in values.items()}
    training = SimpleNamespace(
        split="train",
        observations=[control_input(r) for r in values],
        utility=lambda row, index: by_id[row.request_id][index],
    )
    return neighbors.Nearest(training, physical.read(CONTROL))


def ranks(control, req, decision, fields, menus, selected):
    programs = decision["programs"][:N]
    if sorted(fields) != ["restricted", "self_play", "supervised"] or len(programs) != N:
        raise ValueError("Missing policy distributions")
    ordered = {}
    for key, v in fields.items():
        dist = ranking.distribution(menus, v, programs)
        ordered[key] = [
            row["library_index"]
            for row in sorted(dist, key=lambda x: -x["library_log_probability"])
        ]
    ordered["recommended"] = ordered[selected]
    if any(order[0] != decision["actions"][k] for k, order in ordered.items()):
        raise ValueError("Ranking no longer matches one-choice prediction")
    ids = control.neighbors(control_input(req))
    ordered["neighbors"] = sorted(
        range(N), key=lambda i: -math.fsum(control.values[key][i] for key in ids)
    )
    return ordered


def random_selection(utility, k):
    """Exact winner probabilities under sampling without replacement and first-wins ties."""
    n = len(utility)
    if not np.isfinite(utility).all() or type(k) is not int or not 1 <= k <= n:
        raise ValueError("Invalid menu or proposal budget")
    total = math.comb(n, k)
    weight = []
    for v in utility:
        less = sum(x < v for x in utility)
        tied = sum(x == v for x in utility)
        weight.append((math.comb(less + tied, k) - math.comb(less, k)) / (total * tied))
    return np.asarray(weight)


def choices(plan, order, short):
    """Select exclusively by short utility, before loading any full-cycle measurements."""
    if (
        len(short) != N
        or not np.isfinite(short).all()
        or set(order) != (set(plan["controls"]) - {"uniform"}) | {"recommended"}
        or any(type(k) is not int or not 1 <= k <= N for k in plan["budgets"])
    ):
        raise ValueError("Incomplete short results")
    result = {}
    for key, ids in order.items():
        if sorted(ids) != list(range(N)):
            raise ValueError("Repeated or absent program")
        for k in plan["budgets"]:
            prefix = ids[:k]
            index = max(prefix, key=short.__getitem__)
            result[f"{key}_{k}"] = dict(index=index, extra=k - int(0 in prefix))
    for k in plan["budgets"]:
        p = random_selection(short, k)
        result[f"uniform_{k}"] = dict(weights=p.tolist(), extra=k * (1 - 1 / N))
    return result


def read_inputs(root, domain, cfg, prior):
    source = root / "test"
    study = physical.read(source / "forecast.json")
    lock = physical.read(root / "locked.json")
    records = physical.read(source / "actions.json")
    logp = physical.read(source / "fields.json")
    archive = physical.read(root / "screen/frozen.json")["archive"]
    common = root / "questions/test.parquet"
    meta = physical.read(common.with_suffix(".json"))
    if (
        study["proposed"] != fingerprint(records)
        or study["config"] != cfg
        or study["lock"] != lock
        or study["scores"] != digest(source / "fields.json")
        or study["requests"] != digest(common.with_suffix(".json"))
        or meta["sha256"] != digest(common)
        or meta["lock"] != digest(root / "locked.json")
        or lock["archive"] != fingerprint(archive)
        or study["ranking"] != digest(Path(ranking.__file__))
    ):
        raise ValueError("Missing or altered predictions")
    _, values = physical.evaluate(root, cfg, prior, domain, "supervision", archive)
    estimator = neighbor_control(values)
    requests = physical.operating_tests(cfg, prior)
    inputs = []
    for i, (d, row, v, r) in enumerate(
        zip(records, examples([common]), logp, requests, strict=True)
    ):
        item = questions.Observation.read(row, domain)
        if (
            d["index"] != i
            or d["request"] != r.record()
            or item.request != r
            or item.role != "test"
            or d["programs"][:N] != physical.programs(r.window, archive)
        ):
            raise ValueError("Different library test arrangement")
        rank = ranks(estimator, r, d, v, domain.choices(r.window.pair), lock["recommended"])
        inputs.append((item, d, rank))
    return inputs


def measure(domain, obs, programs, mode, path, pool):
    req = obs.request
    job = dict(request=req.record(), programs=programs, screen=mode)
    if not path.exists() and pool is not None:
        jobs = [(req, p, {}, mode["pitches"], mode["dt"]) for p in programs[1:]]
        data = [obs.reference, *pool.map(domain.measure, jobs)]
        teachers.persist(path, dict(job=job, measurements=data, sha256=fingerprint(data)))
    found = physical.read(path)
    trials = found["measurements"]
    if (
        found["job"] != job
        or trials[0] != obs.reference
        or fingerprint(trials) != found["sha256"]
        or programs[0] != list(space.CENTER)
    ):
        raise ValueError("Changed nominal screen")
    for p, result in zip(programs, trials, strict=True):
        pair, mount = domain.build(req.window, p)
        if result.get("mesh", pair.key) != pair.key:
            raise ValueError("Different screened pair")
        move = [*p[:2], mount.span, mount.axial, mount.clock]
        verify_trial(
            result,
            move,
            {"start": 0},
            mode,
            {**req.record(), **req.record()["window"]},
            follower_teeth=pair.follower.teeth,
        )
    return trials


def screen(base=physical.ROOT, dest=ROOT, workers=0):
    if not 0 <= workers <= 12:
        raise ValueError("Expected zero through twelve workers")
    plan, cfg, prior = map(physical.read, (PLAN, physical.PLAN, physical.PREVIOUS))
    if plan["parent"] != cfg["version"] or plan["screen"] != {"pitches": 2, "dt": 0.02}:
        raise ValueError("Different compose rule")
    domain = space.Domain()
    inputs = read_inputs(base, domain, cfg, prior)
    protocol = dict(
        plan=plan,
        forecast=digest(base / "test/forecast.json"),
        simulator=teachers.provenance(cfg),
        training=digest(base / "supervision/frozen.json"),
        neighbors=digest(CONTROL),
        code={
            p.name: digest(p)
            for p in (Path(__file__), Path(neighbors.__file__), Path(analysis.__file__))
        },
    )
    if workers:
        teachers.persist(dest / "protocol.json", protocol)
    if physical.read(dest / "protocol.json") != protocol:
        raise ValueError("Protocol changed")
    sealed = []
    with ThreadPoolExecutor(max_workers=workers or 1) as pool:
        for i, (obs, decision, order) in enumerate(inputs):
            file = dest / f"short-{i:03d}.json"
            trials = measure(
                domain,
                obs,
                decision["programs"][:N],
                plan["screen"],
                file,
                pool if workers else None,
            )
            short = [r["utility"] for r in trials]
            picks = choices(plan, order, short)
            sealed.append(
                dict(
                    request_id=fingerprint(obs.request.record()),
                    screen=digest(file),
                    steps=sum(t["steps"] for t in trials[1:]),
                    order=order,
                    utility=short,
                    picks=picks,
                )
            )
            if (i + 1) % 16 == 0:
                print("Checked screens", i + 1, "of", len(inputs), flush=True)
    footer = dict(protocol=digest(dest / "protocol.json"), rows=sealed)
    if workers:
        teachers.persist(dest / "choices.json", footer)
    if physical.read(dest / "choices.json") != footer:
        raise ValueError("Results no longer reproduce the chosen programs")
    return plan, cfg, prior, inputs, sealed


def rewards(choices, results, fields):
    if len(results) != N:
        raise ValueError("Need all 16 long-cycle outcomes")
    y = np.asarray([[r[k] for k in fields] for r in results])
    if not np.isfinite(y).all():
        raise ValueError("Missing outcome")
    out = {}
    for key, pick in choices.items():
        scores = y[pick["index"]] if "index" in pick else np.asarray(pick["weights"]) @ y
        out[key] = dict(zip(fields, scores.tolist(), strict=True), extra=pick["extra"])
    return out


def compare(plan, cfg, requests, rows):
    draws = analysis.samples(cfg, requests)
    methods = {}
    for key, item in rows[0].items():
        methods[key] = {metric: np.array([r[key][metric] for r in rows]) for metric in item}
    means = {key: {k: float(v.mean()) for k, v in val.items()} for key, val in methods.items()}
    paired = {}
    for left, right in plan["comparisons"]:
        paired[left + "-" + right] = {
            k: analysis.contrast(
                methods[left][k], methods[right][k], draws, cfg["bootstrap"]["interval"]
            )
            for k in plan["measures"]
        }
    return dict(requests=len(requests), means=means, comparisons=paired)


def assess(base, dest, parent, report, *, verify=False):
    plan, cfg, prior, inputs, sealed = screen(base, dest)
    reference = physical.read(parent)
    source = base / "test"
    if (
        digest(source / "protocol.json") != reference["protocol"]
        or physical.read(source / "protocol.json")["forecast"] != digest(source / "forecast.json")
        or reference != physical.read(source / "results.json")
    ):
        raise ValueError("Unverified full-cycle outcomes")
    rows = []
    trials = {}
    for i, ((obs, decision, _), selection) in enumerate(zip(inputs, sealed, strict=True)):
        path = source / f"window-{i:03d}.json"
        trials[path.name] = digest(path)
        data = physical.read(path)
        row = data["row"]
        if (
            row["request"] != obs.request.record()
            or [t["program"] for t in row["attempts"]] != decision["programs"]
            or data["sha256"] != fingerprint(row)
            or data["inputs"] != fingerprint(dict(panel=reference["protocol"], decision=decision))
        ):
            raise ValueError("Changed cycle scores or ordering")
        outcomes = [analysis.metrics(t) for t in row["attempts"][:N]]
        rows.append(rewards(selection["picks"], outcomes, plan["measures"]))
    if fingerprint(trials) != reference["test"]["blocks"]:
        raise ValueError("Changed cycle files")
    result = dict(
        version=plan["version"],
        objective=plan["primary"],
        settings=plan,
        parent=digest(parent),
        selections=digest(dest / "choices.json"),
        proposals=len(inputs) * N,
        extra=len(inputs) * (N - 1),
        steps=sum(row["steps"] for row in sealed),
    )
    for group, pairs in (
        ("familiar", prior["training_pairs"]),
        ("reversed", prior["transfer_pairs"]),
    ):
        indices = [i for i, (obs, _, _) in enumerate(inputs) if obs.request.window.pair in pairs]
        outcome = compare(
            plan, cfg, [inputs[i][0].request for i in indices], [rows[i] for i in indices]
        )
        for policy in ("restricted", "supervised", "self_play", "recommended", "uniform"):
            observed = outcome["means"][policy + "_1"]
            original = reference[group]["methods"][policy]
            for field in plan["measures"]:
                expected = original[field] / (len(indices) if field == "all_pass" else 1)
                if not math.isclose(observed[field], expected, abs_tol=1e-13):
                    raise ValueError("Different one-proposal result")
        result[group] = outcome
    if not verify:
        teachers.persist(report, result)
    if physical.read(report) != result:
        raise ValueError("Changed budget comparison")
    return result
