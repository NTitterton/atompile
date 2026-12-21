"""Score every locked placement adapter. Keep paired request draws fixed across recipes."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import placement_study as study
import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import adapter


def selected(root, cfg):
    lock = json.loads((root / "selection.json").read_bytes())
    inputs = lock["inputs"]
    context = fingerprint(inputs)
    if (
        lock["phase"] != "selected"
        or lock["context"] != context
        or lock["machines"] != cfg["machines"]
        or inputs["recipe"] != study.recipe(cfg)
        or set(inputs["splits"]) != set(study.states.VALIDATION)
    ):
        raise ValueError("Missing or different training recipe")
    requested = [(arm, seed) for arm in cfg["arms"] for seed in cfg["seeds"]]
    runs = [study.records(root, arm, seed, context) for arm, seed in requested]
    actual = [dict(arm=r["arm"], seed=r["seed"], sha256=fingerprint(r)) for r in runs]
    if actual != lock["runs"] or study.ranking(runs, cfg) != lock["ranking"]:
        raise ValueError("Selection differs from frozen record")
    for r in runs:
        history = r["history"]
        if [(v["phase"], v["epoch"]) for v in history] != [
            (phase, k + 1) for phase in ("sft", "rl") for k in range(cfg[phase]["epochs"])
        ]:
            raise ValueError("Incomplete epoch history")
        sft = [v for v in history if v["phase"] == "sft"]
        for k, choices in (("sft", sft), ("last", [history[-1]]), ("selected", history)):
            if r["weights"][k]["summary"] != max(choices, key=lambda v: v["validation"]["score"]):
                raise ValueError("Incorrect validation choice")
    return lock, runs


def grouping(rows, cfg):
    strata = defaultdict(list)
    for i, r in enumerate(rows):
        strata[r["task"], r["group"]].append(i)
    denom = Counter(task for task, _ in strata)
    if (
        not len(rows)
        or len(set(r["id"] for r in rows)) != len(rows)
        or set(denom) != set(cfg["selection"])
    ):
        raise ValueError("Incomplete matching")
    return [
        (task, group, np.array(indices), cfg["selection"][task] / denom[task])
        for (task, group), indices in sorted(strata.items())
    ]


def contrast(C, D, cfg):
    """Treat the supplied seeds and held-out shaft/mesh families as fixed."""
    if not len(C) == len(D) == len(cfg["seeds"]):
        raise ValueError("Pair each seed")

    def signature(rows):
        return [(r["id"], r["task"], r["group"], r["solvable"]) for r in rows]

    key = signature(C[0])
    if any(signature(m) != key for m in [*C, *D]):
        raise ValueError("Unmatched requests")
    strata = grouping(C[0], cfg)

    def values(x):
        return np.array([[float(r["utility"]) * 0.5 for r in y] for y in x])

    gap = values(C) - values(D)
    weights = np.zeros(len(key))
    item = gap.mean(axis=0)
    bootstrap = cfg["bootstrap"]
    rng = np.random.default_rng(bootstrap["seed"])
    estimates = np.zeros(bootstrap["draws"])
    groups = []
    for task, name, indices, w in strata:
        weights[indices] = w / len(indices)
        groups.append(
            dict(
                task=task,
                group=name,
                requests=len(indices),
                delta=float(item[indices].mean()),
                weight=w,
            )
        )
        estimates += w * rng.choice(item[indices], size=(len(estimates), len(indices))).mean(axis=1)
    seeds = gap @ weights
    if not np.isclose(weights.sum(), 1) or not np.isfinite(estimates).all():
        raise ValueError("Invalid request weights")
    by_task = {}
    for task in cfg["selection"]:
        idx = [i for i, k in enumerate(key) if k[1] == task]

        def outcome(side, indices=idx):
            return np.array([[m[i]["passed"] for i in indices] for m in side], dtype=bool)

        a, b = outcome(C), outcome(D)
        by_task[task] = dict(
            requests=len(idx),
            gained=(a & ~b).sum(axis=1).tolist(),
            lost=(~a & b).sum(axis=1).tolist(),
            net=float((a.sum() - b.sum()) / len(C)),
            delta=float(item[idx] @ weights[idx]) / cfg["selection"][task],
        )
    return dict(
        delta=float(seeds.mean()),
        seeds=seeds.tolist(),
        q=np.quantile(estimates, bootstrap["quantiles"]).tolist(),
        tasks=by_task,
        groups=groups,
    )


def score_family(policy, record, results, cfg):
    weights = record["weights"]
    latest = {"sft": None, "last": None, "selected": None}
    for stage in study.SELECTIONS:
        summary, decisions = policy(stage)
        latest[stage] = dict(
            phase=weights[stage]["summary"]["phase"],
            epoch=weights[stage]["summary"]["epoch"],
            sha256=weights[stage]["sha256"],
            validation=weights[stage]["summary"]["validation"]["score"],
            test=summary,
        )
        results[(record["arm"], record["seed"], stage)] = decisions
    if record["parameters"] != (2880 + len(study.ACTION_ID)) * cfg["sft"]["rank"]:
        raise ValueError("Unexpected output projection")
    return dict(
        arm=record["arm"],
        seed=record["seed"],
        parameters=record["parameters"],
        checkpoints=latest,
        epochs=[
            dict(
                phase=v["phase"],
                epoch=v["epoch"],
                validation=v["validation"]["score"],
                prompts=v["prompts"],
                tokens=v["tokens"],
                updates=v["updates"],
                duels=v.get("duels", 0),
            )
            for v in record["history"]
        ],
    )


def compare(results, cfg):
    contrasts = {}

    def pair(left, lstage, right, rstage):
        name = f"{left}.{lstage}/{right}.{rstage}"
        a = [results[left, seed, lstage] for seed in cfg["seeds"]]
        b = [results[right, seed, rstage] for seed in cfg["seeds"]]
        contrasts[name] = contrast(a, b, cfg)

    for left, right in (
        ("robust_subset", "nominal_subset"),
        *cfg["secondaries"],
        ("robust_subset", "nominal_all"),
    ):
        for stage in study.SELECTIONS:
            pair(left, stage, right, stage)
    for arm in cfg["arms"]:
        for stage in ("last", "selected"):
            pair(arm, stage, arm, "sft")
    return contrasts


def summarize(results, cfg):
    means = {}
    for arm in cfg["arms"]:
        means[arm] = {}
        for stage in study.SELECTIONS:
            summaries = [
                study.measure(results[arm, s, stage], cfg["selection"]) for s in cfg["seeds"]
            ]
            fields = {}
            for task in cfg["selection"]:
                values = [m["tasks"][task] for m in summaries]
                fields[task] = {k: float(np.mean([v[k] for v in values])) for k in values[0]}
            scores = [r["score"] for r in summaries]
            means[arm][stage] = dict(mean=float(np.mean(scores)), scores=scores, tasks=fields)
    return means


def export(root, folder, lock, head, cfg, batch, results):
    name = lock["ranking"]["winner"]
    seed = lock["ranking"]["arms"][name]["seed"]
    model = adapter.SparseLoRA.read(root / name / str(seed) / "selected.safetensors", head)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Export to a new directory")
    model.export(folder, cfg["base"], head)
    tensors = load_file(folder / "adapter_model.safetensors")
    A = tensors["base_model.model.lm_head.lora_A.weight"]
    B = tensors["base_model.model.lm_head.lora_B.weight"]
    allowed = torch.zeros(head.vocab, dtype=torch.bool)
    allowed[head.tokens] = True
    if (
        B[~allowed].count_nonzero()
        or not torch.equal(B[head.tokens], model.B)
        or not torch.equal(A, model.A)
    ):
        raise ValueError("Changed adapter factors")
    _, actual = study.assess(model, batch, cfg)
    if actual != results[name, seed, "selected"]:
        raise ValueError("Incorrect recipe or seed")
    return dict(
        arm=name,
        seed=seed,
        files={k: digest(folder / k) for k in ("adapter_config.json", "adapter_model.safetensors")},
    )


def collect(root, cfg, lock, runs, data, states):
    head = adapter.Readout.load(study.states.FOLDER)
    held = study.inputs(data, "test", head, states, need_lengths=False)
    if len(held) != 2432 or any(r.split != "test" for r in held.rows):
        raise ValueError("Unexpected test population")
    fitted = set()
    for role in study.states.VALIDATION:
        for task in study.states.PLACEMENTS:
            ds = study.states.features(data, task, role)
            expected = lock["inputs"]["splits"][role][task]["recipe"]
            if study.states.recipe(ds, task, role, data.sha256) != expected:
                raise ValueError("Input population changed")
            fitted.update(r.group for r in ds.rows)
    if fitted.intersection(r.group for r in held.rows):
        raise ValueError("Contamination by fitting or validation geometries")
    study.games(data, held)
    empty = held.init_model(cfg["sft"], head)
    base, reference = study.assess(empty, held, cfg)
    results = {}
    compact = []
    for r in runs:
        arm, seed = r["arm"], r["seed"]

        def policy(stage, name=arm, idx=seed):
            path = root / name / str(idx) / (stage + ".safetensors")
            return study.assess(adapter.SparseLoRA.read(path, head), held, cfg)

        row = score_family(policy, r, results, cfg)
        compact.append(row)
        print(
            arm,
            seed,
            *[round(row["checkpoints"][k]["test"]["score"], 6) for k in study.SELECTIONS],
            flush=True,
        )
    return results, reference, base, compact, head, held


def output_decisions(folder, results, reference):
    decisions = {"base": reference}
    for (arm, seed, stage), rows in results.items():
        decisions[f"{arm}.{seed}.{stage}"] = rows
    f = folder / "test-decisions.json.gz"
    buf = json.dumps(decisions, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if f.exists():
        if gzip.decompress(f.read_bytes()) != buf:
            raise ValueError("Different test output for the same selection")
    else:
        tmp = f.with_suffix(".partial")
        tmp.write_bytes(gzip.compress(buf, compresslevel=5, mtime=0))
        tmp.replace(f)
    return dict(sha256=digest(f), decisions=len(reference) * len(decisions))


def total(compact):
    by_stage = {}
    for phase in ("sft", "rl"):
        counts = Counter()
        for run in compact:
            for ep in run["epochs"]:
                if ep["phase"] == phase:
                    counts.update({k: ep[k] for k in ("tokens", "prompts", "updates", "duels")})
        by_stage[phase] = dict(counts)
    return by_stage


def run(a):
    cfg = json.loads(study.SETTINGS.read_bytes())
    lock, runs = selected(a.run, cfg)
    data = Snapshot(a.machines, sha256=cfg["machines"])
    print("Verified validation lock", digest(a.run / "selection.json"), flush=True)
    results, ref, base, compact, head, held = collect(a.run, cfg, lock, runs, data, a.states)
    contrasts = compare(results, cfg)
    summary = summarize(results, cfg)
    for k, v in contrasts.items():
        left, right = k.split("/")
        x, y = left.split(".")
        m, n = right.split(".")
        delta = summary[x][y]["mean"] - summary[m][n]["mean"]
        if not math.isclose(delta, v["delta"], abs_tol=1e-12):
            raise ValueError("Request and score deltas disagree")
    report = dict(
        version=cfg["version"],
        context=lock["context"],
        selection=digest(a.run / "selection.json"),
        ranking=lock["ranking"],
        cfg=cfg,
        base=base,
        heldout=held.identity,
        runs=compact,
        totals=total(compact),
        means=summary,
        contrasts=contrasts,
        decisions=output_decisions(a.run, results, ref),
        export=export(a.run, a.export, lock, head, cfg, held, results),
    )
    atomic_json(a.out, report)
    print("Primary", contrasts["robust_subset.sft/nominal_subset.sft"]["delta"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--run", type=Path, default=study.DEFAULT)
    p.add_argument("--states", type=Path, default=study.states.STATES)
    p.add_argument("--export", type=Path, default=Path("artifacts/experiments/placement-head"))
    p.add_argument("--out", type=Path, default=Path("reports/placement-study.json"))
    a = p.parse_args()
    if any(
        output.resolve().is_relative_to(p.resolve())
        for output in (a.out, a.run, a.export)
        for p in (a.machines, a.states)
    ):
        p.error("Choose separate result paths")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(a)
