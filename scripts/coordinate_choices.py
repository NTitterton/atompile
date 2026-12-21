"""Save placement choices and physical position statistics before joining test rewards."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import coordinate_fit as train
import cycle_trials as tables
import numpy as np
import turn_choices as base
import turn_learn as fit
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import coordinate_inputs as inputs
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.turn_policy import preferred

panel = fit.panel


def choices(a, role, records):
    if role not in {"validation", "test"}:
        raise ValueError("Expected evaluation prompts")
    cfg = train.checks.settings()
    saved = {}
    check = None
    for variant in cfg["variants"]:
        ids, data = train.inputs(a, variant, role)
        if check is None:
            check = ids
        if check != ids:
            raise ValueError("Mismatched candidates")
        for step in cfg["steps"]:
            key = f"{variant}.{step}"
            prob = []
            for seed in cfg["seeds"]:
                name = f"{key}.{seed}"
                net = train.restored(a.out, records[name], cfg)
                distribution = net.forecast(data).exp().numpy()
                prob.append(distribution.astype(np.float64))
                saved[name] = preferred(distribution)
            saved[key] = preferred(np.mean(prob, 0))
    t = fit.receipts(a, a.stage)["states"][role]["prompts"]
    prompts = store.load(a.cache, role, "prompts", t).to_pylist()
    if check != [r["id"] for r in prompts]:
        raise ValueError("Changed evaluation order")
    return prompts, saved


def pose_stats(rows, selected):
    """Count physical positions independently of code, load and objective."""
    parsed = [inputs.parse(r["prompt"]) for r in rows]
    if not rows or any(r.mesh != row["mesh"] for r, row in zip(parsed, rows, strict=True)):
        raise ValueError("Changed physical mesh")
    geometry = np.stack([r.poses for r in parsed])
    mesh = np.array([r["mesh"] for r in rows])

    def measure(poses, idx):
        pairs = Counter(zip(map(tuple, poses.tolist()), (ta.CODES[i] for i in idx), strict=True))
        modes = Counter(map(tuple, poses.tolist()))
        codes = Counter(ta.CODES[i] for i in idx)
        per_pose = Counter(pose for pose, _ in pairs)
        per_code = Counter(code for _, code in pairs)
        return dict(
            requests=len(idx),
            poses=len(modes),
            code_pose_pairs=len(pairs),
            poses_with_multiple_codes=sum(n > 1 for n in per_pose.values()),
            codes_with_multiple_poses=sum(n > 1 for n in per_code.values()),
            codes=len(codes),
            most_frequent_pose=modes.most_common(1)[0][1],
            most_frequent_code=codes.most_common(1)[0][0],
            frequency=codes.most_common(1)[0][1],
        )

    items = {}
    for name, idx in selected.items():
        if (
            idx.shape != (len(rows),)
            or idx.dtype.kind not in "iu"
            or np.any((idx < 0) | (idx >= ta.N))
        ):
            raise ValueError("Expected a legal code for each prompt")
        chosen = geometry[np.arange(len(idx)), idx].round(6)
        items[name] = {
            k: measure(chosen[mesh == k], idx[mesh == k]) for k in sorted(set(mesh.tolist()))
        }
    return items


def score(a, rows, candidates):
    role = "validation"
    if any(r["cohort"] != role for r in rows):
        raise ValueError("Only use validation grades for diagnostic scores")
    name = "short" if a.stage == "short" else "cycles"
    proof = a.reports / ("full-short.json" if name == "short" else "full-validation.json")
    doc = panel.read(proof)
    if doc["protocol"] != digest(store.POLICY):
        raise ValueError("Changed validation data")
    table = store.load(a.cache, role, name, doc["roles"][role][name])
    data = ta.unpack(name, table, [r["id"] for r in rows])
    scores = {k: base.results(data, v) for k, v in candidates.items()}
    mesh = np.array([r["mesh"] for r in rows])
    splits = {}
    for key in sorted(set(mesh.tolist())):
        mask = mesh == key
        trials = {k: data[k][mask] for k in ("passed", "delivery")}
        splits[key] = {k: base.results(trials, v[mask]) for k, v in candidates.items()}
    return dict(labels=digest(proof), all=scores, meshes=splits)


def table(a):
    return a.dest / f"coordinates-{a.stage}-choices.csv.gz"


def report(a):
    return a.dest / f"coordinates-{a.stage}.json"


def freeze(a):
    trained = train.verify(a)
    records = []
    source = {}
    for role in ("validation", "test"):
        rows, selected = choices(a, role, trained)
        diag = pose_stats(rows, selected)
        source[role] = dict(
            requests=len(rows),
            policies=len(selected),
            order=fingerprint([r["id"] for r in rows]),
            poses=diag,
        )
        records.extend(
            dict(id=r["id"], role=role, **{k: ta.CODES[v[i]] for k, v in selected.items()})
            for i, r in enumerate(rows)
        )
        if role == "validation":
            validation = score(a, rows, selected)
    saved = tables.save(table(a), tables.csv_text(records))
    result = dict(
        protocol=digest(train.checks.CONFIG),
        stage=a.stage,
        training=digest(train.receipt(a)),
        script=digest(Path(__file__)),
        choices=saved,
        roles=source,
        validation=validation,
    )
    panel.source.write_once(report(a), result)
    for key, z in validation["all"].items():
        if key.count(".") == 1:
            print(key, z["mean"], z["perfect"], z["distinct"], z["popular"], z["frequency"])
    print(len(records), len(selected), saved, digest(report(a)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    train.options(p)
    p.add_argument("--dest", type=Path, default=fit.REPORTS)
    args = p.parse_args()
    fit.prepare()
    freeze(args)
