"""Make complete-menu decisions from prompt states only and compare with constant actions."""

from __future__ import annotations

import argparse
from pathlib import Path

import cycle_trials as tables
import numpy as np
import torch
import turn_choices as base
import turn_learn as fit
import turn_store as store
import variation_fit as trial

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import turn_policy as tp
from nanollm.posttrain.turn_variation import Projection

panel = fit.panel


def players(spec):
    return [
        f"{which}.{goal}.{step}"
        for which in spec["conditions"]
        for goal in spec["objective"]
        for step in spec["steps"]
    ]


def inputs(a, role):
    record = fit.receipts(a, a.stage)["states"][role]
    rows = store.load(a.cache, role, "prompts", record["prompts"]).to_pylist()
    t = store.load(a.cache, role, "states", record["states"])
    x = tp.Inputs.read(t, [q["id"] for q in rows])
    return rows, x


def evaluation(a, rows):
    # Access only previously reported validation labels for this horizon.
    role = "validation"
    if len(rows) != ta.SIZES[role] or any(r["cohort"] != role for r in rows):
        raise ValueError("Only validation decisions are scored before registration")
    name = "short" if a.stage == "short" else "cycles"
    filename = "short" if a.stage == "short" else "validation"
    doc = panel.read(a.reports / f"full-{filename}.json")
    if doc["protocol"] != digest(store.POLICY):
        raise ValueError("Different settings")
    t = store.load(a.cache, role, name, doc["roles"][role][name])
    return ta.unpack(name, t, [r["id"] for r in rows])


@torch.no_grad()
def predict(a, x, records, operator):
    cfg, spec = trial.settings(a)
    decisions = {}
    folding = {}
    shared = {}
    active = None
    for arm in players(spec):
        method = arm.split(".")[0]
        if method != active:
            power = spec["conditions"][method]
            z = operator.inputs(x, power)
            shared[method] = operator.share(z)
            active = method
        distribution = []
        for seed in cfg["seeds"]:
            name = f"{arm}.{seed}"
            network = fit.restore(a.out, records[name], cfg)
            score = z.logits(network)
            p = score.softmax(-1).numpy()
            decisions[name] = tp.preferred(p)
            distribution.append(p.astype(np.float64))
            # Use the original states to check that a deployable linear update exists.
            m = operator.fold(network, power)
            folded = x.native + (x.hidden @ m["A"].T) @ m["B"].T
            err = float((folded - score).abs().max())
            if not err < 0.001:
                raise ValueError("Failed to fold the input transform")
            alternate = tp.preferred(folded.softmax(-1).numpy())
            folding[name] = dict(max_error=err, switches=int((alternate != decisions[name]).sum()))
        decisions[arm] = tp.preferred(np.mean(distribution, axis=0))
    return decisions, folding, shared


def modal(decisions):
    return {arm: int(np.argmax(np.bincount(idx, minlength=ta.N))) for arm, idx in decisions.items()}


def describe(validation, decision, ref, meshes):
    n = len(decision)
    item = base.results(validation, decision)
    if ref is not None:
        item["constant"] = base.results(validation, np.full(n, ref))
        item["differs"] = int((decision != ref).sum())
    item["meshes"] = {}
    for mesh in sorted(set(meshes)):
        keep = meshes == mesh
        v = {k: validation[k][keep] for k in ("delivery", "passed")}
        item["meshes"][mesh] = base.results(v, decision[keep])
    return item


def freeze(a):
    cfg, spec = trial.settings(a)
    records = trial.verify(a)
    log = panel.read(trial.report(a))
    train, x = inputs(a, "train")
    operator = Projection.fit(x)
    choices, checks, shares = predict(a, x, records, operator)
    reference = modal(choices)
    controls = {**log["constants"], **{k + ".constant": reference[k] for k in players(spec)}}
    if a.stage == "short":
        controls["validation_mode_seen"] = ta.CODES.index("102")
    del x, choices
    analysis = {}
    order = {}
    errors = dict(train=checks)
    energy = dict(train=shares)
    stats = {}
    rows_out = []
    for role in ("validation", "test"):
        rows, h = inputs(a, role)
        selected, errors[role], energy[role] = predict(a, h, records, operator)
        selected.update({k: np.full(len(rows), v) for k, v in controls.items()})
        ids = [r["id"] for r in rows]
        order[role] = fingerprint(ids)
        if role == "validation":
            data = evaluation(a, rows)
            mesh = np.asarray([r["mesh"] for r in rows])
            analysis = {k: describe(data, p, reference.get(k), mesh) for k, p in selected.items()}
            if a.stage == "short":
                original = panel.read(a.reports / base.VALID)["metrics"]
                for step in spec["steps"]:
                    for suffix in ["", *(f".{s}" for s in cfg["seeds"])]:
                        if (
                            analysis[f"raw.delivery.{step}" + suffix]["order"]
                            != original[f"short.{step}" + suffix]["order"]
                        ):
                            raise ValueError("Unmatched short reference")
        stats[role] = dict(questions=len(rows), policies=len(selected))
        for i, key in enumerate(ids):
            rows_out.append(
                dict(id=key, role=role, **{k: ta.CODES[p[i]] for k, p in selected.items()})
            )
    path = a.dest / ("variation-" + a.stage + "-choices.csv.gz")
    table = tables.csv_text(rows_out)
    sha = tables.save(path, table)
    summary = dict(
        protocol=digest(trial.CONFIG),
        source=digest(trial.report(a)),
        stage=a.stage,
        script=digest(Path(__file__)),
        csv=sha,
        order=order,
        stats=stats,
        validation=analysis,
        training_order=fingerprint([r["id"] for r in train]),
        modal={k: ta.CODES[i] for k, i in reference.items()},
        fold_check={
            k: dict(
                total=len(v) * ta.SIZES[k],
                changed=sum(c["switches"] for c in v.values()),
                max_error=max(c["max_error"] for c in v.values()),
            )
            for k, v in errors.items()
        },
        shares=energy,
    )
    target = a.dest / ("variation-" + a.stage + ".json")
    panel.source.write_once(target, summary)
    print(sha, summary["fold_check"])
    for arm in players(spec):
        v = analysis[arm]
        print(
            arm, v["distinct"], v["perfect"], round(v["mean"], 6), round(v["constant"]["mean"], 6)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    trial.options(p)
    p.add_argument("--dest", type=Path, default=fit.REPORTS)
    args = p.parse_args()
    fit.prepare()
    freeze(args)
