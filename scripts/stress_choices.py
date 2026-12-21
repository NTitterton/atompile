"""Freeze design choices for the stress game and evaluate tester skill on validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import coordinate_choices as choices
import cycle_trials as tables
import numpy as np
import stress_fit as fit
import torch
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint

panel = fit.panel
preferred = fit.initial.game.preferred


def report(a):
    return a.dest / f"stress-{a.stage}.json"


def csv_path(a):
    return a.dest / f"stress-{a.stage}-choices.csv.gz"


def expected(data, idx, policy):
    """Exact expectation over one chosen mount's trials, separately for mixed outcomes."""
    row = np.arange(len(idx))
    delivery = data["delivery"][row, idx]
    passed = data["passed"][row, idx]
    if (
        policy.shape != passed.shape
        or delivery.shape != passed.shape
        or passed.dtype != np.bool_
        or not np.isfinite(policy).all()
        or np.any(policy < 0)
        or not np.allclose(policy.sum(-1), 1, atol=2e-6, rtol=0)
    ):
        raise ValueError("Invalid stress probabilities")
    mixed = passed.any(-1) & ~passed.all(-1)
    failures = np.sum(policy * ~passed, -1)
    credit = np.sum(policy * delivery, -1)
    return dict(
        requests=len(idx),
        mixed=int(mixed.sum()),
        delivery=float(credit.mean()),
        failure=float(failures.mean()),
        mixed_failure=float(failures[mixed].mean()) if mixed.any() else None,
        below_uniform=float(delivery.mean() - credit.mean()),
        above_worst=float(credit.mean() - delivery.min(-1).mean()),
        distribution=policy.mean(0).tolist(),
    )


@torch.no_grad()
def inspect(tests, x, idx, data):
    if all(t.arm == "oracle" for t in tests):
        delivered = data["delivery"][np.arange(len(idx)), idx]
        q = np.eye(delivered.shape[1])[delivered.argmin(-1)]
    else:
        arange = torch.arange(len(idx))
        actions = torch.tensor(idx, dtype=torch.long)[:, None]
        q = np.mean([t(x, arange, actions).exp().double().numpy()[:, 0] for t in tests], 0)
        q = q / q.sum(-1, keepdims=True)
    return expected(data, idx, q)


def choices_for_role(a, role, fits, initial):
    if role not in ("validation", "test"):
        raise ValueError("Expected held-out prompts")
    cfg, arch = fit.settings(a)
    state = fit.labels.receipts(a, a.stage)["states"][role]
    rows = store.load(a.cache, role, "prompts", state["prompts"]).to_pylist()
    ids = [r["id"] for r in rows]
    status = {}
    candidates = {}
    for mode in cfg["designers"]:
        order, x = fit.initial.inputs(a, mode, role)
        if order != ids:
            raise ValueError("Mismatched order")
        if role == "validation":
            starting = [fit.warm(a, arch, initial, mode, s) for s in cfg["seeds"]]
            begin = np.mean([m.forecast(x).exp().double().numpy() for m in starting], 0)
            common = preferred(begin)
        for arm in cfg["opponents"]:
            code = f"{mode}.{arm}"
            testers = []
            probs = []
            for seed in cfg["seeds"]:
                key = f"{code}.{seed}"
                net, rival = fit.restore(a, cfg, arch, fits[key])
                p = net.forecast(x).exp().double().numpy()
                candidates[key] = preferred(p)
                testers.append(rival)
                probs.append(p)
            candidates[code] = preferred(np.mean(probs, 0))
            if role == "validation":
                status[code] = (testers, x, candidates[code], common)
    diag = None
    if role == "validation":
        label = "short" if a.stage == "short" else "cycles"
        filename = "short" if label == "short" else "validation"
        ref = a.reports / f"full-{filename}.json"
        meta = panel.read(ref)["roles"][role][label]
        data = ta.unpack(label, store.load(a.cache, role, label, meta), ids)
        diag = choices.score(a, rows, candidates)
        diag["tester"] = {
            name: dict(own=inspect(group, x, idx, data), supervised=inspect(group, x, common, data))
            for name, (group, x, idx, common) in status.items()
        }
    return [
        dict(id=r["id"], role=role, **{k: ta.CODES[v[i]] for k, v in candidates.items()})
        for i, r in enumerate(rows)
    ], diag


def freeze(a):
    fits = fit.run(a, True)
    initial = fit.initial.verify(a)
    entries = []
    order = {}
    for role in ("test", "validation"):
        rows, diag = choices_for_role(a, role, fits, initial)
        if role == "test" and diag is not None:
            raise ValueError("The test set supplies only decisions")
        if role == "validation":
            diagnostics = diag
        entries.extend(rows)
        order[role] = fingerprint([r["id"] for r in rows])
    sha = tables.save(csv_path(a), tables.csv_text(entries))
    result = dict(
        protocol=fit.PIN,
        stage=a.stage,
        training=digest(fit.report(a)),
        script=digest(Path(__file__)),
        choices=sha,
        order=order,
        validation=diagnostics,
    )
    panel.source.write_once(report(a), result)
    for key, z in diagnostics["tester"].items():
        v = diagnostics["all"][key]
        print(
            key,
            v["mean"],
            v["perfect"],
            v["distinct"],
            z["supervised"]["delivery"],
            z["supervised"]["mixed_failure"],
        )
    print(len(entries), len(entries[0]) - 2, sha, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    fit.options(p)
    p.add_argument("--dest", type=Path, default=fit.labels.REPORTS)
    args = p.parse_args()
    fit.labels.prepare()
    freeze(args)
