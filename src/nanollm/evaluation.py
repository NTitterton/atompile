"""Held-out comparisons. No neural optimizer or model selection here."""

import json
from dataclasses import asdict
from math import comb
from pathlib import Path

import numpy as np
import torch

from .catalog import catalog, choices
from .dataset import load_results
from .features import bases
from .game import score
from .geometry import Tube
from .mechanics import metrics
from .policy import Policy, descriptors
from .training import League


def gap_order(b):
    """Hand rule fixed before test. Prefer graphite-like spacing, a mid-length sleeve, no offset."""
    return abs(b.gap - 3.4), abs(b.sleeve.span - 11.0), abs(b.register), b.key


def heuristic(shaft: Tube):
    return min(choices(shaft), key=gap_order)


def exact_random(league, k):
    """Expected metrics when drawing k distinct designs and verifying their best."""
    feasible, rank, optimal = [], [], []
    for i in range(len(league.briefs)):
        n = int((league.ix[i] >= 0).sum())
        m = int(league.ok[i].sum())
        if not 1 <= k <= n:
            raise ValueError("Verification budget exceeds legal actions")
        feasible.append(1 - comb(n - m, k) / comb(n, k))
        v = league.value[i, :n].sort(descending=True).values
        # Rank is one plus the count of *strictly* better actions (ties are common for failures).
        ranks = 1 + (v[:, None] > v[None, :]).sum(0)
        probs = np.array([comb(n - j - 1, k - 1) / comb(n, k) for j in range(n)])
        rank.append(float(probs @ ranks.numpy()))
        optimal.append(float(probs @ (ranks.numpy() == 1)))
    return {
        "expected_feasible_fraction": float(np.mean(feasible)),
        "expected_optimal_fraction": float(np.mean(optimal)),
        "expected_mean_rank": float(np.mean(rank)),
    }


def best_of(league, order, k):
    ids = order[:, :k]
    values = league.value.gather(1, ids)
    return ids.gather(1, values.argmax(1, keepdim=True)).squeeze(1)


@torch.no_grad()
def evaluate(data: Path, models: Path, split: str, cache: Path | None = None):
    torch.set_num_threads(1)
    results = load_results(data, split)
    candidates = list(results)
    policies = {
        name: Policy.load(models / filename)
        for name, filename in [
            ("supervised", "supervised.safetensors"),
            ("self_play", "model.safetensors"),
        ]
    }
    coeff = policies["supervised"].coeff.numpy()
    if not np.array_equal(coeff, policies["self_play"].coeff.numpy()):
        raise ValueError("Mismatched interaction heads")
    mask = [i for i, b in enumerate(catalog()) if b in results]
    geom = bases(list(catalog()), cache)[mask] if cache else bases(candidates)
    if [b for b in catalog() if b in results] != candidates:
        raise ValueError("Unexpected dataset order")
    x = descriptors(candidates, geom, coeff)
    league = League.build(candidates, x, list(results.values()))
    randoms = {f"random_{k}": exact_random(league, k) for k in (1, 5)}
    rough = [metrics(d) for d in geom @ coeff]
    simple = League.build(candidates, x, rough)
    gap = torch.full_like(league.value, -float("inf"))
    for i, brief in enumerate(league.briefs):
        pool = list(choices(brief.shaft))
        for rank, j in enumerate(sorted(range(len(pool)), key=lambda j: gap_order(pool[j]))):
            gap[i, j] = -rank
    logits = {
        "gap_rule": gap,
        "six_pose": simple.value,
        **{k: league.logits(m) for k, m in policies.items()},
    }
    orders = {name: values.argsort(descending=True, stable=True) for name, values in logits.items()}
    actions = {name: order[:, 0] for name, order in orders.items()}
    actions.update({name + "_verify5": best_of(league, order, 5) for name, order in orders.items()})
    actions["oracle"] = league.value.argmax(1)
    summaries = {k: league.summary(a) for k, a in actions.items()}
    choices_by_task = []
    for i, brief in enumerate(league.briefs):
        record = {"shaft": brief.shaft.key, "load_nn": brief.load_nn, "goal": brief.goal}
        for method, picks in actions.items():
            col = int(picks[i])
            b = candidates[league.ix[i, col]]
            m = results[b]
            s = score(brief, b, m)
            record[method] = {
                "id": b.key,
                "sleeve_atoms": b.sleeve.size,
                **asdict(s),
                **asdict(m),
                "rank": int(1 + (league.value[i] > league.value[i, col]).sum()),
            }
        choices_by_task.append(record)
    vs = {}
    for name in ("gap_rule", "six_pose", "supervised"):
        a, b = actions["self_play"], actions[name]
        ix = torch.arange(len(a))
        d = league.value[ix, a] - league.value[ix, b]
        vs[name] = {
            "wins": int((d > 0).sum()),
            "ties": int((d == 0).sum()),
            "losses": int((d < 0).sum()),
        }
    errors = {}
    for name, model in policies.items():
        _, y = model.encode(x)
        err = y - league.y
        errors[name] = {
            "support_mae_nn": float((y[:, 0].sinh() - league.y[:, 0].sinh()).abs().mean()),
            "median_abs_torque_error_pn_nm": float(
                0.25 * (y[:, 1].expm1().clamp_min(0) - league.y[:, 1].expm1()).abs().median()
            ),
            "log_scaled_peak_torque_mae": float(err[:, 1].abs().mean()),
        }
    return {
        "split": split,
        "designs": len(candidates),
        "shafts": len({b.shaft for b in candidates}),
        "briefs": len(league.briefs),
        "random": randoms,
        "summary": summaries,
        "self_play_versus": vs,
        "regression": errors,
        "tasks": choices_by_task,
    }


def write_report(data: Path, models: Path, split: str, output: Path, cache=None):
    report = evaluate(data, models, split, cache)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}, indent=2))
    return report
