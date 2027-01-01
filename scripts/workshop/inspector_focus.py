"""Separate a sign preference from the benefit of inspecting each drawing differently."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from atompile import sign_results as study
from atompile.fetch import digest

CONFIG = Path("configs/inspector-focus.json")
PIN = "bd24d1c01a7e7d8ed4d750e76eb375ccf750643ecf5421e57444d8900bd522ba"
PLAN = Path("reports/inspector-focus-plan.json")
RESULT = Path("reports/inspector-focus.json")
LABELS = study.p.LABELS
FIXED = LABELS.index("37+")


def checked(path, sha):
    if not sha or path.is_symlink() or not path.is_file() or digest(path) != sha:
        raise ValueError("Pin the original " + path.name)
    return json.loads(path.read_bytes())


def distribution(q):
    if (
        q.ndim != 2
        or not len(q)
        or q.shape[1] != 8
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or np.any(q > 1)
        or np.max(np.abs(q.sum(1) - 1)) > 1e-12
    ):
        raise ValueError("An inspection must put unit mass on the eight signs")
    votes = q.argmax(axis=1)
    counts = np.bincount(votes, minlength=8)
    return dict(
        wheels=len(q),
        mean=q.mean(0).tolist(),
        favorite=counts.tolist(),
        peak=float(q.max(1).mean()),
        distance_to_mean=float(np.abs(q - q.mean(0)).sum(1).mean() / 2),
    )


def prepare():
    cfg = checked(CONFIG, PIN)
    if cfg["fixed"] != LABELS[FIXED] or any(
        Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["sources"].items()
    ):
        raise ValueError("Different controls or code")
    board, raw = study.c.verify(cfg["plan"], cfg["picks"])
    forecasts, inspect, *_ = study.c.forecasts(board, raw)
    cases = board["evaluation"]
    labels = np.array([r["group"] for r in cases])
    if Counter(labels) != study.p.FRESH or len(inspect) != 12:
        raise ValueError("Different panel")
    players = {
        k: dict(
            total=distribution(v),
            groups={name: distribution(v[labels == name]) for name in study.p.FRESH},
        )
        for k, v in inspect.items()
    }
    if players["league"]["total"]["favorite"][FIXED] != 195:
        raise ValueError("Different inspection choices")
    plan = dict(
        version="inspector-focus-plan-1",
        protocol=PIN,
        runner=digest(Path(__file__)),
        inputs=cfg["plan"],
        picks=cfg["picks"],
        signs=list(LABELS),
        weights=players,
    )
    return plan, labels, forecasts["league"], inspect


def close(x, y):
    if abs(x - y) > 1e-13:
        raise ValueError("Payoff decomposition failed")


def score(loss, q, groups):
    """Average the payoff difference under a within-group permutation exactly."""
    distribution(q)
    if (
        loss.shape != q.shape
        or len(groups) != len(q)
        or groups.ndim != 1
        or not np.isfinite(loss).all()
        or (loss < 0).any()
        or (loss > 1).any()
    ):
        raise ValueError("Expected a bounded squared error per wheel and sign")
    pooled = q.mean(0)
    uniform = float(loss.mean())
    common = float((loss * pooled).sum(1).mean())
    observed = float((q * loss).sum(1).mean())
    fixed = float(loss[:, FIXED].mean())
    first = q.argmax(1)
    top = float(loss[np.arange(len(q)), first].mean())
    share = np.empty_like(loss, dtype=np.float64)
    parts = {}
    for k in sorted(set(groups)):
        mask = groups == k
        a, b = q[mask], loss[mask]
        typical = a.mean(axis=0)
        share[mask] = typical
        same = float(np.mean(b @ typical))
        # Rows are wheels. Each column of the square matrix assigns another
        # wheel's complete eight weights. Include the diagonal exactly once.
        crossed = np.einsum("ij,kj->ik", b, a, optimize=False)
        direct = float(np.trace(crossed) / len(a))
        close(same, math.fsum(crossed.ravel()) / len(a) ** 2)
        close(direct, float((a * b).sum(1).mean()))
        parts[str(k)] = dict(n=len(a), own=direct, assigned=same, change=direct - same)
    average = float((loss * share).sum(1).mean())
    per_sign = ((q - share) * loss).mean(axis=0)
    delta = observed - average
    close(delta, math.fsum(per_sign))
    close(delta, math.fsum(part["n"] * part["change"] for part in parts.values()) / len(q))
    close(observed - uniform, common - uniform + average - common + delta)
    return dict(
        uniform=uniform,
        fixed=fixed,
        favorite=top,
        favorite_minus_fixed=top - fixed,
        changes=int((first != FIXED).sum()),
        common=common,
        assigned=average,
        own=observed,
        common_minus_uniform=common - uniform,
        mass_change=average - common,
        drawing_change=delta,
        drawing_by_sign=per_sign.tolist(),
        groups=parts,
    )


def grade(plan, groups, forecast, inspect, result_pin):
    reference = checked(study.p.REPORT, result_pin)
    if (
        reference["inputs"] != plan["inputs"]
        or reference["predictions"] != plan["picks"]
        or reference != study.report(plan["inputs"], plan["picks"], reference["forces"])
    ):
        raise ValueError("Different Eight Signs grade")
    decision = reference["decision"]
    y = np.array(decision["observed"])
    loss = (forecast - y) ** 2
    methods = {}
    for key, q in inspect.items():
        observed = score(loss, q, groups)
        paired = score(loss[::-1], q[::-1], groups[::-1])
        for metric in ("common", "own", "assigned", "drawing_change", "favorite"):
            close(observed[metric], paired[metric])
        original = decision["inspectors"]["players"][key]
        close(observed["own"], original["focused"])
        close(observed["favorite"], original["largest_weight"])
        methods[key] = observed
    return dict(
        version="inspector-focus-1",
        plan=digest(PLAN),
        results=result_pin,
        primary=methods["league"]["drawing_change"],
        players=methods,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "grade"))
    p.add_argument("--plan")
    p.add_argument("--results")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    values = prepare()
    if args.mode == "plan":
        if args.plan or args.results:
            p.error("The inspection plan takes only frozen probabilities")
        doc, path = values[0], PLAN
    else:
        if checked(PLAN, args.plan) != values[0] or not args.results:
            p.error("Provide the plan and Eight Signs result hashes")
        doc, path = grade(*values, args.results), RESULT
    payload = study.p.encode(doc)
    if path.is_symlink() or path.exists() == args.write:
        p.error("Use --write once for fresh output, then verify without it")
    if args.write:
        with path.open("xb") as f:
            f.write(payload)
    if path.read_bytes() != payload:
        raise ValueError("Different record")
    print(digest(path), path, doc.get("primary", "unchanged predictions"))


if __name__ == "__main__":
    main()
