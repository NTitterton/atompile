"""Matched installation analysis of permanent machines, counting failed work as zero."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

from . import endurance, league
from . import evaluation as ev
from . import game as g

REPORT = Path("reports/rivals.json")
METRICS = ("score", "complete", "mean_credit", "pass_rate")
COMPARISONS = (
    ("league", "direct"),
    ("league", "frozen"),
    ("league", "local"),
    ("league", "original"),
    ("direct", "frozen"),
    ("direct", "local"),
    ("frozen", "local"),
)


def draw(n, analysis):
    return np.random.default_rng(analysis["seed"]).integers(n, size=(analysis["resamples"], n))


def paired(x, y, take, percentiles):
    # Inputs include every seed on each row, never resample individual
    # launches or declare seeds on the same installation independent.
    x, y = np.broadcast_arrays(x, y)
    if x.ndim != 2 or len(x) != take.shape[1] or not np.isfinite(x + y).all():
        raise ValueError("Expected complete paired grades")
    diff = x - y
    per = diff.mean(1)
    interval = np.percentile(per[take].mean(1), percentiles)
    return dict(
        left=float(x.mean()),
        right=float(y.mean()),
        delta=float(per.mean()),
        interval=interval.tolist(),
        by_seed=diff.mean(0).tolist(),
        installations=len(per),
        higher=int((per > 0).sum()),
        lower=int((per < 0).sum()),
    )


def selected(records, groups):
    cfg = g.settings()["training"]
    indices = {"original": [groups["original"]]}
    for arm in cfg["arms"]:
        indices[arm] = [groups[ev.key(arm, s)] for s in cfg["seeds"]]
    return {
        arm + suffix: [[[*row[p[j]]] for p in entries] for row in records]
        for arm, entries in indices.items()
        for j, suffix in enumerate(("", "_intact"))
    }


def scores(lines):
    flat = [r for group in lines for run in group for r in run]
    n = len(lines)
    s = len(lines[0])
    ok = np.asarray([r["admissible"] for r in flat], dtype=bool).reshape(n, s, 4)
    d = np.asarray([r["credit"] for r in flat]).reshape(n, s, 4)
    if np.any(d[~ok] != 0) or not np.isfinite(d).all():
        raise ValueError("An invalid launch was credited")
    agg = dict(
        score=(d.mean(2) + d.min(2)) / 2,
        complete=ok.all(2) * 1.0,
        mean_credit=d.mean(2),
        pass_rate=ok.mean(2),
    )
    emissions = np.array([r.get("load_work_ev", 0.0) for r in flat]).reshape(n, s, 4)
    cost = np.array(
        [r.get("positive_work_ev", 0.0) + max(0.0, -r.get("delta_energy_ev", 0.0)) for r in flat]
    ).reshape(n, s, 4)
    if not np.all(cost[ok] > 0) or not np.allclose(
        d[ok], emissions[ok] / cost[ok], rtol=1e-8, atol=1e-10
    ):
        raise ValueError("Credited work is inconsistent with stored energy")
    return dict(
        aggregate=agg,
        ok=ok,
        credit=d,
        useful=emissions,
        cost=cost,
        status=dict(Counter(r["status"] for r in flat)),
        failures=dict(Counter(e for r in flat for e in r["failed"])),
    )


def summarize(z):
    ok = z["ok"]
    return dict(
        installations=len(ok),
        seeds=ok.shape[1],
        observations=ok.size,
        passed=int(ok.sum()),
        complete=int(ok.all(2).sum()),
        means={k: float(v.mean()) for k, v in z["aggregate"].items()},
        by_seed={k: v.mean(0).tolist() for k, v in z["aggregate"].items()},
        status=z["status"],
        failures=z["failures"],
        passes_by_case=ok.sum(axis=(0, 1)).tolist(),
        delivered_by_case=z["credit"].mean(axis=(0, 1)).tolist(),
    )


def common(a, b):
    ok = a["ok"] & b["ok"]
    count = int(ok.sum())

    def energy(m):
        v = np.broadcast_to(m["credit"], ok.shape)[ok]
        work = float(np.broadcast_to(m["useful"], ok.shape)[ok].sum())
        supply = float(np.broadcast_to(m["cost"], ok.shape)[ok].sum())
        return dict(
            average=float(v.mean()) if count else None,
            work_ev=work,
            supply_ev=supply,
            fraction=work / supply if count else None,
        )

    return dict(
        observations=count,
        left=energy(a),
        right=energy(b),
        left_only=int((a["ok"] & ~b["ok"]).sum()),
        right_only=int((~a["ok"] & b["ok"]).sum()),
    )


def contrast(values):
    cfg = g.settings()["analysis"]
    pairs = [
        *COMPARISONS,
        *((k, k + "_intact") for k in ("original", *g.settings()["training"]["arms"])),
    ]
    boots = draw(len(values["original"]["ok"]), cfg)
    results = {}
    for a, b in pairs:
        x, y = values[a], values[b]
        results[a + "-" + b] = dict(
            common=common(x, y),
            **{
                k: paired(x["aggregate"][k], y["aggregate"][k], boots, cfg["percentiles"])
                for k in METRICS
            },
        )
    return results


def readout(records, stamp):
    groups = stamp["experiment"]["groups"]
    values = {k: scores(v) for k, v in selected(records, groups).items()}
    boundary = stamp["experiment"]["installations"]
    mean = np.mean(np.asarray(boundary)[:, 1:], 0)
    panel = dict(
        inputs=stamp["inputs"],
        study=fingerprint(stamp["experiment"]),
        distinct_builds=len(stamp["experiment"]["builds"]),
        groups=groups,
        physical_launches=sum(len(gp) for idx in records for gp in idx),
        steps=sum(r["steps"] for item in records for gp in item for r in gp),
        mean_errors=mean.tolist(),
        averages={k: summarize(z) for k, z in values.items()},
        paired=contrast(values),
    )
    return panel, values


def consistency(main, other):
    output = {}
    for name, x in other.items():
        n = len(x["ok"])
        y = main[name]
        d = np.abs(x["credit"] - y["credit"][:n])
        output[name] = dict(
            launches=d.size,
            changed=int((x["ok"] != y["ok"][:n]).sum()),
            gained=int((x["ok"] & ~y["ok"][:n]).sum()),
            lost=int((~x["ok"] & y["ok"][:n]).sum()),
            change_all_four=int((x["ok"].all(2) != y["ok"][:n].all(2)).sum()),
            max_abs_change=float(d.max()),
            mean_abs_change=float(d.mean()),
        )
    return output


def training_summary(training, candidates):
    """Document learning signals, including whether the learned offer policy moved."""
    cfg = g.settings()["training"]
    totals = Counter()
    summary = {}
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            name = ev.key(arm, seed)
            _, folder = league.locations(training, seed, arm)
            ledger = candidates["training"][name]
            totals.update(ledger["totals"])
            replacement = []
            errors = []
            challenger = []
            concentration = []
            kl = []
            spans = []
            changes = []
            for i in range(cfg["rounds"]):
                d = league.restore(folder / f"round-{i:03}.json.gz")["round"]
                z = np.array(d["values"])
                replacement.append([z[:, 0].mean(), z[:, 1:].mean(), z.max(1).mean()])
                chosen = np.array(d["challenge"]["selected"])[:, 1:]
                q = np.array(d["challenge"]["probabilities"])
                errors.extend(chosen)
                concentration.append(np.sum(q * np.log(q * q.shape[1]), axis=1).mean())
                # Measure the law each tester would induce on its actual menu.
                options = g.offered(seed, i)
                env = np.array([[s.vector[1:] for s in offered] for offered in options])
                bias = np.sum((q - 1 / q.shape[1])[:, :, None] * env, axis=1)
                challenger.extend(bias)
                kl.append(d.get("actor", {}).get("kl", 0.0))
                spans.extend(b[2] for b in d["children"])
                for p, r in zip(d["parents"], d["next_parents"], strict=True):
                    changes.append([p[j] != r[j] for j in range(5)])
            half = len(replacement) // 2
            summary[name] = dict(
                first_half_return=np.mean(replacement[:half], axis=0).tolist(),
                second_half_return=np.mean(replacement[half:], axis=0).tolist(),
                mean_realized_errors=np.mean(errors, axis=0).tolist(),
                mean_offer_shift=np.mean(challenger, axis=0).tolist(),
                last_half_tester_kl=float(np.mean(concentration[half:])),
                last_half_designer_kl=float(np.mean(kl[half:])),
                promotion_changes=np.sum(changes, axis=0).tolist(),
                proposal_span_range=[min(spans), max(spans)],
            )
    return dict(fits=summary, totals=dict(totals))


def result(root, book, seal):
    analysis = {}
    changes = {}
    primary = None
    for stage in ("test", "refine", "endurance", "challenge"):
        spec = ev.admitted(stage, book, seal)
        results, meta = endurance.read(root, stage, spec)
        out, z = readout(results, meta)
        if stage == "test":
            primary = z
        elif stage in ("refine", "endurance"):
            changes[stage] = consistency(primary, z)
        analysis[stage] = out
    return dict(
        config=g.PIN,
        analysis=digest(Path(__file__)),
        selection=fingerprint(seal),
        fits=training_summary(root / "training", book),
        primary=analysis["test"]["paired"]["league-direct"]["score"],
        panels=analysis,
        stability=changes,
    )
