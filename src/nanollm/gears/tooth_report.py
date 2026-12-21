"""Pair the four tooth-study arms on identical validation and holdout conditions."""

from __future__ import annotations

from collections import Counter

import numpy as np

from atompile.fetch import digest
from atompile.tooth import read, replay_test
from nanollm.synthesis.outcomes import paired, resample, work

from . import exchange, league, tandem, tournament
from .parts import Mesh

COMPARE = (
    ("trim_league", "trim_league_uncut"),
    ("trim_random", "trim_random_uncut"),
    ("trim_league", "mount_league"),
    ("trim_random", "mount_random"),
    ("trim_league", "trim_random"),
    ("mount_league", "mount_random"),
    ("trim_league", "original"),
    ("trim_league", "short_oracle"),
    ("mount_league", "original"),
)


def controls(source, decision):
    arms = {k: v["program"] for k, v in decision["selected"].items()}
    arms.update({k + "_uncut": [0, 0, *p[2:]] for k, p in arms.items() if k.startswith("trim_")})
    return dict(
        **arms,
        original=[0, 0, source.span, source.axial, source.clock],
        center=[0, 0, 79.25, 0, 0],
        short_oracle=[0, 0, 80.25, 4, 0],
    )


def check(root, cfg):
    signature = digest(root / "recipe.json")
    actual = read(root / "recipe.json")
    current = tournament.version(cfg)
    # A separate reporting host can have different binary and NumPy versions.
    for entry in (actual, current):
        entry.pop("numpy")
        for file in ("_contact.so", "_trajectory.so"):
            entry["source"].pop(file)
    if current != actual:
        raise ValueError("Tooth study source changed")
    if not (root / "locked.json").is_file():
        raise ValueError("Requires the prespecified validation lock")
    selection = tournament.lock(root, cfg, signature)
    arena = tournament.Arena(cfg)
    if arena.describe() != read(root / "actions.json"):
        # Native vectorized reductions can differ in the last bit.
        check_catalog(read(root / "actions.json"), arena.describe())
    outcome = read(root / "results.json")
    expected = controls(arena.source, selection)
    if {k: v["program"] for k, v in outcome["results"].items()} != expected:
        raise ValueError("Controls or selected geometry changed")
    for refined in (True, False):
        n = cfg["evaluation"]["refine_count" if refined else "cases"]
        count = sum(1 for _ in replay_test(root, arena, signature, refined))
        if count != len(expected) * n:
            raise ValueError("Missing evaluation measurements")
    return arena, outcome


def check_catalog(old, new):
    if isinstance(old, dict):
        if not isinstance(new, dict) or old.keys() != new.keys():
            raise ValueError("Rotor edit catalog changed")
        for k, v in old.items():
            check_catalog(v, new[k])
    elif isinstance(old, float) and isinstance(new, float):
        if not np.isclose(old, new, rtol=2e-10, atol=1e-9):
            raise ValueError("Incompatible rotor geometry")
    elif old != new:
        raise ValueError("Different rotor definition")


def sensitivity(full, refined):
    if not refined or len(full) < len(refined):
        raise ValueError("Incomplete half-step measurements")
    selected = full[: len(refined)]
    raw = [(x, y) for x, y in zip(selected, refined, strict=True)]
    valid = [(x, y) for x, y in raw if x["accurate"] and y["accurate"]]
    return dict(
        count=len(raw),
        changed_pass=sum(x["admissible"] != y["admissible"] for x, y in raw),
        changed_outcome=sum(x["status"] != y["status"] for x, y in raw),
        max_utility_change=max(abs(x["utility"] - y["utility"]) for x, y in raw),
        jointly_accurate=len(valid),
        max_delivery_change=max(
            [abs(x["delivery_fraction"] - y["delivery_fraction"]) for x, y in valid], default=None
        ),
    )


def track(root, cfg, key):
    train = read(root / key / "training.json")
    expected = cfg["training"]
    stats = {}
    for seed in expected["seeds"]:
        curve = train["curves"][str(seed)]
        if [v["epoch"] for v in curve] != list(range(1, expected["rounds"] + 1)):
            raise ValueError("Incomplete history")
        for entry in curve:
            file = root / key / entry["file"]
            if digest(file) != entry["digest"] or entry["physical_runs"] != 6 * expected["matches"]:
                raise ValueError("Damaged training trial")
        stats[str(seed)] = dict(
            games=len(curve) * expected["matches"],
            simulations=sum(v["physical_runs"] for v in curve),
            passed=sum(v["passes"] for v in curve),
            first_eight=float(np.mean([v["average"] for v in curve[:8]])),
            last_eight=float(np.mean([v["average"] for v in curve[-8:]])),
            final_peak_probability=[max(c) for c in curve[-1]["policies"]],
        )
    candidates = read(root / key / "selection.json")["records"]
    best = tournament.ranked(candidates)[0]
    return dict(
        seeds=stats,
        unique_proposals=len(train["records"]),
        best_selection_utility=best["utility"],
        best_selection_passed=best["admissible"],
        selection_count=best["count"],
    )


def values(rows):
    return dict(
        pass_fraction=[m["admissible"] for m in rows],
        completed=[m["status"] == "completed" for m in rows],
        utility=[m["utility"] for m in rows],
        delivered=[m["delivery_fraction"] if m["admissible"] else 0.0 for m in rows],
    )


def summarize(root, cfg, arena, outcome):
    records = outcome["results"]
    cases = outcome["conditions"]
    groups = [
        "nominal" if i == 0 else ("mount" if i % 3 == 1 else "mixed") for i in range(len(cases))
    ]
    draws = resample(groups, label="tooth-evaluation")
    results = {}
    stats = {}
    for key, r in records.items():
        rows = r["measurements"]
        score = league.summarize(rows)
        if score != r["summary"]:
            raise ValueError("Incorrect evaluation score")
        a, b, x, y, t = r["program"]
        ca, cb = arena.a[a], arena.b[b]
        results[key] = dict(
            program=r["program"],
            driver=list(ca.recipe),
            follower=list(cb.recipe),
            composition=tandem.composition(Mesh(ca.part, cb.part), tandem.Mount(x, y, t)),
            objective=score,
            energy=work(rows),
            resolution=sensitivity(rows, r["half_step"]),
            operating_conditions={
                k: work([m for g, m in zip(groups, rows, strict=True) if g == k])
                for k in sorted(set(groups))
            },
        )
        stats[key] = values(rows)
    contrasts = {
        left + "_vs_" + right: {
            metric: paired(stats[left][metric], stats[right][metric], draws)
            for metric in stats[left]
        }
        for left, right in COMPARE
    }
    return dict(
        protocol=cfg,
        recipe=digest(root / "recipe.json"),
        lock=digest(root / "locked.json"),
        test=digest(root / "results.json"),
        training={key: track(root, cfg, key) for key in cfg["arms"]},
        comparisons=contrasts,
        results=results,
        uncertainty=dict(
            draws=4096,
            percentiles=[5, 95],
            unit="matched operating condition",
            strata=dict(Counter(groups)),
            nominal_fixed=True,
        ),
    )


def export(root, dest, key, arena, outcome):
    p = outcome["results"][key]["program"]
    a, b, x, y, t = p
    folder = dest / key
    source = dict(study="tooth", policy=key, program=p, lock=digest(root / "locked.json"))
    if folder.exists():
        from .panel import open_pair

        report, _, _, _ = open_pair(folder)
        if report["source"] != source:
            raise ValueError("Changed tooth proposal")
        return report
    return exchange.package(
        folder,
        arena.a[a],
        arena.b[b],
        tandem.Mount(x, y, t),
        arena.brief,
        provenance=source,
        pitches=arena.cfg["evaluation"]["pitches"],
        dt=arena.cfg["evaluation"]["dt"],
    )
