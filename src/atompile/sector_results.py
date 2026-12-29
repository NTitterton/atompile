"""Grade Sectors from frozen choices. No inference, training or spring solver."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import sectors as g

SEEDS = (2731503, 2731504, 2731505)
ORIGINS = (240317, 240318, 240319)
BRANCHES = ("fixed", "updated")
LEARNED = ("supervised", "direct", "league")
RULES = ("first", "loss", "gain", "net", "ridge")
PLAYERS = ("base", *(f"{s}-{k}" for s in SEEDS for k in (*LEARNED, "tester")))
ALL = ("base", *RULES, *LEARNED, "random", "oracle")
LEVELS = (2000, 500, 5000)


def indices(vector, n, high):
    a = np.asarray(vector)
    if (
        a.shape != (n,)
        or a.dtype.kind not in "ui"
        or a.min() < 0
        or a.max() >= high
        or any(type(x) is not int for x in vector)
    ):
        raise ValueError("Wrong action")
    return a.astype(int)


def check_models(section, mode, n):
    """Recompute decisions from raw float32 scores. Map back to drawing order."""
    choices = section["choices"]
    scores = section["logits"]
    if set(choices) != set(PLAYERS) or set(scores) != set(PLAYERS):
        raise ValueError("Missing player")
    result = {}
    attackers = {}
    for name in PLAYERS:
        tester = name.endswith("-tester")
        width = 14 if name == "base" else 8 if tester else 6
        z = np.asarray(scores[name], np.float32)
        if z.shape != (n, width) or not np.isfinite(z).all() or z.tolist() != scores[name]:
            raise ValueError("Invalid model scores")
        if name == "base":
            base = z[:, 6:]
        if tester:
            masked = z - base
            delta = masked.astype(float)
            p = np.exp(delta - delta.max(1, keepdims=True))
            attackers[name] = p / p.sum(1, keepdims=True)
        else:
            masked = z[:, :6]
        picked = indices(choices[name], n, 8 if tester else 6)
        if not np.array_equal(masked.argmax(1), picked):
            raise ValueError("Choice disagrees with scores")
        result[name] = picked if tester else np.asarray(g.permutation(mode))[picked]
    return result, attackers


def controls(decisions, obs):
    if set(decisions) != set(RULES):
        raise ValueError("Wrong controls")
    chosen = {k: indices(decisions[k], len(obs), 6) for k in RULES}
    if np.any(chosen["first"]):
        raise ValueError("First action must be A")
    for i, x in enumerate(obs):
        g.validate(x)
        a = np.array(x["options"])
        expected = [a[:, 7].argmin(), a[:, 8].argmax(), a[:, 9].argmax()]
        if expected != [chosen[k][i] for k in ("loss", "gain", "net")]:
            raise ValueError("Changed estimate control")
    return chosen


def asks(actions, n):
    """The first dimension indexes training seeds or equally weighted choices."""
    out = {"base": actions["base"][None]}
    for name in LEARNED:
        out[name] = np.stack([actions[f"{seed}-{name}"] for seed in SEEDS])
    if "first" in actions:
        for k in RULES:
            out[k] = actions[k][None]
        out["random"] = np.broadcast_to(np.arange(6)[:, None], (6, n))
    return out


def stats(answers, passed, ppm, utility):
    n = len(passed)
    hits = passed[np.arange(n), answers, :]
    changes = ppm[np.arange(n), answers, :]
    scores = utility[np.arange(n), answers]
    worst = changes.min(2)
    average = changes.mean(2)
    all_ok = np.all(hits, axis=2)
    if not np.array_equal(scores, 0.5 * all_ok + 0.5 * hits.mean(2)):
        raise ValueError("Different score")
    return dict(
        score=float(scores.mean()),
        all=float(all_ok.mean()),
        sectors=hits.mean((0, 1)).tolist(),
        pass_rate=float(hits.mean()),
        always_stronger=float((worst > 0).mean()),
        any_weaker=float((worst < 0).mean()),
        mean_change_ppm=float(average.mean()),
        worst_change_ppm=float(worst.mean()),
        median_worst_ppm=float(np.median(worst)),
        min_ppm=float(worst.min()),
        max_ppm=float(changes.max()),
        optimal=float((scores == utility.max(1)).mean()),
        scores=scores.mean(1).tolist(),
        passes=all_ok.sum(1).tolist(),
        choices=np.bincount(answers.ravel(), minlength=6).tolist(),
    ), scores


def difference(a, b, groups):
    # For the random rule, use the expectation over the six possible
    # letters in every paired contrast. Trained runs pair by seed.
    delta = a - (b if len(a) == len(b) else b.mean(0, keepdims=True))
    site = delta.mean(0)
    estimates = {}
    for k in sorted(set(groups)):
        use = np.array([g == k for g in groups])
        estimates[k] = dict(count=int(use.sum()), change=float(site[use].mean()))
    return dict(
        change=float(site.mean()),
        runs=delta.mean(1).tolist(),
        groups=estimates,
        balanced=float(np.mean([row["change"] for row in estimates.values()])),
        improved=int((site > 0).sum()),
        worse=int((site < 0).sum()),
        ties=int((site == 0).sum()),
    )


def reliability(ordered, relabelled, attack, passed):
    result = {}
    for seed in SEEDS:
        editor = f"{seed}-league"
        tester = f"{seed}-tester"
        which = ordered[editor]
        pick = ordered[tester]
        failed = passed[np.arange(len(passed)), which] == 0
        success = failed[np.arange(len(pick)), pick]
        weights = attack[tester]
        result[str(seed)] = dict(
            failures_available=int(failed.any(1).sum()),
            mixed=int((failed.any(1) & ~failed.all(1)).sum()),
            uniform=float(failed.mean()),
            greedy=float(success.mean()),
            probability=float((failed * weights).sum(1).mean()),
            frequency=np.bincount(pick, minlength=8).tolist(),
            sectors=failed.mean(0).tolist(),
            same=int((pick == relabelled[tester]).sum()),
        )
    return result


def grade(menus, matrices, predictions):
    n = len(menus)
    if n != len(matrices) or not n or len({r["id"] for r in menus}) != n:
        raise ValueError("Expected distinct menus")
    groups = [f"{r['branch']}.{r['seed']}" for r in menus]
    if set(groups) != {f"{b}.{s}" for b in BRANCHES for s in ORIGINS}:
        raise ValueError("Missing search family")
    ordered, attack = check_models(predictions["ordered"], "ordered", n)
    remapped, _ = check_models(predictions["relabelled"], "relabelled", n)
    ordered.update(controls(predictions["controls"], [g.observe(r) for r in menus]))
    raw = asks(ordered, n)
    changed = asks(remapped, n)
    panels = {}
    for shifted in (False, True):
        ppm = np.stack([g.changes(x, shifted) for x in matrices])
        for cutoff in LEVELS:
            label = ("shift" if shifted else "main") + "." + str(cutoff)
            passed = np.stack([g.outcomes(x, shifted, cutoff) for x in matrices])
            utility = np.stack([g.score(b) for b in passed])
            methods = {**raw, "oracle": utility.argmax(1)[None]}
            per = {}
            series = {}
            for method in ALL:
                per[method], series[method] = stats(methods[method], passed, ppm, utility)
            contrast = {
                k: difference(series["league"], series[k], groups) for k in ALL if k != "league"
            }
            extra = {
                k: dict(
                    same=(a == raw[k]).sum(1).tolist(),
                    score=utility[np.arange(n), a].mean(1).tolist(),
                    change=(utility[np.arange(n), a] - series[k]).mean(1).tolist(),
                )
                for k, a in changed.items()
            }
            panels[label] = dict(
                criteria_ppm=cutoff,
                rotated=shifted,
                results=per,
                league_minus=contrast,
                attainable=int((utility.max(1) == 1).sum()),
                zero=int((utility.max(1) == 0).sum()),
                informative=int(np.ptp(utility, axis=1).astype(bool).sum()),
                relabelled=extra,
                tester=reliability(ordered, remapped, attack, passed),
            )
    return dict(
        count=n,
        groups=dict(sorted(Counter(groups).items())),
        panels=panels,
        primary=panels["main.2000"]["league_minus"]["supervised"],
    )
