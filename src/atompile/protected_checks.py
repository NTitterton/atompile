"""Count exactly which protected repairs survive each shorter launch calculation."""

from __future__ import annotations

from . import protected_results as grade
from . import repair_checks as prior

direct, PHASES, predicted = prior.direct, prior.PHASES, prior.predicted
x = grade.p
PAIRS = tuple((a, b) for a, b in x.COMPARISONS if a in x.RECHECK and b in x.RECHECK)


def roster(plan, ballot, initial, attempts, small):
    choices = ballot["actions"]
    grade.validate_actions(choices)
    if (
        type(small) is not bool
        or len(plan["drafts"]) != x.N
        or len(initial) != x.N
        or len(attempts) != x.N
    ):
        raise ValueError("Incomplete collection of protected repair tasks")
    drafts = []
    masks = {}
    for i in x.DIRECT if small else range(x.N):
        w = plan["drafts"][i]
        if w in masks or len(initial[i]) != 1 or len(attempts[i]) != x.g.ACTIONS:
            raise ValueError("Repeated word or missing launch records")
        trial = {"draft": w}
        masks[w] = initial[i][0].passed
        variants = x.g.edits(w)[1:]
        for k in x.RECHECK:
            j = choices["observed"][k][i]
            u = variants[j]
            if u in masks and u not in trial.values():
                raise ValueError("Shared word across drafts")
            trial[k] = u
            masks[u] = attempts[i][j].passed
        drafts.append(trial)
    return drafts, masks


def common(first, second):
    """Loss at either resolution disqualifies. A recovered bit must be new at both."""
    gained = x.s.ALL
    lost = 0
    for before, after in (first, second):
        x.compare(before, after)
        gained &= after & ~before
        lost |= before & ~after
    return dict(
        wins=int(not lost and bool(gained)),
        recovered=gained.bit_count(),
        broken=lost.bit_count(),
        protected=gained.bit_count() if not lost else 0,
    )


def paired(stage, screen):
    if len(stage) != len(screen):
        raise ValueError("Unpaired grades")
    wins = lost = new = 0
    for item, base in zip(stage, screen, strict=True):
        wins += item["wins"]
        lost += int(base["wins"] and not item["wins"])
        new += int(item["wins"] and not base["wins"])
    return dict(
        wins=wins,
        lost=lost,
        new=new,
        shared=wins - new,
        protected=sum(v["protected"] for v in stage),
    )


def evaluate(trials, masks):
    return {
        k: [x.compare(masks[case["draft"]], masks[case[k]]) for case in trials] for k in x.RECHECK
    }


def compare(cases, steps, *, small=False):
    trials, masks = cases
    if (
        type(small) is not bool
        or set(steps) != set(PHASES)
        or any(set(d) != set(masks) for d in steps.values())
        or any(set(row) != {"draft", *x.RECHECK} for row in trials)
        or {w for r in trials for w in r.values()} != set(masks)
        or len(trials) != (len(x.DIRECT) if small else x.N)
    ):
        raise ValueError("Incomplete test or missing registered actions")
    a, b = (steps[k] for k in PHASES)
    both = {w: a[w] & b[w] for w in masks}
    special = {
        k: [common(*[(z[case["draft"]], z[case[k]]) for z in (a, b)]) for case in trials]
        for k in x.RECHECK
    }
    previous = evaluate(trials, masks)
    panels = {}
    for step, values in dict(screen=masks, **steps, both=both).items():
        by_method = evaluate(trials, values)
        panel = dict(
            initial=sum(values[r["draft"]].bit_count() for r in trials),
            passed=sum(v.bit_count() for v in values.values()),
            changed=sum((v ^ masks[w]).bit_count() for w, v in values.items()),
            methods={k: grade.summary(v) for k, v in by_method.items()},
            overlaps={k: paired(v, previous[k]) for k, v in by_method.items()},
            contrasts=grade.contrasts(by_method, PAIRS, bootstrap=not small),
        )
        if small:
            panel["detail"] = by_method
        panels[step] = panel
    strict = dict(
        methods={k: paired(v, previous[k]) for k, v in special.items()},
        contrasts=grade.contrasts(special, PAIRS, bootstrap=not small),
    )
    if small:
        strict["detail"] = special
    for k in special:
        for name in ("both", *PHASES):
            if panels[name]["methods"][k]["wins"] < strict["methods"][k]["wins"]:
                raise ValueError("Inconsistent strict and marginal wins")
    return dict(
        results=panels,
        common=strict,
        starts=len(masks) * x.s.N,
        drawings=len(masks),
        drafts=len(trials),
        paths=trials if small else x.g.stamp(trials),
        disagreements=sum((a[w] ^ b[w]).bit_count() for w in masks),
        bootstrap=None if small else x.SAMPLING,
    )


def measured(cases, tables, forecast):
    """Compare direct force integration to the same words on the full contact grid."""
    names = sorted(cases[1])
    if sorted(tables) != names:
        raise ValueError("Unregistered direct drawing")
    estimated = predicted(forecast, names)
    actual = direct.panel_masks(tables)
    records = {w: {k: actual[k][w] for k in PHASES} for w in names}
    confusion = direct.estimates(records, forecast)
    return dict(
        predicted=compare(cases, estimated, small=True),
        actual=compare(cases, actual, small=True),
        estimate_errors=confusion,
        performance={
            w: {
                k: direct.old.describe(direct.old.service(tables[w], k))
                for k in direct.motion.MOTORS
            }
            for w in names
        },
    )
