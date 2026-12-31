"""Grade the direct launches against the previous irregular winner on matched starts."""

from __future__ import annotations

from . import cut_candidates as cuts
from . import motion_trials as grade

s = cuts.s
old = grade.old


def predictions(summary, records):
    """Retain each prediction at the exact steps that were budgeted for its arm."""
    results = {}
    for key in cuts.FINAL:
        arm = key if key in cuts.ARMS else "neighbors"
        word = summary["proposals"][key]
        outputs = {}
        for stage in cuts.WIDTH:
            matches = [row[1:] for row in records[arm][stage] if row[0] == word]
            need = stage == "screen" or word in summary["arms"][arm]["shortlist"]
            width = 1 if stage == "screen" else 2
            if len(matches) != int(need) or (need and len(matches[0]) != width):
                raise ValueError("Missing or duplicated forecast")
            if not matches:
                continue
            columns = ("20fs",) if stage == "screen" else old.PANELS
            for name, row in zip(columns, matches[0], strict=True):
                outputs[name] = s.flags(s.Outcome.unpack(row).passed)
        if old.PANELS[0] in outputs:
            outputs["paired"] = outputs[old.PANELS[0]] & outputs[old.PANELS[1]]
        elif key in cuts.ARMS:
            raise ValueError("Each screen winner needs both fine estimates")
        results[key] = outputs
    return results


def comparisons(baseline, data):
    return {k: old.compare(old.service(baseline, k), old.service(data, k)) for k in grade.MOTORS}


def result(offered, earlier, uniform, current, guesses):
    """The local winner alone can improve the predeclared score, even if another does better."""
    if (
        set(offered) != set(cuts.FINAL)
        or set(current) != set(offered.values())
        or set(guesses) != set(cuts.FINAL)
        or any(w in current for w in (cuts.PREVIOUS, grade.REFERENCE))
    ):
        raise ValueError("Expected the declared four proposals and earlier baselines")
    base = grade.matched(earlier)
    if int(base.sum()) != cuts.THRESHOLD or int(grade.matched(uniform).sum()) != 111:
        raise ValueError("Different direct reference launches")
    detail = {}
    for name, row in current.items():
        mask = grade.matched(row)
        comparisons_old = comparisons(earlier, row)
        paired = comparisons_old["both"]
        if paired["passed_candidate"] != int(mask.sum()):
            raise ValueError("Inconsistent counts")
        detail[name] = dict(
            previous=comparisons_old,
            uniform=comparisons(uniform, row),
            performance={m: old.describe(old.service(row, m)) for m in grade.MOTORS},
            starts=grade.paired_counts(base, mask),
            passed=f"{s.mask(mask):032x}",
        )
    primary = offered["neighbors"]
    main = detail[primary]["previous"]["both"]
    return dict(
        prior=cuts.PREVIOUS,
        reference=grade.REFERENCE,
        primary=dict(name=primary, **main),
        improved=bool(main["change"] > 0),
        results=detail,
        versus_local={
            k: comparisons(current[primary], current[w])
            for k, w in offered.items()
            if k != "neighbors"
        },
        estimates={
            k: {
                step: grade.pilot.confusion(grade.matched(current[w]), mask)
                for step, mask in guesses[k].items()
            }
            for k, w in offered.items()
        },
    )
