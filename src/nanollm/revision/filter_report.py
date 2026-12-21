"""Score frozen choices on three stresses withheld from the nominal turn filter."""

from __future__ import annotations

import math
from collections import Counter

from nanollm.gears.tournament import fingerprint
from nanollm.synthesis.outcomes import paired, resample

from . import nominal

ARMS = ("original", "filtered", "hindsight")


def reward(row):
    if not row["admissible"]:
        return 0.0
    value = row["delivery_fraction"]
    if value is None or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid delivery for a passing turn")
    return value


def decisions(plan, lock, warm, stress):
    """Keep the five proposals in generation order. Compute hindsight only after the lock."""
    if nominal.lock_choices(plan, lock["screen"], warm) != lock:
        raise ValueError("Selection disagrees with nominal results")
    cases = plan["study"]["challenge"]
    expected = {
        (i, item["move"])
        for i, req in enumerate(plan["requests"])
        for item in req["selected"].values()
    }
    if (
        set(warm) != expected
        or set(stress) != expected
        or any(set(d) != set(cases) for d in stress.values())
    ):
        raise ValueError("Incomplete or unexpected trial grid")
    for i, req in enumerate(plan["requests"]):
        brief = req["brief"]
        scores = {}
        passes = {}
        for mount in req["selected"].values():
            code = mount["move"]
            if code not in scores:
                trials = [stress[i, code][k] for k in cases]
                scores[code] = math.fsum(map(reward, trials))
                passes[code] = sum(t["admissible"] for t in trials)
        for method in nominal.METHODS:
            proposals = [req["selected"][f"{method}-{j}"] for j in range(1, 6)]
            codes = [p["move"] for p in proposals]
            choice = lock["decisions"][i][method]
            arms = dict(
                original=choice["original"],
                filtered=choice["filtered"],
                hindsight=max(codes, key=scores.__getitem__),
            )
            yield dict(
                id=req["id"],
                slot=req["slot"],
                mesh=brief["mesh"],
                pitch_ps=brief["pitch"],
                load_pn_nm=brief["load"],
                policy=method,
                actions=codes,
                short_utility=[p["short"] for p in proposals],
                nominal=[warm[i, k]["nominal"]["admissible"] for k in codes],
                nominal_passes=choice["nominal_passes"],
                hidden_passes=[passes[k] for k in codes],
                hidden_delivery=[scores[k] / len(cases) for k in codes],
                **arms,
                **{f"{arm}_delivery": scores[k] / len(cases) for arm, k in arms.items()},
                **{f"{arm}_passes": passes[k] for arm, k in arms.items()},
            )


def tally(rows, arm):
    n = len(rows)
    counts = [r[arm + "_passes"] for r in rows]
    return dict(
        requests=n,
        trials=3 * n,
        passed=sum(counts),
        all_three=counts.count(3),
        delivery=math.fsum(r[arm + "_delivery"] for r in rows) / n,
    )


def contrast(a, x, b, y, draws):
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Mismatched paired requests")

    def columns(rows, arm):
        passes = [r[arm + "_passes"] for r in rows]
        return dict(
            delivery=[r[arm + "_delivery"] for r in rows],
            pass_fraction=[n / 3 for n in passes],
            all_three=[n == 3 for n in passes],
        )

    left, right = columns(a, x), columns(b, y)
    return {k: paired(v, right[k], draws) for k, v in left.items()}


def summarize(plan, lock, warm, stress, proof):
    spec = plan["study"]
    strata = ["/".join(str(r["brief"][k]) for k in spec["strata"]) for r in plan["requests"]]
    if len(set(strata)) != 24 or set(Counter(strata).values()) != {spec["per_cell"]}:
        raise ValueError("Expected a complete balanced panel")
    draws = resample(strata, draws=spec["draws"], label=nominal.VERSION)
    panel = {m: [] for m in nominal.METHODS}
    for row in decisions(plan, lock, warm, stress):
        panel[row["policy"]].append(row)

    def overview(rows):
        return dict(
            changes=sum(r["filtered"] != r["original"] for r in rows),
            no_nominal_pass=sum(r["nominal_passes"] == 0 for r in rows),
            any_all_three=sum(3 in r["hidden_passes"] for r in rows),
            **{arm: tally(rows, arm) for arm in ARMS},
        )

    methods = {}
    for method, rows in panel.items():
        methods[method] = dict(
            **overview(rows),
            mesh={
                mesh: overview([r for r in rows if r["mesh"] == mesh])
                for mesh in sorted({r["mesh"] for r in rows})
            },
            filtered_minus_original=contrast(rows, "filtered", rows, "original", draws),
            hindsight_minus_filtered=contrast(rows, "hindsight", rows, "filtered", draws),
        )
    repeats = [v for v in warm.values() if "half_step" in v]
    return dict(
        study=spec,
        proposals=fingerprint(plan),
        lock=fingerprint(lock),
        screen=lock["screen"],
        challenge=proof,
        requests=len(strata),
        policies=methods,
        filtered_self_play_minus={
            name: contrast(panel["self_play"], "filtered", panel[name], "filtered", draws)
            for name in nominal.METHODS
            if name != "self_play"
        },
        refinement=dict(
            simulations=len(repeats),
            nominal=sum(r["nominal"]["admissible"] for r in repeats),
            refined=sum(r["half_step"]["admissible"] for r in repeats),
            changed=sum(
                r["nominal"]["admissible"] != r["half_step"]["admissible"] for r in repeats
            ),
        ),
        primary=methods["self_play"]["filtered_minus_original"]["delivery"],
    )
