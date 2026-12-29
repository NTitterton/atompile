"""Re-score fixed and newly optimized patterns on disjoint angle sets.

All numerators are Python integers. Combine each load across the full turn
before taking the worst one. Adjacent test bands share six signed loads.
"""

from __future__ import annotations

from . import pattern_results as original

game, costs, teacher = original.game, original.c, original.teacher
PHASES = tuple(range(8))
UNSEEN = tuple(k for k in PHASES if k != 4)
ODD = (1, 3, 5, 7)
GRIDS = {"coarse": (4,), "double": (0, 4), "quadruple": (0, 2, 4, 6), "all": PHASES}
KINDS = ("uniform", "period-four", "hindsight")
PERIOD = dict(zip(KINDS, (1, 4, 16), strict=True))
DEN = costs.DENOM


def source(grid, kind):
    if grid not in GRIDS or kind not in KINDS:
        raise ValueError("Invalid design rule")
    return kind if grid == "coarse" else grid + "." + kind


def choices(row):
    picks = dict(row["frozen"])
    for grid in GRIDS:
        for label in KINDS:
            key = source(grid, label)
            word = row["optima"][grid][label]["word"]
            period = PERIOD[label]
            if word != word[:period] * (16 // period) or key in picks and picks[key] != word:
                raise ValueError("Changed original design or forbidden period")
            picks[key] = word
    return picks


def phase_totals(phases, subset):
    """Each phase has eight cost sums, the missed count and the clip count."""
    if (
        not subset
        or len(set(subset)) != len(subset)
        or any(type(k) is not int or k not in PHASES for k in subset)
    ):
        raise ValueError("Invalid phase set")
    return [sum(phases[k][i] for k in subset) for i in range(10)]


def validate(row, archived, blocked):
    if (
        row["id"] != archived["id"]
        or row["frozen"] != archived["selected"]
        or set(row["frozen"]) != set(original.ROSTER)
        or set(row["optima"]) != set(GRIDS)
        or row["optima"]["coarse"] != archived["hindsight"]
        or any(set(group) != set(KINDS) for group in row["optima"].values())
    ):
        raise ValueError("Wrong requests, optima or prior choices")
    selected = choices(row)
    if set(row["scores"]) != set(selected.values()) or set(archived["results"]) != set(
        row["frozen"].values()
    ):
        raise ValueError("Incomplete score inventory")
    for word, values in row["scores"].items():
        illegal = game.read(word) in blocked
        if len(values) != 8:
            raise ValueError("Missing angular samples")
        penalty = int(illegal) * costs.ILLEGAL**2 * costs.ANGLES
        for phase in values:
            if (
                len(phase) != 10
                or any(type(q) is not int or q < 0 for q in phase)
                or phase[8] + phase[9] > 8 * costs.ANGLES
                or min(phase[:8]) < penalty
                or max(phase[:8]) > penalty + costs.ANGLES * costs.MISS**2
            ):
                raise ValueError("Invalid phase readings")
        if word in archived["results"]:
            v = archived["results"][word]
            if (
                values[4] != [*v["cost"], sum(v["missed"]), sum(v["clipped"])]
                or illegal != v["illegal"]
            ):
                raise ValueError("Changed first measurements")
    for grid, subset in GRIDS.items():
        for kind in KINDS:
            answer = row["optima"][grid][kind]
            word = answer["word"]
            if (
                game.read(word) in blocked
                or type(answer["skipped"]) is not int
                or answer["skipped"] < 0
                or type(answer["cost"]) is not int
            ):
                raise ValueError("Bad solution")
            period = PERIOD[kind]

            def cost(w, phases=subset):
                return sum(phase_totals(row["scores"][w], phases)[:8])

            contenders = [
                (cost(w), w)
                for w in row["scores"]
                if w == w[:period] * (16 // period) and game.read(w) not in blocked
            ]
            if cost(word) != answer["cost"] or min(contenders) != (answer["cost"], word):
                raise ValueError("Wrong cost or domination by another evaluated pattern")


def read(row, key, phases):
    word = row["picks"][key]
    result = phase_totals(row["scores"][word], phases)
    return word, sum(result[:8]), max(result[:8]), result[8], result[9]


def totals(rows, keys, phases, blocked):
    values = [read(r, k, phases) for r in rows for k in keys]
    n = len(values)
    if n == 0:
        raise ValueError("No results to summarize")
    units = n * len(phases) * DEN
    return dict(
        entries=n,
        unique=len({x[0] for x in values}),
        full_period=sum(w[:8] * 2 != w for w, *_ in values),
        unbalanced=sum(game.read(x[0]) in blocked for x in values),
        missed=sum(x[3] for x in values),
        clipped=sum(x[4] for x in values),
        mean=sum(x[1] for x in values) / (8 * units),
        worst=sum(x[2] for x in values) / units,
    )


def contrast(rows, first, second, phases):
    """Difference in means and percent change of aggregate costs, never mean ratios."""
    pairs = [(read(row, first, phases), read(row, second, phases)) for row in rows]
    if not pairs:
        raise ValueError("No matched requests")
    out = dict(count=len(rows), same=sum(a[0] == b[0] for a, b in pairs))
    for k, metric in enumerate(("mean", "worst"), 1):
        gaps = [a[k] - b[k] for a, b in pairs]
        total = sum(gaps)
        ref = sum(b[k] for _, b in pairs)
        scale = DEN * len(phases) * len(gaps) * (8 if k == 1 else 1)
        out[metric] = dict(
            left=(ref + total) / scale,
            right=ref / scale,
            numerator=total,
            difference=total / scale,
            percent=100 * total / ref if ref else None,
            lower=sum(v < 0 for v in gaps),
            tied=gaps.count(0),
            higher=sum(v > 0 for v in gaps),
        )
    return out


def group(rows, first, second, phases):
    out = contrast(rows, first, second, phases)
    sites = {}
    for site in range(game.SIZE["test"]):
        points = [r for r in rows if r["id"] // game.BANDS["test"] == site]
        if len(points) != 15:
            raise ValueError("Incomplete mounting")
        sites[str(site)] = contrast(points, first, second, phases)
    if any(
        sum(v[k]["numerator"] for v in sites.values()) != out[k]["numerator"]
        for k in ("mean", "worst")
    ):
        raise ValueError("Placement totals changed")
    return dict(**out, sites=sites)


def score(rows, archive, blocked):
    if len(rows) != 480 or [v["id"] for v in rows] != list(range(480)):
        raise ValueError("Expected the 480 original requests")
    for r, v in zip(rows, archive, strict=True):
        validate(r, v, blocked)
    data = [dict(**r, picks=choices(r)) for r in rows]
    primary = group(data, "hindsight", "uniform", UNSEEN)
    grid_checks = {str(k): contrast(data, "hindsight", "uniform", [k]) for k in PHASES}
    if (
        sum(grid_checks[str(k)]["mean"]["numerator"] for k in UNSEEN)
        != primary["mean"]["numerator"]
    ):
        raise ValueError("Unseen angles counted incorrectly")
    players = {key: [key] for key in original.ROSTER}
    for branch in original.BRANCHES:
        players[branch] = [original.a.label(seed, branch) for seed in game.SEEDS]
    frozen = {
        name: {p: totals(data, keys, phases, blocked) for p, keys in players.items()}
        for name, phases in [("original", (4,)), ("new", UNSEEN), ("all", PHASES)]
    }
    designed = {}
    for grid, own in GRIDS.items():
        evaluations = {"fit": own}
        if grid != "all":
            evaluations["reserved"] = ODD
        block = {}
        for method, phases in evaluations.items():
            left = source(grid, "hindsight")
            if method == "reserved" and not set(phases).isdisjoint(own):
                raise ValueError("In-sample comparison")
            block[method] = dict(
                results={k: totals(data, [source(grid, k)], phases, blocked) for k in KINDS},
                versus_repeated=group(data, left, source(grid, "uniform"), phases),
                versus_four=contrast(data, left, source(grid, "period-four"), phases),
            )
        designed[grid] = block
    return dict(primary=primary, phases=grid_checks, frozen=frozen, optimization=designed)
