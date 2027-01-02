"""Audit a decision threshold fitted only to the examples already in the question."""

from __future__ import annotations

from itertools import product

from . import tooth_forecasts as f

METHODS = ("original", "offset", "nearest", "majority")
MODELS = f.PLAYERS[:4]
HELD = f.which("held")


def indices(j, brake, cut):
    ids = f.indices(j, brake, cut)
    fit = [i for i in ids if f.CODES[i // 3 % 32] in f.SUPPORT]
    held = [i for i in ids if i not in fit]
    if (len(fit), len(held)) != (4, 12):
        raise ValueError("Need four examples and twelve held triples")
    return fit, held


def fit(margins, labels):
    """The midpoint and sign are exact even if the two classes have different sizes."""
    if (
        len(margins) != 4
        or len(labels) != 4
        or any(type(z) is not int for z in margins)
        or any(type(v) is not bool for v in labels)
    ):
        raise ValueError("Need four known labels with integer scores")
    positive = sum(labels)
    negative = 4 - positive
    if not positive or not negative:
        raise ValueError("No mean for one outcome")
    a = sum(m for m, y in zip(margins, labels, strict=True) if y)
    b = sum(m for m, y in zip(margins, labels, strict=True) if not y)
    numerator = a * negative + b * positive
    denominator = 2 * positive * negative
    delta = a * negative - b * positive
    return dict(
        positive=positive,
        pass_sum=a,
        fail_sum=b,
        numerator=numerator,
        denominator=denominator,
        direction=(delta > 0) - (delta < 0),
    )


def vote(model, z):
    if type(z) is not int:
        raise ValueError("Use the integer pooled margin")
    distance = z * model["denominator"] - model["numerator"]
    return dict(
        original=z > 0,
        offset=distance > 0,
        nearest=model["direction"] * distance > 0,
        majority=model["positive"] > 2,
    )


def align(panel, history):
    scores = panel["totals"]
    if (
        len(scores) != f.N
        or any(type(v) is not int or abs(v) > 240_000_000_000 for v in scores)
        or "".join("1" if v > 0 else "0" for v in scores) != panel["answers"]
    ):
        raise ValueError("Different pooled forecasts")
    if set(history) != set(f.SUPPORT) or any(len(hist) != 3 for hist in history.values()):
        raise ValueError("Missing earlier examples")
    groups = []
    predictions = {k: {} for k in METHODS}
    for j, brake, center in f.PANELS:
        proxies, held = indices(j, brake, center)
        subset = [history[f.CODES[i // 3 % 32]][brake] for i in proxies]
        model = fit([scores[i] for i in proxies], subset)
        groups.append(dict(background=j, rating=brake, center=center, **model))
        for i in held:
            for k, v in vote(model, scores[i]).items():
                predictions[k][i] = "1" if v else "0"
    if any(sorted(d) != HELD for d in predictions.values()):
        raise ValueError("Incomplete held set")
    answers = {k: "".join(d[i] for i in HELD) for k, d in predictions.items()}
    original = answers["original"]
    return dict(
        groups=groups,
        answers=answers,
        calls={k: v.count("1") for k, v in answers.items()},
        changes={
            k: sum(x != y for x, y in zip(bits, original, strict=True))
            for k, bits in answers.items()
        },
        reversed_means=sum(r["direction"] == -1 for r in groups),
        equal_means=sum(r["direction"] == 0 for r in groups),
    )


def answers(forecasts, history):
    """This function has no input for observations on the new wheels."""
    return {
        mode: {name: align(forecasts["panels"][name][mode], history) for name in MODELS}
        for mode in f.MODES
    }


def rank(y, scores):
    """Pool comparisons only within one physical choice of background, load and center."""
    f.check(y)
    if len(scores) != f.N or any(type(z) is not int for z in scores):
        raise ValueError("Expected 1536 integer scores")
    higher = tied = lower = empty = 0
    for j, rating, center in f.PANELS:
        _, test = indices(j, rating, center)
        good = [scores[i] for i in test if y[i] == "1"]
        bad = [scores[i] for i in test if y[i] == "0"]
        empty += int(not good or not bad)
        for a, b in product(good, bad):
            higher += int(a > b)
            tied += int(a == b)
            lower += int(a < b)
    n = higher + tied + lower
    return dict(
        pairs=n,
        higher=higher,
        tied=tied,
        lower=lower,
        empty=empty,
        fraction=(2 * higher + tied) / (2 * n) if n else None,
    )


def expand(bits):
    """Fill the unused support positions with zeros. Only held positions are scored."""
    if type(bits) is not str or len(bits) != len(HELD) or set(bits) - set("01"):
        raise ValueError("Expected 1152 held answers")
    full = ["0"] * f.N
    for i, bit in zip(HELD, bits, strict=True):
        full[i] = bit
    return "".join(full)


def evaluate(y, forecasts, picks):
    f.check(y)
    groups = {}
    for mode in f.MODES:
        groups[mode] = {}
        for name in MODELS:
            filed = forecasts["panels"][name][mode]
            by_rule = {k: expand(v) for k, v in picks[mode][name]["answers"].items()}
            if set(by_rule) != set(METHODS) or any(
                by_rule["original"][i] != filed["answers"][i] for i in HELD
            ):
                raise ValueError("Different original answers")
            controls = {
                k: f.assigned(k, mode, forecasts)
                for k in ("always-pass", "always-fail", "neighbor")
            }
            values = by_rule | controls
            groups[mode][name] = dict(
                ranking=rank(y, filed["totals"]),
                held={k: f.score(y, v)["held"] for k, v in values.items()},
                pairs={
                    a: {b: f.compare(y, values[a], v) for b, v in values.items() if a != b}
                    for a in ("offset", "original")
                },
            )
    return dict(primary=groups["examples"]["league"]["pairs"]["offset"]["original"], groups=groups)
