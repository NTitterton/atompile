"""Price the fixed baselines or the matched feedback experiment on archived test readings."""

from __future__ import annotations

from pathlib import Path

from atompile import probe_swaps as game
from atompile.fetch import digest

from . import combination_report as report

q, c, api = game.q, game.q.c, game.tables
b, a = report.b, report.a
BASE = Path("reports/probe-baselines.json")
RESULTS = Path("reports/probe-swaps.json")
CHOICES = Path("reports/combination-choices-physical.json")
SCALE = api.scores.SCALE


def submitted():
    old = b.sweep.verify_file(report.REPORT, game.RESULTS)
    receipt = b.sweep.verify_file(CHOICES, game.SUBMISSION)
    forms = b.sweep.verify_file(b.OBS, game.OBSERVATIONS)
    if (
        old["results"] != digest(report.TABLE)
        or old["observations"] != receipt["observations"]
        or receipt["observations"] != game.OBSERVATIONS
        or old["submitted"]["physical"] != game.SUBMISSION
        or receipt["order"] != "physical"
        or forms["tables"] != old["tables"]
    ):
        raise ValueError("Changed study inputs")
    original = game.originals(receipt["picks"]["designs"], forms["controls"])
    return original, report.load_rows(report.TABLE)


def menus(original, crossed):
    """For a given target, use every word associated with its register and load band."""
    if crossed is None:
        _, fixed = game.anchors(original)
        terms = [original]
    else:
        if (
            set(crossed) != set(range(game.K))
            or any(set(group) != set(original) for group in crossed.values())
            or crossed[0] != original
        ):
            raise ValueError("Missing comparison or changed control")
        fixed = {}
        terms = list(crossed.values())
    for i in range(game.ROWS):
        requested = {words[i] for words in fixed.values()}
        for d in range(game.K):
            j = game.source(i, d)
            for vector in terms:
                for words in vector.values():
                    requested.add(words[j])
        yield sorted(requested)


def price(match, j, words):
    """Require agreement of both signed torque reading and factored cost on every load."""
    by_cut = match.all_costs(j, words).tolist()
    answers = {}
    for word, row in zip(words, by_cut, strict=True):
        signed = match.rotation(j, word)
        blocked = game.g.read(word) in match.blocked
        paid = c.per_load(signed, blocked)
        if row != paid["cost"]:
            raise ValueError("Reconstruction disagrees with signed rotation")
        answers[word] = dict(
            cost=row,
            illegal=blocked,
            missed=sum(paid["missed"]),
            clipped=sum(paid["clipped"]),
        )
    return answers


def reference(i, reference_row, original, scores):
    if reference_row["id"] != i:
        raise ValueError("Changed request order")
    for tag, words in original.items():
        prev = tag if tag in game.RULES else "physical/" + tag
        word = reference_row["selected"][prev]
        prior = reference_row["results"][word]
        if (
            words[i] != word
            or word not in scores
            or scores[word]["cost"] != prior["cost"]
            or scores[word]["illegal"] != prior["illegal"]
            or scores[word]["missed"] != sum(prior["missed"])
            or scores[word]["clipped"] != sum(prior["clipped"])
        ):
            raise ValueError("Published submission or payoff did not reproduce")


def price_all(db, original, rows, crossed, reverse):
    requested = list(menus(original, crossed))
    observations = b.observations("test", game.OBSERVATIONS)
    table = [None] * game.ROWS
    for i in range(api.SITES["test"])[:: -1 if reverse else 1]:
        match = api.Match.read(db, "test", i)
        match.verify()
        for j in range(q.BANDS):
            k = i * q.BANDS + j
            if match.prompts[j].pack() != observations[k].pack():
                raise ValueError("Measurements do not match the prompt")
            words = requested[k]
            table[k] = price(match, j, words[::-1] if reverse else words)
            reference(k, rows[k], original, table[k])
        if i % 4 == 0:
            print("verified site", i, flush=True)
    return table


def costs(answers):
    if not answers:
        raise ValueError("Need a positive number of trials")
    worst = [max(v["cost"]) for v in answers]
    return dict(
        trials=len(answers),
        worst=sum(worst) / (len(worst) * SCALE),
        worst_ticks=sum(worst),
        mean=sum(sum(v["cost"]) for v in answers) / (len(answers) * 8 * SCALE),
        illegal=sum(v["illegal"] for v in answers),
        missed=sum(v["missed"] for v in answers),
        clipped=sum(v["clipped"] for v in answers),
    )


def group(differences):
    if not differences:
        raise ValueError("Empty contrast")
    return dict(
        changed_cost=sum(d != 0 for d in differences),
        worse=sum(d > 0 for d in differences),
        better=sum(d < 0 for d in differences),
        tied=sum(d == 0 for d in differences),
        gap=sum(differences) / (len(differences) * SCALE),
        gap_ticks=sum(differences),
    )


def compare(scores, own, alternate, copies):
    """Positive gap means the original choice has the smaller worst-load error."""
    if (
        len(scores) != game.ROWS
        or len(own) != game.ROWS
        or copies not in (1, game.K - 1)
        or len(alternate) != copies * game.ROWS
    ):
        raise ValueError("Incomplete set of paired comparisons")
    original = [word for word in own for _ in range(copies)]
    chosen = [scores[k // copies][w] for k, w in enumerate(alternate)]
    delta = [
        max(measurement["cost"]) - max(scores[k // copies][original[k]]["cost"])
        for k, measurement in enumerate(chosen)
    ]
    n = q.BANDS * copies
    sites = [sum(delta[i : i + n]) for i in range(0, len(delta), n)]
    m = game.BLOCK * copies
    offsets = [group(delta[i : i + m]) for i in range(0, len(delta), m)]
    return dict(
        choices=game.changes(original, alternate),
        scores=costs(chosen),
        **group(delta),
        offsets=offsets,
        sites=[d / (n * SCALE) for d in sites],
    )


def baseline(scores, original):
    stock, fixed = game.anchors(original)
    policies = {}
    for name, own in original.items():
        other = [own[game.source(i, shift)] for i in range(game.ROWS) for shift in range(1, game.K)]
        policies[name] = dict(
            inventory=stock[name],
            original=costs([entry[word] for entry, word in zip(scores, own, strict=True)]),
            together=compare(scores, own, other, game.K - 1),
            mode=compare(scores, own, fixed[f"mode/{name}"], 1),
            digits=compare(scores, own, fixed[f"digits/{name}"], 1),
            uniform={word[0]: compare(scores, own, fixed[word[0]], 1) for word in game.FLAT},
        )
    return policies


def contrasts(scores, original, crossed, controls):
    out = {}
    for name, own in original.items():
        four = {d: branch[name] for d, branch in crossed.items()}
        replacements = game.contrasts(four)
        cases = {
            case: compare(scores, own, [item[case] for item in replacements], game.K - 1)
            for case in game.CASES
        }
        if cases["together"] != controls["policies"][name]["together"]:
            raise ValueError("Reassigned original decisions disagree")
        if name in game.RULES and (
            cases["measurements"] != cases["together"] or cases["placement"]["choices"]["drawings"]
        ):
            raise ValueError("Placement changed a pure feedback rule")
        out[name] = cases
    return out


def study(folder, pin, verify):
    original, rows = submitted()
    crossed = None
    if pin is not None:
        from . import probe_swaps as models

        crossed = models.recover(pin)
    db = api.evidence(folder, sha256=game.ARCHIVE)
    scores = price_all(db, original, rows, crossed, verify)
    if crossed is None:
        policies = baseline(scores, original)
        path = BASE
    else:
        controls = b.sweep.verify_file(BASE, digest(BASE))
        if controls["published"] != game.RESULTS or controls["archive"] != game.ARCHIVE:
            raise ValueError("Mismatched control experiment")
        policies = contrasts(scores, original, crossed, controls)
        path = RESULTS
    record = dict(
        version="probe-swaps-1",
        archive=game.ARCHIVE,
        published=game.RESULTS,
        choices=game.SUBMISSION,
        swaps=pin,
        controls=digest(BASE) if crossed is not None else None,
        source={**a.modules(game, q, api, c, report), __name__: digest(Path(__file__))},
        priced=sum(len(row) for row in scores),
        cost_digest=a.stamp(scores),
        policies=policies,
    )
    b.sweep.record(path, record, verify)
    return record
