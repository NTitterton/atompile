"""Rebuild Preserve predictions and verify labels with CPU library functions only."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import numpy as np

from . import preserve_repairs as a
from .fetch import digest

p, g, s = a.p, a.g, a.s
network, checks, one, text = a.network, a.checks, a.one, a.wording
panel, joined, grade = network.panel, a.joined, a.grade


def same(archive, expected):
    for k, v in expected.items():
        if k not in archive or g.stamp(archive[k]) != g.stamp(v):
            raise ValueError("Changed Preserve evidence for " + k)


def drawing_set(db, d):
    """Re-run the draw with no access to files from earlier studies."""
    doc = d["plan"]
    prior = d["history"]
    banned = a.earlier.excluded(db, prior)
    keyspace = np.array([k for w in prior["drafts"] for k in g.spins(w)], dtype=np.uint32)
    selected = np.empty(16 * p.N, dtype=np.uint32)
    rng = random.Random(p.SEED)
    rejected = Counter(history=0, overlap=0, series=0)
    candidates = []
    attempts = sum(doc["rejected"].values()) + p.N
    if not p.N <= attempts <= p.N + 100000:
        raise ValueError("Unexpected sampling count")
    for _ in range(attempts):
        key = rng.getrandbits(32)
        word = s.name(key)
        j = len(candidates)
        if j >= p.N:
            raise ValueError("Spare random draws")
        if panel.conflict(keyspace, key):
            rejected["series"] += 1
        elif g.near(selected[: j * 16], key):
            rejected["overlap"] += 1
        elif any(not banned.valid(w) for w in g.edits(word)):
            rejected["history"] += 1
        else:
            candidates.append(word)
            selected[j * 16 : (j + 1) * 16] = g.spins(word)
    if len(candidates) != p.N:
        raise ValueError("Too few sampled words")
    same(
        doc,
        dict(
            seed=p.SEED,
            drawings=p.N * g.G,
            previous=panel.PREVIOUS,
            unbalanced=panel.REMOVED,
            prior=g.stamp(sorted(banned.classes)),
            removed=g.stamp(sorted(banned.unbalanced)),
            process=digest(Path(panel.__file__)),
            rejected=dict(rejected),
            drafts=candidates,
            rotations=panel.validate(candidates, banned, keyspace),
        ),
    )


def measured(db, d):
    words = d["plan"]["drafts"]
    first = []
    rest = []
    for word, trial in zip(words, a.games(db), strict=True):
        if trial.draft != word:
            raise ValueError("Trials have changed order")
        first.append([trial.measurements[0]])
        rest.append(list(trial.measurements[1:]))
    for key, answers in (("initial", first), ("alternatives", rest)):
        blocks = []
        for j in panel.BLOCKS:
            rows = []
            for i in panel.index(j):
                keys = [words[i]] if key == "initial" else g.edits(words[i])[1:]
                rows.extend([w, t.pack()] for w, t in zip(keys, answers[i], strict=True))
            blocks.append(rows)
        n = sum(map(len, blocks))
        same(
            d[key], dict(drawings=n, measurements=n * s.N, repeats=n * s.N, payload=g.stamp(blocks))
        )
    same(d["initial"], dict(initial=sum(r[0].passed.bit_count() for r in first)))
    return first, rest


def estimates(plan, first, stats, rule):
    words = plan["drafts"]
    masks = np.stack([s.flags(r[0].passed) for r in first])
    geometry = np.vstack([rule.scores(words[network.window(j)]) for j in range(network.CHUNKS)])
    return {
        k: p.score_rows(stats, words, np.roll(masks, -offset, axis=0), geometry)
        for offset, k in enumerate(network.CASES)
    }


def fixed_scores(raw):
    if set(raw) != set(a.FIXED):
        raise ValueError("Incomplete fixed scores")
    return {
        k: network.m.old.raw.values("base" if k == "base" else "league-" + k, v, network.WIDTH)
        for k, v in raw.items()
    }


def blocks(db, d, case, prompts):
    fixed = case == "fixed"
    note = d[case if case in ("explicit", "fixed") else "choices"]
    stream = iter(joined.rows(db, "predictions", case))
    players = a.FIXED if fixed else a.SCORES
    arm = "shifted" if case == "shifted" else "observed"
    for j in range(network.CHUNKS):
        sl = network.window(j)
        group = {k: [] for k in players}
        for i in range(sl.start, sl.stop):
            for k in players:
                item = next(stream, None)
                if item is None or item != a.prediction(
                    case, i, d["plan"]["drafts"][i], k, item["logits"]
                ):
                    raise ValueError("Changed score order")
                group[k].append(item["logits"])
        payload = group if fixed else network.pack(group)
        label = network.key(arm, j)
        if len(note["runs"]) != 2:
            raise ValueError("Need both prediction passes")
        first, repeat = (row[label] for row in note["runs"])
        if (
            first["raw"] != g.stamp(payload)
            or repeat["raw"] != first["raw"]
            or first["group"] != label
            or repeat["group"] != label
            or first["prefix"]["sha256"] != repeat["prefix"]["sha256"]
            or first["prefix"]["plan"] != repeat["prefix"]["plan"]
            or first["prefix"]["plan"]["prompts"] != g.stamp(prompts[sl])
        ):
            raise ValueError("Scores or observations disagree with recorded passes")
        yield fixed_scores(group) if fixed else payload
    if next(stream, None) is not None:
        raise ValueError("Spare prediction rows")


def prompts(d, first):
    arms = {k: panel.prompts(d["plan"], first, k == "shifted") for k in network.CASES}
    expected = {"observed": g.stamp(arms["observed"]), "swapped": g.stamp(arms["shifted"])}
    if d["initial"]["prompts"] != expected or expected["observed"] == expected["swapped"]:
        raise ValueError("Changed original or shifted prompts")
    arms["fixed"] = arms["observed"]
    arms["explicit"] = [text.revise(q) for q in arms["observed"]]
    if g.stamp(arms["explicit"]) != d["explicit"]["prompts"]:
        raise ValueError("Changed instruction")
    return arms


def counts(groups):
    """Join the per-block diagnostics in submission order, including individual votes."""
    result = {}
    for k in network.ROLES:
        values = [r[k] for r in groups]
        result[k] = dict(
            changed=sum(q["changed"] for q in values),
            tied=sum(q["tied"] for q in values),
            saturated=np.sum([q["saturated"] for q in values], axis=0).tolist(),
            seed_choices=np.concatenate([q["seed_choices"] for q in values], axis=1).tolist(),
        )
    return result


def action_groups(d, rules):
    words = d["plan"]["drafts"]
    table = [g.suggest(d["training"]["table"], w) for w in words]
    proposals = {}
    for mode in p.MODES:
        _, prior = network.variants(mode)
        proposals[mode] = dict(
            table=table,
            **{k: row.argmax(1).tolist() for k, row in rules[prior].items()},
            **{k: [] for k in p.PLAYERS},
        )
    proposals.update(explicit={k: [] for k in p.PLAYERS}, fixed={"fixed": []})
    return proposals


def outputs(db, d, first, stats, rule):
    """Score all four crossed report assignments and both follow-up experiments."""
    words = d["plan"]["drafts"]
    rules = estimates(d["plan"], first, stats, rule)
    choices = action_groups(d, rules)
    details = {k: [] for k in (*p.MODES, "explicit")}
    challenger = []
    inputs = prompts(d, first)
    parts = [blocks(db, d, case, inputs[case]) for case in a.CASES]
    for j, values in zip(range(network.CHUNKS), zip(*parts, strict=True), strict=True):
        raw = dict(zip(a.CASES, values, strict=True))
        sl = network.window(j)
        for mode in details:
            arm, key = ("explicit", "observed") if mode == "explicit" else network.variants(mode)
            priors = {k: z[sl] for k, z in rules[key].items()}
            actions, details_part = network.read_network(words[sl], raw[arm], priors)
            details[mode].append(details_part)
            for name, moves in actions.items():
                choices[mode][name].extend(moves.tolist())
        base = network.unpack(raw["observed"])["base"]
        if not np.array_equal(raw["fixed"]["base"], base):
            raise ValueError("Changed base scores for constant challenge")
        fixed = {seed: raw["fixed"][str(seed)] for seed in one.SEEDS}
        picks = one.ensemble(words[sl], base, fixed, rules["observed"]["prior"][sl])
        choices["fixed"]["fixed"].extend(picks)
        challenger.append(one.distribution(raw["observed"]))
    for case in a.LABELS:
        if choices[case] != a.decisions(case, d) or list(
            joined.rows(db, "decisions", case)
        ) != list(a.selections(case, d)):
            raise ValueError("Different designer choices")
    decisions = choices["observed"]
    priors = {k: g.stamp({name: x.tolist() for name, x in v.items()}) for k, v in rules.items()}
    changed = {
        k: {
            name: sum(x != y for x, y in zip(choices[k][name], v, strict=True))
            for name, v in decisions.items()
        }
        for k in p.MODES
    }
    same(
        d["choices"],
        dict(
            diagnostics={k: counts(details[k]) for k in p.MODES},
            shifts=changed,
            priors=priors,
            reader=digest(Path(network.__file__)),
            cases=list(network.CASES),
            logits_per_pass=2 * network.ROW * p.N,
        ),
    )
    same(
        d["explicit"],
        dict(
            diagnostics=details["explicit"],
            prior=priors["observed"],
            reader=digest(Path(text.__file__)),
            logits_per_pass=network.ROW * p.N,
        ),
    )
    fixed = choices["fixed"]["fixed"]
    same(
        d["fixed"],
        dict(
            changes={
                k: sum(i != j for i, j in zip(fixed, decisions[k], strict=True))
                for k in ("league", "uniform", "prior")
            }
        ),
    )
    return choices, np.vstack(challenger)


def scores(db, d, first, rest, estimate, rule):
    choices, prob = outputs(db, d, first, estimate, rule)
    original = choices["observed"]
    result, _ = grade.grade(d["plan"], first, rest, d["choices"])
    same(d["result"], result)
    role = {k: original[k] for k in p.PLAYERS}
    changed = text.compare(first, rest, role, choices["explicit"])
    same(d["rewritten"], changed)
    picks = {**choices["fixed"], **{k: role[k] for k in ("uniform", "league")}}
    constant = one.summary(first, rest, picks, prob)
    same(d["challenge"], constant)
    return dict(
        wins={k: v["wins"] for k, v in result["methods"]["observed"].items()},
        explicit={k: r["explicit"]["wins"] for k, r in changed["players"].items()},
        fixed=constant["policies"]["fixed"]["wins"],
        possible=result["best_protected_wins"],
        logits=p.N
        * (
            3 * network.ROW
            + sum(
                network.m.old.raw.width("base" if k == "base" else "league-" + k) for k in a.FIXED
            )
        ),
    )


def refinement(db, d, cases):
    rows = list(joined.rows(db, "refinements", "proposed"))
    names = sorted(cases[1])
    raw = [
        [a["word"], *[[row[k] for k in ("passed", "reserve", "trace")] for row in (a, b)]]
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    ]
    values = a.previous.fine.read(raw, names)
    if rows != list(a.earlier.refinement_rows(values)):
        raise ValueError("Reordered fine steps or inconsistent start counts")
    panel = checks.compare(cases, checks.predicted(values, names))
    doc = d["fine"]
    if (
        doc["names"] != names
        or doc["recorded"] != len(raw) * s.N * 2
        or doc["repeated"] != doc["recorded"]
        or doc["payload"] != g.stamp(raw)
        or any(g.stamp(doc[k]) != g.stamp(v) for k, v in panel.items())
    ):
        raise ValueError("Changed refinement")
    return values


def wins(panel):
    return {k: v["wins"] for k, v in panel["common"]["methods"].items()}


def contacts(db, d, small, values):
    names = sorted(small[1])
    doc = d["direct"]
    drawings = doc["drawings"]
    if doc["names"] != names or sorted(drawings) != names:
        raise ValueError("Wrong direct design set")
    pieces = a.history.inventory(db, drawings)
    rows = list(joined.rows(db, "launches", "direct"))
    blocks = a.launches.ungroup({"choices": dict(drawings=drawings)}, "new", rows)
    if (
        doc["payload"] != g.stamp(blocks)
        or doc["recorded"] != len(rows)
        or doc["repeated"] != len(rows)
        or doc["steps"]
        != sum(run["result"]["steps"] for group in blocks for run in group["records"])
    ):
        raise ValueError("Inconsistent direct launch evidence")
    matrices = checks.direct.motion.matrix(drawings, d["service"], blocks)
    summary = checks.measured(small, matrices, {k: values[k] for k in names})
    if rows != list(a.launches.start_rows(blocks, matrices)) or any(
        g.stamp(doc[k]) != g.stamp(value) for k, value in summary.items()
    ):
        raise ValueError("Changed contact comparison")
    return dict(
        launches=len(rows),
        atom_records=sum(len(v["atomic_numbers"]) for v in pieces.values()),
        direct=wins(summary["actual"]),
    )


def run(db):
    """Rebuild every choice before grading. Keep the two direct drafts separate."""
    d, h = joined.documents(db, a.PLANS)
    a.validate(d, h)
    if list(joined.rows(db, "starts", "settings")) != [a.launches.key_data(i) for i in range(s.N)]:
        raise ValueError("Changed order of test conditions")
    drawing_set(db, d)
    fit, rule = a.fit(db, d)
    first, rest = measured(db, d)
    result = scores(db, d, first, rest, fit, rule)
    inputs = (d["plan"], d["choices"], first, rest)
    values = refinement(db, d, checks.roster(*inputs, small=False))
    direct = contacts(db, d, checks.roster(*inputs, small=True), values)
    return dict(**result, strict=wins(d["fine"]), **direct)
