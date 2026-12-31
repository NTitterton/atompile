"""Reconstruct the Inspection players and launch comparisons from verified tables."""

from __future__ import annotations

import json
from itertools import chain

import numpy as np

from . import five_loads, launch_refinement
from . import gear_inspections as m
from . import repair_paths as paths

p, c, g, s = m.p, m.c, m.g, m.s
joined, dev, refine = m.joined, m.dev, m.refine
r, model, mark, Rules = p.r, dev.model, dev.mark, dev.Rules


def require(doc, pins):
    p.validate(doc["rules"])
    setup = doc["fit"]["plan"]
    picks = doc["choices"]
    result = doc["result"]
    if (
        pins["rules"] != p.PIN
        or pins["recipe"] != m.tooth_recipe.PIN
        or doc["service"]["loads_pN_nm"][2] != 925
        or doc["plan"]["protocol"] != p.PIN
        or doc["plan"]["seed"] != p.SEED
        or doc["learning"]["protocol"] != p.PIN
        or doc["prompts"]["training"] != pins["learning"]
        or doc["prompts"]["protocol"] != p.PIN
        or setup["inputs"] != pins["learning"]
        or setup["prompts"] != pins["prompts"]
        or setup["protocol"] != p.PIN
        or (doc["fit"]["adapters"], doc["fit"]["steps"], doc["fit"]["rows"]) != (18, 7680, 122880)
        or picks["protocol"] != p.PIN
        or picks["plan"] != pins["plan"]
        or picks["initial"] != pins["initial"]
        or picks["training"] != pins["fit"]
        or picks["scores"] != c.TOTAL
        or picks["edits"] != 2 * m.N * len(c.ROSTERS["designer"])
        or picks["inspections"] != 2 * m.N * len(c.ROSTERS["tester"]) * m.D
        or result["plan"] != pins["plan"]
        or result["picks"] != pins["choices"]
        or result["study"] != p.PIN
        or result["initial"] != pins["initial"]
        or result["alternatives"] != pins["alternatives"]
        or doc["direct"]["refinement"] != pins["fine"]
    ):
        raise ValueError("Broken links between inspection records")
    for kind in ("initial", "alternatives"):
        v = doc[kind]
        choice = None if kind == "initial" else pins["choices"]
        n = m.N * (m.D if choice else 1)
        if (
            v["plan"] != pins["plan"]
            or v["protocol"] != p.PIN
            or v["split"] != kind
            or v["picks"] != choice
            or v["drawings"] != n
            or v["measurements"] != n * m.T
            or v["repeats"] != n * m.T
        ):
            raise ValueError("Wrong split, repeat or chronology")
    for kind in ("fine", "direct"):
        v = doc[kind]
        if (
            v["protocol"] != p.PIN
            or v["plan"] != pins["plan"]
            or v["submissions"] != pins["choices"]
            or v["recorded"] != v["repeated"]
        ):
            raise ValueError("Different refined choices")


def controls(words, states, receipt):
    """Fit the controls once on every historical draft. Never use the evaluation panel."""
    lost, gained = r.changes(states)
    geometry, _ = model.solve(words, gained.sum(2) - lost.sum(2), validate=False)
    rates = r.estimate(words, states)
    expected = dict(
        seen=mark(rates.seen),
        changes=mark(rates.flipped),
        geometry=mark(np.asarray(geometry.weights, dtype=np.int64)),
    )
    if (
        receipt["protocol"] != p.PIN
        or mark(states) != receipt["states"]
        or p.game.stamp(list(words)) != receipt["drafts"]
        or receipt["full"] != expected
    ):
        raise ValueError("Historical controls do not reproduce")
    return Rules(
        geometry,
        rates,
        r.correct(words, states, rates, False),
        r.correct(words, states, rates, True),
    )


def fit(db, doc):
    words, states = m.training_data(db)
    training = doc["learning"]
    generated = dev.solve(words, states).receipt
    if generated != training:
        raise ValueError("Changed training assignments, folds or targets")
    previous = c.panels.classes(words)
    panel = doc["plan"]
    current = c.panels.classes(panel["drafts"])
    if (
        len(current) != m.N * (m.D + 1)
        or current & previous
        or panel["rotations"] != g.stamp(sorted(current))
        or panel["excluded_orbits"] != g.stamp(sorted(c.panels.classes(words[g.TRAIN :])))
    ):
        raise ValueError("Repeated drawing or a rotation occurred in training")
    return controls(words, states, training)


def measurements(db, doc):
    if list(joined.rows(db, "starts", "settings")) != [m.starts.key_data(i) for i in range(m.T)]:
        raise ValueError("Different start order")
    original = []
    replacement = []
    prompts = {role: [] for role in c.ROSTERS}
    for name, game in zip(doc["plan"]["drafts"], m.games(db), strict=True):
        if name != game.draft:
            raise ValueError("Changed test drawing")
        for role in prompts:
            prompts[role].append(m.question(role, game.i, name, game.panel[0]))
        original.append(game.panel[:1])
        replacement.append(game.panel[1:])
    for role, expected in prompts.items():
        if list(m.questions(db, role)) != expected:
            raise ValueError("Changed prompt")
    values = []
    for split, panel in (("initial", original), ("alternatives", replacement)):
        raw = []
        for group in c.panels.BLOCKS:
            items = [outcome for i in c.panels.index(group) for outcome in panel[i]]
            keys = c.panels.jobs(doc["plan"], split, group)
            raw.append([[k, v.pack()] for k, v in zip(keys, items, strict=True)])
        outcomes = list(chain.from_iterable(panel))
        summary = doc[split]
        if (
            summary["payload"] != g.stamp(raw)
            or sum(row.passed.bit_count() for row in outcomes) != summary["passed"]
            or sum(row.reserve.bit_count() for row in outcomes) != summary["reserve"]
        ):
            raise ValueError("Different launch panel")
        values.append(p.h.states(outcomes).reshape(m.N, -1, m.T))
    if mark(values[0][:, 0]) != doc["choices"]["seen"]:
        raise ValueError("Unexpected original prompts")
    return values[0][:, 0], values[1]


def scores(db, doc, words):
    archive = {}
    for case in p.CASES:
        groups = {}
        rows = iter(joined.rows(db, "predictions", case))
        for block in c.GROUPS:
            data = {name: np.empty((p.WIDTH, n), dtype=np.float32) for name, n in c.WIDTH.items()}
            for i, word in enumerate(words[p.group(block, False)]):
                for name, width in c.WIDTH.items():
                    row = next(rows, None)
                    if (
                        not row
                        or set(row) != {"id", "word", "player", "logits"}
                        or row["id"] != i + p.group(block, False).start
                        or row["word"] != word
                        or row["player"] != name
                        or len(row["logits"]) != width
                    ):
                        raise ValueError("Different prediction layout")
                    data[name][i] = row["logits"]
            groups[str(block)] = c.pack(data)
        if next(rows, None) is not None:
            raise ValueError("Extra readout")
        archive[case] = groups
    c.validate_runs(doc["choices"]["runs"], archive, doc["fit"])
    return archive


def played(db, doc, seen, edited, models):
    words = doc["plan"]["drafts"]
    predicted = c.decide(words, seen, scores(db, doc, words), models)
    if c.record(predicted, seen) != doc["choices"]["decisions"]:
        raise ValueError("Different tester or designer")
    for case, teams in predicted.items():
        if any(
            x != y
            for x, y in zip(joined.rows(db, "decisions", case), m.choices(teams), strict=True)
        ):
            raise ValueError("Changed ballots")
    result, details = m.grade.grade(words, seen, predicted, edited)
    if any(g.stamp(doc["result"][k]) != g.stamp(v) for k, v in result.items()):
        raise ValueError("Different catches, strict edits or paired interval")
    return predicted, details


def selection(words, votes, doc, *, small):
    groups, checks = refine.sample(words, votes["observed"]["tester"], small=small)
    names = [w for group in groups for w in group]
    if names != doc["names"] or doc["probes"] != g.stamp(
        {k: v.tolist() for k, v in checks.items()}
    ):
        raise ValueError("Different drawings or inspection assignments")
    return groups, checks


def refinement(db, d, votes):
    doc = d["fine"]
    groups, checks = selection(d["plan"]["drafts"], votes, doc, small=False)
    rows = list(joined.rows(db, "refinements", "proposed"))
    raw = [
        [
            first["word"],
            *[[row[k] for k in ("passed", "reserve", "trace")] for row in (first, last)],
        ]
        for first, last in zip(rows[::2], rows[1::2], strict=True)
    ]
    lookup = launch_refinement.read(raw, doc["names"])
    if (
        rows != list(paths.refinement_rows(lookup))
        or len(rows) * m.T != doc["recorded"]
        or doc["payload"] != g.stamp(raw)
        or g.stamp(doc["results"]) != g.stamp(refine.calculated(groups, checks, lookup))
    ):
        raise ValueError("Different refined masks or catch totals")
    return lookup


def moment(gear):
    mass = np.where(gear.numbers == 1, 1.008, 12.011)
    return float((mass * (gear.xyz[:, 0] ** 2 + gear.xyz[:, 1] ** 2)).sum())


def launch(word, code, step, record, spec, inertia):
    key = m.starts.key_data(code)
    drive, start = key["motor"], key["start"]
    if (
        type(code) is not int
        or step not in refine.PANELS
        or set(record) != {"drive", "start", "result"}
        or (record["drive"], record["start"]) != (drive, start)
    ):
        raise ValueError("Different inspection conditions")
    result = record["result"]
    if (drive == "torque" or result["status"] != "unseated") and (
        result["span_angstrom"] != spec["span_A"]
        or result["axial_angstrom"] != spec["axial_A"]
        or result["clock"] != key["clock"]
    ):
        raise ValueError("Different motor registration")
    flags = five_loads.measure(
        dict(key=[step, word, 2, key["tooth"], drive, start], result=result), spec, inertia
    )
    return dict(
        word=word,
        panel=step,
        **key,
        status=result["status"],
        passed=flags["ok"],
        motion_ok=flags["passed"],
        energy_limit=flags["blocked"],
        failed=result["failures" if drive == "torque" else "failed"],
        mean_torque_pN_nm=flags["mean_torque_pN_nm"],
        supply_eV=flags["supply_eV"],
        steps=result["steps"],
        result_json=m.starts.encode(result),
    )


def direct_rows(lab, spec, keys, records):
    """Rebuild each rotor once and reuse its moment for its two step sizes and selected probes."""
    moments = {}
    for (word, code), row in zip(keys, records, strict=True):
        if row[:2] != [word, code] or type(row[1]) is not int:
            raise ValueError("Wrong selected launch")
        if word not in moments:
            moments[word] = moment(lab.follower(word))
        for step, record in zip(refine.PANELS, row[2:], strict=True):
            yield launch(word, code, step, record, spec, moments[word])


def contacts(db, d, votes, lab, lookup):
    doc = d["direct"]
    groups, checks = selection(d["plan"]["drafts"], votes, doc, small=True)
    keys = refine.selected(groups, checks)
    rows = list(joined.rows(db, "launches", "direct"))
    records = []
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        pair = [
            dict(drive=x["motor"], start=x["start"], result=json.loads(x["result_json"]))
            for x in (left, right)
        ]
        records.append([left["word"], left["code"], *pair])
    if (
        doc["starts"] != len(keys)
        or doc["ordered"] != g.stamp(keys)
        or doc["recorded"] != len(rows)
        or doc["payload"] != g.stamp(records)
        or rows != list(direct_rows(lab, d["service"], keys, records))
    ):
        raise ValueError("Different direct contacts or derived loads")
    actual = {step: {} for step in refine.PANELS}
    for row in rows:
        actual[row["panel"]][row["word"], row["code"]] = row["passed"]
    results = refine.measured(groups, checks, {k: lookup[k] for k in doc["names"]}, actual)
    if g.stamp(results) != g.stamp(doc["results"]):
        raise ValueError("Different catch count or agreement")
    return results


def run(db):
    """Refit statistical controls before reading edited outcomes. Do not require a checkout."""
    doc, pins = joined.documents(db, m.PLANS)
    require(doc, pins)
    lab = m.geometry(db)
    rules = fit(db, doc)
    original, edited = measurements(db, doc)
    votes, details = played(db, doc, original, edited, rules)
    lookup = refinement(db, doc, votes)
    direct = contacts(db, doc, votes, lab, lookup)
    return dict(
        references=lab.verify(),
        drafts=m.N,
        launches=doc["initial"]["measurements"] + doc["alternatives"]["measurements"],
        scores=c.TOTAL,
        checks=doc["choices"]["inspections"],
        edits=doc["choices"]["edits"],
        primary=doc["result"]["primary"],
        details=g.stamp(details),
        fine=doc["fine"]["recorded"],
        direct=doc["direct"]["recorded"],
        passed=direct["launched"],
        disagreements=direct["disagreements"],
    )
