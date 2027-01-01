"""CPU audit of Five Brakes from the published tables, without a checkout or weights."""

from __future__ import annotations

import json
from itertools import product

from . import brake_choices as decide
from . import brake_finals as physical
from . import brake_results as grade
from . import five_brakes as m

d, p, scores = m.d, m.p, m.scores
task, transfer, loads = decide.tasks, physical.t, d.loads
steps = loads.PANELS
ref = d.REFERENCE
REFERENCE_TRACES = "5bfa281f6f0f4a7b6604e7aecf564ad39a3fb0e8e892d8c60131f498fe235243"


def expect(observed, **fields):
    if any(k not in observed or d.encode(observed[k]) != d.encode(v) for k, v in fields.items()):
        raise ValueError("Receipt differs from the reconstructed study")


def require(docs, pins):
    if (
        tuple(docs) != tuple(m.PLANS)
        or set(pins) != set(docs)
        or any(not d.fingerprint(v) for v in pins.values())
        or (pins["rules"], pins["encoding"], pins["limits"], pins["recipe"])
        != (d.PIN, p.PIN, loads.PIN, m.tooth_recipe.PIN)
    ):
        raise ValueError("Wrong study or incomplete study reports")
    original = docs["original"]
    expect(
        original,
        service=pins["service"],
        nominal=pins["nominal"],
        rules=pins["limits"],
        loads=list(loads.LOADS),
    )
    expect(docs["history"], service=pins["service"])
    expect(docs["controls"], protocol=d.PIN)
    expect(docs["plan"], protocol=d.PIN, calibration=pins["controls"], earlier=pins["earlier"])
    for split, n in d.DRAWINGS.items():
        expect(
            docs[split],
            split=split,
            protocol=d.PIN,
            design=pins["plan"],
            repeats=640 * n,
            ballot=None if split == "train" else pins["votes"],
        )
    expect(docs["tasks"], protocol=p.PIN, design=pins["plan"], training=pins["train"])
    expect(docs["tokens"], protocol=p.PIN, design=pins["plan"], markers=40320)
    expect(docs["fit"], steps=5040, adapters=18, rows=80640)
    expect(
        docs["fit"]["plan"],
        protocol=p.PIN,
        design=pins["plan"],
        training=pins["train"],
        inputs=pins["tasks"],
        prompts=pins["tokens"],
    )
    expect(
        docs["votes"],
        protocol=p.PIN,
        design=pins["plan"],
        training=pins["train"],
        checked=decide.TRAINING,
        scores=decide.PREDICTIONS,
    )
    expect(docs["votes"]["job"], plan=pins["tasks"], fit=pins["fit"])
    expect(
        docs["results"],
        protocol=d.PIN,
        rules=p.PIN,
        design=pins["plan"],
        training=pins["train"],
        fit=pins["fit"],
        challenges=pins["tasks"],
        votes=pins["votes"],
        test=pins["test"],
        rims=pins["repeat"],
    )
    expect(
        docs["selection"], protocol=d.PIN, game=p.PIN, ballot=pins["votes"], sweep=pins["repeat"]
    )
    expect(docs["fine"], protocol=d.PIN, selection=pins["selection"])
    expect(
        docs["direct"],
        protocol=d.PIN,
        selection=pins["selection"],
        finalists=pins["fine"],
        control=pins["original"],
        votes=pins["votes"],
        nominations=docs["fine"]["nominations"],
    )
    return docs["plan"]["drafts"]


def geometry(lab, drawing, name):
    follower = lab.follower(name)
    expect(
        drawing,
        name=name,
        driver=lab.driver.signature(),
        follower=follower.signature(),
        driver_atoms=len(lab.driver.numbers),
        follower_atoms=len(follower.numbers),
        mass_mDa=lab.driver.mass_mDa + follower.mass_mDa,
    )
    if drawing["mass_mDa"] != loads.MASS or not drawing["moment_Da_A2"] > 0:
        raise ValueError("Wrong mass or inertia")


def launches(row, drawing, spec):
    step, opening, word, i = row["key"]
    out = loads.decode(row, drawing["moment_Da_A2"], spec)
    for j, record in enumerate(row["records"]):
        key = (opening, record["drive"], record["start"])
        if key != loads.CODE[opening * 8 + j]:
            raise ValueError("Different start order")
        q = out[key]
        yield dict(
            drawing=word,
            step_fs=float(step[:-2]),
            brake_pN_nm=float(loads.LOADS[i]),
            start=opening * 8 + j,
            opening=opening,
            drive=key[1],
            condition=key[2],
            status=q["status"],
            passed=q["ok"],
            supply_eV=q["supply_eV"],
            work_eV=q["work_eV"],
            uniform_eV=q.get("uniform_eV"),
            torque_pN_nm=q["mean_torque_pN_nm"],
            record=d.encode(record["result"]).decode(),
        )


def reference_keys():
    return [(step, j, ref, i) for j, i, step in product(range(16), loads.STEPS, steps)]


def reconstruct(rows, names, drawings, spec):
    if set(names) != set(drawings) or len(names) != len(drawings):
        raise ValueError("Unexpected inventory")
    keys = reference_keys() if names == [ref] else physical.keys(names)
    source = iter(rows)
    output = []
    for k in keys:
        _, opening, w, _ = k
        inputs = []
        for _ in range(8):
            item = next(source, None)
            if item is None:
                raise ValueError("Missing trial")
            inputs.append(item)
        raw = dict(
            key=list(k),
            records=[
                dict(drive=x["drive"], start=x["condition"], result=json.loads(x["record"]))
                for x in inputs
            ],
        )
        if d.encode(inputs) != d.encode(list(launches(raw, drawings[w], spec))):
            raise ValueError("Launch differs from the stored contact record")
        output.append(raw)
    if next(source, None) is not None:
        raise ValueError("Extra contact records")
    return output


def reference_band(x, group, spec):
    """The original wheel has no edits. Apply exactly the same per-opening checks."""
    if x["name"] != ref or x["mass_mDa"] != loads.MASS:
        raise ValueError("Not the original wheel")
    band = [{p: {} for p in steps} for _ in loads.STEPS]
    for command, row in zip(reference_keys(), group, strict=True):
        if row["key"] != list(command):
            raise ValueError("Reference order")
        step, _, _, i = command
        band[i][step].update(loads.decode(row, x["moment_Da_A2"], spec))
    loads.robust(band)
    return band


def contacts(db, docs, lab):
    ar = docs["direct"]
    spec = docs["service"]
    names = physical.roster(docs["fine"])
    if names != ar["names"] or ref in names:
        raise ValueError("Different new designs")
    drawings = {ref: docs["original"]["drawings"][ref]}
    for w, x in {**drawings, **ar["drawings"]}.items():
        geometry(lab, x, w)
    old = reconstruct(m.joined.rows(db, "launches", "reference"), [ref], drawings, spec)
    new = reconstruct(m.joined.rows(db, "launches", "final"), names, ar["drawings"], spec)
    if d.stamp(old) != REFERENCE_TRACES:
        raise ValueError("Different historical launch traces")
    original = reference_band(drawings[ref], old, spec)
    previous = physical.outcomes(original)
    expect(previous, **docs["controls"]["wheels"][ref]["actual"])
    bands = physical.join(ar["drawings"], new, spec)
    results = physical.grade(original, bands, docs["fine"])
    total = len(new) * 8
    calls = sum(x["result"]["steps"] for item in new for x in item["records"])
    expect(
        ar,
        **results,
        recorded=total,
        repeated=total,
        reused=len(old) * 8,
        steps=calls,
        payload=d.stamp(new),
    )
    return results["joint"]


def probe(db, docs, rows):
    q = docs["selection"]
    choice = docs["votes"]["selected"]
    expect(q, single=choice, **transfer.shortlist(rows, choice["word"]))
    refined = {w: {} for w in q["measure"]}
    keys = product(q["measure"], steps)
    for (w, step), x in zip(keys, m.joined.rows(db, "refinements", "search"), strict=True):
        if x["drawing"] != w or x["step"] != step:
            raise ValueError("Wrong drawing or refinement order")
        refined[w][step] = m.recover({k: v for k, v in x.items() if k != "step"})
    result = transfer.refinement(q, refined)
    expect(docs["fine"], **result, repeats=result["launches"])
    expect(docs["controls"]["wheels"][ref]["traces"], **result["tables"][ref]["traces"])
    return result["nominations"]


def inputs(db, docs, drafts):
    if list(m.joined.rows(db, "starts", "settings")) != list(m.starts()):
        raise ValueError("Changed opening or motor")
    seen = set()
    for split in d.PANELS:
        words = d.names(drafts[split], split)
        if split != "repeat" and any(w.count("0") >= 14 for w in words):
            raise ValueError("Transfer pattern in a random panel")
        keys = {min(w[j:] + w[:j] for j in range(16)) for w in words}
        if keys & seen or split != "repeat" and len(keys) != len(words):
            raise ValueError("Rotation overlap between random questions")
        seen.update(keys)
        expect(
            docs["plan"]["inventory"][split],
            sha256=d.stamp(words),
            drawings=len(words),
            rotations=len(keys),
        )
        for i, (draft, item) in enumerate(zip(drafts[split], m.questions(db, split), strict=True)):
            if d.encode(item) != d.encode(
                m.question(split, i, draft, docs["encoding"]["encoding"])
            ):
                raise ValueError("Different marker inputs")
    return len(seen)


def games(db, split, drafts, doc):
    rows = dict(m.trials(db, split))
    names = d.names(drafts, split)
    if list(rows) != names:
        raise ValueError("Different order or missing completion")
    frozen = [[w, r.pack()] for w, r in rows.items()]
    expect(doc, words=d.stamp(names), totals=scores.summary(rows), payload=d.stamp(frozen))
    for i, (w, row) in enumerate(zip(drafts, m.joined.rows(db, "games", split), strict=True)):
        if d.encode(row) != d.encode(m.payoff(split, i, w, rows)):
            raise ValueError("Different game")
    return rows


def learning(db, docs, drafts):
    rows = games(db, "train", drafts["train"], docs["train"])
    matrix = task.matrix(drafts["train"], rows)
    model = task.train(drafts["train"], matrix)
    expect(
        docs["tasks"],
        matrix=task.pack(matrix),
        model=model,
        summary=task.describe(matrix),
        drafts={s: d.stamp(drafts[s]) for s in d.PANELS},
        controls={s: task.controls(drafts[s], model) for s in m.EVAL},
    )


def proposals(db, docs, drafts):
    ar = docs["votes"]
    archive = {}
    for split in d.PANELS:
        x = m.recover_readout(db, split)
        for j, part in enumerate(p.sections(split)):
            archive[decide.key(split, j)] = decide.pack(
                {k: a[part] for k, a in x.items()}, split, j
            )
    proof = decide.validate_runs(ar["job"], ar["runs"], archive, docs["tokens"], docs["fit"])
    choices = decide.choose(drafts, docs["tasks"], archive)
    expect(ar, historical=proof, **choices)
    for split in m.EVAL:
        for recorded, derived in zip(
            m.joined.rows(db, "moves", split), m.moves(choices, split), strict=True
        ):
            if d.encode(recorded) != d.encode(derived):
                raise ValueError("Different player or action")


def summary(docs):
    return dict(
        questions=sum(d.SIZES.values()),
        drawings=sum(d.DRAWINGS.values()),
        launches=640 * sum(d.DRAWINGS.values()),
        scores=decide.COUNT * sum(d.SIZES.values()),
        ballots=sum(d.SIZES[s] for s in m.EVAL) * 29,
        main=docs["results"]["primary"],
        resampling=docs["results"]["sensitivity"]["sha256"],
        shortlist=len(docs["selection"]["measure"]),
        entries=docs["fine"]["nominations"],
        contacts=docs["direct"]["recorded"],
        joint=docs["direct"]["joint"],
    )


def run(db):
    docs, h = m.joined.documents(db, m.PLANS)
    drafts = require(docs, h)
    inputs(db, docs, drafts)
    lab = m.geometry(db)
    lab.verify()
    learning(db, docs, drafts)
    proposals(db, docs, drafts)
    tests = {}
    for split in m.EVAL:
        rows = games(db, split, drafts[split], docs[split])
        tests[split] = grade.panel(split, drafts[split], rows, docs["votes"])
        if split == "repeat":
            if rows[ref].trace != docs["controls"]["wheels"][ref]["traces"]["20fs"]:
                raise ValueError("Different reference trace")
            probe(db, docs, rows)
    expect(
        docs["results"],
        panels=tests,
        primary=tests["test"]["deltas"]["supervised"],
        sensitivity=tests["test"]["sensitivity"],
    )
    contacts(db, docs, lab)
    return summary(docs)
