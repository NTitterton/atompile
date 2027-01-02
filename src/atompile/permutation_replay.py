"""Rebuild the physical payoffs, list positions and paired comparisons from tables."""

from __future__ import annotations

import numpy as np

from . import cut_permutations as m
from .brake_replay import expect

d, p, r = m.d, m.p, m.r
prior, ballot, tally = m.prior, m.ballot, m.tally


def groups(docs):
    test = docs["inputs"]["groups"]["test"]
    if len(test) != ballot.BLOCKS:
        raise ValueError("Missing digit batches")
    ordered = [test[str(j)] for j in range(ballot.BLOCKS)]
    forms = docs["questions"]["drawings"]
    for j, group in enumerate(ordered):
        view = r.VIEWS[j // 2]
        part = p.sections("test")[j % 2]
        expect(
            group,
            mode="test",
            view=view,
            index=j,
            part=j % 2,
            shuffle=r.PIN,
            drafts=d.stamp(forms[part]),
            maps=d.stamp(r.orders("test", view)[part]),
            tokenizer=docs["inputs"]["tokenizer"],
        )
        expect(group["tokens"], rows=ballot.SIZE, queries=16)
    return ordered


def require(docs, pins):
    if (
        tuple(docs) != tuple(m.PLANS)
        or set(docs) != set(pins)
        or any(not d.fingerprint(v) for v in pins.values())
        or (pins["rules"], pins["encoding"], pins["limits"], pins["recipe"], pins["protocol"])
        != (d.PIN, p.PIN, d.loads.PIN, prior.tooth_recipe.PIN, r.PIN)
    ):
        raise ValueError("Expected the registered Cut Permutations study")
    sources = {
        ("configs/" + v[6:] if v.startswith("rules-") else "reports/" + v) + ".json": pins[k]
        for k, v in m.PLANS.items()
    }
    if any(sources.get(k) != v for k, v in docs["protocol"]["sources"].items()):
        raise ValueError("Unmatched source")
    expect(docs["controls"], protocol=d.PIN)
    expect(docs["plan"], protocol=d.PIN, calibration=pins["controls"])
    expect(docs["training"], protocol=d.PIN, design=pins["plan"], split="train", ballot=None)
    expect(docs["tasks"], protocol=p.PIN, design=pins["plan"], training=pins["training"])
    expect(docs["parent"]["plan"], protocol=p.PIN, inputs=pins["tasks"], training=pins["training"])
    forms = dict(train=docs["plan"]["drafts"]["train"], test=docs["questions"]["drawings"])
    drawn = r.r.words(forms["test"], r.M)
    prior_rotations = set(map(r.r.e.cycle, d.names(forms["train"], "train")))
    if not prior_rotations.isdisjoint(map(r.r.e.cycle, drawn)):
        raise ValueError("Found a practice completion in the test")
    expect(
        docs["questions"],
        version=r.VERSION,
        protocol=r.PIN,
        previous=pins["previous"],
        words=d.stamp(drawn),
        maps={k: d.stamp(r.orders(k, "shuffled")) for k in m.SIZE},
        rotations=r.M * 16,
    )
    expect(
        docs["inputs"],
        protocol=r.PIN,
        plan=pins["questions"],
        training=pins["tasks"],
        tokens=1263360,
        rows=3360,
        markers=53760,
    )
    groups(docs)
    expect(docs["fit"], version=r.VERSION, steps=5040, adapters=18, rows=80640)
    expect(
        docs["fit"]["plan"],
        protocol=r.PIN,
        reference=pins["parent"],
        questions=pins["questions"],
        prompts=pins["inputs"],
        payoffs=docs["inputs"]["payoffs"],
        view="shuffled",
    )
    expect(
        docs["answers"]["job"],
        protocol=r.PIN,
        fit=pins["fit"],
        tokens=pins["inputs"],
        weights=ballot.expected(dict(original=docs["parent"], mixed=docs["fit"])),
    )
    expect(docs["fields"], version=tally.FIELD)
    expect(
        docs["fields"]["job"],
        protocol=r.PIN,
        choices=pins["answers"],
        plan=pins["questions"],
        mode="coarse",
        roster=d.stamp(tally.roster(forms["test"])),
        solver=docs["controls"]["code"],
    )
    expect(
        docs["results"],
        version=tally.VERSION,
        protocol=r.PIN,
        plan=pins["questions"],
        choices=pins["answers"],
        simulation=pins["fields"],
    )
    return forms


def inputs(db, docs, forms):
    if list(m.joined.rows(db, "starts", "settings")) != list(prior.starts()):
        raise ValueError("Changed opening or motor")
    for split, drawings in forms.items():
        for (view, i, a, b), row in zip(
            m.bindings(split), m.joined.rows(db, "questions", split), strict=True
        ):
            reference = m.question(
                split, view, i, drawings[i], docs["encoding"]["encoding"], (a, b)
            )
            if d.encode(row) != d.encode(reference):
                raise ValueError("Incorrect marker position")


def learning(db, docs, drawings):
    games = list(m.games(db, "train"))
    if [g.drawing for g in games] != drawings:
        raise ValueError("Different practice drawings")
    physical = np.array([g.openings for g in games], np.int64)
    expect(
        docs["tasks"],
        matrix=r.task.pack(physical),
        model=r.task.train(drawings, physical),
        summary=r.task.describe(physical),
    )
    expect(docs["inputs"], payoffs=d.stamp(r.task.pack(r.table(physical))))
    expect(
        docs["training"]["totals"],
        robust=sum(sum(g.robust) for g in games),
        total_credit=int(physical.sum()),
    )


def decisions(db, docs):
    answer = docs["answers"]
    z = m.recover_readout(db)
    raw = {}
    for j in range(ballot.BLOCKS):
        part = slice(j * ballot.SIZE, (j + 1) * ballot.SIZE)
        raw[str(j)] = ballot.paired.pack(
            {k: v[part] for k, v in z.items()}, ballot.PLAYERS, ballot.SIZE
        )
    data = ballot.paired.verify(answer["job"], groups(docs), ballot.PLAYERS, raw, answer["checks"])
    choices = ballot.decide(data)
    expect(answer, version=ballot.VERSION, choices=choices, questions=r.M, readouts=ballot.READOUTS)
    for row, reference in zip(m.joined.rows(db, "moves", "test"), m.moves(choices), strict=True):
        if d.encode(row) != d.encode(reference):
            raise ValueError("Choice does not follow its marker")
    return choices


def trials(db, docs, drawings):
    raw = {w: {"20fs": z.pack()} for w, z in m.trials(db)}
    summary, records = tally.panel(raw, drawings)
    expect(docs["fields"], summary=summary, payload=d.stamp(raw))
    if raw[d.REFERENCE]["20fs"][2] != docs["controls"]["wheels"][d.REFERENCE]["traces"]["20fs"]:
        raise ValueError("Uniform control changed")
    for i, (q, row) in enumerate(zip(drawings, m.joined.rows(db, "games", "test"), strict=True)):
        if d.encode(m.payoff("test", i, q, records)) != d.encode(row):
            raise ValueError("Different game or start count")
    return r.task.matrix(drawings, records), np.asarray(
        [[records[w].robust.bit_count() for w in d.choices(q)] for q in drawings], np.int64
    )


def outcomes(docs, drawings, choices, payoffs, counts):
    overall = payoffs.sum(axis=2)
    rows = np.arange(r.M)
    local = r.task.controls(drawings, docs["tasks"]["model"])
    indices = {name: [d.ACTIONS.index(code) for code in local[name]] for name in ("zero", "local")}
    indices["oracle"] = overall.argmax(axis=1).tolist()
    controls = {k: tally.selected(v, overall, counts) for k, v in indices.items()}
    controls["uniform"] = dict(
        mean=int(overall.sum()) / (r.M * 16 * r.SCALE), expected_robust=int(counts.sum()) / 16
    )
    views = {}
    for view, teams in choices.items():
        views[view] = {
            k: tally.original.performance(
                teams["designer"][k], teams["inspector"][k], payoffs, counts
            )
            for k in ballot.TEAMS
        }
    retention = {
        role: {
            k: tally.stability(choices["shuffled"][role][k], choices["mirrored"][role][k], role)
            for k in ballot.TEAMS
        }
        for role in p.ROLES
    }
    first, second = (np.asarray(choices["shuffled"]["designer"][k]) for k in tally.LEAGUES)
    shift = overall[rows, second] - overall[rows, first]
    primary = tally.interval(drawings, shift, docs["protocol"]["primary"])
    primary.update(
        same=int((second == first).sum()),
        robust=int((counts[rows, second] - counts[rows, first]).sum()),
    )
    expect(
        docs["results"],
        views=views,
        retention=retention,
        controls=controls,
        indices=indices,
        paired=shift.tolist(),
        primary=primary,
    )
    return primary


def run(db):
    docs, pins = m.joined.documents(db, m.PLANS)
    forms = require(docs, pins)
    prior.geometry(db).verify()
    inputs(db, docs, forms)
    learning(db, docs, forms["train"])
    choices = decisions(db, docs)
    tables = trials(db, docs, forms["test"])
    result = outcomes(docs, forms["test"], choices, *tables)
    return dict(
        questions=sum(m.SIZE.values()),
        tests=r.M,
        training=p.TRAIN,
        prompts=sum(m.sizes()["questions"].values()),
        games=sum(m.SIZE.values()) * 256,
        readouts=ballot.READOUTS,
        ballots=m.sizes()["moves"]["test"],
        launches=docs["fields"]["summary"]["launches"],
        gap=result["mean"],
        benefit=result["benefit"],
        draws=result["sha256"],
    )
