"""Rebuild the matched descriptions and all scores from the published tables only."""

from __future__ import annotations

import hashlib

import numpy as np

from . import cut_contexts as m
from . import reward_replay as previous
from .brake_replay import expect

d, p, r, o = m.d, m.p, m.r, m.o
prior, ballot, tally = m.prior, m.ballot, m.tally
early = tally.earlier


def condition(docs, pins):
    fine = docs["condition"]
    model = docs["original_scores"]["panels"]["test"]["actors"]
    gap = model["league"]["credit"] - model["supervised"]["credit"]
    both = sum(fine["gaps"]["joint"])
    divisor = 2 * p.TEST * prior.UNIT
    if (
        not o.acceptable(gap, both)
        or gap != sum(fine["gaps"]["20fs"])
        or any(len(fine["gaps"][k]) != p.TEST for k in ("20fs", "joint"))
    ):
        raise ValueError("Numerical gate did not open")
    expect(
        fine,
        version="fine-cuts-1",
        protocol=o.fine.PIN,
        choices=pins["old_plan"],
        questions=p.TEST,
        primary=both / divisor,
        original=2 * gap / divisor,
    )
    return dict(fine=pins["condition"], original=2 * gap, joint=both, divisor=divisor, proceed=True)


def description(docs, pins, forms):
    ticket = docs["tokens"]
    changed = [o.BASE + i * o.STRIDE + j for i in range(p.COLS) for j in (4, 7)]
    edits = {}
    expect(
        ticket,
        version=o.VERSION,
        protocol=o.PIN,
        questions=pins["questions"],
        nonpad=2 * (p.TRAIN + p.TEST) * p.USED,
        markers=2 * (p.TRAIN + p.TEST) * p.COLS,
    )
    if set(ticket["groups"]) != set(m.VIEWS) or not d.fingerprint(ticket["tokenizer"]):
        raise ValueError("Unknown descriptions")
    for split, drawings in forms.items():
        for i, sl in enumerate(p.sections(split)):
            pair = []
            for view in m.VIEWS:
                record = ticket["groups"][view][split][str(i)]
                expect(
                    record,
                    protocol=o.PIN,
                    view=view,
                    mode=split,
                    part=i,
                    tokenizer=ticket["tokenizer"],
                    drafts=d.stamp(drawings[sl]),
                    revision=p.REVISION,
                )
                expect(record["tokens"], rows=len(drawings[sl]))
                pair.append(record)
            a, b = pair
            if (
                a | dict(view="visible", tokens=b["tokens"]) != b
                or a["tokens"] | {k: b["tokens"][k] for k in ("inputs", "prompts")} != b["tokens"]
                or any(a["tokens"][k] == b["tokens"][k] for k in ("inputs", "prompts"))
            ):
                raise ValueError("Expected a matched pair of distinct inputs")
            edits[f"{split}-{i}"] = changed
    expect(ticket, changes=edits)


def require(docs, pins):
    if (
        tuple(docs) != tuple(m.PLANS)
        or set(pins) != set(docs)
        or not all(map(d.fingerprint, pins.values()))
        or pins["outer"] != o.PIN
    ):
        raise ValueError("Unregistered Cut Contexts sources")
    base = m.source.PLANS
    past = previous.require(*({k: q[k] for k in base} for q in (docs, pins)))
    forms = dict(train=docs["plan"]["drafts"]["train"], test=past["test"])
    aliases = {
        ("configs/" + v[6:] if v.startswith("rules-") else "reports/" + v) + ".json": pins[k]
        for k, v in m.PLANS.items()
    }
    if any(aliases[k] != v for k, v in docs["outer"]["sources"].items()):
        raise ValueError("Changed source for the outer pairs")
    proceed = condition(docs, pins)
    description(docs, pins, forms)
    paired = docs["paired"]
    expect(
        paired,
        version=o.VERSION,
        protocol=o.PIN,
        adapters=36,
        steps=10080,
        rows=161280,
        condition=proceed,
        prompts=pins["tokens"],
        questions=pins["questions"],
    )
    a, b = [paired["views"][k]["plan"] for k in m.VIEWS]
    if set(paired["views"]) != set(m.VIEWS) or a | dict(view="visible") != b:
        raise ValueError("Different training schedules")
    weights = []
    for view in m.VIEWS:
        record = paired["views"][view]
        expect(record, version=o.VERSION, steps=5040, rows=80640, adapters=18)
        expect(
            record["plan"],
            view=view,
            protocol=o.PIN,
            inputs=pins["tasks"],
            training=pins["training"],
            design=pins["plan"],
            questions=pins["questions"],
            prompts=pins["tokens"],
            condition=proceed,
            tokenizer=docs["tokens"]["tokenizer"],
            revision=p.REVISION,
            parameters_per_player=docs["outer"]["fit"]["parameters"],
        )
        if not (0 <= record["error"] <= 2e-10 and 0 <= record["gradient_error"] <= 2e-9):
            raise ValueError("Unconfirmed losses")
        for seed in p.SEEDS:
            for stage in p.STAGES:
                part = record["run"]["seeds"][str(seed)][stage]
                weights.extend(part["adapters"][role] for role in p.ROLES)
        expect(
            docs["votes"]["jobs"][view],
            protocol=o.PIN,
            view=view,
            fit=pins["paired"],
            tokens=pins["tokens"],
            questions=pins["questions"],
            weights=ballot.members(record),
        )
    if len(set(weights)) != 36 or not all(map(d.fingerprint, weights)):
        raise ValueError("Missing trained players")
    expect(
        docs["votes"],
        version=o.VERSION,
        protocol=o.PIN,
        fit=pins["paired"],
        tokens=pins["tokens"],
        questions=pins["questions"],
        readouts=2 * len(ballot.PLAYERS) * 32 * r.M,
        scale=p.SCALE,
    )
    expect(
        docs["union"],
        version=o.VERSION,
        protocol=o.PIN,
        votes=pins["votes"],
        rewards=pins["answers"],
        questions=pins["questions"],
    )
    expect(
        docs["comparison"],
        version=o.VERSION,
        protocol=o.PIN,
        plan=pins["union"],
        reference=pins["results"],
        questions=r.M,
    )
    return forms


def inputs(db, docs, forms):
    if list(m.joined.rows(db, "starts", "settings")) != list(prior.starts()):
        raise ValueError("Changed opening or motor")
    for split, rows in forms.items():
        for i, (drawing, pair) in enumerate(zip(rows, m.paired_questions(db, split), strict=True)):
            for view, row in pair.items():
                if d.encode(row) != d.encode(
                    m.question(split, i, drawing, docs["outer"]["encoding"], view)
                ):
                    raise ValueError("Changed context around a cut")


def learning(db, docs, drawings):
    games = list(m.games(db))
    if [g.drawing for g in games] != drawings:
        raise ValueError("Different practice drawings")
    physical = np.array([g.openings for g in games], np.int64)
    expect(
        docs["tasks"],
        matrix=r.tasks.pack(physical),
        model=r.tasks.train(drawings, physical),
        summary=r.tasks.describe(physical),
    )
    expect(
        docs["training"]["totals"],
        robust=sum(sum(g.robust) for g in games),
        total_credit=int(physical.sum()),
    )


def decisions(db, docs, test):
    saved = docs["votes"]
    all_scores = m.recover_readout(db)
    policies, actions, votes = {}, {}, {}
    for view, scores in all_scores.items():
        raw = {}
        for i, sl in enumerate(p.sections("test")):
            raw[str(i)] = ballot.paired.pack(
                {k: v[sl] for k, v in scores.items()}, ballot.PLAYERS, p.PARTS["test"][i]
            )
        groups = ballot.inputs(docs["tokens"], view, test)
        x = ballot.paired.verify(
            saved["jobs"][view], groups, ballot.PLAYERS, raw, saved["checks"][view]
        )
        scores, counts = ballot.decisions(x)
        for method, rows in scores.items():
            key = f"{view}_{method}"
            policies[key] = rows
            actions[key] = [d.ACTIONS[ballot.decoder.winner(v)] for v in rows]
            votes[key] = counts[method]
    equal = {
        s: sum(a == b for a, b in zip(*(actions[f"{v}_{s}"] for v in m.VIEWS), strict=True))
        for s in p.STAGES
    }
    expect(saved, policies=policies, choices=actions, unanimous=votes, identical=equal)
    ref = docs["answers"]["choices"]
    for k in ("zero", "local"):
        if ref[k] != r.tasks.controls(test, docs["tasks"]["model"])[k]:
            raise ValueError("Different reference answers")
    expect(docs["answers"], measurement=early.ballot.measurement(test, ref))
    plan = tally.partition(test, actions, ref)
    expect(docs["union"], **plan)
    for a, b in zip(m.joined.rows(db, "moves", "test"), m.moves(docs), strict=True):
        if d.encode(a) != d.encode(b):
            raise ValueError("Changed move")
    return plan


def sensitivity(spec, delta):
    """Replay the draws from the supplied protocol without project files."""
    keys = tally.OTHERS
    if (
        spec["draws"] != 20000
        or spec["resample"] != o.RESAMPLE
        or spec["primary"] != [tally.PRIMARY, tally.CONTROL]
    ):
        raise ValueError("Unregistered sensitivity settings")
    total = spec["draws"]
    rng = np.random.default_rng(spec["resample"])
    offset = np.arange(r.M) // 4 * 4
    matrix = np.stack([delta[k] for k in keys], axis=0)
    blocks = []
    for _ in range(total // 200):
        indices = offset + rng.integers(4, size=(200, r.M))
        blocks.append(matrix[:, indices].sum(-1))
    scores = np.concatenate(blocks, axis=1)
    divisor = tally.CREDIT * r.M
    bands = {}
    for key, values in zip(keys, scores, strict=True):
        order = np.sort(values)
        limits = [int(order[499]), int(order[-500])]
        bands[key] = dict(
            sha256=hashlib.sha256(values.astype("<i8").tobytes()).hexdigest(),
            below=int((values < 0).sum()),
            zero=int((values == 0).sum()),
            above=int((values > 0).sum()),
            limits=limits,
            interval=[v / divisor for v in limits],
        )
    return dict(
        draws=total, seed=spec["resample"], ranks=[500, 19501], divisor=divisor, bands=bands
    )


def outcomes(docs, test, actions, ledger, data):
    recorded = docs["comparison"]
    plan = docs["union"]
    n = len(ledger["words"]) - 1
    expect(
        recorded,
        control=d.REFERENCE,
        unique=n,
        launches=(n + 1) * 1280,
        repeated=plan["additional"],
        additional=plan["additional"],
        reused=len(plan["reuse"]),
        payload=d.stamp(data),
        denominator=r.M * m.UNIT,
        primary=[tally.PRIMARY, tally.CONTROL],
    )
    if set(data) != set(ledger["words"]):
        raise ValueError("Unexpected set of outcomes")
    trials = {w: early.observed(row) for w, row in data.items()}
    players = {}
    for k in tally.METHODS:
        codes = actions[k]
        words = [d.complete(q, c) for q, c in zip(test, codes, strict=True)]
        a, b = tuple(np.stack(x) for x in zip(*(trials[w] for w in words), strict=True))
        players[k] = (a, b)
        expect(
            recorded["policies"][k],
            credit=int(b.sum()),
            mean=int(b.sum()) / (r.M * m.UNIT),
            robust=int(a.sum()),
            coverage=int(a.sum()) / (r.M * 128),
            by_question=b.sum(axis=1).tolist(),
            robust_by_question=a.sum(axis=1).tolist(),
            frequencies={c: codes.count(c) for c in d.ACTIONS},
            distinct=len(set(codes)),
        )
    matches = {}
    delta = {}
    for k in tally.OTHERS:
        same = np.asarray(actions[k]) == np.asarray(actions[tally.PRIMARY])
        matches[k], delta[k] = early.compare(players[tally.PRIMARY], players[k], same)
    evidence = sensitivity(docs["outer"]["test"], delta)
    expect(
        recorded,
        against=matches,
        sensitivity=evidence,
        improved=early.passed(
            matches[tally.CONTROL]["change"], evidence["bands"][tally.CONTROL]["limits"][0]
        ),
    )

    for key in o.REFERENCES:
        if recorded["policies"][key] != docs["results"]["policies"][key]:
            raise ValueError("Control differs from the earlier test")


def summary(docs):
    test = docs["comparison"]
    return dict(
        questions=p.TRAIN + p.TEST,
        prompts=2 * (p.TRAIN + p.TEST),
        training=p.TRAIN,
        tests=r.M,
        games=p.TRAIN * 16 * 16,
        readouts=len(ballot.PLAYERS) * r.M * 2 * 32,
        launches=test["launches"],
        reused=test["reused"] * 1280,
        additional=test["additional"],
        designs=test["unique"],
        ballots=r.M * len(tally.METHODS),
        gap=test["against"][tally.CONTROL]["mean"],
        passed=test["improved"],
        draws=test["sensitivity"]["bands"][tally.CONTROL]["sha256"],
    )


def run(db):
    docs, pins = m.joined.documents(db, m.PLANS)
    forms = require(docs, pins)
    inputs(db, docs, forms)
    prior.geometry(db).verify()
    learning(db, docs, forms["train"])
    plan = decisions(db, docs, forms["test"])
    rows = previous.trials(db, "test", plan["ledger"]["words"])
    outcomes(docs, forms["test"], plan["choices"], plan["ledger"], rows)
    return summary(docs)
