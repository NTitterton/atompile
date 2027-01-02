"""Reconstruct the paired tasks, the test decisions and the combined work comparison."""

from __future__ import annotations

import hashlib

import numpy as np

from . import reward_pairs as m
from .brake_replay import expect

d, p, r = m.d, m.p, m.r
prior, ballot, tally = m.prior, m.ballot, m.tally
starts = prior.starts


def check_panels(docs, pins):
    spec = docs["protocol"]
    all_forms = docs["plan"]["drafts"]
    train = all_forms["train"]
    test = docs["questions"]["drawings"]
    ids = r.select(train, spec["practice"]["random"])
    selected = [train[i] for i in ids]
    earlier = set()
    for split, v in all_forms.items():
        earlier.update(map(r.e.cycle, d.names(v, split)))
    for item in docs["neighborhoods"]["drawings"]:
        number = item["initial"]
        for pair in item["sites"]:
            earlier.update(map(r.e.cycle, d.choices(d.pattern(number, tuple(pair)))))
    earlier.update(
        r.e.cycle(w) for paths in docs["earlier"]["frames"].values() for row in paths for w in row
    )
    held = r.words(test, r.M)
    if not earlier.isdisjoint(map(r.e.cycle, held)) or [d.holes(w) for w in test] != [
        k for k in d.PAIRS for _ in range(4)
    ]:
        raise ValueError("Overlapping drawings or changed site-pair order")
    training = r.words(selected, r.N)
    expect(
        docs["practice"],
        version=r.VERSION,
        protocol=r.PIN,
        tasks=pins["tasks"],
        indices=ids,
        drawings=selected,
        completions=len(training),
        words=d.stamp(training),
        control=d.REFERENCE,
        launches=len(training) * 1280,
    )
    expect(
        docs["questions"],
        version=r.VERSION,
        protocol=r.PIN,
        previous=pins["earlier"],
        rotations=len(held),
        words=d.stamp(held),
    )
    expect(
        docs["inputs"],
        protocol=r.PIN,
        questions=pins["questions"],
        prompts=d.stamp(test),
        tokens=r.M * p.USED,
        queries=r.M * 16,
    )
    return dict(train=selected, test=test)


def require(docs, pins):
    if (
        tuple(docs) != tuple(m.PLANS)
        or set(pins) != set(docs)
        or any(not d.fingerprint(v) for v in pins.values())
        or (pins["rules"], pins["encoding"], pins["limits"], pins["recipe"], pins["protocol"])
        != (d.PIN, p.PIN, d.loads.PIN, prior.tooth_recipe.PIN, r.PIN)
    ):
        raise ValueError("Expected the registered reward comparison")
    expect(docs["controls"], protocol=d.PIN)
    expect(docs["plan"], protocol=d.PIN, calibration=pins["controls"])
    expect(docs["training"], protocol=d.PIN, design=pins["plan"], split="train", ballot=None)
    expect(docs["tasks"], protocol=p.PIN, design=pins["plan"], training=pins["training"])
    expect(docs["parent"]["plan"], protocol=p.PIN, inputs=pins["tasks"], training=pins["training"])
    expect(docs["earlier"]["job"], plan=pins["neighborhoods"], fit=pins["parent"])
    expect(
        docs["fields"],
        protocol=r.PIN,
        practice=pins["practice"],
        control_launches=1280,
        launches=r.N * 16 * 1280,
        repeated=(r.N * 16 + 1) * 1280,
    )
    expect(docs["fit"], version=ballot.fit.VERSION, adapters=24, steps=1440, examples=23040)
    expect(
        docs["fit"]["plan"],
        protocol=r.PIN,
        fields=pins["fields"],
        previous=pins["parent"],
        settings=docs["protocol"]["fit"],
        codes=d.stamp(docs["practice"]["drawings"]),
        coarse=docs["fields"]["comparison"]["coarse_table"],
        fine=docs["fields"]["comparison"]["fine_table"],
    )
    expect(
        docs["answers"]["job"],
        protocol=r.PIN,
        fit=pins["fit"],
        questions=pins["questions"],
        tokens=pins["inputs"],
        weights=ballot.members(docs["parent"], docs["fit"]),
    )
    expect(
        docs["results"],
        choices=pins["answers"],
        version=tally.VERSION,
        protocol=r.PIN,
        questions=r.M,
    )
    for k in ("plan", "training", "tasks", "parent", "neighborhoods"):
        if docs["protocol"]["sources"]["reports/" + m.PLANS[k] + ".json"] != pins[k]:
            raise ValueError("Changed input to the paired study")
    return check_panels(docs, pins)


def inputs(db, docs, forms):
    if list(m.joined.rows(db, "starts", "settings")) != list(starts()):
        raise ValueError("Changed launches")
    for split, questions in forms.items():
        for i, (draft, row) in enumerate(zip(questions, m.questions(db, split), strict=True)):
            if d.encode(row) != d.encode(m.question(split, i, draft, docs["encoding"]["encoding"])):
                raise ValueError("Changed prompt, drawing or markers")


def trials(db, split, words):
    iterator = iter(m.trials(db, split))
    rows = {}
    for w in words:
        rows[w] = {}
        for k in r.STEPS:
            word, step, result = next(iterator, (None, None, None))
            if (word, step) != (w, k):
                raise ValueError("Missing wheel, wrong resolution or changed trial order")
            rows[w][k] = result.pack()
    if next(iterator, None) is not None:
        raise ValueError("Extra trials")
    return rows


def learning(db, docs, train):
    words = r.words(train, r.N)
    coarse = {}
    for w, row in zip(words, m.joined.rows(db, "coarse", "train"), strict=True):
        if w != row["drawing"]:
            raise ValueError("Different 20 fs training wheel")
        coarse[w] = prior.recover(row)
    fine = trials(db, "train", [d.REFERENCE, *words])
    values = np.asarray(
        [[[2 * v for v in coarse[w].totals()] for w in d.choices(q)] for q in train], np.int64
    )
    table = r.tasks.unpack(docs["tasks"]["matrix"])
    if not np.array_equal(values, 2 * table[docs["practice"]["indices"]]):
        raise ValueError("Different coarse training scores")
    expect(docs["practice"], payoffs=r.signature(values))
    rebuilt, _ = r.results(docs["practice"], values, fine)
    expect(docs["fields"], **rebuilt)
    for i, (q, row) in enumerate(zip(train, m.joined.rows(db, "games", "train"), strict=True)):
        checked = m.game(row)
        if d.encode(row) != d.encode(m.payoff(i, q, coarse, fine)) or checked.id != m.ident(
            "train", i
        ):
            raise ValueError("Different practice game")
    return fine[d.REFERENCE]


def decisions(db, docs, test):
    saved = docs["answers"]
    raw = {}
    scores = m.recover_readout(db, "test")
    for i, section in enumerate(p.sections("test")):
        raw[str(i)] = ballot.paired.pack(
            {k: v[section] for k, v in scores.items()}, ballot.PLAYERS, p.PARTS["test"][i]
        )
    verified = ballot.paired.verify(
        saved["job"], docs["inputs"]["groups"], ballot.PLAYERS, raw, saved["checks"]
    )
    policies, votes = ballot.decisions(verified)
    actions = {
        k: [d.ACTIONS[ballot.decoder.winner(v)] for v in rows] for k, rows in policies.items()
    }
    references = r.tasks.controls(test, docs["tasks"]["model"])
    for k in ("zero", "local"):
        actions[k] = references[k]
    counts = {
        k: sum(a == b for a, b in zip(actions[tally.PRIMARY], v, strict=True))
        for k, v in actions.items()
    }
    ledger = ballot.measurement(test, actions)
    expect(
        saved,
        version=ballot.VERSION,
        readouts=len(ballot.PLAYERS) * 32 * r.M,
        policies=policies,
        scale=p.SCALE,
        agreements=votes,
        choices=actions,
        identical=counts,
        measurement=ledger,
    )
    for a, b in zip(m.joined.rows(db, "moves", "test"), m.moves(saved), strict=True):
        if d.encode(a) != d.encode(b):
            raise ValueError("Changed joint vote")
    return actions, ledger


def sensitivity(spec, delta):
    """Replay the draws from the supplied protocol without project files."""
    keys = tally.OTHERS
    if (
        spec["draws"] != 20000
        or spec["resample"] != 270102103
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
    recorded = docs["results"]
    n = len(ledger["words"]) - 1
    expect(
        recorded,
        control=d.REFERENCE,
        unique=n,
        launches=(n + 1) * 1280,
        repeated=(n + 1) * 1280,
        payload=d.stamp(data),
        denominator=r.M * m.UNIT,
        primary=[tally.PRIMARY, tally.CONTROL],
    )
    if set(data) != set(ledger["words"]):
        raise ValueError("Unexpected set of outcomes")
    trials = {w: tally.observed(row) for w, row in data.items()}
    players = {}
    for k in r.METHODS:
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
        matches[k], delta[k] = tally.compare(players[tally.PRIMARY], players[k], same)
    evidence = sensitivity(docs["protocol"]["test"], delta)
    expect(
        recorded,
        against=matches,
        sensitivity=evidence,
        improved=tally.passed(
            matches[tally.CONTROL]["change"], evidence["bands"][tally.CONTROL]["limits"][0]
        ),
    )


def summary(docs):
    test = docs["results"]
    start = test["against"][tally.CONTROL]
    return dict(
        questions=r.M + r.N,
        training=r.N,
        tests=r.M,
        games=r.N * 16 * 16,
        readouts=len(ballot.PLAYERS) * r.M * 32,
        launches=640 * r.N * 16 + (r.N * 16 + 1) * 1280 + test["launches"],
        reused=640 * r.N * 16,
        changed=docs["fields"]["comparison"]["changed"],
        designs=test["unique"],
        ballots=r.M * len(r.METHODS),
        gap=start["mean"],
        passed=test["improved"],
        draws=test["sensitivity"]["bands"][tally.CONTROL]["sha256"],
    )


def run(db):
    docs, pins = m.joined.documents(db, m.PLANS)
    forms = require(docs, pins)
    inputs(db, docs, forms)
    prior.geometry(db).verify()
    control = learning(db, docs, forms["train"])
    actions, ledger = decisions(db, docs, forms["test"])
    data = trials(db, "test", ledger["words"])
    if control != data[d.REFERENCE]:
        raise ValueError("Control measurements differ between panels")
    outcomes(docs, forms["test"], actions, ledger, data)
    return summary(docs)
