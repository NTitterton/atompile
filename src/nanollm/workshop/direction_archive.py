"""Publish signed angle factors, exact selections and independent whole-drawing checks."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import tooth_directions as api
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import pattern_archive as prior
from . import reversible_trials as work

pick, early, source = work.pick, work.prior, work.o
q, a = api.q, source.a
NAME = "tooth-directions"
CARD = Path("cards/tooth-directions.md")
RECEIPT = Path("reports/tooth-directions-dataset.json")
PROOF = Path("reports/tooth-directions-audit.json")
FOLDER = Path("artifacts/experiments") / NAME
PLAN = "036b30e6291d98c033b84364daa7d5d92689fef41d386fc832f74ce1e0ad5ae9"
VALID = "dbd19b63dccd2ff31fa42f3ba55dedbd205216c1f1f04bd5abed65a523257bdb"
INT = pa.int32()
CONTACT = pa.schema(
    dict(turn1024=INT, teeth=pa.list_(INT), positive=pa.list_(INT), negative=pa.list_(INT))
)
SIGNED = pa.schema(dict(word=pa.string(), delta_mA=INT, turn1024=INT, ticks=pa.list_(INT)))


def sources():
    return {
        p.name: p
        for p in (
            Path("reports/direction-changes.json"),
            source.LIBRARY,
            source.PICKS,
            source.scan.REPORT,
            early.SUMMARY,
            early.OUT,
            pick.PLAN,
            work.OUT,
            prior.RECEIPT,
            Path("sources/catalog.json"),
            Path("sources/objects.csv"),
            Path("third_party/Diamond_Machine_Parts.LICENSE"),
        )
    } | {"angular-rules.json": source.PLAN, "reversible-rules.json": pick.RULES}


def details():
    return dict(
        package=digest(Path(__file__)),
        scripts=a.modules(
            api,
            api.follow,
            api.choose,
            api.results,
            q,
            q.cost,
            q.ring,
            api.original,
            source,
            early,
            pick,
            work,
            prior,
            package,
        ),
        sources={k: digest(v) for k, v in sources().items()},
        raw={
            p.name: digest(p) for p in (source.RAW, source.scan.RAW, early.RAW, pick.LIST, work.RAW)
        },
    )


def original():
    cfg = pick.config()
    previous = source.s.verify_file(early.OUT, cfg["observed"])
    if previous != early.grade(cfg["original"], VALID):
        raise ValueError("Different angular validation")
    best = source.picks(cfg["original"])
    plan = pick.nominations(PLAN)
    candidates = source.decode(pick.LIST)
    if (
        plan["candidates"]["payload"] != a.stamp(candidates)
        or api.choose.decision(candidates) != plan["summary"]
    ):
        raise ValueError("Changed candidate set")
    return dict(
        best=best,
        plan=plan,
        candidates=candidates,
        contacts=source.tables(cfg["angular"]),
        previous=early.earlier(),
        validation=source.decode(early.RAW),
        summary=previous["results"],
    )


def context():
    state = original()
    later = source.decode(work.RAW)
    grade = api.follow.grade(later, state["plan"]["roles"])
    raw = dict(sha256=digest(work.RAW), payload=a.stamp(later))
    if a.m.s.read(work.OUT) != dict(**work.fields(PLAN), raw=raw, results=grade):
        raise ValueError("Different reversible response")
    return dict(**state, later=later, grade=grade)


def optima(task, reverse=False):
    factors = q.matrices(task[0])
    for step in q.PER_PITCH:
        selected = q.resolved(q.subset(factors, step), task[1], reverse)
        for period in q.ring.PERIODS:
            i = api.QUESTIONS.index((step, period))
            yield dict(id=i, **selected[str(period)])


def changes(task, reverse=False):
    result = []
    for period in (1, 16):
        ranges = api.envelope(task, period=period, reverse=reverse)
        result.extend(dict(period=period, **v) for v in ranges)
        answer = api.solve(task, period=period, positive=50)
        if api.selection(result, period, 50) != answer["word"]:
            raise ValueError("Unexpected equal-share solution")
    return result


def contact_rows(data):
    return pa.Table.from_pylist(
        [
            dict(
                turn1024=r["index"] * 4,
                teeth=r["teeth"],
                positive=r["ticks"][0],
                negative=r["ticks"][1],
            )
            for r in data
        ],
        schema=CONTACT,
    )


def descriptors(state, reverse=False):
    yield from prior.geometry()
    yield "questions", "search", pa.Table.from_pylist([api.question(i) for i in range(25)])
    yield (
        "solutions",
        "search",
        pa.Table.from_pylist(
            [
                dict(id=i, **state["best"]["search"][str(k)][str(p)])
                for i, (k, p) in enumerate(api.QUESTIONS)
            ]
        ),
    )
    yield "contacts", "search", contact_rows(state["contacts"])
    yield (
        "candidates",
        "search",
        pa.Table.from_pylist(
            [
                dict(
                    word=q.game.name(code),
                    positive_squared=p,
                    negative_squared=m,
                    eligible=admitted,
                )
                for code, p, m, admitted in state["candidates"]
            ]
        ),
    )
    yield (
        "roles",
        "search",
        pa.Table.from_pylist(
            [dict(role=label, word=state["plan"]["roles"][label]) for label in api.follow.MODES]
        ),
    )
    task = state["contacts"], source.blocked()
    spans = changes(task, reverse)
    before = a.m.s.read(Path("reports/direction-changes.json"))
    if before["library"] != digest(source.LIBRARY) or spans != before["changes"]:
        raise ValueError("Changed transition points")
    yield "changes", "search", pa.Table.from_pylist(spans)


def groups(state):
    for i, (word, ticks) in enumerate(sorted(state["previous"].items())):
        yield api.settings("previous", i, word, 0, -1.0), ticks
    for grid in ("interpolated", "refined"):
        for i, (word, data) in enumerate(sorted(state["validation"].items())):
            resid = data["residual"] if grid == "refined" else -1.0
            yield api.settings(grid, i, word, 0, resid), data[grid]
    index = 0
    for delta in api.follow.DELTAS:
        for word, data in sorted(state["later"][str(delta)].items()):
            job = api.settings("quarter", index, word, delta, data["residual"])
            yield job, data["refined"]
            index += 1


def readings(job, ticks):
    n = job["size"]
    starts = range(job["first"], job["first"] + job["stride"] * n, job["stride"])
    table = pa.Table.from_arrays(
        [[job["word"]] * n, [job["delta_mA"]] * n, list(starts), ticks], schema=SIGNED
    )
    if api.unpack(table, job).tolist() != ticks:
        raise ValueError("Lossy torque packing")
    return table


def prepare(dest):
    state = context()
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, table in descriptors(state):
        package.store(pkg, name, split, split, table)
    items = list(groups(state))
    meta = [x for x, _ in items]
    package.store(pkg, "settings", "verification", "verification", pa.Table.from_pylist(meta))
    for job, ticks in items:
        grid = job["series"]
        package.store(pkg, "signed", grid, f"{grid}-{job['start']:05d}", readings(job, ticks))
    if pkg.totals != api.COUNTS:
        raise ValueError("Wrong angle inventory")
    pkg.finish(
        CARD, "AtomPile Tooth Directions", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=api.COUNTS,
        card=digest(CARD),
        **details(),
    )


def recover(db, task, state):
    best = state["best"]
    repeated = list(optima(task, True))
    if repeated != list(api.original.rows(db, "solutions", "search")):
        raise ValueError("Different resolution optima")
    records = api.shortlist(db)
    candidates, decision = api.choose.search(*task, 5)
    if records != candidates or decision != state["plan"]["summary"]:
        raise ValueError("Different eligible optima or direction counts")
    index = api.roster(db)
    previous, body, later = {}, {}, {str(k): {} for k in api.follow.DELTAS}
    counts = dict.fromkeys(api.GRIDS, 0)
    for (grid, delta, word), job in index.items():
        values = api.direct(db, grid, word, delta, index=index)
        counts[grid] += values.size
        if grid == "previous":
            previous[word] = values.tolist()
        elif grid == "quarter":
            later[str(delta)][word] = dict(refined=values.tolist(), residual=job["residual"])
        else:
            item = body.setdefault(word, {})
            item[grid] = values.tolist()
            if grid == "refined":
                item["residual"] = job["residual"]
    if previous != state["previous"] or body != state["validation"] or later != state["later"]:
        raise ValueError("Different signed measurements")
    if api.results.analysis(best, task[0], body, previous) != state["summary"]:
        raise ValueError("Different design validation")
    if api.follow.grade(later, state["plan"]["roles"]) != state["grade"]:
        raise ValueError("Changed spacing transfer")
    return counts


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different source records")
    db = api.evidence(folder, sha256=sha)
    state = context()
    for name, split, expected in descriptors(state, True):
        actual = pa.Table.from_batches(list(db.batches(name, split, batch_size=2048)))
        if not actual.equals(expected):
            raise ValueError("Changed table " + name)
    task = api.problem(db)
    if task != (state["contacts"], source.blocked()):
        raise ValueError("Wrong local data")
    counts = recover(db, task, state)
    return dict(
        dataset=sha,
        **details(),
        counts=api.COUNTS,
        verified_choices=len(api.QUESTIONS),
        signed=counts,
        local=q.inventory(task[0])["readings"],
        readings=sum(counts.values()) + 500192,
    )
