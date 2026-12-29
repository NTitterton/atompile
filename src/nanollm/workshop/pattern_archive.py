"""Share the measured contact tables, choices and scores of Whole Pattern."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import gear_rims, integrity
from atompile import pattern_tables as api
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import pattern_report as grade
from . import rim_drawings as rims

s, a, t, sc = grade.s, grade.a, grade.teacher, grade.score
g, c, p, grid = api.game, api.c, api.p, api.grids
NAME = "whole-pattern"
CARD = Path("cards/whole-pattern.md")
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/whole-pattern-dataset.json")
PROOF = Path("reports/whole-pattern-audit.json")
FIT = Path("reports/pattern-fit.json")
RAW = Path("reports/pattern-logits.json.gz")
INT, LONG, TEXT = pa.int32(), pa.int64(), pa.string()
EIGHT = pa.list_(INT, 8)
QUESTIONS = pa.schema(
    dict(
        id=INT,
        site=INT,
        band=INT,
        span_mA=INT,
        axial_mA=INT,
        register=INT,
        phase_32=INT,
        loads=EIGHT,
        prompt=TEXT,
    )
)
TARGETS = pa.schema(dict(id=INT, word=TEXT, cost=LONG, skipped=INT, missed=INT, clipped=INT))
DECISIONS = pa.schema(
    dict(id=INT, player=TEXT, word=TEXT, load_index=INT, logits=pa.list_(pa.float32()))
)
OUTCOMES = pa.schema(
    dict(
        id=INT,
        policy=TEXT,
        word=TEXT,
        illegal=pa.bool_(),
        cost=pa.list_(LONG, 8),
        missed=EIGHT,
        clipped=EIGHT,
        unclipped=pa.list_(TEXT, 8),
        skipped=INT,
    )
)
CHECKS = pa.schema(
    dict(
        id=INT,
        site=INT,
        name=TEXT,
        word=TEXT,
        loads=EIGHT,
        original=pa.list_(EIGHT, 256),
        refined=pa.list_(EIGHT, 512),
        residual=pa.float64(),
    )
)


def sources():
    paths = (
        a.CFG,
        a.PLAN,
        s.f.FIXED,
        *s.f.REPORTS.values(),
        t.REPORT,
        FIT,
        s.f.PICKS,
        s.f.DIRECT,
        rims.d.PLAN,
        rims.p.PICKS,
        Path("sources/catalog.json"),
        Path("sources/objects.csv"),
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
    )
    return {q.name: q for q in paths} | {"results.json": grade.STUDY}


def details():
    modules = (
        api,
        gear_rims,
        rims,
        grid,
        sc,
        c,
        g,
        p,
        p.a,
        t,
        t.teacher,
        s,
        a,
        grade,
        grade.grid,
        package,
        turn_live,
    )
    return dict(
        protocol=a.PIN,
        ledger=s.LEDGER,
        teacher=digest(t.REPORT),
        choices=digest(s.f.PICKS),
        counts=api.COUNTS,
        package=digest(Path(__file__)),
        scripts=a.modules(*modules),
        sources={name: digest(q) for name, q in sources().items()},
        raw={q.name: digest(q) for q in (RAW, grade.TABLE, grade.grid.RAW)},
    )


def panel_table(site, measurements):
    game = measurements.part
    g.integer(site, g.SIZE[game])
    n = len(c.torques(game))
    sizes = [4 ** len(scope) * n for scope in measurements.sites]
    bounds = pa.array(np.cumsum([0, *sizes], dtype=np.int32))
    ticks = pa.ListArray.from_arrays(bounds, pa.array(measurements.ticks.ravel(), type=INT))
    cols = dict(
        site=pa.array([site] * c.ANGLES, type=INT),
        angle=pa.array(range(c.ANGLES), type=INT),
        teeth=pa.array(list(measurements.sites), type=pa.list_(INT)),
        ticks=ticks,
    )
    return pa.table(cols)


def geometry():
    rotors, edits = rims.stock()
    yield "rotors", "geometry", rotors
    yield "edits", "geometry", edits
    for key, table in rims.layouts().items():
        yield "layouts", key, table
    yield "excluded", "geometry", pa.table({"code": pa.array(sorted(t.excluded()), type=LONG)})


def targets(labels):
    return pa.Table.from_pylist(
        [dict(id=i, **item) for i, item in enumerate(labels)], schema=TARGETS
    )


def actions(picks, logits):
    items = []
    for i in range(p.N):
        for name in p.PLAYERS:
            tester = name in p.a.TESTERS
            items.append(
                dict(
                    id=i,
                    player=name,
                    word=None if tester else picks["designs"][name][i],
                    load_index=picks["testers"][name][i] if tester else None,
                    logits=logits[name][i],
                )
            )
    return pa.Table.from_pylist(items, schema=DECISIONS)


def scored(data):
    items = []
    for row in data:
        for method in sc.ROSTER:
            word = row["selected"][method]
            values = sc.observed(row, method)
            item = dict(
                id=row["id"],
                policy=method,
                word=word,
                **values,
                skipped=row["hindsight"].get(method, {}).get("skipped"),
            )
            item["unclipped"] = [None if k is None else str(k) for k in item["unclipped"]]
            items.append(item)
    tab = pa.Table.from_pylist(items, schema=OUTCOMES)
    if list(api.outcomes(tab.to_pylist())) != data:
        raise ValueError("Changed payoffs")
    return tab


def committed():
    from . import pattern_players as players

    study = json.loads(grade.STUDY.read_bytes())
    if (
        study["spec"] != a.PIN
        or study["ledger"] != s.LEDGER
        or study["check"] != digest(s.f.DIRECT)
        or study["test"] != digest(s.f.REPORTS["test"])
        or study["results"] != digest(grade.TABLE)
        or players.LOGITS != RAW
        or players.r.FIT != FIT
    ):
        raise ValueError("Wrong evaluation sources")
    note, logits, (designs, loads, probs) = players.locked(study["choices"])
    if any(note[k] != study[k] for k in ("teacher", "fit", "training")):
        raise ValueError("Changed players or training")
    with gzip.open(grade.TABLE, "rb") as f:
        raw = f.read(grade.LIMIT + 1)
    if len(raw) > grade.LIMIT:
        raise ValueError("Excessive responses")
    data = json.loads(raw)
    if (
        raw != a.WRITE(data)
        or a.stamp(data) != study["payload"]
        or sc.grade(data, designs, loads, probs) != study["metrics"]
    ):
        raise ValueError("Changed evaluation scores")
    direct = s.verify_file(s.f.DIRECT, study["check"])
    readings = grade.grid.load()
    if direct["payload"] != a.stamp(readings) or direct["raw"] != digest(grade.grid.RAW):
        raise ValueError("Different direct check")
    grade.verify_sampling(direct["checks"]["rows"], data)
    return note, logits, study, data, readings, direct["checks"]


def tables(root):
    note, logits, study, data, readings, _ = committed()
    for table, key, content in geometry():
        yield table, key, key, content
    for part in g.PARTS:
        info = s.validate(root, part, study["training" if part == "train" else "test"])
        yield "games", part, part, pa.Table.from_pylist(list(api.questions(part)), schema=QUESTIONS)
        for site in range(g.SIZE[part]):
            panel = s.load_raw(part, s.file(root / part, site))
            api.verify(site, panel, info["rows"][site])
            yield "panels", part, f"{part}-{site:03d}", panel_table(site, panel)
    teach = t.restore(study["teacher"])
    yield "targets", "train", "train", targets(teach["solutions"]["targets"])
    yield "decisions", "test", "test", actions(note["picks"], logits)
    yield "outcomes", "test", "test", scored(data)
    yield "checks", "test", "test", pa.Table.from_pylist(readings, schema=CHECKS)


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, part, tag, content in tables(root):
        package.store(pkg, name, part, tag, content)
        if name != "panels" or tag.endswith(("000", "015", "031", "047", "063")):
            print(name, part, tag, len(content), flush=True)
    if pkg.totals != api.COUNTS:
        raise ValueError("Changed table counts")
    pkg.finish(
        CARD, "AtomPile Whole Pattern", "games", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        **details(),
        card=digest(CARD),
    )


def panel_checks(db, part):
    for i in range(g.SIZE[part]):
        yield api.panel(db, part, i)


def teacher_checks(db, receipt, blocked):
    labels = []
    groups = {str(k): [] for k in g.REGISTERS}
    tiles = hashlib.sha256()
    count = 0
    for i, u in enumerate(panel_checks(db, "train")):
        count += api.verify(i, u, receipt["rows"][i])
        solved, terms = t.teacher.solve(u, blocked, True)
        labels.extend(solved)
        groups[str(g.placement("train", i)[2])].append(terms)
        windows = c.windows(u.sums())
        for j in range(g.BANDS["train"]):
            tiles.update(c.band(windows, j).astype("<i8", copy=False).tobytes(order="C"))
        if (i + 1) % 8 == 0:
            print("recomputed training", i + 1, flush=True)
    register = {
        key: c.optimum(c.merged(terms), blocked, reverse=True) for key, terms in groups.items()
    }
    recovered = t.teacher.summarize(labels, register)
    if (
        count != receipt["readings"]
        or targets(labels).to_pylist() != list(api.rows(db, "targets", "train"))
        or t.restore(digest(t.REPORT))["solutions"] != recovered
        or tiles.hexdigest() != json.loads(FIT.read_bytes())["run"]["tiles"]
    ):
        raise ValueError("Incorrect training labels, optimization or rewards")
    return count, tiles.hexdigest()


def test_checks(db, receipt, blocked, designs, original):
    count = 0
    rebuilt = []
    for i, u in enumerate(panel_checks(db, "test")):
        count += api.verify(i, u, receipt["rows"][i])
        rebuilt.extend(sc.one_site(u, i, designs, blocked, True))
        if (i + 1) % 8 == 0:
            print("recomputed test", i + 1, flush=True)
    if (
        count != receipt["readings"]
        or rebuilt != original
        or rebuilt != list(api.outcomes(api.rows(db, "outcomes", "test")))
    ):
        raise ValueError("Changed actions, scores or hindsight optimum")
    return count


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different sources")
    db = api.evidence(folder, sha256=sha)
    note, raw, study, data, readings, direct = committed()
    for name, part, expected in geometry():
        tab = pa.Table.from_batches(list(db.batches(name, part)))
        if not tab.equals(expected):
            raise ValueError("Changed geometry or exclusions")
    lab = gear_rims.Rims.read(db)
    blocked = api.exclusions(db)
    if blocked != t.excluded():
        raise ValueError("Changed blocked set")
    for part in g.PARTS:
        if list(api.rows(db, "games", part)) != list(api.questions(part)):
            raise ValueError("Incorrect questions")
    training, tiles = teacher_checks(
        db, s.verify_file(s.f.REPORTS["train"], study["training"]), blocked
    )
    recorded, picks, probs = api.decoded(db)
    if recorded != raw or picks != note["picks"]:
        raise ValueError("Different logits")
    designs = {**picks["designs"], **note["controls"]}
    test = test_checks(
        db, s.verify_file(s.f.REPORTS["test"], study["test"]), blocked, designs, data
    )
    if api.grades(db, picks, probs, note["controls"]) != study["metrics"]:
        raise ValueError("Different game metrics")
    queries = list(api.rows(db, "checks", "test"))
    if (
        readings != queries
        or grid.report(queries, designs, blocked, lambda i: api.panel(db, "test", i)) != direct
    ):
        raise ValueError("Changed direct torques")
    words = sorted({row["word"] for row in queries if g.read(row["word"]) not in blocked})
    for word in words:
        drawing = lab.pattern(word)
        rims.verify_sources(lab.original, drawing)
        if drawing.pair_mDa != 115570736:
            raise ValueError("Unexpected moving mass")
    return dict(
        dataset=sha,
        **details(),
        tiles=tiles,
        verified=dict(train=training, test=test),
        designs=len(words),
        logits=picks["logits"],
        comparisons=direct["total"],
        checked=digest(grade.STUDY),
    )
