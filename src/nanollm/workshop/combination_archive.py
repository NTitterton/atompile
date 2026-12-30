"""Package the interleaved tooth tests with single-edit feedback and both decoders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import combination_tables as api
from atompile import gear_rims, integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import combination_report as grade
from . import pattern_archive as w

b, f, a = grade.b, grade.tables, grade.a
q, c, sc, p, g = api.q, api.c, api.scores, api.p, api.game
NAME = "tooth-combinations"
CARD = Path("cards/tooth-combinations.md")
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/tooth-combinations-dataset.json")
PROOF = Path("reports/tooth-combinations-audit.json")
FIT = {order: Path(f"reports/combination-fit-{order}.json") for order in q.ORDERS}
PLAYS = {order: Path(f"reports/combination-choices-{order}.json") for order in q.ORDERS}
RAW = {order: Path(f"reports/combination-logits-{order}.json.gz") for order in q.ORDERS}
INT, LONG, TEXT = w.INT, w.LONG, w.TEXT
QUESTIONS = pa.schema(
    dict(
        id=INT,
        site=INT,
        band=INT,
        span_mA=INT,
        axial_mA=INT,
        register=INT,
        loads=w.EIGHT,
        draft=TEXT,
        phases=INT,
        costs=pa.list_(pa.list_(LONG, 8), 49),
        physical=TEXT,
        ranked=TEXT,
    )
)
OUTCOMES = pa.schema(
    [
        *w.OUTCOMES,
        pa.field("edits", INT),
        pa.field("overlap", INT),
        pa.field("interaction", pa.list_(LONG, 8)),
    ]
)


def sources():
    paths = (
        a.CFG,
        a.PLAN,
        w.rims.d.PLAN,
        w.rims.p.PICKS,
        b.sweep.f.FIXED,
        b.sweep.f.REPORTS["train"],
        b.t.REPORT,
        b.RULES,
        b.PLAN,
        b.REPORT,
        Path("reports/combination-tokens.json"),
        *FIT.values(),
        f.REPORT,
        b.OBS,
        *PLAYS.values(),
        Path("sources/catalog.json"),
        Path("sources/objects.csv"),
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
    )
    return {v.name: v for v in paths} | {"results.json": grade.REPORT}


def details():
    return dict(
        protocol=b.PIN,
        counts=api.COUNTS,
        package=digest(Path(__file__)),
        choices={k: digest(v) for k, v in PLAYS.items()},
        scripts=a.modules(
            api,
            api.w,
            w,
            w.rims,
            gear_rims,
            b,
            f,
            grade,
            sc,
            api.act,
            q,
            c,
            g,
            c.ring,
            p,
            package,
            turn_live,
        ),
        sources={k: digest(v) for k, v in sources().items()},
        raw={v.name: digest(v) for v in (b.TRAINING, b.PROBES, *RAW.values(), grade.TABLE)},
    )


def questions(part, probes):
    if len(probes) != len(api.REQUESTS[part]):
        raise ValueError("All game observations are required")
    batch = pa.Table.from_pylist(
        [api.question(part, i, probe) for i, probe in enumerate(probes)], schema=QUESTIONS
    )
    for row, probe in zip(batch.to_pylist(), probes, strict=True):
        if api.feedback(row, part).pack() != probe.pack():
            raise ValueError("Wrong game encoding")
    return batch


def phase_table(i, table, part="test"):
    n = api.PHASES[part]
    site, phase = divmod(g.integer(i, n * api.SITES[part]), n)
    loads = len(c.torques("train")) if part == "train" else len(b.signed())
    sizes = [4 ** len(scope) * loads for scope in table.sites]
    if table.ticks.shape != (sum(sizes) // loads, loads):
        raise ValueError("Unexpected load grid")
    offsets = pa.array(np.cumsum([0, *sizes], dtype=np.int32))
    ticks = pa.ListArray.from_arrays(offsets, pa.array(table.ticks.ravel(), type=INT))
    return pa.table(
        dict(
            site=pa.array([site] * 256, type=INT),
            phase=pa.array([phase] * 256, type=INT),
            angle=pa.array(range(256), type=INT),
            teeth=pa.array(list(table.sites), type=pa.list_(INT)),
            ticks=ticks,
        )
    )


def scored(data, probes, blocked):
    items = []
    for row in data:
        for name in sc.ALL:
            word = row["selected"][name]
            values = row["results"][word]
            entry = dict(
                id=row["id"],
                policy=name,
                word=word,
                **values,
                skipped=row["hindsight"]["skipped"] if name == sc.HINDSIGHT else None,
            )
            entry["unclipped"] = [None if k is None else str(k) for k in values["unclipped"]]
            items.append(entry)
    tab = pa.Table.from_pylist(items, schema=OUTCOMES)
    if list(api.outcomes(tab.to_pylist(), probes, blocked)) != data:
        raise ValueError("Changed losses or interactions")
    return tab


def committed():
    from . import combination_players as players

    study = grade.check(digest(grade.REPORT))
    if (
        study["protocol"] != b.PIN
        or study["plan"] != digest(b.PLAN)
        or players.PICKS != PLAYS
        or players.LOGITS != RAW
        or players.f.OUTPUT != FIT
    ):
        raise ValueError("Unexpected submission history")
    probes = {
        part: b.observations(part, study[key])
        for part, key in [("train", "training"), ("test", "observations")]
    }
    plays = {o: players.locked(o, study["submitted"][o], study["observations"]) for o in q.ORDERS}
    return study, probes, plays, grade.load_rows(grade.TABLE)


def tables(root, training):
    study, probes, plays, outputs = committed()
    f.validate(root, study["plan"], study["tables"])
    train = b.sweep.validate(training, "train", b.settings()["lineage"]["training"])
    blocked = b.t.excluded()
    for name, part, content in w.geometry():
        yield name, part, part, content
    for part in g.PARTS:
        yield "games", part, part, questions(part, probes[part])
    yield "targets", "train", "train", w.targets(b.teacher()["targets"])
    for site in range(api.SITES["train"]):
        panel = b.t.panel(training, site)
        api.w.verify(site, panel, train["rows"][site])
        yield "panels", "train", f"train-{site:03d}", phase_table(site, panel, "train")
    for i in range(f.N):
        yield "panels", "test", f"test-{i:03d}", phase_table(i, f.read(root, i))
    for order, (note, raw) in plays.items():
        yield "decisions", order, order, w.actions(note["picks"], raw)
    yield "outcomes", "test", "test", scored(outputs, probes["test"], blocked)


def prepare(dest, root, training):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, part, tag, content in tables(root, training):
        package.store(pkg, name, part, tag, content)
        if name != "panels" or tag.endswith(("000", "015", "031", "047", "063")):
            print(name, part, tag, len(content), flush=True)
    if pkg.totals != api.COUNTS:
        raise ValueError("Changed game inventory")
    pkg.finish(
        CARD, "AtomPile Tooth Combinations", "games", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        **details(),
        card=digest(CARD),
    )


def train_check(db, probes, blocked):
    prior = b.settings()["lineage"]
    note = b.sweep.verify_file(b.sweep.f.REPORTS["train"], prior["training"])
    teach = b.teacher()
    if w.targets(teach["targets"]).to_pylist() != list(api.rows(db, "targets", "train")):
        raise ValueError("Different supervised targets")
    count = 0
    train = []
    for i in range(api.SITES["train"]):
        match = api.Match.read(db, "train", i)
        match.verify()
        panel = match.readings[0]
        count += api.w.verify(i, panel, note["rows"][i])
        train.append(match.terms)
        for j, probe in enumerate(match.prompts):
            k = i * api.bands("train") + j
            req = api.request("train", k)
            if (
                probe.pack() != probes[k].pack()
                or probe.draft != teach["register"][str(req.register)]["word"]
            ):
                raise ValueError("Changed draft or feedback")
            entry = teach["targets"][k]
            result = match.evaluate(j, entry["word"])
            if (
                result["illegal"]
                or sum(result["cost"]) != entry["cost"]
                or sum(result["missed"]) != entry["missed"]
                or sum(result["clipped"]) != entry["clipped"]
            ):
                raise ValueError("Mismatch in target or exclusions")
        if (i + 1) % 16 == 0:
            print("verified train", i + 1, flush=True)
    if count != note["readings"] or blocked != b.t.excluded():
        raise ValueError("Different training count or exclusions")
    return train, count


def test_check(db, study, probes, blocked, training, submissions, outputs):
    reference = b.teacher()
    plan = b.sweep.verify_file(b.PLAN, study["plan"])
    grids = b.sweep.verify_file(f.REPORT, study["tables"])
    n = 0
    rebuilt = []
    for i in range(api.SITES["test"]):
        match = api.Match.read(db, "test", i)
        match.verify()
        for j, table in enumerate(match.readings):
            n += api.verify(i, j, table, grids["rows"][2 * i + j])
        for j, probe in enumerate(match.prompts):
            k = i * q.BANDS + j
            ref = plan["tests"][k]
            if (
                probe.pack() != probes[k].pack()
                or ref["draft"] != probe.draft
                or ref["neighbor"] != b.nearest(q.TEST[k])
            ):
                raise ValueError("Different probe, draft or training neighbor")
            fixed = q.menu(probe, *b.neighbor(training, reference, ref["neighbor"]), blocked, True)
            if any(fixed[key] != submissions[key][k] for key in q.ARMS):
                raise ValueError("Changed control")
        sl = slice(i * q.BANDS, (i + 1) * q.BANDS)
        words = {k: v[sl] for k, v in submissions.items()}
        rebuilt.extend(sc.at_site(i, match.readings[::-1], words, match.prompts, blocked, True))
        if (i + 1) % 4 == 0:
            print("verified test", i + 1, flush=True)
    if rebuilt != outputs:
        raise ValueError("Changed physical outcome or exact optimum")
    return n


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Changed study sources")
    db = api.evidence(folder, sha256=sha)
    study, probes, plays, outputs = committed()
    for name, part, expected in w.geometry():
        if not pa.Table.from_batches(list(db.batches(name, part))).equals(expected):
            raise ValueError("Different geometry")
    blocked = api.w.exclusions(db)
    for part in g.PARTS:
        if [t.pack() for t in api.questions(db, part)] != [t.pack() for t in probes[part]]:
            raise ValueError("Incorrect single-edit costs")
    training, n = train_check(db, probes["train"], blocked)
    saved = api.decoded(db, probes["test"])
    for order, (note, raw) in plays.items():
        if saved[order][0]["picks"] != note["picks"] or saved[order][1] != raw:
            raise ValueError("Different raw readouts")
    observed = b.sweep.verify_file(b.OBS, study["observations"])
    submissions, indices, probs = api.act.entries(probes["test"], observed["controls"], saved)
    nt = test_check(db, study, probes["test"], blocked, training, submissions, outputs)
    records = api.outcomes(api.rows(db, "outcomes", "test"), probes["test"], blocked)
    if (
        list(records) != outputs
        or sc.grade(outputs, submissions, indices, probs) != study["metrics"]
    ):
        raise ValueError("Different interactions or scores")
    return dict(
        dataset=sha,
        **details(),
        logits=sum(
            len(value) for _, raw in saved.values() for values in raw.values() for value in values
        ),
        comparisons=len(outputs) * len(sc.ALL),
        verified=dict(
            training=n,
            test=nt,
            probes=sum(len(v) * 49 for v in probes.values()),
            optimal=len(outputs),
        ),
    )
