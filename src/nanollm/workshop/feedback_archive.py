"""Build Load Feedback from Pair Trial training and independent signed test measurements."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import feedback_tables as api
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import feedback_results as grade
from . import pair_archive as parent

m, g, prior = api.m, api.g, api.prior
players, grid, b = grade.players, grade.grid, grade.b
w, inputs, q = parent.w, players.inputs, players.q
a, d = b.a, grid.prior
NAME = "load-feedback"
CARD = Path("cards/load-feedback.md")
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/load-feedback-dataset.json")
PROOF = Path("reports/load-feedback-audit.json")
GAMES = parent.GAMES.append(pa.field("informed", w.TEXT))
DECISIONS = parent.DECISIONS.append(pa.field("view", w.TEXT))


def sources():
    paths = (
        parent.RECEIPT,
        grid.SPEC,
        grid.PLAN,
        grid.TABLES,
        q.TOKENS,
        players.audit.driver.REPORT,
        inputs.REPORT,
        inputs.TOKENS,
        players.PICKS,
    )
    common = parent.sources()
    common["pair-trial-results.json"] = common.pop("results.json")
    return {**common, **{p.name: p for p in paths}, "results.json": grade.OUT}


def details():
    return dict(
        protocol=grid.PIN,
        counts=api.COUNTS,
        package=digest(Path(__file__)),
        choices=digest(players.PICKS),
        training=digest(d.TRAIN),
        scripts=a.modules(
            api,
            api.score,
            m,
            m.api,
            g,
            m.old,
            prior,
            prior.score,
            prior.source,
            prior.source.w,
            grade,
            grid,
            inputs,
            players,
            q,
            players.audit,
            players.audit.driver,
            d,
            parent,
            w,
            b,
            package,
            turn_live,
        ),
        sources={k: digest(v) for k, v in sources().items()},
        raw={v.name: digest(v) for v in (inputs.OBS, grade.DETAIL, b.TRAINING)},
    )


def committed():
    result = b.sweep.verify_file(grade.OUT, digest(grade.OUT))
    note = b.sweep.verify_file(players.PICKS, digest(players.PICKS))
    _, plan, prompts = players.sealed(note["models"], note["tokens"])
    players.validate_runs(note["runs"], plan, prompts)
    m.validated(note["picks"])
    records = grade.stored()
    if (
        result["choices"] != digest(players.PICKS)
        or result["tables"] != digest(grid.TABLES)
        or result["raw"] != digest(grade.DETAIL)
        or any(
            result[k] != note[k]
            for k in ("protocol", "original", "training", "observations", "models")
        )
        or any(note[k] != v for k, v in plan.items())
        or result["protocol"] != grid.PIN
        or len(records) != m.N
    ):
        raise ValueError("Unexpected simulator or player records")
    return result, note, records


def phase_table(table):
    samples = len(table.sites)
    sizes = [4 ** len(scope) * len(m.api.LOADS) for scope in table.sites]
    offsets = pa.array(np.cumsum([0, *sizes], dtype=np.int32))
    ticks = pa.ListArray.from_arrays(offsets, pa.array(table.ticks.ravel(), type=w.INT))
    return pa.table(
        dict(
            site=pa.array([table.site] * samples, type=w.INT),
            phase=pa.array([table.phase] * samples, type=w.INT),
            angle=pa.array(range(samples), type=w.INT),
            teeth=pa.array(list(table.sites), type=pa.list_(w.INT)),
            ticks=ticks,
        )
    )


def scores(folders, note):
    if len(folders) != 2 or folders[0].resolve() == folders[1].resolve():
        raise ValueError("Need both sets of answers")
    result = {}
    for key in m.VIEWS:
        pair = [players.load(path, key) for path in folders]
        if [x[0] for x in pair] != note["runs"][key] or any(
            m.signature(value, key) != note["picks"]["scores"][key] for _, value in pair
        ):
            raise ValueError("Different submitted logits")
        result[key] = pair[0][1]
    return result


def test_groups(root, probes, blocked, picks, records):
    for site in range(m.api.SITES):
        start = site * m.api.BANDS
        obs = probes[start : start + m.api.BANDS]
        panels = [grid.read(root, (site, phase)) for phase in m.api.PHASES]
        if [x.pack() for x in obs] != [x.pack() for x in m.api.observe(panels, obs[0].draft)]:
            raise ValueError("Different extra trial inputs")
        for j, outcome in grade.site(panels, obs, blocked, reverse=False):
            i = start + j
            if api.score.measure(i, obs[j], outcome, picks) != records[i]:
                raise ValueError("Different trial rewards")
            yield i, obs[j], outcome


def tables_for_part(part, groups, blocked):
    games, checks, buf = [], [], []
    for i, probe, outcome in groups:
        if len(games) != i:
            raise ValueError("Wrong request order")
        games.append(api.question(part, i, probe, blocked))
        checks.append(prior.proof(i, *outcome))
        buf.extend(prior.answers(i, probe, blocked, outcome))
        if len(buf) >= prior.W * 48 or i + 1 == api.SIZES[part]:
            yield "trials", part, f"{part}-{i:04d}", pa.Table.from_pylist(buf, schema=parent.TRIALS)
            buf = []
    if len(games) != api.SIZES[part] or buf:
        raise ValueError("Incomplete trial inventory")
    yield "games", part, part, pa.Table.from_pylist(games, schema=GAMES)
    yield "checks", part, part, pa.Table.from_pylist(checks, schema=parent.CHECKS)


def tables(root, training, manifest, folders):
    if manifest != b.sweep.verify_file(parent.RECEIPT, digest(parent.RECEIPT))["sha256"]:
        raise ValueError("Wrong training companion")
    study, note, actual = committed()
    if grid.collect(root, q.PLAN) != b.sweep.verify_file(grid.TABLES, study["tables"]):
        raise ValueError("Different repeated test grids")
    db = prior.evidence(training, sha256=manifest)
    blocked = prior.source.w.exclusions(db)
    if blocked != b.t.excluded():
        raise ValueError("Wrong assembly exclusions")
    train = list(prior.rounds(db, "train", blocked))
    if [x.probe.pack() for x in train] != [p.pack() for p in d.feedback("train")]:
        raise ValueError("Wrong training controls")
    for name, part, items in w.geometry():
        yield name, part, part, items
    yield from tables_for_part("train", ((x.index, x.probe, x.outcomes) for x in train), blocked)
    observations = inputs.observations(study["observations"])
    raw = scores(folders, note)
    picks = m.decode(raw, observations, blocked, prior.library(train, blocked))
    if picks != note["picks"]:
        raise ValueError("Different decisions")
    for i, key in enumerate(m.api.JOBS):
        yield "panels", "test", f"test-{i:03d}", phase_table(grid.read(root, key))
    groups = test_groups(root, observations, blocked, picks, actual)
    yield from tables_for_part("test", groups, blocked)
    buf = []
    for row in api.submissions(picks, raw):
        buf.append(row)
        if len(buf) == 2400:
            yield (
                "decisions",
                "test",
                f"test-{row['id']:04d}",
                pa.Table.from_pylist(buf, schema=DECISIONS),
            )
            buf = []
    if buf:
        raise ValueError("Incomplete scores")


def prepare(dest, root, training, manifest, folders):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, part, tag, items in tables(root, training, manifest, folders):
        package.store(pkg, name, part, tag, items)
        print(name, part, tag, len(items), flush=True)
    if pkg.totals != api.COUNTS:
        raise ValueError("Incomplete Load Feedback inventory")
    pkg.finish(
        CARD, "AtomPile Load Feedback", "games", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        **details(),
        card=digest(CARD),
        companion=manifest,
    )


def verify_panels(db, picks, actual, probes, blocked, records):
    tables = b.sweep.verify_file(grid.TABLES, digest(grid.TABLES))
    if len(tables["rows"]) != len(m.api.JOBS) or tables["plan"] != q.PLAN:
        raise ValueError("Incomplete angular receipt")
    ticks = 0
    for site in range(m.api.SITES):
        panels = []
        for phase in m.api.PHASES:
            table = api.panel(db, site, phase)
            record = tables["rows"][len(panels) + 2 * site]
            if (record["site"], record["phase"]) != (site, phase) or hashlib.sha256(
                table.pack()
            ).hexdigest() != record["sha256"]:
                raise ValueError("Wrong angular responses")
            ticks += table.ticks.size
            panels.append(table)
        start = site * m.api.BANDS
        batch = probes[start : start + m.api.BANDS]
        if [x.pack() for x in batch] != [x.pack() for x in m.api.observe(panels, batch[0].draft)]:
            raise ValueError("Different observations")
        for j, response in grade.site(panels, batch, blocked, reverse=True):
            i = start + j
            if (
                prior.proof(i, *response) != actual[i]
                or api.score.measure(i, batch[j], response, picks) != records[i]
            ):
                raise ValueError("Different measured trials")
    if ticks != tables["readings"]:
        raise ValueError("Different table lengths")
    return ticks


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different data provenance")
    db = api.evidence(folder, sha256=sha)
    result, note, records = committed()
    blocked = prior.source.w.exclusions(db)
    if blocked != b.t.excluded():
        raise ValueError("Different assembly balance constraints")
    train = list(api.rounds(db, "train", blocked))
    fresh = np.stack([r.outcomes[0][api.K :] for r in train])
    original = b.sweep.verify_file(d.TRAIN, note["training"])
    if original["training"] != d.stamp(fresh) or [x.probe.pack() for x in train] != [
        p.pack() for p in d.feedback("train")
    ]:
        raise ValueError("Wrong training table")
    scores, picks, values, actual = api.replay(db)
    probes = inputs.observations(note["observations"])
    if (
        scores != result["results"]
        or actual != records
        or picks != note["picks"]
        or any(m.signature(values[k], k) != picks["scores"][k] for k in m.VIEWS)
        or list(api.rows(db, "games", "test"))
        != [api.question("test", i, p, blocked) for i, p in enumerate(probes)]
    ):
        raise ValueError("Different feedback and outcomes")
    ticks = verify_panels(db, picks, list(api.rows(db, "checks", "test")), probes, blocked, records)
    return dict(
        dataset=sha,
        **details(),
        logits=picks["logits"],
        comparisons=m.N * len(api.score.METHODS),
        verified=api.COUNTS["trials"],
        readings=ticks,
    )
