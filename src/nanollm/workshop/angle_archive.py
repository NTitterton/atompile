"""Publish arbitrary-angle test tables together with the two fixed endpoint checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile import rim_angles as api
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import angle_transfer as result
from . import fixed_archive as original
from . import rim_cross_scores as crossed

x = crossed.x
m, c, a = result.m, api.c, result.a
NAME = "rim-angles"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/rim-angles.md")
RECEIPT = Path("reports/rim-angles-dataset.json")
PROOF = Path("reports/rim-angles-audit.json")
PLAN = "b9864bd97c5df31415e3d979ffd52209be87fcb190129889d1c1379a0af5a338"
INT, LONG, TEXT = pa.int32(), pa.int64(), pa.string()
CHOICES = pa.schema(
    dict(
        id=INT,
        method=TEXT,
        word=TEXT,
        scores=pa.list_(pa.list_(LONG)),
        period=INT,
        grid=TEXT,
        skipped=LONG,
        objective=LONG,
    )
)


def sources():
    return {
        p.name: p
        for p in (
            m.PLAN,
            m.TABLES,
            m.s.f.REPORTS["test"],
            result.REPORT,
            result.old.STUDY,
            crossed.TRAIN,
            crossed.FRESH,
            crossed.RESULT,
            x.m.PLAN,
            original.prior.RECEIPT,
            original.RECEIPT,
            Path("sources/catalog.json"),
            Path("sources/objects.csv"),
            Path("third_party/Diamond_Machine_Parts.LICENSE"),
        )
    } | {"angle-rules.json": m.SPEC, "fixed-rules.json": x.m.study.RULES}


def details():
    return dict(
        parent=x.m.study.ARCHIVE,
        fixed=x.ARCHIVE,
        package=digest(Path(__file__)),
        scripts=a.modules(
            api,
            api.study,
            api.fixed,
            api.g,
            c,
            api.archive,
            m,
            result,
            x,
            crossed,
            original.prior,
            package,
        ),
        sources={k: digest(v) for k, v in sources().items()},
        raw={p.name: digest(p) for p in (result.OUTCOMES, crossed.DATA)},
    )


def context():
    plan = m.s.verify_file(m.PLAN, PLAN)
    measurements = m.s.verify_file(m.TABLES, digest(m.TABLES))
    if (
        measurements["plan"] != PLAN
        or measurements["source"] != plan["grid"]
        or json.loads(original.prior.RECEIPT.read_bytes())["sha256"] != original.study.ARCHIVE
        or json.loads(original.RECEIPT.read_bytes())["sha256"] != x.ARCHIVE
        or x.WORDS != api.WORDS
        or tuple(plan["loads"]) != c.torques("test")
        or [tuple(q) for q in plan["locations"]] != [api.g.placement("test", i) for i in range(32)]
        or [(v["phase"], v["site"]) for v in measurements["rows"]] != list(m.JOBS)
    ):
        raise ValueError("Different input series")
    old = m.s.verify_file(m.s.f.REPORTS["test"], plan["grid"])
    result.check(PLAN, digest(m.TABLES))
    other = crossed.check()
    table = {(4, r["site"]): r for r in old["rows"]}
    table.update({(r["phase"], r["site"]): r for r in measurements["rows"]})
    entries = [
        api.index("settings", site * 8 + phase, table[phase, site]["sha256"])
        for site in range(32)
        for phase in range(8)
    ]
    ends = [api.index("mounts", i, v["sha256"]) for i, v in enumerate(crossed.saved())]
    return entries, ends, measurements, other


def descriptors(records):
    yield from original.prior.geometry()
    yield "questions", "test", pa.Table.from_pylist(list(api.archive.questions("test")))
    yield (
        "choices",
        "test",
        pa.Table.from_pylist(
            [api.choice(row, method) for row in records for method in api.METHODS], schema=CHOICES
        ),
    )


def to_panel(job, sample):
    if sample.part != "test":
        raise ValueError("Expected a test installation")
    tab = original.prior.panel_table(job["site"], sample)
    turns = pa.array(range(job["phase"], 2048, 8), type=INT)
    out = tab.set_column(1, "turn128", turns)
    if api.unpack(out, job).pack() != sample.pack():
        raise ValueError("Lossy local torque record")
    return out


def to_pair(job, ticks):
    if ticks.dtype != np.dtype("<i4") or ticks.shape != x.SHAPE:
        raise ValueError("Invalid crossed measurements")
    out = pa.table(
        dict(
            site=pa.array([job["site"]] * 2048, type=INT),
            word=pa.array([w for w in api.WORDS for _ in range(1024)], type=TEXT),
            turn64=pa.array(list(range(1024)) * 2, type=INT),
            ticks=pa.ListArray.from_arrays(
                pa.array(range(0, ticks.size + 1, 74), type=INT), pa.array(ticks.ravel(), type=INT)
            ),
        )
    )
    if not np.array_equal(api.unpack_pair(out, job), ticks):
        raise ValueError("Lossy paired readings")
    return out


def prepare(dest, root, prior, cross):
    settings, mounts, _, _ = context()
    db = api.archive.evidence(prior, sha256=x.m.study.ARCHIVE)
    if root.is_symlink() or cross.is_symlink():
        raise ValueError("Expected real storage directories")
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for key, split, tab in descriptors(result.read_outcomes()):
        package.store(pkg, key, split, split, tab)
    package.store(pkg, "settings", "test", "test", pa.Table.from_pylist(settings))
    package.store(pkg, "mounts", "fixed", "fixed", pa.Table.from_pylist(mounts))
    for job in settings:
        site, phase = job["site"], job["phase"]
        if phase == 4:
            sample = api.archive.panel(db, "test", site)
        else:
            key = (phase, site)
            path, _ = m.files(root, key)
            marker, receipt = m.receipt(root, key, PLAN)
            a.scan.write_once(marker, a.WRITE(receipt), True)
            sample = m.s.load_raw("test", path)
        package.store(pkg, "panels", "test", f"{site:02d}-{phase}", to_panel(job, sample))
    for start in range(0, 128, 8):
        block = [
            to_pair(mounts[i], x.read(cross, i, repeated=True)[0]) for i in range(start, start + 8)
        ]
        package.store(pkg, "pairs", "fixed", f"{start:03d}", pa.concat_tables(block))
    if pkg.totals != api.COUNTS:
        raise ValueError("Wrong count of settings or drawings")
    pkg.finish(
        CARD, "AtomPile Rim Angles", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=api.COUNTS,
        card=digest(CARD),
        **details(),
    )


def verify_readouts(samples, group, blocked):
    """Recover every unique submitted answer directly from the local contact assignments."""
    observed = {}
    count = 0
    for band, submission in enumerate(group):
        if submission["id"] % 15 != band:
            raise ValueError("Out-of-order torque band")
        for word, reported in submission["scores"].items():
            if word not in observed:
                observed[word] = [result.column(panel, word, blocked) for panel in samples]
            actual = [result.reduce_band(v, band) for v in observed[word]]
            if actual != reported:
                raise ValueError("Changed phase scores")
            count += 1
    return count


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different source material")
    db = api.evidence(folder, sha256=sha)
    settings, mounts, receipts, summary = context()
    scores = result.read_outcomes()
    if (
        settings != api.manifest(db, "settings")
        or mounts != api.manifest(db, "mounts")
        or len(scores) != 480
    ):
        raise ValueError("Wrong torque or angle inventory")
    blocked = api.archive.exclusions(db)
    for name, split, expected in descriptors(scores):
        tab = pa.Table.from_batches(list(db.batches(name, split, batch_size=1024)))
        if not tab.equals(expected):
            raise ValueError("Different arrangements, submissions or question order")
    count = checked = 0
    for site in range(32):
        phases = [api.panel(db, site, k, settings=settings) for k in api.PHASES]
        count += sum(row.ticks.size for row in phases)
        checked += verify_readouts(phases, scores[site * 15 : (site + 1) * 15], blocked)
    if count != receipts["readings"] + receipts["original_readings"]:
        raise ValueError("Wrong local contact count")
    recovered = []
    for i, entry in enumerate(crossed.saved()):
        grid = api.pair(db, i, mounts=mounts)
        proof = x.receipt(i, grid.tobytes(), entry["check"])
        row = crossed.reduce_site(grid, proof)
        if row != entry:
            raise ValueError("Different endpoint phase costs")
        recovered.append(row)
    if crossed.grade(recovered) != summary:
        raise ValueError("Different endpoint effects")
    return dict(
        dataset=sha,
        **details(),
        counts=api.COUNTS,
        verified_choices=checked,
        test_ticks=count,
        paired_ticks=summary["contacts"],
        readings=count + summary["contacts"],
    )
