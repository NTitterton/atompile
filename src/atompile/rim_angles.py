"""Study angular resolution with the signed torque grids in Rim Angles.

A test site supports arbitrary choices at all sixteen teeth. Each crossed
mounting instead measures two complete drawings. The two series use different
angle steps, load inventories and installation numbers.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from . import angle_transfer as study
from . import fixed_tables as fixed
from . import guide, tables
from .snapshot import Snapshot

archive = fixed.archive
c, g = fixed.c, fixed.g
ROOT = tables.DEFAULT / "rim-angles"
WORDS = (fixed.word(0), fixed.word(31))
PHASES = study.PHASES
COUNTS = {k: archive.COUNTS[k] for k in ("rotors", "edits", "layouts", "excluded")}
METHODS = tuple(sorted(study.original.ROSTER)) + tuple(
    study.source(grid, kind) for grid in ("double", "quadruple", "all") for kind in study.KINDS
)
COUNTS.update(
    questions=dict(test=480),
    choices=dict(test=480 * len(METHODS)),
    settings=dict(test=32 * 8),
    panels=dict(test=32 * 8 * 256),
    mounts=dict(fixed=128),
    pairs=dict(fixed=128 * 2 * 1024),
)
PARTS = ("train", "test")
LOADS = fixed.LOADS["train"] + fixed.LOADS["test"]


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("rim-angles", {}).get("manifest")
    if type(sha256) is not str or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Need a trusted Rim Angles manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Unexpected angle inventory")
    return db


def load(db, config, split, begin, n):
    import pyarrow as pa

    batches = db.batches(config, split, offset=begin, take=n, batch_size=n)
    tab = pa.Table.from_batches(list(batches)).combine_chunks()
    if len(tab) != n or any(col.null_count for col in tab.columns):
        raise ValueError("Missing angular data")
    return tab


def index(config, index, sha):
    if type(sha) is not str or not re.fullmatch("[a-f0-9]{64}", sha):
        raise ValueError("Invalid measurement digest")
    if config == "settings":
        site, phase = divmod(g.integer(index, 256), 8)
        span, axial, register, _ = g.placement("test", site)
        info = dict(site=site, phase=phase, loads=list(c.torques("test")), start=index * 256)
    elif config == "mounts":
        group, site = divmod(g.integer(index, 128), 64)
        span, axial, register = fixed.installation(PARTS[group], site)
        info = dict(
            site=index, grid=PARTS[group], offset_site=site, loads=list(LOADS), start=index * 2048
        )
    else:
        raise ValueError("Invalid series")
    return dict(**info, span_mA=span, axial_mA=axial, register=register, sha256=sha)


def manifest(db, config):
    if config not in ("settings", "mounts"):
        raise ValueError("Invalid installation index")
    split, n = next(iter(COUNTS[config].items()))
    rows = list(archive.rows(db, config, split))
    if len(rows) != n or any(v != index(config, j, v["sha256"]) for j, v in enumerate(rows)):
        raise ValueError("Changed measurement order or location")
    return rows


def ticks(column, sizes):
    import pyarrow as pa

    if (
        column.null_count
        or not pa.types.is_list(column.type)
        or column.type.value_type != pa.int32()
        or not np.array_equal(np.diff(column.offsets.to_numpy()), sizes)
    ):
        raise ValueError("Wrong signed tick type or width")
    flat = column.flatten()
    if flat.null_count:
        raise ValueError("Missing reading")
    return flat.to_numpy().astype("<i4", copy=False)


def unpack(table, job):
    site, phase = job["site"], job["phase"]
    if (
        job != index("settings", g.integer(site, 32) * 8 + g.integer(phase, 8), job["sha256"])
        or table.column_names != ["site", "turn128", "teeth", "ticks"]
        or len(table) != 256
    ):
        raise ValueError("Invalid angular panel")
    ids, turns, teeth, raw = [col.chunk(0) for col in table.combine_chunks().columns]
    if ids.to_pylist() != [site] * 256 or turns.to_pylist() != list(range(phase, 2048, 8)):
        raise ValueError("Different installation or angular phase")
    if teeth.null_count or teeth.flatten().null_count:
        raise ValueError("Missing contact scope")
    scopes = tuple(tuple(s) for s in teeth.to_pylist())
    c.header(scopes)
    sizes = [4 ** len(row) * 36 for row in scopes]
    panel = c.Panel("test", scopes, ticks(raw, sizes).reshape(-1, 36))
    if hashlib.sha256(panel.pack()).hexdigest() != job["sha256"]:
        raise ValueError("Signed readings do not match test panel")
    return panel


def panel(db, site, phase, *, settings=None):
    """Load 256 angles of one mounting. Angle j advances (8*j+phase)/128 tooth pitches."""
    k = g.integer(site, 32) * 8 + g.integer(phase, 8)
    job = (manifest(db, "settings") if settings is None else settings)[k]
    if (job["site"], job["phase"]) != (site, phase):
        raise ValueError("Wrong phase or installation")
    return unpack(load(db, "panels", "test", k * 256, 256), job)


def unpack_pair(table, job):
    site = job["site"]
    if (
        job != index("mounts", site, job["sha256"])
        or table.column_names != ["site", "word", "turn64", "ticks"]
        or len(table) != 2048
    ):
        raise ValueError("Invalid endpoint pair")
    ids, words, turns, raw = [col.chunk(0) for col in table.combine_chunks().columns]
    if (
        ids.to_pylist() != [site] * 2048
        or words.to_pylist() != [w for w in WORDS for _ in range(1024)]
        or turns.to_pylist() != list(range(1024)) * 2
    ):
        raise ValueError("Wrong installation, endpoint or angle")
    array = ticks(raw, [74] * 2048).reshape(2, 1024, 74)
    c.valid(array)
    if hashlib.sha256(array.tobytes()).hexdigest() != job["sha256"]:
        raise ValueError("Different crossed measurements")
    array.flags.writeable = False
    return array


def pair(db, site, *, mounts=None):
    """Both endpoint gears at one mounting. Return [word, turn64, signed load]."""
    g.integer(site, 128)
    job = (manifest(db, "mounts") if mounts is None else mounts)[site]
    if job["site"] != site:
        raise ValueError("Wrong mounting")
    return unpack_pair(load(db, "pairs", "fixed", 2048 * site, 2048), job)


def read(db, site, phases=PHASES):
    """Load only the specified test phases, keyed by their physical indices."""
    g.integer(site, 32)
    keys = tuple(phases)
    if (
        not keys
        or len(set(keys)) != len(keys)
        or any(type(k) is not int or k not in PHASES for k in keys)
    ):
        raise ValueError("Use at least one distinct phase in 0..7")
    settings = manifest(db, "settings")
    return {p: panel(db, site, p, settings=settings) for p in keys}


def phase_loss(sample, word, band, blocked):
    illegal = g.read(word) in blocked
    if sample.part != "test":
        raise ValueError("Only test panels have these angular positions")
    v = c.per_load(c.band(sample.at(word).T, band).T, illegal)
    return [*v["cost"], sum(v["missed"]), sum(v["clipped"])]


def score(samples, word, band, blocked):
    """Combine the angle samples separately at each load. Return squared (pN nm) errors."""
    if not samples or any(type(k) is not int or k not in PHASES for k in samples):
        raise ValueError("Use angular phases 0..7")
    rows = [phase_loss(v, word, band, blocked) for v in samples.values()]
    totals = [sum(column) for column in zip(*rows, strict=True)]
    den = len(rows) * c.DENOM
    return dict(
        word=word,
        loads=list(c.band(c.torques("test"), band)),
        angles=len(rows) * 256,
        by_load=[n / den for n in totals[:8]],
        worst=max(totals[:8]) / den,
        mean=sum(totals[:8]) / (8 * den),
        missed=totals[8],
        clipped=totals[9],
        unbalanced=g.read(word) in blocked,
    )


def design(samples, band, blocked, period=16):
    """Find the lowest mean error on the chosen angles, at a specified maximum period."""
    if (
        not samples
        or any(type(k) is not int or k not in PHASES for k in samples)
        or any(v.part != "test" for v in samples.values())
        or type(period) is not int
        or period not in (1, 4, 16)
    ):
        raise ValueError("Expected test panels and period 1, 4 or 16")
    terms = c.merged(c.summed(p.sums(), band) for p in samples.values())
    return c.optimum(terms, blocked, period=period)


def choice(row, method):
    """Flat release row for one submission. Each list of ten integers describes one phase."""
    word = study.choices(row)[method]
    record = dict(id=row["id"], method=method, word=word, scores=row["scores"][word])
    for grid in study.GRIDS:
        for kind in study.KINDS:
            if study.source(grid, kind) == method:
                opt = row["optima"][grid][kind]
                record.update(
                    period=study.PERIOD[kind],
                    grid=grid,
                    skipped=opt["skipped"],
                    objective=opt["cost"],
                )
                return record
    return dict(**record, period=0, grid="frozen", skipped=0, objective=0)


def choices(db, question):
    i = g.integer(question, 480)
    n = len(METHODS)
    rows = load(db, "choices", "test", i * n, n).to_pylist()
    if any(r["id"] != i or r["method"] != k for k, r in zip(METHODS, rows, strict=True)):
        raise ValueError("Different submission or question order")
    return {row["method"]: row for row in rows}
