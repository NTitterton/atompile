"""Recheck the repeating rim, one model choice and 24 double edits at both step limits."""

from __future__ import annotations

import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import brake_transfer as t
from atompile.fetch import digest

from . import brake_fields as f

d, search, score = t.d, f.search, f.score
PHASES = ("measure", "repeat")


def select(votes, rims, verify, reserve):
    path = t.SELECT
    if path.is_symlink() or path.exists() != verify:
        raise ValueError("Use new outputs or verify a committed selection")
    layout = t.selection(votes, rims)
    if not verify:
        search.m.f.budget(path.parent, reserve, d.LIMIT)
    search.src.write_once(path, d.encode(layout), verify)
    print(path, digest(path), layout["learned"], layout["rank"], layout["better_count"], flush=True)


def control(word, rows):
    if word == d.REFERENCE:
        plan = d.read(d.PLAN, digest(d.PLAN))
        doc = d.read(d.CONTROL, plan["calibration"])
        data = d.read(d.archive(d.CONTROL), doc["archive"], packed=True)
        expected = {step: score.receiver(f.unpack(data[word][step])).pack() for step in t.PANELS}
        if rows != expected:
            raise ValueError("Different repeating control at fine resolution")


def evaluate(word, table, params, reverse):
    grid = table.prepare(word)
    out = {}
    for step in t.PANELS[::-1] if reverse else t.PANELS:
        raw = f.evaluate(word, grid, params, step, reverse)
        out[step] = score.receiver(raw).pack()
    control(word, out)
    return out


def path(root, phase, w):
    d.s.number(w)
    if phase not in PHASES or root.is_symlink() or (root / phase).is_symlink():
        raise ValueError("Invalid trial folder")
    file = root / phase / (w + ".json")
    if file.is_symlink():
        raise ValueError("Unexpected trial link")
    return file


def header(pin):
    d.settings()
    return dict(
        selection=pin,
        fields=f.source(),
        implementation=digest(Path(__file__)),
        source=digest(Path(t.__file__)),
        code=digest(Path("scripts/workshop/brake_transfer.py")),
    )


def read(root, phase, w, study):
    file = path(root, phase, w)
    if not file.is_file() or file.stat().st_size > 50_000:
        raise ValueError("Missing launch block")
    doc = d.read(file, digest(file), 50_000)
    data = doc["rows"]
    if doc != dict(word=w, study=study, phase=phase, rows=data, stamp=d.stamp(data)) or set(
        data
    ) != set(t.PANELS):
        raise ValueError("Different gear, code or resolution")
    for row in data.values():
        score.Result.unpack(row)
    control(w, data)
    return data


def inventory(root, phase, words):
    expected = {path(root, phase, w).name for w in words}
    if {item.name for item in (root / phase).iterdir()} != expected:
        raise ValueError("Extra or missing fine measurements")


def run(phase, pin, root, fields, workers, reserve):
    study = header(pin)
    layout = t.locked(pin)
    if (
        phase not in PHASES
        or type(workers) is not int
        or not 1 <= workers <= 10
        or root.resolve() == fields.resolve()
        or root.is_symlink()
        or (root / phase).is_symlink()
    ):
        raise ValueError("Invalid resolution replay request")
    reverse = phase == "repeat"
    words = layout["measure"][::-1] if reverse else layout["measure"]
    if reverse:
        inventory(root, "measure", words)
    (root / phase).mkdir(mode=0o700, parents=True, exist_ok=True)
    search.m.f.budget(root, reserve, 4 * d.LIMIT)
    table = search.x.reduce_fields(f.fields(fields), 1, 1)
    params = {w: search.x.params(w, rebuild=True) for w in words}

    def probe(w):
        previous = read(root, "measure", w, study) if reverse else None
        target = path(root, phase, w)
        if not target.exists():
            rows = evaluate(w, table, params[w], reverse)
            if reverse and rows != previous:
                raise ValueError("Different traces after reversing the launches")
            doc = dict(word=w, study=study, phase=phase, rows=rows, stamp=d.stamp(rows))
            search.src.write_once(target, d.encode(doc), False)
        saved = read(root, phase, w, study)
        if reverse and saved != previous:
            raise ValueError("Different checkpoints")
        return w

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, w in enumerate(pool.map(probe, words), 1):
            print(phase, i, "of", len(words), "refined", w, flush=True)
    inventory(root, phase, words)


def archive(phase, pin, root, reserve):
    fresh = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        v.is_symlink() or v.exists() == fresh for v in (t.OUT, t.TAPE)
    ):
        raise ValueError("Record fresh estimates or verify the saved files")
    study = header(pin)
    layout = t.locked(pin, deep=True)
    words = layout["measure"]
    if phase == "check":
        data = d.read(t.TAPE, d.read(t.OUT, digest(t.OUT))["archive"], packed=True)
    else:
        if root.is_symlink() or {k.name for k in root.iterdir()} != set(PHASES):
            raise ValueError("Need two traversals")
        for mode in PHASES:
            inventory(root, mode, words)
        data = {w: read(root, "measure", w, study) for w in words}
        if data != {w: read(root, "repeat", w, study) for w in reversed(words)}:
            raise ValueError("Unmatched fine steps")
    control(d.REFERENCE, data[d.REFERENCE])
    rows = {w: {k: score.Result.unpack(a) for k, a in entry.items()} for w, entry in data.items()}
    report = t.refinement(layout, rows)
    raw = d.encode(data)
    if len(raw) > d.LIMIT:
        raise ValueError("Unexpected fine screen size")
    if fresh:
        search.m.f.budget(t.TAPE.parent, reserve, 2 * d.LIMIT)
        search.src.write_once(t.TAPE, gzip.compress(raw, mtime=0), False)
    pin_tape = digest(t.TAPE)
    if d.read(t.TAPE, pin_tape, packed=True) != data:
        raise ValueError("Changed resolution record")
    note = dict(**study, **report, archive=pin_tape, repeats=report["launches"])
    search.src.write_once(t.OUT, d.encode(note), not fresh)
    t.read_fine(digest(t.OUT))
    print(t.OUT, digest(t.OUT), note["launches"], note["nominations"], flush=True)
    return note
