"""Refine the same four submissions per fresh draft, including equal choices only once."""

from __future__ import annotations

import gzip
from pathlib import Path

from atompile import neighbor_steps as assess
from atompile.fetch import digest

from . import launch_refinement as previous

io, game, search, s = previous.io, previous.game, previous.search, previous.s
score = assess.assessment
OUT = Path("reports/neighbor-steps.json")
RAW = OUT.with_name(OUT.name + ".gz")
LIMIT = 2_000_000
WIDTH = 16
compute = previous.compute
load = previous.load
validate_controls = previous.validate_controls


def requests(picks):
    plan, _, note, _, _ = score.submission(picks)
    cases = assess.requested(plan["drafts"], note)
    first = io.settings()
    cfg, names = search.inputs()
    if (
        cfg["grids"][2:] != [[1, 1], [1, 1]]
        or cfg["intervals_fs"][2:] != [5, 1.25]
        or search.paired.INTERVAL != 0.00125
        or first["fields"] != cfg["fields"]
    ):
        raise ValueError("Changed refinement controls")
    head = dict(
        version="neighbor-steps-1",
        rules=score.panel.PIN,
        choices=picks,
        plan=note["plan"],
        study=search.header(),
        code=digest(Path(__file__)),
        grading=digest(Path(assess.__file__)),
        earlier=digest(Path(score.__file__)),
        names=assess.unique(cases),
    )
    return cases, head, search.controls(names)


def blocks(names):
    if not score.N * 2 <= len(names) <= score.N * 4 or names != sorted(set(names)):
        raise ValueError("Invalid refinement roster")
    return {
        f"panel-{i // WIDTH:03d}.json": names[i : i + WIDTH] for i in range(0, len(names), WIDTH)
    }


def measure(root, fields, picks, phase, workers, reserve):
    if (
        root.is_symlink()
        or fields.is_symlink()
        or phase not in game.PHASES
        or type(workers) is not int
        or not 1 <= workers <= 10
        or root.resolve() == fields.resolve()
        or root.resolve() in fields.resolve().parents
        or fields.resolve() in root.resolve().parents
    ):
        raise ValueError("Unexpected refinement configuration")
    _, head, known = requests(picks)
    folders = blocks(head["names"])
    reverse = phase == "repeat"
    top = root / phase
    if top.is_symlink():
        raise ValueError("Unexpected output path")
    top.mkdir(mode=0o700, parents=True, exist_ok=True)
    if reverse and any(not (root / "measure" / k).is_file() for k in folders):
        raise ValueError("Missing first pass")
    search.m.f.budget(root, reserve, 10 * LIMIT)
    search.sim.native()
    search.x.reference()
    full = search.x.reduce_fields(search.src.load(head["study"]["fields"], fields), 1, 1)
    for i, name in enumerate(reversed(folders) if reverse else folders, 1):
        words = folders[name]
        if not (top / name).exists():
            rows = compute(words, full, known, workers, reverse)
            assess.read(rows, words)
            if reverse and rows != load(root / "measure", name, head, words):
                raise ValueError("Changed replay")
            search.src.write_once(top / name, io.encode(dict(header=head, masks=rows)), False)
        saved = load(top, name, head, words)
        if reverse and saved != load(root / "measure", name, head, words):
            raise ValueError("Inconsistent fine launches")
        print(phase, i, "of", len(folders), name, len(words), flush=True)


def collect(root, head):
    spec = blocks(head["names"])

    def contents(folder):
        if folder.is_symlink():
            raise ValueError("Unexpected directory link")
        return {p.name for p in folder.iterdir()}

    if contents(root) != set(game.PHASES) or any(
        contents(root / v) != set(spec) for v in game.PHASES
    ):
        raise ValueError("Different sets of measured panels")
    data = []
    for name, words in spec.items():
        first, second = [load(root / part, name, head, words) for part in game.PHASES]
        if first != second:
            raise ValueError("Recomputed estimates differ")
        data.extend(first)
    return data


def compare(cases, records, picks, grade):
    if score.OUT.is_symlink() or digest(score.OUT) != grade:
        raise ValueError("Need the sealed 20 fs comparison")
    earlier = search.load(score.OUT)
    if earlier["picks"] != picks or earlier["rules"] != score.panel.PIN:
        raise ValueError("Different proposal file or grading run")
    prior = score.archive(score.DETAIL, earlier["archive"], score.DETAIL_LIMIT)
    if game.stamp(prior) != earlier["payload"]:
        raise ValueError("Different outcomes")
    return assess.comparison(cases, records, prior["observed"])


def archive(phase, picks, grade, root, reserve):
    if phase not in ("record", "verify", "check"):
        raise ValueError("Unknown record action")
    recording = phase == "record"
    if any(path.is_symlink() or path.exists() == recording for path in (RAW, OUT)):
        raise ValueError("Use fresh paths to record")
    cases, header, known = requests(picks)
    rows = search.raw(RAW, LIMIT) if phase == "check" else collect(root, header)
    validate_controls(known, rows)
    stats = assess.summary(cases, rows)
    changes = compare(cases, rows, picks, grade)
    if recording:
        data = io.encode(rows)
        if len(data) > LIMIT:
            raise ValueError("Oversized paired release")
        search.m.f.budget(RAW.parent, reserve, LIMIT * 2)
        search.src.write_once(RAW, gzip.compress(data, mtime=0), False)
    if rows != search.raw(RAW, LIMIT):
        raise ValueError("Different saved launches")
    attempts = stats["drawings"] * s.N * 2
    result = dict(
        **header,
        grade=grade,
        rows=digest(RAW),
        measurements=attempts,
        repeats=attempts,
        study_changes=changes,
        **stats,
    )
    search.src.write_once(OUT, io.encode(result), not recording)
    print(OUT, digest(OUT), stats["drawings"], stats["results"]["both"]["paired"], flush=True)
    return result
