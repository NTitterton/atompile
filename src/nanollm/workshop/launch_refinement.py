"""Two complete full-grid refinements for the three predetermined alternatives per draft."""

from __future__ import annotations

import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import launch_refinement as assess
from atompile.fetch import digest

from . import launch_players as p

io, game = p.io, p.game
search, s = io.search, assess.s
OUT = Path("reports/launch-refinement.json")
RAW = Path("reports/launch-refinement.json.gz")
SCORES = Path("reports/launch-repair.json")
TRIALS = Path("reports/launch-repair.json.gz")
WIDTH = 16
LIMIT = 2_000_000


def requests(picks):
    note, (panel, _, _), _ = p.locked(picks)
    cases = assess.requested(panel, note)
    first = io.settings()
    cfg, names = search.inputs()
    if (
        cfg["grids"][2:] != [[1, 1], [1, 1]]
        or cfg["intervals_fs"][2:] != [5, 1.25]
        or search.paired.INTERVAL != 0.00125
        or first["fields"] != cfg["fields"]
    ):
        raise ValueError("Need the complete grid for both steps")
    head = dict(
        version="launch-refinement-1",
        rules=io.PIN,
        choices=picks,
        protocol=first["protocol"],
        plan=note["plan"],
        study=search.header(),
        code=digest(Path(__file__)),
        grading=digest(Path(assess.__file__)),
        earlier=digest(Path(assess.grade.__file__)),
        names=assess.unique(cases),
    )
    return cases, head, search.controls(names)


def compute(words, fields, known, workers, reverse):
    # Compute each full inertia from the atom list before starting the worker pool.
    params = {w: search.x.params(w, rebuild=True) for w in words}
    inc = -1 if reverse else 1
    keys = list(range(s.N))[::inc]

    def one(w):
        grid = fields.prepare(w)

        def run(j):
            if j == 0:
                raw = search.sim.drive(grid, params[w], 5, keys)[::inc]
            else:
                raw = search.paired.trace(grid, params[w], reverse)
            outcome = s.tally(raw)
            if w in known and outcome != known[w][2 + j]:
                raise ValueError("Different known launch")
            return outcome.pack()

        values = [run(j) for j in [0, 1][::inc]][::inc]
        return [w, *values]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, words[::inc]))[::inc]


def blocks(names):
    if not assess.EXAMPLE + 1 <= len(names) <= 3 * (assess.EXAMPLE + 1) or names != sorted(
        set(names)
    ):
        raise ValueError("Invalid refinement inventory")
    return {
        f"panel-{i // WIDTH:02d}.json": names[i : i + WIDTH] for i in range(0, len(names), WIDTH)
    }


def load(top, name, head, words):
    path = top / name
    if top.is_symlink() or path.is_symlink():
        raise ValueError("Unexpected panel folder")
    doc = search.load(path, LIMIT)
    assess.read(doc["masks"], words)
    if io.encode(doc) != io.encode(dict(header=head, masks=doc["masks"])):
        raise ValueError("Different recording protocol")
    search.src.write_once(path, io.encode(doc), True)
    return doc["masks"]


def measure(root, fields, picks, phase, workers, reserve):
    if (
        root.is_symlink()
        or fields.is_symlink()
        or phase not in game.PHASES
        or type(workers) is not int
        or not 1 <= workers <= 6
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


def validate_controls(known, rows):
    for w, five, fine in rows:
        pair = [s.Outcome.unpack(v) for v in (five, fine)]
        if w in known and pair != known[w][2:]:
            raise ValueError("Changed controls")


def compare(cases, records, picks, grade):
    if SCORES.is_symlink() or digest(SCORES) != grade:
        raise ValueError("Need locked 20 fs grades")
    scores = search.load(SCORES)
    if scores["details"] != digest(TRIALS) or scores["choices"] != picks:
        raise ValueError("Changed 20 fs tests")
    prior = search.raw(TRIALS, 3_000_000)
    return assess.comparison(cases, records, prior)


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
