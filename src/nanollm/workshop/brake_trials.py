"""Create and replay five-brake estimates on disjoint random panels and one transfer task."""

from __future__ import annotations

import gzip
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest

from . import brake_fields as f
from . import cold_ring as prior

d, score, search = f.d, f.score, f.search
h = prior.h
VOTE = Path("reports/brake-players.json")
PHASES = ("measure", "repeat")
BATCH_SIZE = d.BLOCK * len(d.ACTIONS)
ONE = 460_000
MAX_VOTE = 36_000_000


def checked_control(pin):
    doc = d.read(d.CONTROL, pin)
    data = d.read(d.archive(d.CONTROL), doc["archive"], packed=True)
    if (
        doc["protocol"] != d.PIN
        or doc["code"] != f.source()
        or doc["attempts"] != 11520
        or doc["traversals"] != 2
        or sorted(data) != sorted(doc["wheels"])
        or len(data) != 6
    ):
        raise ValueError("Different six-wheel comparison")
    for w, cols in data.items():
        if (
            set(cols) != set(f.STEPS)
            or {p: score.receiver(f.unpack(v)).trace for p, v in cols.items()}
            != doc["wheels"][w]["traces"]
        ):
            raise ValueError("Historical trace has changed")
    return doc


def history(pin):
    """Rebuild the entire previous search and extend its cyclic holdout ledger."""
    cfg = d.settings()
    first = cfg["sources"][str(h.PLAN)]
    head = d.read(h.SELECTION, pin)
    if head["plan"] != first or head["protocol"] != prior.f.PIN:
        raise ValueError("Changed Cold Ring inputs")
    initial, past, blocked, base, _ = prior.identity(first)
    tape = search.raw(h.TAPE, h.LIMIT)
    after = h.compare(initial, past, blocked, tape)
    saved = dict(
        **base,
        **after,
        archive=digest(h.TAPE),
        payload=hashlib.sha256(prior.encode(tape)).hexdigest(),
    )
    if d.encode(saved) != d.encode(head):
        raise ValueError("Changed Cold Ring history")
    current = {h.cycle(w) for arm in prior.f.ARMS for w, _ in tape[arm]["screen"]}
    if not current or current & past:
        raise ValueError("New exclusions overlap the previous archive")
    return past | current, blocked


def draw(control, screen, verify, reserve):
    if d.PLAN.is_symlink() or d.PLAN.exists() != verify:
        raise ValueError("Use a new drawing list or validate the published one")
    checked_control(control)
    past, blocked = history(screen)
    plan = d.draw(past, blocked, control, screen)
    if not verify:
        search.m.f.budget(d.PLAN.parent, reserve, d.LIMIT)
    search.src.write_once(d.PLAN, d.encode(plan), verify)
    print(d.PLAN, digest(d.PLAN), len(past), len(blocked), plan["rejected"], flush=True)
    for panel, info in plan["inventory"].items():
        print(panel, info, flush=True)
    return plan


def ballot(split, pin, lock):
    """No measurements outside training until responses exist for both panels."""
    if split == "train":
        if lock is not None:
            raise ValueError("The training screen must precede the vote")
        return
    if split not in d.PANELS or not d.fingerprint(lock):
        raise ValueError("Need a signed list of choices")
    receipt = d.read(VOTE, lock, MAX_VOTE)
    if (
        receipt["version"] != "brake-players-1"
        or receipt["design"] != pin
        or d.FIT.is_symlink()
        or receipt["training"] != digest(d.FIT)
        or set(receipt["votes"]) != {"test", "repeat"}
    ):
        raise ValueError("Votes for another training or test panel")
    for panel, group in receipt["votes"].items():
        if not {"league", "supervised", "fixed", "base", "position", "local"}.issubset(
            group
        ) or any(
            type(v) is not list or len(v) != d.SIZES[panel] or any(a not in d.ACTIONS for a in v)
            for v in group.values()
        ):
            raise ValueError("Missing choices")


def roster(split, pin, lock):
    cfg = d.settings()
    plan = d.read(d.PLAN, pin)
    if (
        plan["version"] != "brake-drawings-1"
        or plan["protocol"] != d.PIN
        or plan["eligibility"] != digest(Path(d.__file__))
        or h.SELECTION.is_symlink()
        or digest(h.SELECTION) != plan["earlier"]
    ):
        raise ValueError("Changed drawing rules")
    checked_control(plan["calibration"])
    ballot(split, pin, lock)
    words = d.names(plan["drafts"][split], split)
    if d.stamp(words) != plan["inventory"][split]["sha256"] or len(words) != d.DRAWINGS[split]:
        raise ValueError("Inventory differs from committed list")
    head = dict(
        version="brake-trials-1",
        split=split,
        design=pin,
        protocol=d.PIN,
        ballot=lock,
        implementation=digest(Path(__file__)),
        runner=digest(Path("scripts/workshop/brake_trials.py")),
        sources=f.source(),
        study=search.header(),
        words=d.stamp(words),
        fields=cfg["sources"][str(search.src.REPORT)],
    )
    return head, words


def batches(words):
    if not words or len(set(words)) != len(words):
        raise ValueError("Only simulate distinct gears")
    return [words[i : i + BATCH_SIZE] for i in range(0, len(words), BATCH_SIZE)]


def evaluate(words, table, workers, reverse):
    if (
        type(workers) is not int
        or not 1 <= workers <= 12
        or type(reverse) is not bool
        or (table.step, table.lag) != (2, 2)
        or not 0 < len(words) <= BATCH_SIZE
    ):
        raise ValueError("Wrong batch or launch settings")
    inc = -1 if reverse else 1

    # Build every geometry on the calling thread. Only read fields inside workers.
    def one(w, params):
        grid = table.prepare(w)
        raw = f.evaluate(w, grid, params, "20fs", reverse)
        return [w, score.receiver(raw).pack()]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(one, w, search.x.params(w, rebuild=True)) for w in words[::inc]]
        return [job.result() for job in jobs[::inc]]


def folder(root, split, phase, create):
    if split not in d.PANELS or phase not in PHASES:
        raise ValueError("Unknown trial set")
    for folder in (root, root / split, root / split / phase):
        if folder.is_symlink() or folder.exists() and not folder.is_dir():
            raise ValueError("Redirected trial directory")
        if create:
            folder.mkdir(mode=0o700, exist_ok=True)
        elif not folder.is_dir():
            raise ValueError("Missing trial folder")
    return folder


def filename(index):
    return f"{index:04d}.json.gz"


def read_block(path, tag, keys):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > ONE:
        raise ValueError("Missing or oversized batch")
    saved = d.read(path, digest(path), ONE, packed=True)
    if (
        set(saved) != {"tag", "rows", "signature"}
        or saved["tag"] != tag
        or saved["signature"] != d.stamp(saved["rows"])
    ):
        raise ValueError("Changed batch or simulation settings")
    score.population(keys, saved["rows"])
    return saved["rows"]


def block(root, head, phase, index, keys, compute=None):
    split = head["split"]
    name = filename(index)
    path = folder(root, split, phase, compute is not None) / name
    tag = dict(setup=d.stamp(head), phase=phase, index=index, order=d.stamp(keys))
    previous = None
    if phase == "repeat":
        previous = block(root, head, "measure", index, keys)
    if path.is_symlink():
        raise ValueError("Redirected trial batch")
    if compute is not None and not path.exists():
        rows = compute(keys)
        score.population(keys, rows)
        if previous is not None and rows != previous:
            raise ValueError("Changed launch series in reverse")
        data = d.encode(dict(tag=tag, rows=rows, signature=d.stamp(rows)))
        if len(data) > ONE:
            raise ValueError("Oversized record")
        search.src.write_once(path, gzip.compress(data, compresslevel=3, mtime=0), False)
    rows = read_block(path, tag, keys)
    if previous is not None and rows != previous:
        raise ValueError("Different saved traversals")
    return rows


def complete(root, head, phase, parts):
    path = folder(root, head["split"], phase, False)
    if {p.name for p in path.iterdir()} != {filename(i) for i in range(len(parts))}:
        raise ValueError("Unexpected batch inventory")


def measure(split, phase, pin, lock, root, fields, workers, reserve, count=0):
    head, words = roster(split, pin, lock)
    parts = batches(words)
    if (
        type(count) is not int
        or count < 0
        or count > len(parts)
        or type(workers) is not int
        or not 1 <= workers <= 12
        or fields.resolve() == root.resolve()
        or phase not in PHASES
    ):
        raise ValueError("Invalid number of blocks, workers, location or phase")
    folder(root, split, phase, True)
    reverse = phase == "repeat"
    if reverse:
        complete(root, head, "measure", parts)
    search.m.f.budget(root, reserve, len(parts) * ONE)
    table = search.x.reduce_fields(f.fields(fields), 2, 2)
    inc = -1 if reverse else 1
    start = time.monotonic()
    actual = 0
    for ordinal, index in enumerate(range(len(parts))[::inc], 1):
        wrote = False

        def simulate(keys):
            nonlocal wrote
            search.m.f.budget(root, reserve, 2 * ONE)
            readings = evaluate(keys, table, workers, reverse)
            wrote = True
            return readings

        block(root, head, phase, index, parts[index], simulate)
        if wrote:
            actual += 1
        if wrote or ordinal == len(parts):
            print(
                split,
                phase,
                ordinal,
                "of",
                len(parts),
                "blocks",
                actual,
                "new",
                round(time.monotonic() - start, 2),
                "seconds",
                flush=True,
            )
        if count and actual >= count and ordinal < len(parts):
            return
    complete(root, head, phase, parts)


def collect(root, head, words):
    parts = batches(words)
    for phase in PHASES:
        complete(root, head, phase, parts)
    if {p.name for p in (root / head["split"]).iterdir()} != set(PHASES):
        raise ValueError("Expected one first and one reversed traversal")
    # Reading the reverse side always checks the corresponding first traversal too.
    return [row for i, part in enumerate(parts) for row in block(root, head, "repeat", i, part)]


def archive(split, phase, pin, lock, root, reserve):
    if split not in d.PANELS or phase not in ("record", "verify", "check"):
        raise ValueError("Unknown archive")
    head, words = roster(split, pin, lock)
    target = d.REPORTS[split]
    tape = d.archive(target)
    fresh = phase == "record"
    if any(p.is_symlink() or p.exists() == fresh for p in (target, tape)):
        raise ValueError("Create a new archive or check both original files")
    if phase == "check":
        data = d.read(tape, d.read(target, digest(target))["archive"], d.ARCHIVE, packed=True)
    else:
        data = collect(root, head, words)
    rows = score.population(words, data)
    if split == "repeat":
        calibration = d.read(d.CONTROL, digest(d.CONTROL))
        if rows[d.REFERENCE].trace != calibration["wheels"][d.REFERENCE]["traces"]["20fs"]:
            raise ValueError("The repeating reference has changed")
    stats = score.summary(rows)
    payload = d.encode(data)
    if len(payload) > d.ARCHIVE:
        raise ValueError("Too many observations")
    if fresh:
        search.m.f.budget(target.parent, reserve, 2 * d.ARCHIVE)
        search.src.write_once(tape, gzip.compress(payload, compresslevel=6, mtime=0), False)
    if d.read(tape, digest(tape), d.ARCHIVE, packed=True) != data:
        raise ValueError("Recorded rows did not survive round-trip")
    report = dict(
        **head,
        archive=digest(tape),
        payload=hashlib.sha256(payload).hexdigest(),
        totals=stats,
        repeats=stats["launches"],
        batches=len(batches(words)),
    )
    search.src.write_once(target, d.encode(report), not fresh)
    print(target, digest(target), stats["drawings"], stats["launches"], stats["robust"], flush=True)
    return report
