"""Directly test the six filed gear designs with the original two-shaft solver."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import motion_trials as grade
from atompile.fetch import digest

from . import motion_search as search

m, rules, encode = search.m, search.rules, search.encode
PHASES = m.PHASES
SUMMARY = Path("reports/motion-trials.json")
RECORDS = Path("reports/motion-trials.json.gz")
CONTROL = "8743ee007f2768696f2f1f7386367be680f76a664072063df3f435377c75540f"


def prepare(pin, simulate):
    if digest(m.REPORT) != CONTROL:
        raise ValueError("Different original control")
    selection = search.selections(pin)
    _, original = m.identity(simulate)
    names = sorted(selection["drawings"])
    if (
        len(names) != 6
        or set(names) != set(selection["roles"].values())
        or set(names).intersection(original["names"])
    ):
        raise ValueError("Need six new drawings")
    for name in names:
        if encode(m.p.assembly(name)[1]) != encode(selection["drawings"][name]):
            raise ValueError("Changed proposed assembly")
    stamp = {
        **original,
        "version": "motion-trials-1",
        "names": names,
        "selection": pin,
        "reference": CONTROL,
        "driver": digest(Path(__file__)),
        "scoring": digest(Path(grade.__file__)),
    }
    return stamp, selection


def assignments(names, phase, start, end):
    if (
        phase not in PHASES
        or len(set(names)) != len(names)
        or len(names) != 6
        or type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= 192
    ):
        raise ValueError("Invalid launch groups")
    keys = list(grade.old.cases(names))
    if len(keys) != 192:
        raise ValueError("Unexpected launch schedule")
    block = keys[start:end]
    return block if phase == PHASES[0] else block[::-1]


def run(phase, root, pin, workers, reserve, start=0, end=192):
    if (
        root.is_symlink()
        or phase not in PHASES
        or (root / phase).is_symlink()
        or not 1 <= workers <= 12
    ):
        raise ValueError("Invalid launch settings")
    stamp, _ = prepare(pin, True)
    keys = assignments(stamp["names"], phase, start, end)
    (root / phase).mkdir(exist_ok=True, parents=True, mode=0o700)
    m.f.budget(root, reserve, 65_000_000)

    def work(key):
        # The repeat reads this group's original before integrating and
        # requires exact agreement. Disjoint blocks can run independently.
        return m.visit(root, phase, key, stamp, reserve)

    steps = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, n in enumerate(pool.map(work, keys), 1):
            steps += n
            if i % 4 == 0 or i == len(keys):
                print(phase, i, "of", len(keys), "groups", steps, "steps", flush=True)
    if start == 0 and end == 192:
        m.inventory(root, phase, stamp)


def predictions(selection):
    result = {}
    for word in sorted(selection["drawings"]):
        masks = selection["final"][word]["masks"]
        if set(masks) != set(rules.SETTINGS):
            raise ValueError("Expected all four forecast resolutions")
        a = {k: rules.flags(rules.Outcome.unpack(v).passed) for k, v in masks.items()}
        a["paired"] = a["short_step"] & a["matched"]
        result[word] = a
    return result


def evaluate(stamp, selection, rows):
    info = m.validate(stamp, rows)
    if info["recorded"] != 1536 or info["repeated"] != 1536:
        raise ValueError("Incomplete direct launch panel")
    cfg = m.f.settings()
    plan, old_rows = m.archive("check", None, None)
    original = grade.old.unpack(plan, cfg, old_rows)
    fresh = grade.matrix(selection["drawings"], cfg, rows)
    outcome = grade.outcomes(original, fresh, selection["roles"]["primary"], predictions(selection))
    primary = outcome["primary"]
    if primary["total"] != 128 or primary["passed_reference"] != 111:
        raise ValueError("Changed reference launches")
    return dict(**info, roles=selection["roles"], improved=primary["change"] > 0, **outcome)


def archive(phase, root, pin, reserve, summary=SUMMARY, records=RECORDS):
    if (
        phase not in ("record", "verify", "check")
        or records.is_symlink()
        or summary.is_symlink()
        or summary == records
    ):
        raise ValueError("Invalid trial output")
    recording = phase == "record"
    if recording and (summary.exists() or records.exists()):
        raise ValueError("Use fresh output paths")
    stamp, selection = prepare(pin, False)
    rows = m.common.read(records, m.common.LIMIT) if phase == "check" else m.collect(root, stamp)
    result = evaluate(stamp, selection, rows)
    if recording:
        m.f.budget(records.parent, reserve, 40_000_000)
        m.common.save(records, rows, m.common.LIMIT)
    if phase != "check" and encode(m.common.read(records, m.common.LIMIT)) != encode(rows):
        raise ValueError("Different launch archive")
    search.src.write_once(summary, encode(dict(**result, archive=digest(records))), not recording)
    print("verified", result["recorded"], result["steps"], digest(summary), flush=True)
    return result
