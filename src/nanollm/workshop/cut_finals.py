"""Repeat selected complete gears on direct rigid contacts with the earlier launch convention."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import cut_finals as score
from atompile.fetch import digest

from . import cut_order as screen
from . import motion_trials as previous

c = score.cuts
search = screen.search
m = search.m
encode = screen.encode
OUT = Path("reports/cut-finals.json")
RAW = OUT.with_name(OUT.name + ".gz")


def historical():
    """Recover both comparison masks and torques from the original raw trajectories."""
    primary = search.load(search.OUT)
    if primary["roles"]["primary"] != c.PREVIOUS:
        raise ValueError("Wrong irregular comparison")
    checked = previous.archive("check", None, digest(search.OUT), None)
    if (
        checked["primary"]["passed_candidate"] != c.THRESHOLD
        or checked["primary"]["passed_reference"] != 111
    ):
        raise ValueError("Changed earlier pass counts")
    cfg = m.f.settings()
    raw = m.common.read(previous.RECORDS, m.common.LIMIT)
    earlier = score.grade.matrix(primary["drawings"], cfg, raw)[c.PREVIOUS]
    plan, baseline = m.archive("check", None, None)
    uniform = score.old.unpack(plan, cfg, baseline)[score.grade.REFERENCE]
    return earlier, uniform


def prepare(selection, simulate):
    if c.SELECTION.is_symlink() or digest(c.SELECTION) != selection:
        raise ValueError("Need the published selection")
    report = screen.archive("check", digest(c.PLAN), None, None)
    data = search.raw(c.RAW, c.LIMIT)
    predictions = score.predictions(report, data)
    names = report["unique"]
    _, identity = m.identity(simulate)
    ref = search.load(previous.SUMMARY)
    prior = search.load(search.OUT)["drawings"]
    if (
        ref["kernels"] != identity["kernels"]
        or ref["archive"] != digest(previous.RECORDS)
        or set(names) & (set(prior) | set(identity["names"]))
        or names != sorted(set(report["proposals"].values()))
        or not 1 <= len(names) <= 4
    ):
        raise ValueError("Incompatible controls or proposals")
    drawings = {w: m.p.assembly(w)[1] for w in names}
    mass = prior[c.PREVIOUS]["mass_mDa"]
    if any(x["mass_mDa"] != mass or x["name"] != w for w, x in drawings.items()):
        raise ValueError("Changed mass or identity")
    return {
        **identity,
        "version": "cut-finals-1",
        "names": names,
        "drawings": drawings,
        "proposals": report["proposals"],
        "selection": selection,
        "rules": c.PIN,
        "earlier": digest(previous.SUMMARY),
        "implementation": {
            lib.__name__: digest(Path(lib.__file__))
            for lib in (score, score.grade, screen, previous)
        },
        "driver": digest(Path(__file__)),
    }, predictions


def order(names, phase):
    if phase not in m.PHASES or not 1 <= len(names) <= 4 or names != sorted(set(names)):
        raise ValueError("Expected one to four unique proposed drawings")
    jobs = [(p, j, w) for j in range(score.old.POSITIONS) for w in names for p in score.old.PANELS]
    if len(jobs) != 32 * len(names) or set(jobs) != set(score.old.cases(names)):
        raise ValueError("Changed launch cases")
    return jobs if phase == m.PHASES[0] else jobs[::-1]


def run(phase, root, selection, workers, reserve):
    if (
        phase not in m.PHASES
        or root.is_symlink()
        or (root / phase).is_symlink()
        or type(workers) is not int
        or not 1 <= workers <= 10
    ):
        raise ValueError("Invalid direct trial settings")
    stamp, _ = prepare(selection, True)
    jobs = order(stamp["names"], phase)
    if phase == m.PHASES[1]:
        if (root / m.PHASES[0]).is_symlink():
            raise ValueError("Unexpected results path")
        m.inventory(root, m.PHASES[0], stamp)
    (root / phase).mkdir(mode=0o700, parents=True, exist_ok=True)
    m.f.budget(root, reserve, 60_000_000)

    def execute(key):
        return m.visit(root, phase, key, stamp, reserve)

    steps = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, n in enumerate(pool.map(execute, jobs), 1):
            steps += n
            if i % 4 == 0:
                print(phase, i, "of", len(jobs), "groups", steps, "steps", flush=True)
    m.inventory(root, phase, stamp)


def evaluate(stamp, rows, guesses):
    info = m.validate(stamp, rows)
    if (
        info["names"] != sorted(info["drawings"])
        or info["recorded"] != info["repeated"]
        or info["recorded"] != len(info["names"]) * 256
    ):
        raise ValueError("Unexpected trial inventory")
    earlier, uniform = historical()
    solved = score.grade.matrix(info["drawings"], m.f.settings(), rows)
    result = score.result(stamp["proposals"], earlier, uniform, solved, guesses)
    return dict(**info, **result)


def archive(phase, root, selection, reserve):
    recording = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or p.exists() == recording for p in (RAW, OUT)
    ):
        raise ValueError("Use fresh output paths or verify a completed experiment")
    stamp, forecasts = prepare(selection, False)
    if phase != "check" and (
        root.is_symlink()
        or {p.name for p in root.iterdir()} != set(m.PHASES)
        or any((root / name).is_symlink() for name in m.PHASES)
    ):
        raise ValueError("Need two launch passes")
    rows = m.common.read(RAW, m.common.LIMIT) if phase == "check" else m.collect(root, stamp)
    result = evaluate(stamp, rows, forecasts)
    if recording:
        m.f.budget(RAW.parent, reserve, 40_000_000)
        m.common.save(RAW, rows, m.common.LIMIT)
    if phase != "check" and encode(m.common.read(RAW, m.common.LIMIT)) != encode(rows):
        raise ValueError("Changed final launch log")
    report = dict(**result, archive=digest(RAW))
    search.src.write_once(OUT, encode(report), not recording)
    print(
        OUT,
        digest(OUT),
        report["recorded"],
        report["steps"],
        report["primary"]["passed_candidate"],
        flush=True,
    )
    return report
