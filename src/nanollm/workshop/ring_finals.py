"""Two direct passes for the filed winners at the original geometry and load."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import ring_finals as score
from atompile.fetch import digest

from . import cold_ring as screen
from . import cut_finals as previous

h = score.ring
m, search, encode = previous.m, screen.search, screen.encode
OUT, RAW = score.OUT, score.RAW


def historical():
    """Recover direct rows for the champion and the uniform reference."""
    checked = previous.archive("check", None, digest(previous.c.SELECTION), None)
    if (
        checked["primary"]["name"] != h.f.PREVIOUS
        or checked["primary"]["passed_candidate"] != h.f.THRESHOLD
        or digest(previous.RAW) != checked["archive"]
    ):
        raise ValueError("Changed Cut Order winner")
    cfg = m.f.settings()
    rows = m.common.read(previous.RAW, m.common.LIMIT)
    earlier = score.grade.matrix(checked["drawings"], cfg, rows)[h.f.PREVIOUS]
    plan, raw = m.archive("check", None, None)
    uniform = score.earlier.old.unpack(plan, cfg, raw)[score.grade.REFERENCE]
    return earlier, uniform


def prepare(selection, simulate):
    if h.SELECTION.is_symlink() or digest(h.SELECTION) != selection:
        raise ValueError("Supply the locked two-arm screen")
    report = screen.archive("check", digest(h.PLAN), None, None)
    data = search.raw(h.TAPE, h.LIMIT)
    estimates = score.guesses(report, data)
    names = report["unique"]
    _, identity = m.identity(simulate)
    old = search.load(previous.OUT)
    if (
        old["kernels"] != identity["kernels"]
        or old["archive"] != digest(previous.RAW)
        or set(names).intersection(set(old["names"]) | set(identity["names"]))
        or names != sorted(set(report["proposals"].values()))
        or not 1 <= len(names) <= 2
    ):
        raise ValueError("Incompatible reference or trial list")
    drawings = {w: m.p.assembly(w)[1] for w in names}
    mass = old["drawings"][h.f.PREVIOUS]["mass_mDa"]
    if mass != 115570736 or any(
        v["mass_mDa"] != mass or v["name"] != k for k, v in drawings.items()
    ):
        raise ValueError("Changed gear identity or mass")
    return {
        **identity,
        "version": "cold-ring-1",
        "names": names,
        "drawings": drawings,
        "proposals": report["proposals"],
        "selection": selection,
        "rules": h.f.PIN,
        "earlier": digest(previous.OUT),
        "implementation": {
            lib.__name__: digest(Path(lib.__file__))
            for lib in (score, score.grade, screen, previous, h)
        },
        "driver": digest(Path(__file__)),
    }, estimates


def run(phase, root, selection, workers, reserve):
    if (
        phase not in m.PHASES
        or root.is_symlink()
        or (root / phase).is_symlink()
        or type(workers) is not int
        or not 1 <= workers <= 10
    ):
        raise ValueError("Invalid direct trial settings")
    if phase == m.PHASES[0] and (root / m.PHASES[1]).exists():
        raise ValueError("Already started the repeat")
    stamp, _ = prepare(selection, True)
    jobs = previous.order(stamp["names"], phase)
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
    result = score.grade_panel(stamp["proposals"], earlier, uniform, solved, guesses)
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
