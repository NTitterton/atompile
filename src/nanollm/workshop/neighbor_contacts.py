"""Direct contact integrations on the first four sealed neighbor-repair drafts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import neighbor_contacts as grade
from atompile.fetch import digest

from . import launch_contact as earlier
from . import neighbor_steps as fine

m, io = earlier.m, earlier.io
search, encode = earlier.search, earlier.encode
assess = grade.fine
OUT = Path("reports/neighbor-contacts.json")
RAW = OUT.with_name(OUT.name + ".gz")


def prepare(picks, simulate):
    cases, head, _ = fine.requests(picks)
    ordered = search.load(assess.m.panel.PLAN)["drafts"]
    selected = grade.targets(cases, ordered)
    _, identity = m.identity(simulate)
    names = assess.unique(selected)
    previous = search.load(earlier.OUT)
    known = (
        set(identity["names"])
        | set(previous["drawings"])
        | set(search.load(search.OUT)["drawings"])
    )
    if (
        digest(earlier.OUT) != "003960e519013dcf06754fa775d4e616bc4481d48a012d0e8ee2d2f627f8dbb7"
        or previous["version"] != "launch-contact-1"
        or digest(earlier.RAW) != previous["archive"]
        or previous["kernels"] != identity["kernels"]
        or set(names) & known
    ):
        raise ValueError("Unexpected previous trial or overlap with known direct launches")
    drawings = {w: m.p.assembly(w)[1] for w in names}
    return {
        **identity,
        "version": "neighbor-contact-1",
        "names": names,
        "drawings": drawings,
        "requests": selected,
        "rules": assess.m.panel.PIN,
        "choices": picks,
        "plan": head["plan"],
        "prior": digest(earlier.OUT),
        "implementation": {
            a.__name__: digest(Path(a.__file__))
            for a in (grade, assess, earlier, fine, grade.motion, grade.prior, assess.assessment)
        },
        "driver": digest(Path(__file__)),
    }


def order(names, phase):
    if phase not in m.PHASES or not 8 <= len(names) <= 16 or names != sorted(set(names)):
        raise ValueError("Unexpected one-tooth measurements")
    # Alternate the steps so both queues include fine and coarse work.
    jobs = [(p, j, w) for j in range(grade.old.POSITIONS) for w in names for p in grade.old.PANELS]
    if len(jobs) != 32 * len(names) or set(jobs) != set(grade.old.cases(names)):
        raise ValueError("Different set of launched gears")
    return jobs if phase == m.PHASES[0] else jobs[::-1]


def run(phase, root, picks, workers, reserve):
    if (
        phase not in m.PHASES
        or type(workers) is not int
        or not 1 <= workers <= 12
        or root.is_symlink()
        or (root / phase).is_symlink()
    ):
        raise ValueError("Unexpected integration settings")
    stamp = prepare(picks, True)
    jobs = order(stamp["names"], phase)
    if phase == m.PHASES[1]:
        m.inventory(root, m.PHASES[0], stamp)
    (root / phase).mkdir(exist_ok=True, mode=0o700, parents=True)
    m.f.budget(root, reserve, 80_000_000)

    def launch(key):
        return m.visit(root, phase, key, stamp, reserve)

    steps = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, n in enumerate(pool.map(launch, jobs), 1):
            steps += n
            if i % 4 == 0:
                print(phase, i, "of", len(jobs), "groups", steps, "steps", flush=True)
    m.inventory(root, phase, stamp)


def forecast(stamp, pin):
    if fine.OUT.is_symlink() or digest(fine.OUT) != pin:
        raise ValueError("Need published matched estimates")
    summary = search.load(fine.OUT)
    if summary["choices"] != stamp["choices"] or summary["rows"] != digest(fine.RAW):
        raise ValueError("Different estimated proposals")
    complete = search.raw(fine.RAW, fine.LIMIT)
    values = assess.read(complete, summary["names"])
    return {w: values[w] for w in stamp["drawings"]}


def evaluate(stamp, rows, estimated):
    info = m.validate(stamp, rows)
    if (
        sorted(info["drawings"]) != info["names"]
        or info["recorded"] != info["repeated"]
        or info["recorded"] != len(info["names"]) * 256
    ):
        raise ValueError("Incomplete or unplanned direct integrations")
    tables = grade.motion.matrix(stamp["drawings"], m.f.settings(), rows)
    result = grade.report(stamp["requests"], tables, estimated)
    return dict(**info, **result)


def archive(phase, root, picks, refined, reserve):
    if phase not in ("record", "verify", "check"):
        raise ValueError("Unknown archive phase")
    recording = phase == "record"
    if any(p.is_symlink() or p.exists() == recording for p in (RAW, OUT)):
        raise ValueError("Use new paths to record")
    stamp = prepare(picks, False)
    if phase != "check" and (
        root.is_symlink() or {p.name for p in root.iterdir()} != set(m.PHASES)
    ):
        raise ValueError("Expected two integration passes")
    rows = m.common.read(RAW, m.common.LIMIT) if phase == "check" else m.collect(root, stamp)
    summary = evaluate(stamp, rows, forecast(stamp, refined))
    if recording:
        m.f.budget(RAW.parent, reserve, 40_000_000)
        m.common.save(RAW, rows, m.common.LIMIT)
    if phase != "check" and encode(m.common.read(RAW, m.common.LIMIT)) != encode(rows):
        raise ValueError("Changed direct measurements")
    report = dict(**summary, archive=digest(RAW), refinement=refined)
    search.src.write_once(OUT, encode(report), not recording)
    print(OUT, digest(OUT), "new", report["recorded"], "steps", report["steps"], flush=True)
    return report
