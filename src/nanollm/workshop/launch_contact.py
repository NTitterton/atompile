"""Keep the two submitted test cases separate. Acquire only previously unmeasured launches."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import launch_contact as grade
from atompile.fetch import digest

from . import launch_refinement as fine
from . import motion_trials as previous

m, io = previous.m, fine.io
search, encode = io.search, io.encode
assess = grade.fine
OUT = Path("reports/launch-contact.json")
RAW = Path("reports/launch-contact.json.gz")


def earlier(report, archive, pin):
    if report.is_symlink() or archive.is_symlink() or digest(report) != pin:
        raise ValueError("Need the published integration record")
    meta = search.load(report)
    if meta["archive"] != digest(archive):
        raise ValueError("Changed earlier archive")
    return dict(report=pin, archive=meta["archive"])


def prepare(picks, prior, simulate):
    cases, head, _ = fine.requests(picks)
    selected = grade.targets(cases)
    first, identity = m.identity(simulate)
    data = earlier(m.REPORT, m.LAUNCHES, previous.CONTROL)
    extra = earlier(previous.SUMMARY, previous.RECORDS, prior)
    plan = search.load(previous.SUMMARY)
    offers = search.selections(head["protocol"])["drawings"]
    if (
        plan["selection"] != head["protocol"]
        or plan["reference"] != previous.CONTROL
        or plan["names"] != sorted(offers)
        or plan["kernels"] != identity["kernels"]
    ):
        raise ValueError("New proposals or integration protocol")
    tasks = grade.split(selected, identity["names"], offers)
    drawings = {w: m.p.assembly(w)[1] for w in assess.unique(selected)}
    for word in tasks["control"]:
        if encode(drawings[word]) != encode(first["drawings"][word]["drawing"]):
            raise ValueError("Revised original gear")
    for word in tasks["nominees"]:
        if encode(drawings[word]) != encode(offers[word]):
            raise ValueError("Revised prior nominee")
    stamp = {
        **identity,
        "names": tasks["fresh"],
        "version": "launch-contact-1",
        "drawings": drawings,
        "requests": selected,
        "assignments": tasks,
        "rules": io.PIN,
        "choices": picks,
        "plan": head["plan"],
        "selection": head["protocol"],
        "controls": data,
        "earlier": extra,
        "implementation": {
            s.__name__: digest(Path(s.__file__))
            for s in (grade, assess, previous, fine, grade.motion, assess.grade)
        },
        "driver": digest(Path(__file__)),
    }
    return stamp


def order(names, phase):
    if phase not in m.PHASES or not 2 <= len(names) <= 5 or names != sorted(set(names)):
        raise ValueError("Unexpected one-tooth measurements")
    # Alternate the steps so both queues include fine and coarse work.
    jobs = [(p, j, w) for j in range(grade.old.POSITIONS) for w in names for p in grade.old.PANELS]
    if len(jobs) != 32 * len(names) or set(jobs) != set(grade.old.cases(names)):
        raise ValueError("Different set of launched gears")
    return jobs if phase == m.PHASES[0] else jobs[::-1]


def run(phase, root, picks, prior, workers, reserve):
    if (
        phase not in m.PHASES
        or type(workers) is not int
        or not 1 <= workers <= 12
        or root.is_symlink()
        or (root / phase).is_symlink()
    ):
        raise ValueError("Unexpected integration settings")
    stamp = prepare(picks, prior, True)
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


def reuse(stamp):
    plan, raw = m.archive("check", None, None)
    cfg = m.f.settings()
    initial = grade.old.unpack(plan, cfg, raw)
    tasks = stamp["assignments"]
    used = {w: initial[w] for w in tasks["control"]}
    if tasks["nominees"]:
        previous.archive("check", None, stamp["selection"], None)
        more = m.common.read(previous.RECORDS, m.common.LIMIT)
        prior = grade.motion.matrix(search.load(search.OUT)["drawings"], cfg, more)
        used.update({w: prior[w] for w in tasks["nominees"]})
    return used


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
        info["names"] != info["assignments"]["fresh"]
        or info["recorded"] != info["repeated"]
        or info["recorded"] != len(info["names"]) * 256
    ):
        raise ValueError("Incomplete direct measurements")
    current = {w: stamp["drawings"][w] for w in stamp["names"]}
    fresh = grade.motion.matrix(current, m.f.settings(), rows)
    used = reuse(stamp)
    if set(used) & set(fresh):
        raise ValueError("Do not duplicate published integrations")
    tables = {**used, **fresh}
    result = grade.report(stamp["requests"], tables, estimated)
    return dict(**info, reused=256 * len(used), **result)


def archive(phase, root, picks, prior, refined, reserve):
    if phase not in ("record", "verify", "check"):
        raise ValueError("Unknown archive phase")
    recording = phase == "record"
    if any(p.is_symlink() or p.exists() == recording for p in (RAW, OUT)):
        raise ValueError("Use new paths to record")
    stamp = prepare(picks, prior, False)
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
    print(OUT, digest(OUT), "new", report["recorded"], "reused", report["reused"], flush=True)
    return report
