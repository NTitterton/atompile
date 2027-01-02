"""Direct contact replay for the full survey and matched-work nominations."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import survey_contact as g
from atompile.fetch import digest

from . import brake_finals as direct

d, loads, f = g.d, g.loads, direct.f
sweep, m, cfg = direct.sweep, direct.m, direct.cfg
PHASES, ROOTS = direct.PHASES, direct.ROOTS
destination, part, inventory = direct.destination, direct.part, direct.inventory


def prepare(pin, simulate):
    conf = d.settings()
    report = g.survey.read(pin, deep=True)
    names = g.roster(report)
    _, identity = m.identity(simulate)
    control = sweep.search.load(sweep.OUT)
    if (
        control["kernels"] != identity["kernels"]
        or control["loads"] != list(loads.LOADS)
        or conf["sources"][str(sweep.OUT)] != digest(sweep.OUT)
    ):
        raise ValueError("Changed kernel, reference or settings")
    loads.settings(cfg.settings())
    drawings = {w: m.p.assembly(w)[1] for w in names}
    if any(
        v["name"] != w or v["mass_mDa"] != loads.MASS or not m.p.eligible(w)
        for w, v in drawings.items()
    ):
        raise ValueError("Invalid mass or balance")
    method = {
        lib.__name__: digest(Path(lib.__file__))
        for lib in (f, g, g.survey, g.verify, direct, g.pair, sweep, loads, g.pair.score, d)
    }
    method[__name__] = digest(Path(__file__))
    stamp = {
        **identity,
        "version": "survey-contact-1",
        "names": names,
        "drawings": drawings,
        "protocol": g.survey.PIN,
        "finalists": pin,
        "previous": report["prior"],
        "control": digest(sweep.OUT),
        "loads": list(loads.LOADS),
        "nominations": report["nominations"],
        "method": method,
    }
    return stamp, report


def run(phase, pin, root, workers, reserve):
    if (
        phase not in PHASES
        or root.is_symlink()
        or type(workers) is not int
        or not 1 <= workers <= 12
    ):
        raise ValueError("Unexpected contact phase or worker count")
    stamp, _ = prepare(pin, True)
    jobs = g.keys(stamp["names"])
    if not jobs:
        print("Every selected drawing already has direct trials", flush=True)
        return
    reverse = phase == PHASES[1]
    if reverse:
        inventory(root, PHASES[0], jobs)
        jobs.reverse()
    for key in jobs:
        dest = destination(root, phase, key)
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg.budget(root, reserve, 75_000_000)

    def execute(key):
        parent = root / part(key)
        if key[-1] == loads.MID:
            return m.visit(parent, phase, key[:3], stamp, reserve)
        return sweep.visit(parent, phase, key, stamp, reserve)

    steps = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, done in enumerate(pool.map(execute, jobs), 1):
            steps += done
            if not i % 4:
                print("direct", phase, i, "of", len(jobs), "groups", steps, "steps", flush=True)
    inventory(root, phase, jobs)


def collect(root, study):
    jobs = g.keys(study["names"])
    if not jobs:
        return []
    for phase in PHASES:
        inventory(root, phase, jobs)
    if any({v.name for v in (root / p).iterdir()} != set(PHASES) for p in ROOTS):
        raise ValueError("Unexpected direct data")
    rows = []
    for key in jobs:
        home = root / part(key)
        a, b = [
            m.load_group(home, mode, key[:3], study)
            if key[-1] == loads.MID
            else sweep.load(home, mode, key, study)
            for mode in PHASES
        ]
        if d.encode(a) != d.encode(b):
            raise ValueError("Different contact trajectories in reverse")
        rows.append(dict(key=list(key), records=a))
    return rows


def old_results(pin, protocol):
    old = g.pair
    doc = d.read(old.OUT, pin)
    if (
        doc["finalists"] != protocol["sources"][str(g.survey.previous.OUT)]
        or doc["nominations"] != protocol["previous"]
        or digest(old.TAPE) != doc["archive"]
    ):
        raise ValueError("Changed original direct submissions")
    records = m.common.read(old.TAPE, old.LIMIT)
    inputs, report = direct.prepare(doc["finalists"], False)
    recovered = direct.evaluate(inputs, report, records)
    if d.encode(dict(**recovered, archive=doc["archive"])) != d.encode(doc):
        raise ValueError("Historical motion report does not match its source")
    return old.join(doc["drawings"], records, cfg.settings())


def evaluate(stamp, report, data, prior):
    direct.validate_groups(data)
    bands = g.join(stamp["drawings"], data, cfg.settings())
    _, old = f.reference()
    overlap = sorted(set(bands) & set(old))
    if any(bands[w] != old[w] for w in overlap):
        raise ValueError("Changed historical contact observations")
    earlier = old_results(prior, g.survey.settings())
    result = g.grade(direct.verify_controls(), earlier, bands, report)
    n = len(data) * 8
    steps = sum(r["result"]["steps"] for batch in data for r in batch["records"])
    if n != len(stamp["names"]) * 1280 or n and steps <= 0:
        raise ValueError("Incomplete direct comparison")
    return dict(
        **stamp,
        **result,
        prior=prior,
        recorded=n,
        repeated=n,
        steps=steps,
        payload=d.stamp(data),
        reused=1280 * (1 + len(result["reused_names"])),
        older_matches=overlap,
    )


def archive(phase, pin, root, reserve, prior):
    fresh = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        v.is_symlink() or v.exists() == fresh for v in (g.OUT, g.TAPE)
    ):
        raise ValueError("Record on a fresh path or check the two original files")
    stamp, report = prepare(pin, False)
    data = m.common.read(g.TAPE, g.LIMIT) if phase == "check" else collect(root, stamp)
    result = evaluate(stamp, report, data, prior)
    if fresh:
        cfg.budget(g.TAPE.parent, reserve, 2 * g.LIMIT)
        m.common.save(g.TAPE, data, g.LIMIT)
    if d.encode(m.common.read(g.TAPE, g.LIMIT)) != d.encode(data):
        raise ValueError("Changed measurement archive")
    receipt = dict(**result, archive=digest(g.TAPE))
    if len(d.encode(receipt)) > d.LIMIT:
        raise ValueError("Oversized motion report")
    f.search.src.write_once(g.OUT, d.encode(receipt), not fresh)
    print(g.OUT, digest(g.OUT), receipt["recorded"], receipt["steps"], receipt["joint"], flush=True)
    return receipt
