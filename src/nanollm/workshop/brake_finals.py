"""Run the original direct motor and contact kernels on only the two signed entries."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import brake_finals as g
from atompile.fetch import digest

from . import brake_fields as f
from . import brake_transfer as fine

d, t, loads = g.d, g.t, g.loads
sweep = f.ref
m, cfg = sweep.m, sweep.cfg
PHASES = m.PHASES
ROOTS = ("nominal", "outside")


def prepare(pin, simulate):
    conf = d.settings()
    layout, report, _ = t.read_fine(pin)
    if report["implementation"] != digest(Path(fine.__file__)) or report["fields"] != f.source():
        raise ValueError("Use the signed fine estimates")
    if report["nominations"]["learned"] != layout["learned"]:
        raise ValueError("The learned entry changed")
    names = g.roster(report)
    _, identity = m.identity(simulate)
    control = sweep.search.load(sweep.OUT)
    if (
        control["kernels"] != identity["kernels"]
        or control["loads"] != list(loads.LOADS)
        or conf["sources"][str(sweep.OUT)] != digest(sweep.OUT)
        or set(names) & set(control["names"])
    ):
        raise ValueError("Different launch conditions or old design")
    loads.settings(cfg.settings())
    drawings = {w: m.p.assembly(w)[1] for w in names}
    if any(
        v["name"] != w or v["mass_mDa"] != loads.MASS or not m.p.eligible(w)
        for w, v in drawings.items()
    ):
        raise ValueError("Unbalanced or altered finalist")
    study = {
        **identity,
        "version": "brake-finals-1",
        "names": names,
        "drawings": drawings,
        "protocol": d.PIN,
        "votes": layout["ballot"],
        "selection": report["selection"],
        "finalists": pin,
        "control": digest(sweep.OUT),
        "loads": list(loads.LOADS),
        "nominations": report["nominations"],
        "method": {
            **{
                lib.__name__: digest(Path(lib.__file__))
                for lib in (f, g, t, fine, sweep, loads, g.score, d)
            },
            __name__: digest(Path(__file__)),
        },
    }
    return study, report


def part(key):
    loads.keycheck(key, nominal=True)
    return ROOTS[int(key[-1] != loads.MID)]


def destination(root, phase, key):
    if root.is_symlink() or phase not in PHASES:
        raise ValueError("Unexpected direct-motion folder")
    parent = root / part(key)
    path = (
        m.path(parent, phase, key[:3]) if key[-1] == loads.MID else sweep.path(parent, phase, key)
    )
    if path.is_symlink():
        raise ValueError("Linked measurements file")
    return path


def inventory(root, phase, jobs):
    want = {v: set() for v in ROOTS}
    for key in jobs:
        want[part(key)].add(destination(root, phase, key).name)
    if root.is_symlink() or not root.is_dir() or {p.name for p in root.iterdir()} != set(ROOTS):
        raise ValueError("Expected the nominal and four surrounding settings")
    for sub, allowed in want.items():
        folder = root / sub / phase
        if (
            not folder.is_dir()
            or {p.name for p in folder.iterdir()} != allowed
            or any(not p.is_file() for p in folder.iterdir())
        ):
            raise ValueError("Incomplete launch inventory")


def verify_controls():
    """Replay the public reference, checking every step and its work ledger."""
    _, controls = f.reference()
    wheel = controls[d.REFERENCE]
    observed = g.outcomes(wheel)
    plan = d.read(d.PLAN, digest(d.PLAN))
    original = d.read(d.CONTROL, plan["calibration"])["wheels"][d.REFERENCE]["actual"]
    if any(observed[k] != v for k, v in original.items()):
        raise ValueError("Changed reference motion")
    return wheel


def validate_groups(data):
    for row in data:
        key = row["key"]
        loads.keycheck(key, nominal=True)
        if key[-1] == loads.MID:
            m.group(key[:3], row["records"])
        sweep.group(key, row["records"])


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


def evaluate(stamp, report, data):
    validate_groups(data)
    bands = g.join(stamp["drawings"], data, cfg.settings())
    control = verify_controls()
    results = g.grade(control, bands, report)
    n = len(data) * 8
    steps = sum(row["result"]["steps"] for batch in data for row in batch["records"])
    if n != len(stamp["names"]) * 1280 or steps <= 0:
        raise ValueError("Incomplete direct measurements")
    return dict(
        **stamp, **results, recorded=n, repeated=n, reused=1280, steps=steps, payload=d.stamp(data)
    )


def archive(phase, pin, root, reserve):
    fresh = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        v.is_symlink() or v.exists() == fresh for v in (g.OUT, g.TAPE)
    ):
        raise ValueError("Record on a fresh path or check the two original files")
    stamp, report = prepare(pin, False)
    data = m.common.read(g.TAPE, g.LIMIT) if phase == "check" else collect(root, stamp)
    result = evaluate(stamp, report, data)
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
