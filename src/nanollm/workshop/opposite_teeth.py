"""Repeat cold reverse starts after swapping the near and opposite tooth edits."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from atompile import opposite_teeth as score
from atompile.fetch import digest

from . import brake_margin as probe
from . import brake_trials as five
from . import tooth_motion as m

d = score.d
encode = d.encode
PLAN, OUT, RAW = score.PLAN, score.OUT, score.RAW
LIMIT = 28_000_000
ONE = 128_000


def references(cfg):
    def at(p):
        return d.read(p, cfg["sources"][str(p)])

    return at(d.PLAN), at(score.ORIGIN), at(score.NOMINAL)


def draw(verify, reserve):
    if PLAN.is_symlink() or PLAN.exists() != verify:
        raise ValueError("Select draw for a new plan or redraw for a saved one")
    cfg = score.settings()
    old, first, _ = references(cfg)
    past, blocked = five.history(old["earlier"])
    plan = score.choose(cfg, old, past, blocked, first)
    if not verify:
        m.f.budget(PLAN.parent, reserve, d.LIMIT)
    m.q.write_once(PLAN, encode(plan), verify)
    print(PLAN, digest(PLAN), plan["exclusions"], plan["inventory"], plan["rejected"], flush=True)


def previous(plan, nominal):
    past = {w for pair in plan["controls"].values() for w in pair}
    raw = d.archive(score.NOMINAL)
    records = d.read(raw, nominal["archive"], m.common.LIMIT, packed=True)
    ref = {}
    for row in records:
        step, j, name = row["key"]
        if name in past and j in score.OPENINGS:
            item = row["records"][3]
            if (item["drive"], item["start"]) != ("speed", "cold_reverse") or (
                name,
                j,
                step,
            ) in ref:
                raise ValueError("Changed prior start")
            ref[name, j, step] = item["result"]
    if set(ref) != {(w, j, t) for w in past for j in score.OPENINGS for t in score.STEPS}:
        raise ValueError("Need every old control")
    return ref


def prepare(pin, live):
    cfg = score.settings()
    plan = d.read(PLAN, pin)
    _, first, nominal = references(cfg)
    if (
        plan["experiment"] != score.PIN
        or plan["sampler"] != digest(Path(score.__file__))
        or score.controls(first) != plan["controls"]
        or score.expand(plan["drafts"]) != plan["assignments"]
        or len(plan["drafts"]) != score.DRAW
        or len(set(score.names(plan))) != cfg["entries"]
    ):
        raise ValueError("Changed plan")
    _, base = m.identity(live)
    service = m.f.settings()
    if (
        nominal["kernels"] != base["kernels"]
        or service["supply_cap_eV"] != cfg["supply_cap_eV"]
        or probe.rules()["clearance_floor"] != cfg["clearance_floor"]
        or [service["loads_pN_nm"][2] * (1000 + i) / 1000 for i in cfg["offsets_per_thousand"]]
        != list(score.LOADS)
    ):
        raise ValueError("Changed brake or service")
    controls = previous(plan, nominal)
    study = dict(
        version="opposite-teeth-1",
        plan=pin,
        rules=score.PIN,
        code={
            **base["code"],
            **{
                lib.__name__: digest(Path(lib.__file__))
                for lib in (probe, probe.steady, score, d, m.m)
            },
            __name__: digest(Path(__file__)),
        },
        kernels=base["kernels"],
        loads_pN_nm=list(score.LOADS),
        steps_fs=[1000 * service["panels"][p] for p in score.STEPS],
        openings=list(score.OPENINGS),
        mass_mDa=d.loads.MASS,
        permissions=dict(
            supply_cap_eV=cfg["supply_cap_eV"], clearance_floor=cfg["clearance_floor"]
        ),
    )
    return plan, study, controls


def outline(name):
    gear, meta = m.p.assembly(name)
    if meta["mass_mDa"] != d.loads.MASS or not m.p.eligible(name):
        raise ValueError("Changed mass or balance")
    return gear, meta


@lru_cache(maxsize=1)
def variable():
    """Map exact atoms in the tooth-dependent part of the original H16 decomposition."""
    _, regions = m.p.partition()
    sites = {}
    for tooth, options in enumerate(regions):
        for mask, atoms in options.items():
            for z, pt in zip(atoms.numbers, atoms.xyz, strict=True):
                key = (int(z), *map(float, pt))
                if key in sites and sites[key][0] != tooth:
                    raise ValueError("Ambiguous coordinate")
                sites.setdefault(key, (tooth, set()))[1].add(mask)
    return sites


def locate(gear, name, closest):
    if closest is None:
        return None
    idx = closest["follower_index"] - len(gear.driver.atoms)
    a = gear.follower.atoms
    if idx < 0 or idx >= len(a) or a.numbers[idx] != closest["follower_z"]:
        raise ValueError("Unrecognized atom index")
    item = variable().get((int(a.numbers[idx]), *map(float, a.xyz[idx])))
    if item is None:
        return None
    tooth, masks = item
    if m.m.decode(int(name, 4))[tooth] not in masks:
        raise ValueError("Atom absent from this tooth")
    return tooth


def start(rating, opening, step):
    origin, _, clock = m.scoring.indices(opening)
    case = next(
        row for drive, s, row in m.f.cases(2, origin) if (drive, s) == ("speed", "cold_reverse")
    )
    if (
        origin
        or case["start"]
        or case.get("as_placed")
        or case["span_delta"]
        or case["axial_delta"]
    ):
        raise ValueError("Offset installation")
    return dict(case, load_pn_nm=-float(score.LOADS[rating])), m.f.mode(step), clock


def launch(gear, name, key, old, saved=None):
    i, j, t = key
    rig = m.Rig(name, gear, j)
    case, mode, clock = start(i, j, t)
    _, mount = rig.assembly()
    if saved is None:
        raw, frame = probe.simulate(gear, mount, case, mode)
    else:
        raw, frame = saved["result"], saved["minimum"]
    m.m.rows.check(rig, case, mode, "speed", raw)
    if raw["status"] != "unseated" and raw["clock"] != clock:
        raise ValueError("Wrong register")
    if i == score.CENTER and (name, j, t) in old and encode(raw) != encode(old[name, j, t]):
        raise ValueError("Changed historical trajectory")
    trial = dict(key=[t, name, 0, 0, "speed", "cold_reverse"], result=raw)
    spec = dict(m.f.settings(), loads_pN_nm=[score.LOADS[i]])
    grade = m.scoring.g.measure(trial, spec, gear.follower.inertia)
    nearest = probe.inspect(gear, mount, raw, frame)
    row = dict(
        key=list(key),
        result=raw,
        minimum=frame,
        closest=nearest,
        variable_tooth=locate(gear, name, nearest),
        ok=grade["ok"],
        blocked=grade["blocked"],
    )
    if saved is not None and encode(saved) != encode(row):
        raise ValueError("Different launch or contact reconstruction")
    return row


def control():
    cfg = score.settings()
    _, first, nominal = references(cfg)
    plan = dict(controls=score.controls(first))
    controls = previous(plan, nominal)
    _, identity = m.identity(True)
    if nominal["kernels"] != identity["kernels"]:
        raise ValueError("Changed comparison kernel")
    for name, j, t in controls:
        gear, _ = outline(name)
        launch(gear, name, (score.CENTER, j, t), controls)
    print("Reproduced", len(controls), "old launch records at 925", flush=True)


def group(w, old, reverse, saved=None):
    if saved is not None and len(saved) != len(score.GRID):
        raise ValueError("Incomplete gear")
    gear, _ = outline(w)
    jobs = list(enumerate(score.GRID))
    if reverse:
        jobs.reverse()
    rows = [launch(gear, w, key, old, None if saved is None else saved[j]) for j, key in jobs]
    return rows[::-1] if reverse else rows


def path(root, phase, w):
    m.p.number(w)
    if phase not in m.PHASES or root.is_symlink() or (root / phase).is_symlink():
        raise ValueError("Invalid group")
    dest = root / phase / (w + ".json.gz")
    if dest.is_symlink():
        raise ValueError("Invalid group path")
    return dest


def load(root, phase, w, stamp):
    data = m.common.read(path(root, phase, w), ONE)
    if encode(data) != encode(dict(phase=phase, study=stamp, name=w, records=data["records"])):
        raise ValueError("Different trajectory group")
    return data["records"]


def inventory(root, phase, names):
    expected = {path(root, phase, w).name for w in names}
    directory = root / phase
    if not directory.is_dir() or {p.name for p in directory.iterdir()} != expected:
        raise ValueError("Unexpected group inventory")


def run(phase, root, pin, workers, reserve):
    if (
        phase not in m.PHASES
        or type(workers) is not int
        or not 1 <= workers <= 8
        or root.is_symlink()
        or (root / phase).is_symlink()
        or phase == m.PHASES[0]
        and (root / m.PHASES[1]).exists()
    ):
        raise ValueError("Check workers and phase")
    plan, study, old = prepare(pin, True)
    names = score.names(plan)
    repeat = phase == m.PHASES[1]
    stamp = d.stamp(study)
    if repeat:
        inventory(root, m.PHASES[0], names)
        names.reverse()
    (root / phase).mkdir(parents=True, mode=0o700, exist_ok=True)
    m.f.budget(root, reserve, 75_000_000)
    variable()

    def process(w):
        dest = path(root, phase, w)
        if not dest.exists():
            m.f.budget(root, reserve, ONE * workers)
            rows = group(w, old, repeat)
            m.common.save(dest, dict(phase=phase, study=stamp, name=w, records=rows), ONE)
        saved = load(root, phase, w, stamp)
        if repeat and encode(saved) != encode(load(root, m.PHASES[0], w, stamp)):
            raise ValueError("Order check failed")
        return sum(row["result"]["steps"] for row in saved)

    steps = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, n in enumerate(pool.map(process, names), 1):
            steps += n
            if i % 4 == 0:
                print(phase, i, "of", len(names), "gears", steps, "steps", flush=True)
    inventory(root, phase, names)


def collect(root, study, plan):
    if root.is_symlink() or {p.name for p in root.iterdir()} != set(m.PHASES):
        raise ValueError("Incomplete run")
    names = score.names(plan)
    for phase in m.PHASES:
        inventory(root, phase, names)
    tag = d.stamp(study)
    records = {}
    for w in names:
        a, b = [load(root, p, w, tag) for p in m.PHASES]
        if encode(a) != encode(b):
            raise ValueError("Repeat mismatch")
        records[w] = a
    return records


def evaluate(data, plan, study, old):
    names = score.names(plan)
    if set(data) != set(names):
        raise ValueError("Drawings differ")
    checks = {}
    steps = 0
    failures = Counter()
    closest = Counter()
    drawings = {}
    for w in names:
        drawings[w] = outline(w)[1]
        rows = group(w, old, False, data[w])
        for row in rows:
            key = tuple(row["key"])
            checks[w, *key] = row["ok"]
            steps += row["result"]["steps"]
            failures.update(row["result"]["failed"])
            if row["blocked"]:
                failures["supply"] += 1
            code = row["variable_tooth"]
            closest[
                "unseated" if row["closest"] is None else "shared" if code is None else str(code)
            ] += 1
    return dict(
        **study,
        recorded=len(checks),
        repeated=len(checks),
        integration_steps=steps,
        old_matches=len(old),
        payload=d.stamp(data),
        drawings=drawings,
        failures=dict(failures),
        nearest_by_tooth=dict(closest),
        **score.summary(checks, plan),
    )


def archive(phase, root, pin, reserve):
    recording = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or p.exists() == recording for p in (OUT, RAW)
    ):
        raise ValueError("Choose a new record or replay a completed trial")
    plan, study, old = prepare(pin, False)
    data = m.common.read(RAW, LIMIT) if phase == "check" else collect(root, study, plan)
    summary = evaluate(data, plan, study, old)
    if recording:
        m.f.budget(RAW.parent, reserve, LIMIT * 2)
        m.common.save(RAW, data, LIMIT)
    if phase != "check" and encode(m.common.read(RAW, LIMIT)) != encode(data):
        raise ValueError("Different exported records")
    result = dict(**summary, archive=digest(RAW))
    m.q.write_once(OUT, encode(result), not recording)
    print(
        OUT, digest(OUT), result["recorded"], result["primary"], len(result["all_five"]), flush=True
    )
    return result
