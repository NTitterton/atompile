"""Assemble Light Machines from the signed force summaries and repeated drive records."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import light_machines as m
from atompile import light_replay as replay
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import cut_archive as cuts
from . import light_drive
from . import shaft_archive as reference
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

r, d = m.rule, m.d
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/light-machines.md")
RECEIPT = Path("reports/light-machines-dataset.json")
PROOF = Path("reports/light-machines-audit.json")
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
REPORTS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(
    v
    for k, v in m.PLANS.items()
    if k.endswith(("_run", "_loads")) or k in ("confirmation", "calibration")
)
MODULES = tuple(
    dict.fromkeys(
        (
            m,
            replay,
            r,
            r.cut,
            r.cut.edge,
            r.tests,
            r.tests.p,
            m.recipe,
            m.parts,
            cuts,
            reference,
            light_drive,
            light_drive.study,
            *reference.MODULES,
        )
    )
)
table = reference.table
CANDIDATE = pa.schema(
    dict(
        panel=TEXT,
        drawing=TEXT,
        rank=INT,
        selected=BOOL,
        mass_mDa=LONG,
        carbon_sha256=TEXT,
        follower_sha256=TEXT,
        removed=pa.list_(INT),
        successes=INT,
        valid=INT,
        returns=INT,
        passed=BOOL,
        margin_mdeg=FLOAT,
    )
)
STATIC = pa.schema(
    dict(
        panel=TEXT,
        drawing=TEXT,
        sign=TEXT,
        selected=BOOL,
        torque_pN_nm=INT,
        resolved=BOOL,
        returned=BOOL,
        passed=BOOL,
        result=TEXT,
        angle_mdeg=FLOAT,
        realized_pN_nm=FLOAT,
    )
)
FINALIST = pa.schema(
    dict(
        panel=TEXT,
        drawing=TEXT,
        control=BOOL,
        placement=INT,
        span_A=FLOAT,
        axial_A=FLOAT,
        mass_mDa=LONG,
        driver=TEXT,
        follower=TEXT,
        follower_atoms=INT,
        driver_diameter_A=FLOAT,
        follower_diameter_A=FLOAT,
        moment_Da_A2=FLOAT,
    )
)
MATCH = pa.schema(
    dict(
        panel=TEXT,
        drawing=TEXT,
        position=INT,
        direction=TEXT,
        coarse_id=INT,
        fine_id=INT,
        passed=BOOL,
        disagreed=BOOL,
        first_passed=BOOL,
        work_eV=FLOAT,
        uniform_eV=FLOAT,
        mean_torque_pN_nm=FLOAT,
        input_upper_eV=FLOAT,
    )
)


def sources():
    return {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in RULES},
        **{k + ".json": Path("reports") / (k + ".json") for k in REPORTS},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }


def details():
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(v) for k, v in sources().items()},
        scripts={m.__name__: digest(Path(m.__file__)) for m in MODULES},
        raw={k + ".json.gz": digest(Path("reports") / (k + ".json.gz")) for k in RAW},
    )


def plans():
    plans = []
    for label, name in m.PLANS.items():
        path = sources()[name + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Use the original study reports")
        plans.append(dict(name=label, sha256=digest(path), content=path.read_bytes().decode()))
    docs = {r["name"]: json.loads(r["content"]) for r in plans}
    pins = {r["name"]: r["sha256"] for r in plans}
    return m.require(docs, pins), table(plans, reference.earlier.PLANS)


def geometry(env, docs):
    lab, stock, _ = cuts.stock(docs)
    other = reference.indexed.part(d.BASE, env.pairs[d.BASE].follower)
    original = m.parts.Structure.read(other)
    if original.signature() != m.parts.H16:
        raise ValueError("Changed intact part")
    cohort = list(m.candidates(lab, docs))
    group = {v["drawing"]: v for v in cohort}
    if len(group) != m.N:
        raise ValueError("Repeated candidate")
    library = m.MachineSet(lab, original, group)
    yield "rotors", "geometry", table([*stock.to_pylist(), other], reference.indexed.ROTOR)
    yield "candidates", "geometry", table(cohort, CANDIDATE)
    yield "loads", "static", table(m.loads(docs), STATIC)
    yield "finalists", "geometry", table(m.finalists(library, docs), FINALIST)


def locked(runner, env, docs):
    """Replay both controls from their full comparison before taking just one arm."""
    baseline = docs["confirmation"]
    path = runner.common.OUTPUTS["confirm"].with_suffix(".json.gz")
    runner.controls(env, docs["index"]["baseline"])
    if digest(path) != baseline["archive"]:
        raise ValueError("Different reference drives")
    reference_jobs = runner.store.read(path, runner.common.ARCHIVE)
    for key, desc, mount in m.installed(docs):
        n = desc["name"]
        if key in m.PANELS:
            record = docs[key + "_pick"]
            details = docs[key + "_run"]
            archived = r.shortlist(key, details["source"])
            if record != archived:
                raise ValueError("Changed force results or carbon sites")
            runner.install(env, record, details["choice"])
            path = runner.output(key).with_suffix(".json.gz")
            if path.is_symlink() or digest(path) != details["archive"]:
                raise ValueError("Different measured launch archive")
            raw = runner.store.read(path, runner.ARCHIVE)
            original, _ = runner.score(env, record, raw)
            if details != dict(**original, archive=digest(path)):
                raise ValueError("Changed launch score")
        else:
            raw = [v for v in reference_jobs if v["key"][:2] == [n, r.ARM]]
        yield key, desc, mount, raw


def extract(env, runner, key, desc, mount, raw, start):
    n = desc["name"]
    span, axial = d.MOUNTS[mount]
    ordered = []
    driver = env.pairs[n].driver.inertia
    for want, item in zip(r.layout(n), raw, strict=True):
        if item["key"] != list(want) or set(item["rows"]) != set(d.DIRECTIONS):
            raise ValueError("Wrong launch order")
        for way in d.DIRECTIONS:
            _, _, j, step = want
            mesh, src = runner.common.fixture(env, n, j, step, way, span, axial)
            inertia = mesh.follower.inertia
            setup = replay.setting(start + len(ordered), (*want, way), mount, src, inertia, driver)
            t, h, series, _ = m.shaft.separate(setup, item["release"], item["rows"][way], inertia)
            ordered.append((setup, t, h, series))
    scores, _, stamp = replay.check(ordered, desc, mount, driver, start)
    if stamp != runner.fingerprint(raw):
        raise ValueError("Different measurement records")
    return ordered, list(replay.paired(key, n, scores))


def motions(groups):
    setup = []
    trials = []
    signals = []
    intervals = []
    matched = []
    for ordered, paired in groups:
        for s, t, h, series in ordered:
            setup.append(s)
            trials.append(t)
            signals.append(h)
            intervals.extend(series)
        matched.extend(paired)
    yield "starts", m.SPLIT, table(setup, reference.START)
    yield "trials", m.SPLIT, table(trials, reference.TRIAL)
    yield "signals", m.SPLIT, table(signals, reference.SIGNAL)
    yield "intervals", m.SPLIT, table(intervals, reference.INTERVAL)
    yield "matched", m.SPLIT, table(matched, MATCH)


def make(runner):
    docs, settings = plans()
    env = runner.environment(False)
    yield "plans", "settings", settings
    yield from geometry(env, docs)
    groups = (
        extract(env, runner, *args, 64 * i) for i, args in enumerate(locked(runner, env, docs))
    )
    yield from motions(groups)


def simulate(library, start):
    """Reintegrate a measured request from the stock tables and the launch inputs alone."""
    name = start["drawing"]
    if name not in m.CONTROLS and not library.cohort[name]["selected"]:
        raise ValueError("Use one of the seven driven wheels")
    left, right = library.pair(name)

    def rotor(label, count, p):
        atoms = reference.parts.Atoms(p.numbers, p.xyz)
        return reference.parts.Rotor(label, count, atoms, p.bonds, NAME)

    a, b = rotor("S8", 8, left), rotor(name, 16, right)
    source = json.loads(start["settings_json"])
    key = name, start["arm"], start["position"], start["step"], start["direction"]
    if start != replay.setting(start["id"], key, start["placement"], source, b.inertia, a.inertia):
        raise ValueError("Different start inputs")
    if start["driver_rad"]:
        a = reference.beam.reorient(a, start["driver_rad"])
    for part, label in ((a, "driver"), (b, "follower")):
        d.control.close(
            part.inertia * reference.dynamics.INERTIA_CONVERSION, source[label + "_inertia_ev_ps2"]
        )
    pair = reference.parts.Mesh(a, b)
    solver = reference.solver
    release = solver.equilibrium(pair, source)
    row = solver.solve(pair, source, solver.inspect(release), start["profile"], start["windows"])
    return release, row


def prepare(dest, runner):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, content in make(runner):
        package.store(pkg, name, split, split, content)
    if pkg.totals != m.SIZES:
        raise ValueError("Unexpected Light Machines inventory")
    pkg.finish(
        CARD, "AtomPile Light Machines", "candidates", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=m.SIZES,
        card=digest(CARD),
        **details(),
    )


def check(folder, sha, runner, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(f) for k, f in sources().items()):
            raise ValueError("Different source reports")
    db = m.evidence(folder, sha256=sha)
    for name, split, content in make(runner):
        reference.indexed.earlier.same(db, name, split, content)
    return dict(dataset=sha, counts=db.counts, **details(), **replay.replay(db))
