"""Assemble the public comparison of matched shaft installations and longer drives."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import shaft_trials as api
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import beam, dynamics, parts, turn_live
from nanollm.rival import package

from . import common_drive as solver
from . import indexed_archive as indexed
from . import reading_archive as earlier
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

d = api.drive
NAME = api.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/shaft-trials.md")
RECEIPT = Path("reports/shaft-trials-dataset.json")
PROOF = Path("reports/shaft-trials-audit.json")
RULES = ("common-drive",)
REPORTS = RAW = ("common-drive-mounts", "common-drive")
MODULES = tuple(
    dict.fromkeys(
        (
            api,
            d,
            api.balance,
            d.control,
            d.base,
            d.base.seat,
            d.control.spacing,
            d.brake,
            api.readings,
            api.geometry,
            api.bodies,
            api.joined,
            solver,
            solver.history,
            earlier,
            indexed,
            indexed.earlier,
            beam,
            dynamics,
            parts,
        )
    )
)
table = earlier.table
START = pa.schema(
    dict(
        id=INT,
        drawing=TEXT,
        position=INT,
        direction=TEXT,
        step=TEXT,
        dt_ps=FLOAT,
        arm=TEXT,
        placement=INT,
        span_A=FLOAT,
        axial_A=FLOAT,
        register=INT,
        driver_rad=FLOAT,
        profile=TEXT,
        windows=INT,
        motor_pN_nm=INT,
        brake_pN_nm=INT,
        settings_json=TEXT,
    )
)
TRIAL = pa.schema(
    dict(
        id=INT,
        passed=BOOL,
        first_passed=BOOL,
        status=TEXT,
        failed_window=INT,
        faults=pa.list_(TEXT),
        steps=LONG,
        credit_eV=FLOAT,
        supply_eV=FLOAT,
        torque_pN_nm=FLOAT,
        uniform_eV=FLOAT,
        release_json=TEXT,
        record_json=TEXT,
    )
)
SIGNAL = pa.schema(dict(id=INT, **{k: pa.list_(FLOAT) for k in api.readings.READINGS}))
INTERVAL = pa.schema(
    dict(
        id=INT,
        window=INT,
        measured=BOOL,
        passed=BOOL,
        status=TEXT,
        elapsed_ps=FLOAT,
        steps=LONG,
        driver_turns=FLOAT,
        follower_turns=FLOAT,
        speed=FLOAT,
        late_speed=FLOAT,
        ratio=FLOAT,
        gap=FLOAT,
        peak_phase_teeth=FLOAT,
        peak_nN=FLOAT,
        brake_eV=FLOAT,
        supply_eV=FLOAT,
        motion_faults=pa.list_(TEXT),
    )
)
MATCH = pa.schema(
    dict(
        drawing=TEXT,
        arm=TEXT,
        position=INT,
        direction=TEXT,
        coarse_id=INT,
        fine_id=INT,
        primary=BOOL,
        robust=BOOL,
        passed=BOOL,
        disagreed=BOOL,
        credit_eV=FLOAT,
    )
)
PLACEMENT = pa.schema(
    dict(
        drawing=TEXT,
        placement=INT,
        span_A=FLOAT,
        axial_A=FLOAT,
        rank=INT,
        selected=BOOL,
        passing=INT,
        two_way=INT,
        credit_eV=FLOAT,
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
    for label, name in api.PLANS.items():
        path = sources()[name + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Use the original study reports")
        plans.append(dict(name=label, sha256=digest(path), content=path.read_bytes().decode()))
    docs = {r["name"]: json.loads(r["content"]) for r in plans}
    pins = {r["name"]: r["sha256"] for r in plans}
    return api.require(docs, pins), table(plans, earlier.PLANS)


def rotors(env, rules):
    records = [indexed.part("S8", env.pairs[d.BASE].driver)]
    api.body(records[0], rules["driver"])
    for name in d.NAMES:
        mesh = env.pairs[name]
        if indexed.part("S8", mesh.driver) != records[0]:
            raise ValueError("Different input rotor")
        records.append(indexed.part(name, mesh.follower))
        api.body(records[-1], rules["followers"][name])
    return table(records, indexed.ROTOR)


def one_split(split, doc, payload, runner, env, prior):
    stage = api.SPLIT[split]
    choices = None if split == "calibration" else doc["selection"]
    grader = runner.start if choices is None else runner
    header = grader.header(env, stage, doc["selection_sha256"])
    fresh = grader.evaluate(env, stage, choices, payload, prior)
    if doc != dict(**header, **fresh, archive=doc["archive"], payload=runner.fingerprint(payload)):
        raise ValueError("Different choices, scores or stage identity")
    grades = {}
    setup, trials, signals, intervals = [], [], [], []
    for item in payload:
        n, arm, j, step = item["key"]
        span, axial, _, _ = d.location(n, arm, choices)
        for way in d.DIRECTIONS:
            key = (*item["key"], way)
            i = len(setup)
            mesh, src = runner.start.fixture(env, n, j, step, way, span, axial)
            start = api.setting(i, key, choices, src, mesh.follower.inertia)
            t, h, series, score = api.separate(
                start, item["release"], item["rows"][way], mesh.follower.inertia
            )
            setup.append(start)
            trials.append(t)
            signals.append(h)
            intervals.extend(series)
            grades[key] = i, score
    yield "starts", split, table(setup, START)
    yield "trials", split, table(trials, TRIAL)
    yield "signals", split, table(signals, SIGNAL)
    yield "intervals", split, table(intervals, INTERVAL)
    if choices is None:
        yield "placements", split, table(api.ranks(doc), PLACEMENT)
    else:
        yield "matched", split, table(api.pairs(grades), MATCH)


def make(runner):
    docs, plan = plans()
    env = runner.start.prepare(False)
    yield "plans", "settings", plan
    yield "rotors", "geometry", rotors(env, docs["rules"])
    prior = None
    for split, stage in api.SPLIT.items():
        path = runner.OUTPUTS[stage].with_suffix(".json.gz")
        doc = docs[split]
        if path.is_symlink() or digest(path) != doc["archive"]:
            raise ValueError("Different shaft measurements")
        payload = runner.store.read(path, runner.ARCHIVE)
        yield from one_split(split, doc, payload, runner, env, prior)
        prior = payload


def simulate(shapes, start, selection=None):
    """Recompute an equilibrium and a full drive from the rotor and request tables only."""

    def rotor(n, teeth):
        item = shapes[n]
        return parts.Rotor(n, teeth, parts.Atoms(item.z, item.x), item.bonds, NAME)

    name = start["drawing"]
    a, b = rotor("S8", 8), rotor(name, 16)
    arm = start["placement"] if selection is None else start["arm"]
    key = name, arm, start["position"], start["step"], start["direction"]
    src = json.loads(start["settings_json"])
    if start != api.setting(start["id"], key, selection, src, b.inertia):
        raise ValueError("Changed settings")
    if start["driver_rad"]:
        a = beam.reorient(a, start["driver_rad"])
    for part, label in ((a, "driver"), (b, "follower")):
        d.control.close(part.inertia * dynamics.INERTIA_CONVERSION, src[label + "_inertia_ev_ps2"])
    mesh = parts.Mesh(a, b)
    release = solver.equilibrium(mesh, src)
    row = solver.solve(mesh, src, solver.inspect(release), start["profile"], start["windows"])
    return release, row


def prepare(dest, runner):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, content in make(runner):
        package.store(pkg, name, split, split, content)
    if pkg.totals != api.SIZES:
        raise ValueError("Unexpected Shaft Trials inventory")
    pkg.finish(
        CARD, "AtomPile Shaft Trials", "starts", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=api.SIZES,
        card=digest(CARD),
        **details(),
    )


def check(folder, sha, runner, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(f) for k, f in sources().items()):
            raise ValueError("Different source reports")
    db = api.evidence(folder, sha256=sha)
    for name, split, content in make(runner):
        indexed.earlier.same(db, name, split, content)
    return dict(dataset=sha, counts=db.counts, **details(), **api.replay(db))
