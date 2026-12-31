"""Publish measured command histories and verify them against the two original experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile import startup_readings as api
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import beam, dynamics, parts, turn_live
from nanollm.rival import package

from . import mesh_archive as mesh
from . import sparse_feedback as controller
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

NAME = api.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/startup-readings.md")
RECEIPT = Path("reports/startup-readings-dataset.json")
PROOF = Path("reports/startup-readings-audit.json")
RULES = ("start-angle", "torque-rise", "startup-feedback", "sparse-feedback")
RAW = ("startup-feedback", "sparse-feedback")
REPORTS = (
    "service-motion",
    "trim-drive",
    "exchange-drive",
    "start-angle-plan",
    "startup-signal",
    *RAW,
)
MODULES = (
    api,
    api.fb,
    api.slow,
    api.tolerance,
    api.motion,
    api.fb.start,
    api.fb.rise,
    api.peaks,
    api.peaks.loaded_gears,
    api.peaks.gear_states,
    api.joined,
    controller,
    controller.fast,
    controller.fast.earlier,
    controller.gov,
    parts,
    beam,
    dynamics,
    mesh,
    mesh.base,
    mesh.rim_archive,
    package,
    turn_live,
)
PLANS = pa.schema(dict(name=TEXT, sha256=TEXT, content=TEXT))
START = pa.schema(
    dict(
        start=INT,
        drawing=TEXT,
        position=INT,
        step=TEXT,
        direction=TEXT,
        driver_index=INT,
        mount=INT,
        register=INT,
        dt_ps=FLOAT,
        driver_rad=FLOAT,
        follower_rad=FLOAT,
        phase_teeth=FLOAT,
        driver_target_rad_ps=FLOAT,
        motor_pN_nm=INT,
        brake_pN_nm=INT,
        settings_json=TEXT,
    )
)
REFERENCE = pa.schema(
    dict(
        drawing=TEXT,
        step=TEXT,
        position=INT,
        drive=TEXT,
        direction=TEXT,
        ok=BOOL,
        mean_torque_pN_nm=FLOAT,
        grade_json=TEXT,
    )
)
COMMON = dict(
    id=INT,
    start=INT,
    drawing=TEXT,
    position=INT,
    direction=TEXT,
    step=TEXT,
    profile=TEXT,
    dt_ps=FLOAT,
    motor_pN_nm=INT,
    steps=LONG,
    trace_sha256=TEXT,
)
VERDICT = pa.schema(
    dict(
        **COMMON,
        ok=BOOL,
        blocked=BOOL,
        status=TEXT,
        failures=pa.list_(TEXT),
        supply_eV=FLOAT,
        input_eV=FLOAT,
        net_eV=FLOAT,
        brake_eV=FLOAT,
        delivery=FLOAT,
        elapsed_ps=FLOAT,
        mean_torque_pN_nm=FLOAT,
        impulse_pN_nm_ps=FLOAT,
        peak_nN=FLOAT,
        peak_ps=FLOAT,
        phase_teeth=FLOAT,
        gap_ratio=FLOAT,
        intervals=INT,
        decisions=INT,
        metrics_json=TEXT,
    )
)
TRACE = pa.schema(dict(**COMMON, **{k: pa.list_(FLOAT) for k in api.READINGS}))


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


def table(items, schema):
    pool = list(items)
    if not pool or any(set(x) != set(schema.names) for x in pool):
        raise ValueError("Different table columns")
    return pa.Table.from_pylist(pool, schema=schema)


def drawings(meshes):
    def entry(name, rotor):
        z, x = rotor.atoms.numbers, rotor.atoms.xyz
        item = dict(
            id=name,
            teeth=rotor.teeth,
            geometry_sha256=api.SHAPES[name][1],
            atomic_numbers=z.tolist(),
            positions_angstrom=x.tolist(),
            bond_index=rotor.bonds.tolist(),
            anchors=np.flatnonzero((z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10)).tolist(),
        )
        api.rotor(item)
        return item

    control = entry("S8", meshes[api.fb.TRAIN[0]].driver)
    items = [control]
    for name in tuple(api.SHAPES)[1:]:
        if entry("S8", meshes[name].driver) != control:
            raise ValueError("The input rotor changed")
        items.append(entry(name, meshes[name].follower))
    return table(items, mesh.PARTS)


def plan():
    entries = []
    docs = {}
    for k, name in api.PLANS.items():
        f = sources()[name + ".json"]
        if f.is_symlink():
            raise ValueError("Use standard reports")
        text = f.read_bytes().decode()
        docs[k] = json.loads(text)
        entries.append(dict(name=k, sha256=digest(f), content=text))
    return docs, table(entries, PLANS)


def one_split(split, expected, measurements, angles, signal):
    setups = []
    launches = []
    histories = []
    for i, (k, trial) in enumerate(zip(api.KEYS[split], measurements, strict=True)):
        items = trial["rows"]
        if trial["key"] != list(k) or set(items) != set(api.PROFILES[split]):
            raise ValueError("Trial order or population changed")
        if any(v != expected[k][name] for name, v in items["step"]["result"].items()):
            raise ValueError("Different original trajectory")
        phase = angles[k[0]][k[1]]["equilibria"][0]
        setting = api.start(i, k, expected[k], phase)
        setups.append(setting)
        for profile in api.PROFILES[split]:
            outcome, trace, _ = api.pack(len(launches), setting, profile, items[profile], signal)
            launches.append(outcome)
            histories.append(trace)
    return [
        ("starts", split, table(setups, START)),
        ("launches", split, table(launches, VERDICT)),
        ("readings", split, table(histories, TRACE)),
    ]


def make(runner):
    docs, plans = plan()
    inputs, earlier, expected, meta, signal = runner.prepare(False)
    reports = docs["original"], docs["result"]
    if (
        meta["source"] != digest(runner.fast.OUT)
        or signal != docs["signal"]["commands"]
        or any(docs["result"][k] != v for k, v in meta.items())
    ):
        raise ValueError("Changed source or command sequence")
    pools = []
    for path, doc, job in zip(
        (runner.fast.RAW, runner.RAW), reports, (runner.fast, runner), strict=True
    ):
        if path.is_symlink() or digest(path) != doc["archive"]:
            raise ValueError("Changed raw controller measurements")
        rows = runner.store.read(path, runner.store.LIMIT)
        if runner.hash_of(rows) != doc["payload"]:
            raise ValueError("Different controller archive")
        recalculated = job.evaluate(rows, earlier, expected, signal)
        if any(api.encode(doc[k]) != api.encode(v) for k, v in recalculated.items()):
            raise ValueError("Changed source grades")
        pools.append(rows)
    combined = []
    for earlier_run, later_run in zip(*pools, strict=True):
        if earlier_run["key"] != later_run["key"] or set(earlier_run["rows"]) & set(
            later_run["rows"]
        ):
            raise ValueError("Conflicting launch keys")
        combined.append(
            dict(key=earlier_run["key"], rows={**earlier_run["rows"], **later_run["rows"]})
        )
    out = [
        ("rotors", "geometry", drawings(inputs.meshes)),
        ("plans", "settings", plans),
        ("reference", "practice", table(api.reference_rows(earlier), REFERENCE)),
    ]
    for split, observed in (("calibration", docs["signal"]["groups"]), ("practice", combined)):
        out.extend(one_split(split, expected, observed, docs["seats"]["scans"], signal))
    return out


def simulate(shapes, setup, profile, signal):
    """Use only the original drawing, starting conditions and command rule."""

    def body(key, teeth):
        item = shapes[key]
        return parts.Rotor(key, teeth, parts.Atoms(item.z, item.x), item.bonds, NAME)

    src = json.loads(setup["settings_json"])
    key = tuple(setup[k] for k in ("drawing", "position", "step", "direction"))
    if setup != api.start(setup["start"], key, src, setup["phase_teeth"]):
        raise ValueError("Different starting conditions")
    a = body("S8", 8)
    if setup["driver_index"]:
        a = beam.reorient(a, setup["driver_rad"])
    b = body(setup["drawing"], 16)
    for name, rotor in (("driver", a), ("follower", b)):
        api.fb.close(src[name + "_inertia_ev_ps2"], rotor.inertia * dynamics.INERTIA_CONVERSION)
    implementation = controller.fast if profile in api.fb.PROFILES else controller
    api.fb.fixed("frozen", signal)
    history, tape = implementation.drive(parts.Mesh(a, b), src, profile, signal)
    if profile == "step":
        src.update(controller.fast.torque.metrics(history[:, :14], src))
    row = controller.fast.record(history, tape, "step" if profile == "step" else "frozen", src)
    return row


def prepare(dest, runner):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, content in make(runner):
        package.store(pkg, name, split, split, content)
    if pkg.totals != api.sizes():
        raise ValueError("Unexpected motor archive inventory")
    pkg.finish(
        CARD, "AtomPile Startup Readings", "launches", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=api.sizes(),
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
        mesh.rim_archive.same(db, name, split, content)
    return dict(dataset=sha, counts=db.counts, **details(), **api.replay(db))
