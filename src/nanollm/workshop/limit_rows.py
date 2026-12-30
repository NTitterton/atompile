"""Construct the load tables and retrieve only the named original-order states."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import limit_states as st
from atompile.fetch import digest

from . import five_loads as f
from . import signal_rows as earlier
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT, compressed, encoded

a, p = st.a, earlier.p
table = earlier.table
PLAN_NAMES = dict(
    opposed="opposed-loads-plan",
    paths="load-paths-plan",
    service="service-loads-plan",
    sharing="shared-load-plan",
    bounds="shared-load-bounds",
    arcs="rim-arcs-plan",
)
FILES = dict(
    opposed="opposed-loads",
    paths="load-paths",
    service="service-loads",
    threshold="rim-thresholds",
    precision="torque-precision",
    conditioned="conditioned-rim",
)
PLANS = pa.schema(dict(name=TEXT, sha256=TEXT, content=TEXT))
PROPOSALS = pa.schema(
    dict(
        method=TEXT,
        seed=LONG,
        id=INT,
        parent=INT,
        status=TEXT,
        target_percent=INT,
        carbon_sha256=TEXT,
        removed=pa.list_(INT),
        mass_mDa=LONG,
        k_A2=pa.list_(FLOAT),
        proposal_json=TEXT,
    )
)
TRIALS = pa.schema(
    dict(
        study=TEXT,
        level=TEXT,
        gear=TEXT,
        drawing=TEXT,
        pair_mDa=LONG,
        first_state=INT,
        saved=INT,
        record_json=TEXT,
    )
)
LOADS = pa.schema(
    dict(
        gear=TEXT,
        level=TEXT,
        axis=TEXT,
        torque_pN_nm=INT,
        shares=pa.list_(LONG),
        status=TEXT,
        actual_pN_nm=FLOAT,
        deflection_mdeg=FLOAT,
        prediction_mdeg=FLOAT,
        margin_mdeg=FLOAT,
        returned=BOOL,
        passed=BOOL,
    )
)
STATES = pa.schema(dict(gear=TEXT, level=TEXT, step=TEXT, phase=TEXT, **earlier.FIELDS))


def documents(keys=a.PLANS):
    for key in keys:
        file = p.R / (PLAN_NAMES[key] + ".json")
        if file.is_symlink() or not file.is_file():
            raise ValueError("Missing load plan")
        yield dict(name=key, sha256=digest(file), content=file.read_bytes().decode())


def proposals():
    file = p.R / "load-paths-search.json.gz"
    if digest(file) != p.report(PLAN_NAMES["paths"])["search"]:
        raise ValueError("Changed search history")
    for key, run in sorted(compressed(file, 35000000).items()):
        if key != run["arm"] + "." + str(run["seed"]):
            raise ValueError("Different search")
        for item in run["rows"]:
            yield dict(
                method=run["arm"],
                proposal_json=encoded(item),
                **{k: item.get(k) for k in PROPOSALS.names if k not in ("method", "proposal_json")},
            )


def rotor(name, part, mass):
    row = dict(
        gear=name,
        pair_mDa=mass,
        atomic_numbers=part.atoms.numbers.tolist(),
        positions_angstrom=part.atoms.xyz.tolist(),
        bond_index=np.asarray(part.bonds).tolist(),
    )
    return dict(drawing=a.signals.identity(row), **row)


def bodies(docs):
    """One unmodified S8 and three linked sets of H16 followers."""
    driver, body = f.c.stock()
    driver_mass = f.c.mass(driver.atoms)
    stock = {"S8": rotor("S8", driver, driver_mass)}
    fleet = f.fleet()
    for name in a.op.BODIES:
        rig = fleet[name]
        data = f.describe(rig)
        if docs["opposed"]["roster"][name] != data:
            raise ValueError("Changed opposed control")
        stock[name] = rotor(name, rig.machine.follower, data["mass_mDa"])
    for name, proposal in sorted(docs["paths"]["nominees"].items()):
        ids = proposal["removed"]
        gear = body.build(ids)
        trial = f.Rig(name, f.parts.Mesh(driver, gear.part))
        data = f.describe(trial)
        if (
            f.c.stamp(ids) != name
            or proposal["caps"] != len(gear.caps)
            or docs["paths"]["roster"][name] != data
        ):
            raise ValueError("Changed free or circular cut")
        stock[name] = rotor(name, gear.part, data["mass_mDa"])
    for item in earlier.bodies():
        name = item["gear"]
        if name in a.rt.CENTERS:
            raw = docs["arcs"]["roster"][name]
            if item["pair_mDa"] != raw["pair_mDa"] or len(item["atomic_numbers"]) != raw["atoms"]:
                raise ValueError("Changed boundary trial")
            stock[name] = item
    if len(stock) != 18:
        raise ValueError("Incomplete rotor table")
    return stock


def measurements(study):
    file = p.R / (FILES[study] + ".json.gz")
    report = p.report(FILES[study])
    if digest(file) != report["raw"]:
        raise ValueError("Wrong measurement ledger")
    return compressed(file, 16000000)


def entries(study, raw):
    if study == "service":
        for level in a.service.LEVELS:
            for name, item in sorted(raw[level].items()):
                yield level, name, item
    elif study == "precision":
        yield None, a.precision.NAME, raw
    else:
        for name, item in sorted(raw.items()):
            yield None, name, item


def trials(study, raw, stock):
    offset = 0
    for level, name, item in entries(study, raw):
        gear = stock[name]
        saved = sum(s["record"] is not None for *_, s in st.sequence(study, item))
        yield dict(
            study=study,
            level=level,
            gear=name,
            drawing=gear["drawing"],
            pair_mDa=gear["pair_mDa"],
            first_state=offset,
            saved=saved,
            record_json=encoded(item),
        )
        offset += saved


def series(study, docs, stock):
    parent = {"service": "opposed", "conditioned": "opposed", "precision": "threshold"}.get(study)
    raw = measurements(study)
    grade = a.observations(study, docs, raw, measurements(parent) if parent else None)
    expected = p.report(FILES[study])
    if any(expected[k] != v for k, v in grade.items()):
        raise ValueError("Different torque grades")
    if study == "conditioned":
        pin = digest(p.C / "conditioned-rim.json")
        if (
            expected["source"] != digest(p.R / "opposed-loads.json")
            or expected["rules"] != pin
            or any(item["plan"] != pin for item in raw.values())
        ):
            raise ValueError("Wrong preparation history")
    if study in ("opposed", "paths", "service"):
        pin = digest(p.R / (PLAN_NAMES[study] + ".json"))
        if expected["plan"] != pin or any(v["plan"] != pin for _, _, v in entries(study, raw)):
            raise ValueError("Wrong load assessment")
    return (
        table(trials(study, raw, stock), TRIALS),
        table(a.load_rows(study, docs, raw, grade), LOADS),
    )


def reference(trial, doc, label):
    study, gear = trial["study"], trial["gear"]
    folder = Path(FILES[study])
    if study == "precision":
        return folder / "first" / (label + ".bin")
    if study == "threshold" and label == "zero":
        folder = Path("rim-arcs")
    if study == "service":
        folder /= trial["level"]
        if label != "zero":
            name = label.removesuffix(".off")
            probe = doc["loads"][name]["record"]
            suffix = ".off" if label.endswith(".off") else ""
            label = name[:2] + "/" + str(probe["nominal_pN_nm"]) + suffix
    return folder / "first" / gear / (label + ".bin")


def arrays(root, records, stock):
    for trial in records.to_pylist():
        gear = trial["gear"]
        doc = json.loads(trial["record_json"])
        for label, phase, _, _, item in st.sequence(trial["study"], doc):
            if item["record"] is None:
                continue
            rel = reference(trial, doc, label)
            values = earlier.static(root, rel, stock[gear], item["record"])
            yield dict(gear=gear, level=trial["level"], step=label, phase=phase, **values)
