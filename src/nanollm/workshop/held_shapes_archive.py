"""Package the measurements of all nominated drawings and their new AIREBO states."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import held_shapes as api
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import flexible_finals as lab
from . import mesh_archive as old
from .body_archive import TEXT

q, t, base = api.q, lab.t, old.base
NAME = api.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/held-shapes.md")
RECEIPT = Path("reports/held-shapes-dataset.json")
PROOF = Path("reports/held-shapes-audit.json")
MAT = Path("reports/loaded-mesh-dataset.json")
CHUNK = 8
TASK = pa.schema(
    dict(
        protocol_json=TEXT,
        base_json=TEXT,
        plan_json=TEXT,
        report_json=TEXT,
        prior_sha256=TEXT,
        report_sha256=TEXT,
    )
)
OBS = pa.schema([*old.REQUESTS, pa.field("source_key", TEXT)])
MODS = (
    api,
    q,
    q.mesh,
    lab,
    lab.forces,
    t,
    t.pair,
    t.pair.solve,
    t.scan,
    t.scan.p,
    t.scan.t,
    t.scan.m,
    lab.two,
    lab.eight,
    api.mesh,
    api.mesh_state,
    api.gear_states,
    old,
    old.rim_archive,
    base,
    turn_live,
    package,
)


def sources():
    reports = (
        q.PLAN,
        q.REPORT,
        q.OLD,
        q.CONTROL,
        q.PROOF,
        MAT,
        lab.two.OUT,
        lab.eight.e.RESULTS,
        Path("sources/catalog.json"),
        Path("sources/objects.csv"),
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
    )
    return {**{"rules-" + p.name: p for p in (q.SPEC, q.BASE)}, **{p.name: p for p in reports}}


def details():
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(v) for k, v in sources().items()},
        scripts={v.__name__: digest(Path(v.__file__)) for v in MODS},
        raw={k.name: digest(k) for k in (q.RAW, t.RAW)},
    )


def rotors(plan):
    parts = {}
    for w in q.drawings(plan["roles"]):
        mesh, code = lab.geometry(w)
        if code != plan["drawings"][w] or code["driver"] != plan["drawings"][q.UNIFORM]["driver"]:
            raise ValueError("Wrong pair identity")
        parts["S8"] = mesh.driver
        parts[w] = mesh.follower
    rows = []
    for name, part in parts.items():
        z, x = part.atoms.numbers, part.atoms.xyz
        row = dict(
            id=name,
            geometry_sha256=t.d.f.signature(part),
            teeth=part.teeth,
            atomic_numbers=z.tolist(),
            positions_angstrom=x.tolist(),
            bond_index=part.bonds.tolist(),
            anchors=np.flatnonzero((z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10)).tolist(),
        )
        api.body(row)
        rows.append(row)
    return pa.Table.from_pylist(rows, schema=old.PARTS)


def table(plan, entries, refs, base_cfg):
    rows = []
    offset = 0
    for case, item in q.join(plan, entries, refs):
        row = api.measurement(case, item, base_cfg, offset)
        rows.append(row)
        offset += int(row["offset"] is not None)
    return pa.Table.from_pylist(rows, schema=OBS)


def make():
    pin = digest(q.PLAN)
    plan, refs = lab.locked(pin)
    new = t.read(q.RAW)
    doc = lab.report(plan, pin, new, refs, digest(q.RAW))
    if api.encode(doc) != q.REPORT.read_bytes() or base.read(MAT)["sha256"] != api.PRIOR:
        raise ValueError("Incorrect record or historical manifest")
    row = dict(
        protocol_json=q.SPEC.read_text(),
        base_json=q.BASE.read_text(),
        plan_json=q.PLAN.read_text(),
        report_json=q.REPORT.read_text(),
        prior_sha256=api.PRIOR,
        report_sha256=digest(q.REPORT),
    )
    _, _, cfg = api.read_task(row)
    return doc, [
        ("task", api.PART, pa.Table.from_pylist([row], schema=TASK)),
        ("rotors", "geometry", rotors(plan)),
        ("measurements", api.PART, table(plan, new, refs, cfg)),
    ]


def states(root, requests):
    """Stream the fresh endpoints. Keep historical state hashes and source keys in the main table."""
    if root.is_symlink():
        raise ValueError("Unexpected state directory")
    root = root.resolve(strict=True)
    records = []
    count = 0
    for row in requests.to_pylist():
        if row["offset"] is None:
            continue
        key = row["key"]
        if row["source_key"] is not None or row["offset"] != count or Path(key).name != key:
            raise ValueError("Invalid endpoint order or path")
        file = root / key / "state.bin"
        if file.resolve(strict=True) != file or not file.is_relative_to(root):
            raise ValueError("Unexpected path to atom arrays")
        raw = t.read_checked(file, q.SITES * 48)
        data = api.gear_states.array(q.SITES, raw, row["state_sha256"])
        records.append(
            dict(
                key=key,
                panel=api.PART,
                state_sha256=row["state_sha256"],
                positions_angstrom=data[:, :3].tolist(),
                forces_eV_A=data[:, 3:].tolist(),
            )
        )
        count += 1
        if len(records) == CHUNK:
            yield pa.Table.from_pylist(records, schema=old.STATES)
            records.clear()
    if records:
        yield pa.Table.from_pylist(records, schema=old.STATES)


def prepare(dest, root):
    doc, groups = make()
    pkg = Package(dest, link_large=True)
    for name, source in sources().items():
        pkg.add(source, "provenance/" + name)
    for title, part, table in groups:
        package.store(pkg, title, part, part, table)
    requests = groups[-1][2]
    for index, block in enumerate(states(root, requests)):
        package.store(pkg, "states", api.PART, f"poses-{index:03d}", block)
    expected = api.counts(len(doc["results"]["coverage"]), doc["audited"])
    if not doc["audited"] or pkg.totals != expected:
        raise ValueError("Different state or rotor counts")
    pkg.finish(
        CARD, "AtomPile Held Shapes", "measurements", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=expected,
        card=digest(CARD),
        **details(),
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(src) for k, src in sources().items()):
            raise ValueError("Different pose sources")
    db = api.evidence(folder, sha256=sha)
    doc, groups = make()
    for name, part, table in groups:
        old.rim_archive.same(db, name, part, table)
    grade = api.grade(db)
    count = api.check_endpoints(db)
    if count != doc["audited"] or count * api.q.SITES != doc["measured"]["atom_records"]:
        raise ValueError("Missing relaxed atoms")
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        **grade,
        checked=count,
        new_atom_records=count * api.q.SITES,
        linked_reference=api.PRIOR,
    )
