"""Signed-load measurements, explicit historical links and the newly relaxed atom arrays."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from . import flexible_finals as q
from . import gear_states, guide, mesh_state, tables
from . import loaded_gears as mesh
from .snapshot import Snapshot

NAME = "held-shapes"
ROOT = tables.DEFAULT / NAME
PRIOR = "34d92852eb9807d501ab2a2e15678b02826c90288bf0dab4f4764933b8c57a3e"
PART = "signed"
rows = mesh.rows
encode = q.d.encode


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get(NAME, {}).get("manifest")
    if not q.d.fingerprint(sha256):
        raise ValueError("Supply the trusted Held Shapes manifest")
    db = Snapshot(root, sha256=sha256)
    n = db.counts.get("rotors", {}).get("geometry", 0) - 1
    states = db.counts.get("states", {}).get(PART, 0)
    if not 3 <= n <= 6 or not 1 <= states <= 64 * (n - 2) or db.counts != counts(n, states):
        raise ValueError("Incomplete inventory for the registered finalists")
    return db


def counts(n, states):
    return dict(
        rotors=dict(geometry=1 + n),
        measurements=dict(signed=64 * n),
        task=dict(signed=1),
        states=dict(signed=states),
    )


def entry(text):
    doc = json.loads(text)
    if encode(doc).decode() != text:
        raise ValueError("Changed canonical observation")
    return doc


def read_task(row):
    cfg = json.loads(row["protocol_json"])
    base = json.loads(row["base_json"])
    plan = entry(row["plan_json"])
    doc = entry(row["report_json"])
    if (
        hashlib.sha256(row["protocol_json"].encode()).hexdigest() != q.PIN
        or hashlib.sha256(row["base_json"].encode()).hexdigest() != cfg["sources"][str(q.BASE)]
        or row["prior_sha256"] != PRIOR
        or doc["inputs"]["protocol"] != q.PIN
        or plan["protocol"] != q.PIN
        or doc["inputs"]["plan"] != q.d.stamp(plan)
        or row["report_sha256"] != q.d.stamp(doc)
        or plan["roles"] != doc["results"]["roles"]
        or doc["requests"] != len(plan["cases"])
        or doc["reused"] != 128
        or doc["new"] + doc["reused"] != doc["requests"]
        or doc["new"] != doc["replayed"]
        or doc["audited"] != doc["rechecked"]
        or doc["audited"] != doc["measured"]["states"]
        or set(plan["drawings"]) != set(q.drawings(plan["roles"]))
    ):
        raise ValueError("Different study, reference or filed outcomes")
    return plan, doc, base


def task(db):
    (row,) = rows(db, "task", PART)
    plan, doc, base = read_task(row)
    if db.counts != counts(len(plan["drawings"]), doc["audited"]):
        raise ValueError("Table counts differ from the signed report")
    return plan, doc, base


def describe(key, entry, config, offset):
    r = entry["record"]
    proof = entry["check"]
    check = q.mesh.classify(config, r, proof)
    available = r["state"] is not None
    seen = r["final"] if available else None
    item = dict(
        key=key,
        drawing=r["drawing"],
        index=int(16 * r["turn"]),
        turn=r["turn"],
        load_pN_nm=r["load_pN_nm"],
        initial_lag=r["rigid"]["lag"],
        final_lag=r.get("lag"),
        initial_input_pN_nm=check["rigid"],
        final_input_pN_nm=check["flex"],
        ideal_pN_nm=r["load_pN_nm"] / 2,
        holder_pN_nm=seen["driver"]["hub_pN_nm"] if available else None,
        support_nN=seen["contact"]["support_nN"] if available else None,
        gap=seen["contact"]["gap"] if available else None,
        energy_eV=r.get("energy_eV"),
        status=check["status"],
        flags=check["reasons"],
        extra_cc=check["extra_cc"],
        state_sha256=r["state"],
        offset=offset if available else None,
    )
    return item


def measurement(case, item, base, offset):
    source = case["source_key"]
    if item["key"] != case["key"]:
        raise ValueError("Misplaced pose")
    row = describe(case["key"], item, base, offset if source is None else None)
    return dict(
        **row,
        source_key=source,
        measurement_json=encode(item["record"]).decode(),
        audit_json=encode(item["check"]).decode(),
    )


def split(plan, base, readings):
    ref = {}
    new = []
    offset = 0
    for case, row in zip(plan["cases"], readings, strict=True):
        item = dict(
            key=row["key"], record=entry(row["measurement_json"]), check=entry(row["audit_json"])
        )
        if encode(row) != encode(measurement(case, item, base, offset)):
            raise ValueError("Summary or offset differs from the measurement")
        if row["source_key"] is not None:
            i, s, w = case["index"], case["sign"], case["drawing"]
            if (
                w not in q.REFERENCES
                or row["source_key"] != f"{q.code(i, s)}-{q.REFERENCES.index(w)}"
            ):
                raise ValueError("Incorrect historical mapping")
            ref[w, i, s] = dict(item, key=row["source_key"])
        else:
            new.append(item)
            offset += int(row["state_sha256"] is not None)
    return new, ref


def grade(db):
    """Reconstruct all matched torque errors and coverage without reading the atom arrays."""
    plan, doc, base = task(db)
    new, ref = split(plan, base, rows(db, "measurements", PART))
    report = q.summarize(plan, new, ref, base)
    fresh = [[e["key"], e["record"]["state"]] for e in new if e["record"]["state"] is not None]
    expected = {k: doc[k] for k in report}
    if (
        q.d.stamp(new) != doc["payload"]
        or encode(report) != encode(expected)
        or len(fresh) != doc["audited"]
        or q.d.stamp(fresh) != doc["measured"]["states_sha256"]
    ):
        raise ValueError("Measurements do not reproduce the filed comparisons")
    return report


def body(row):
    n, teeth = (4518, 8) if row["id"] == "S8" else (9362, 16)
    if row["id"] != "S8":
        q.wheel(row["id"])
    z, x = gear_states.numbers_and_positions(row)
    edges = np.asarray(row["bond_index"])
    if (
        len(z) != n
        or row["teeth"] != teeth
        or edges.ndim != 2
        or edges.shape[1] != 2
        or edges.dtype.kind not in "iu"
        or not len(edges)
        or edges.max() >= n
        or edges.min() < 0
    ):
        raise ValueError("Different rotor or connectivity")
    h = hashlib.sha256()
    for a, typ in ((z, "<i2"), (x, "<f8"), (edges, "<i8")):
        h.update(np.ascontiguousarray(a, dtype=typ).tobytes())
    hubs = (z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10)
    if h.hexdigest() != row["geometry_sha256"] or row["anchors"] != np.flatnonzero(hubs).tolist():
        raise ValueError("Changed geometry or anchors")
    return mesh.Body(z, x, edges, hubs)


def library(db):
    plan, _, _ = task(db)
    shapes = {}
    for row in rows(db, "rotors", "geometry"):
        key = row["id"]
        slot = "driver" if key == "S8" else "follower"
        source = q.UNIFORM if key == "S8" else key
        if (
            key in shapes
            or source not in plan["drawings"]
            or plan["drawings"][source][slot] != row["geometry_sha256"]
        ):
            raise ValueError("Unknown or repeated rotor")
        shapes[key] = body(row)
    if set(shapes) != {"S8", *plan["drawings"]}:
        raise ValueError("Incomplete rotor set")
    return shapes


def restore(shapes, row, state):
    if (
        row["offset"] is None
        or state["key"] != row["key"]
        or row["source_key"] is not None
        or state["panel"] != PART
        or row["state_sha256"] != state["state_sha256"]
    ):
        raise ValueError("State and request differ")
    frame = mesh.place(shapes, row)
    data = gear_states.array(q.SITES, gear_states.packed(state), row["state_sha256"])
    props = mesh_state.evaluate(frame, data[:, :3], data[:, 3:])
    target = entry(row["measurement_json"])
    mesh.compare(props, target["final"])
    return mesh.Endpoint(row, frame, data, props)


def sequence(db):
    """Return one row per request including reference rows and solver stops."""
    plan, _, base = task(db)
    offset = 0
    for c, row in zip(plan["cases"], rows(db, "measurements", PART), strict=True):
        item = dict(
            key=row["key"], record=entry(row["measurement_json"]), check=entry(row["audit_json"])
        )
        if encode(measurement(c, item, base, offset)) != encode(row) or any(
            encode(item["record"][k]) != encode(c[k]) for k in ("rigid", "sign", "drawing", "turn")
        ):
            raise ValueError("Inconsistent signed pose")
        offset += int(row["offset"] is not None)
        yield row


def endpoint(db, row, *, shapes=None, prior=None):
    """Resolve a signed request. Historical atom arrays live in the earlier release."""
    if row["state_sha256"] is None:
        raise ValueError("This solver attempt has no recorded state")
    expected = next((x for x in sequence(db) if x["key"] == row["key"]), None)
    if expected is None or encode(expected) != encode(row):
        raise ValueError("Use an unmodified measurement from this snapshot")
    if row["source_key"] is not None:
        if prior is None or prior.sha256 != PRIOR:
            raise ValueError("Use the pinned Loaded Mesh snapshot for a reference endpoint")
        for archived, record in mesh.sequence(prior, "practice"):
            if archived["key"] == row["source_key"]:
                if (
                    archived["state_sha256"] != row["state_sha256"]
                    or encode(record["record"]).decode() != row["measurement_json"]
                    or encode(record["check"]).decode() != row["audit_json"]
                ):
                    raise ValueError("Historical state does not match")
                result = mesh.endpoint(prior, archived)
                return mesh.Endpoint(row, result.assembly, result.values, result.analysis)
        raise ValueError("Missing historical state")
    if type(row["offset"]) is not int or row["offset"] < 0:
        raise ValueError("Missing state offset")
    (state,) = rows(db, "states", PART, offset=row["offset"], take=1)
    return restore(shapes or library(db), row, state)


def check_endpoints(db):
    shapes = library(db)
    available = (r for r in sequence(db) if r["offset"] is not None)
    full = rows(db, "states", PART, batch_size=1)
    kept = 0
    for index, (row, frame) in enumerate(zip(available, full, strict=True)):
        if index != row["offset"]:
            raise ValueError("Out of order atom arrays")
        result = restore(shapes, row, frame)
        if result.values.shape != (q.SITES, 6):
            raise ValueError("Incomplete endpoint")
        kept += 1
    if kept != db.counts["states"][PART]:
        raise ValueError("Different number of available endpoints")
    return kept
