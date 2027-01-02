"""Compare one full follower in the drawing, in isolation, under load and after release."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import guide, tables
from . import released_rims as r
from .snapshot import Snapshot

c, h, d = r.c, r.h, r.d
NAME = "released-shapes"
ROOT = tables.DEFAULT / NAME
PRIOR = "75c52f848b295c2a92479a4174ea517906f1f18550aa65082af2c03de5d13f60"
POSES = ("000-m", "029-m", "157-m")
rows = h.rows


def counts(n):
    if type(n) is not int or not 1 <= n <= 18:
        raise ValueError("Wrong number of released states")
    return dict(
        rotors=dict(geometry=7),
        pairs=dict(signed=384),
        trials=dict(release=18),
        starts=dict(loaded=18),
        states=dict(isolated=7, released=n),
    )


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get(NAME, {}).get("manifest")
    if not d.fingerprint(sha256):
        raise ValueError("Supply the Released Shapes manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != counts(db.counts.get("states", {}).get("released")):
        raise ValueError("Incomplete release archive")
    return db


def drawing(key):
    if (
        type(key) is not str
        or len(key) != 22
        or key[:5] not in POSES
        or key[5] != "-"
        or set(key[6:]) - set("0123")
    ):
        raise ValueError("Expected a selected pose and one oriented gear")
    return key[6:]


def close_pairs(record):
    """One table row per signed request, even for the two absent endpoints."""
    present = record["pairs"]
    if present is not None:
        if present["driver"] or not d.fingerprint(record["state_sha256"]):
            raise ValueError("Unexpected driver pair or missing state digest")
        distances = c.mapping(present["follower"])
    elif record["state_sha256"] is not None or record["status"] == "usable":
        raise ValueError("Missing loaded state")
    else:
        distances = {}
    return dict(
        key=record["key"],
        drawing=record["drawing"],
        status=record["status"],
        source_key=record["source_key"],
        state_sha256=record["state_sha256"],
        manifest=PRIOR,
        count=len(distances) if present is not None else None,
        site_i=[i for i, j in distances],
        site_j=[j for i, j in distances],
        distance_A=list(distances.values()),
    )


def describe(record):
    k = record["key"]
    name = drawing(k)
    q = record.get("quality")
    if (
        (q is None) != (record["stop"] is not None)
        or q is None
        and record["status"] != "unresolved"
        or record["status"] not in ("returned", "different", "unresolved")
    ):
        raise ValueError("Different endpoint status")
    return dict(
        key=k,
        drawing=name,
        index=int(k[:3]),
        load_pN_nm=-925,
        status=record["status"],
        stop=record["stop"],
        loaded_sha256=record["initial"],
        start_sha256=record["start_sha256"],
        isolated_sha256=record["reference"],
        release_sha256=q["state_sha256"] if q else None,
        maximum_A=record.get("maximum_A"),
        rms_A=record.get("rms_A"),
        site=record.get("site"),
        delta_eV=record.get("delta_eV"),
        above_tolerance=record.get("above_tolerance"),
        result_json=d.encode(record).decode(),
    )


def trials(db):
    items = list(rows(db, "trials", "release"))
    drawings = sorted({r["drawing"] for r in items})
    expected = [p + "-" + name for p in POSES for name in drawings]
    if len(drawings) != 6 or [item["key"] for item in items] != expected:
        raise ValueError("Expected all three poses of six followers")
    if sum(q["release_sha256"] is not None for q in items) != db.counts["states"]["released"]:
        raise ValueError("Wrong number of recorded states")
    for item in items:
        if d.encode(item) != d.encode(describe(h.entry(item["result_json"]))):
            raise ValueError("Altered release measurement")
        yield item


def coverage(db):
    out = {k: Counter() for k in POSES}
    for item in trials(db):
        out[item["key"][:5]][item["status"]] += 1
    return {k: dict(v) for k, v in out.items()}


def unpack(body, row, key, digest):
    if row["key"] != key or row["state_sha256"] != digest or not np.isfinite(row["energy_eV"]):
        raise ValueError("Wrong isolated or released state")
    x = h.gear_states.array(len(body.z), h.gear_states.packed(row), digest)
    if not np.array_equal(x[body.hub, :3], body.x[body.hub]):
        raise ValueError("Shifted support atoms")
    return x


def start(body, record, link):
    x = np.asarray(record["positions_angstrom"], dtype="<f8")
    if (
        x.shape != body.x.shape
        or not np.isfinite(x).all()
        or record["key"] != link["key"]
        or not np.array_equal(x[body.hub], body.x[body.hub])
        or hashlib.sha256(x.tobytes()).hexdigest() != link["start_sha256"]
        or link["start_sha256"] != record["start_sha256"]
        or link["loaded_sha256"] != record["loaded_sha256"]
    ):
        raise ValueError("Changed aligned starting positions")
    return x


@dataclass(frozen=True)
class Case:
    trial: dict
    body: h.mesh.Body
    isolated: np.ndarray
    loaded: np.ndarray
    released: np.ndarray | None

    def shifts(self):
        if self.released is None:
            raise ValueError("No released state")
        return np.linalg.norm(self.released[:, :3] - self.isolated[:, :3], axis=1)

    def distances(self, i, j):
        if type(i) is not int or type(j) is not int or not 0 <= i < j < len(self.body.z):
            raise ValueError("Use an increasing pair of local indices")
        xs = (self.body.x, self.isolated, self.loaded, self.released)
        return [None if x is None else float(np.linalg.norm(x[i, :3] - x[j, :3])) for x in xs]


def observe(link, body, control, initial, endpoint):
    base = unpack(body, control, link["drawing"], link["isolated_sha256"])
    x = start(body, initial, link)
    if (endpoint is None) != (link["release_sha256"] is None):
        raise ValueError("Unexpected or missing release")
    y = None if endpoint is None else unpack(body, endpoint, link["key"], link["release_sha256"])
    found = Case(link, body, base, x, y)
    if y is not None:
        distances = found.shifts()
        change = endpoint["energy_eV"] - control["energy_eV"]
        if (
            int(np.argmax(distances)) != link["site"]
            or abs(float(distances.max()) - link["maximum_A"]) > 1e-11
            or change != link["delta_eV"]
        ):
            raise ValueError("Recovered motion or energy disagrees")
    return found


def case(db, key):
    """Use one local atom order. Isolated and released arrays include forces in columns 3 to 5."""
    name = drawing(key)
    links = list(trials(db))
    link = next((item for item in links if item["key"] == key), None)
    if link is None:
        raise ValueError("Unknown release")

    def get(table, split, column, value):
        (idx,) = (
            j for j, v in enumerate(rows(db, table, split, columns=[column])) if v[column] == value
        )
        (row,) = rows(db, table, split, offset=idx, take=1)
        return row

    body = h.body(get("rotors", "geometry", "id", name))
    return observe(
        link,
        body,
        get("states", "isolated", "key", name),
        get("starts", "loaded", "key", key),
        None if link["release_sha256"] is None else get("states", "released", "key", key),
    )


def lookup(db, table, split):
    data = {}
    for row in rows(db, table, split, batch_size=1):
        if row["key"] in data:
            raise ValueError("Repeated state")
        data[row["key"]] = row
    return data


def signatures(start, held, decision):
    return dict(
        usable=held["status"]["usable"],
        paired=held["pose_sha256"],
        linked=PRIOR,
        source=start,
        positions=decision["start_sha256"],
        outcomes=decision["counts"],
        released=sum(r["stop"] is None for r in decision["results"].values()),
        cases=d.stamp(decision["results"]),
    )


def pair_record(row):
    values = list(zip(row["site_i"], row["site_j"], row["distance_A"], strict=True))
    c.mapping(values)
    if row["manifest"] != PRIOR or row["count"] is None and values:
        raise ValueError("Unexpected loaded pair source")
    pairs = None if row["count"] is None else dict(driver=[], follower=values)
    item = dict(
        key=row["key"],
        drawing=row["drawing"],
        state_sha256=row["state_sha256"],
        status=row["status"],
        source_key=row["source_key"],
        pairs=pairs,
    )
    if d.encode(close_pairs(item)) != d.encode(row):
        raise ValueError("Inconsistent pair count or key")
    return item


def replay(db):
    """Recover the three starting patterns and all returns without the training checkout."""
    bodies = {}
    for row in rows(db, "rotors", "geometry"):
        if row["id"] in bodies:
            raise ValueError("Repeated geometry")
        bodies[row["id"]] = h.body(row)
    base = lookup(db, "states", "isolated")
    release = lookup(db, "states", "released")
    loaded = lookup(db, "starts", "loaded")
    if set(base) != set(bodies) or "S8" not in base:
        raise ValueError("Incomplete controls")
    pairs = {}
    for name, body in bodies.items():
        x = unpack(body, base[name], name, base[name]["state_sha256"])
        pairs[name] = set(c.mapping(c.find(body, x[:, :3])))
        if c.find(body, body.x) or len(pairs[name]) != (0 if name == "S8" else 7):
            raise ValueError("Changed isolated or initial pair set")
    history = [pair_record(v) for v in rows(db, "pairs", "signed")]
    matched = {x["key"]: x for x in history}
    if len(matched) != 384 or len(history) != 384:
        raise ValueError("Different signed pose set")
    observed = {}
    for link in trials(db):
        k = link["key"]
        name = link["drawing"]
        expected = h.entry(link["result_json"])
        if (
            k not in matched
            or matched[k]["state_sha256"] != link["loaded_sha256"]
            or matched[k]["status"] != "usable"
        ):
            raise ValueError("Wrong loaded state")
        actual = observe(link, bodies[name], base[name], loaded.pop(k), release.pop(k, None))
        close = set(c.mapping(c.find(bodies[name], actual.loaded)))
        needed = {"029-m": set(), "000-m": {(3437, 4072)}, "157-m": {(1585, 4124)}}[k[:5]]
        if close != pairs[name] | needed or close != set(
            c.mapping(matched[k]["pairs"]["follower"])
        ):
            raise ValueError("Incorrect loaded close pairs")
        if actual.released is not None:
            end = actual.released[:, :3]
            after = c.find(bodies[name], end)
            result = r.outcome(
                expected["quality"],
                float(actual.shifts().max()),
                link["delta_eV"],
                dict(displacement_A=0.01, energy_eV=0.0001),
            )
            if result != link["status"] or d.encode(after) != d.encode(expected["pairs"]):
                raise ValueError("Wrong released pair or outcome")
            if [z["sites"] for z in expected["diagnostics"]] != [list(k) for k in r.SITES]:
                raise ValueError("Changed diagnostic")
            for rec in expected["diagnostics"]:
                _, isolated, initial, final = actual.distances(*rec["sites"])
                if any(
                    abs(rec[key] - v) > 1e-11
                    for key, v in (
                        ("isolated_A", isolated),
                        ("loaded_A", initial),
                        ("released_A", final),
                    )
                ):
                    raise ValueError("Different diagnostic distance")
        observed[k] = expected
    if loaded or release:
        raise ValueError("Orphan endpoint")
    details = {
        k: {
            name: row[name] for name in ("key", "initial", "reference", "start_sha256", "alignment")
        }
        for k, row in observed.items()
    }
    control = dict(status=Counter(row["status"] for row in history), pose_sha256=d.stamp(history))
    proof = dict(
        results=observed,
        counts=coverage(db),
        start_sha256=d.stamp([details[k] for k in sorted(details)]),
    )
    return signatures(d.stamp({k: r["state_sha256"] for k, r in base.items()}), control, proof)
