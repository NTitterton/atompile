"""Recover all 640 eight-carbon choices from one shared H16 and a table of cap positions."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from atompile import paired_supports as p
from atompile.fetch import digest
from nanollm.workshop import restored_paths as study

if __package__:
    from . import gallery_cuts as c
else:
    import gallery_cuts as c

PINS = {
    "src/nanollm/workshop/load_paths.py": "f2f680b770bb60f5938657029b0255f8c9454e9915360e813296b8b8766a792d",
    "src/nanollm/workshop/sectors.py": "ec5d854a89fcb3165621a4487c324faa7c43f3dc0c0284ea460a1a1fae208b14",
    "src/nanollm/workshop/body_response.py": "a25a67e85c122068962a6fbbc21cba2e51413cd1fc2ebd79d28461718398d64e",
    "reports/support-questions.json": "24a4f7c50bcf60217502b6d297789fd617f60edabf608f4c4ca8b6053c9ef1d2",
    "reports/support-training.json": "42d6de6f77c35468aae932d112f4dc02c636a6bc265f032cc03d4b4ae7bcd70a",
    "src/atompile/paired_supports.py": "685bca0bf3176de4815fa4331df51e695538eb4be3be03aa0fbb7a66ba18b316",
    "src/nanollm/workshop/restored_paths.py": "8d6d0b379b898f4860e3674cbf56b1253096dfc3683fb194e7acfe6f6a141375",
    "src/atompile/restored_paths.py": "3b59451f580aa072201c8458b229e8a43943e1cb18aee39332a5a34c7dcb45e4",
    "src/nanollm/workshop/body_cuts.py": "08a3d12eebdaa4251dc3e5854f2632cb445b70abf14f415ad5ae82b3a9fb1042",
    "scripts/workshop/gallery_cuts.py": "97d7aaaf52d0ad9bdff24253c7b0a2daf7921f9e51f1472bc0ee313fdabc8755",
    "site/repairs.js": "805d5f6dd7e6c9dfe0eef0e86ee321ee6b7ab92e0a756c6ab061beceb8a33c70",
    "site/machines.js": "e805cf6ad7248f163bd9dc0cd192cc6830bd68eef3b78bc09af53e8fdb8d51e6",
    "site/renderer.js": "71a5d5d2a455e49aef30cab9699eb93d3c51d5949a20d1913710259553e88450",
    "third_party/Diamond_Machine_Parts.LICENSE": "43ff979cc21be8d41bd92072ef0e5b81b44432f9cd932869659436d6e643c5af",
}
OUTPUT = Path("site/supports.js")
REPORT = Path("reports/gallery-pairs.json")
PREFIX = b"window.nanoSupports = "
pack = c.atlas.pack
Mesh = c.study.f.parts.Mesh
fingerprint = c.fingerprint


def checked(pins):
    for name, sha in pins.items():
        f = Path(name)
        if f.is_symlink() or not f.is_file() or digest(f) != sha:
            raise ValueError("Changed drawing or support source " + name)


def unpack(stock):
    def array(k, t):
        return np.frombuffer(base64.b64decode(stock[k], validate=True), t)

    z = array("z", "u1")
    xyz = array("xyz", "<f8").reshape(-1, 3)
    bonds = array("bonds", "<u2").reshape(-1, 2)
    if (
        len(z) != len(xyz)
        or not np.isfinite(xyz).all()
        or bonds.max() >= len(z)
        or fingerprint(z, xyz, bonds) != stock["sha256"]
    ):
        raise ValueError("Changed H16")
    return z, xyz, bonds


def reconstruct(arrays, caps, gone, sha):
    """Apply just the carbon edits to the archived stock, including edge order."""
    z, xyz, bonds = arrays
    a, b = bonds.T
    keep = np.ones(len(z), bool)
    keep[list(gone)] = False
    if any(z[~keep] != 6):
        raise ValueError("Only carbon can be cut")
    for u, v in [(a, b), (b, a)]:
        hydrogen = z[v] == 1
        keep[v[hydrogen]] = keep[u[hydrogen]]
    slot = np.full(len(z), -1)
    n = int(keep.sum())
    slot[keep] = np.arange(n)
    survivors = bonds[keep[a] & keep[b]]
    open_edges = bonds[(keep[a] != keep[b]) & (z[a] == 6) & (z[b] == 6)].copy()
    flip = ~keep[open_edges[:, 0]]
    open_edges[flip] = open_edges[flip, ::-1]
    open_edges = open_edges[np.lexsort(open_edges[:, ::-1].T)]
    hydrogens = np.array([caps[tuple(x)] for x in open_edges])
    new_bonds = np.column_stack([slot[open_edges[:, 0]], n + np.arange(len(hydrogens))])
    result = (
        np.r_[z[keep], np.ones(len(hydrogens), np.uint8)],
        np.vstack([xyz[keep], hydrogens]),
        np.vstack([slot[survivors], new_bonds]),
    )
    if fingerprint(*result) != sha:
        raise ValueError("Changed repaired atoms, positions or bonds")
    return result


def deletion(data, row, i):
    cut = [a for k in row["cut"] for a in data["cut"][k]]
    restored = data["fill"][row["menu"][i]]
    old = set(data["old"])
    if (
        len(cut) != len(set(cut))
        or len(cut) != 32
        or not old.isdisjoint(cut)
        or len(set(restored)) != 8
        or not old.issuperset(restored)
    ):
        raise ValueError("Expected five cuts and one restoration")
    return old.difference(restored).union(cut)


def recover(data):
    arrays = unpack(data["stock"])
    caps = {(a, b): x for a, b, x in data["caps"]}
    if len(caps) != len(data["caps"]):
        raise ValueError("Repeated cap")
    reconstruct(arrays, caps, data["old"], data["parent_sha256"])
    fingerprints = set()
    rim = set(k for pair in data["rim"] for k in pair)
    if any(arrays[0][list(rim)] != 6) or not rim.isdisjoint(data["old"]):
        raise ValueError("Unexpected rim sites")
    for row in data["layouts"]:
        for i, sha in enumerate(row["sha256"]):
            gone = deletion(data, row, i)
            if not rim.isdisjoint(gone):
                raise ValueError("Missing a loaded carbon")
            z, _, _ = reconstruct(arrays, caps, gone, sha)
            if len(z) != data["atoms"] or sha in fingerprints:
                raise ValueError("Repeated or incomplete geometry")
            fingerprints.add(sha)
    if len(fingerprints) != 640:
        raise ValueError("Incomplete collection")
    return len(fingerprints)


def verify_driver(mesh):
    """Check the shared S8 before exporting either complete pair."""
    site = c.material(c.atlas.OUT, c.atlas.PREFIX.encode())
    fixed = site["driver"]

    def array(entry, key, fmt):
        return np.frombuffer(base64.b64decode(entry[key], validate=True), fmt)

    idx = array(fixed, "indices", "<u2")
    z = array(site, "z", "u1")[idx]
    x = array(site, "xyz", "<f8").reshape(-1, 3)[idx]
    e = array(fixed, "bonds", "<u2").reshape(-1, 2)
    shared = fingerprint(z, x, e)
    first, _ = mesh.place(mesh.poses(0, 5, 81.5, -5.75))
    if shared != fingerprint(first.numbers, first.xyz, mesh.driver.bonds) or len(z) != 4518:
        raise ValueError("The gallery driver does not fit these wheels")
    return shared


def rim_groups(body):
    """Map loaded carbons before applying the fixed installation rotation."""
    from nanollm.workshop import load_paths as spring

    sites = np.flatnonzero(body.z == 6)
    f = spring.combinations(body.xyz[sites])
    out = [sites[np.any(y != 0, axis=1)].tolist() for y in f.transpose(2, 0, 1)]
    ids = [k for axis in out for k in axis]
    if len(out) != 4 or not all(out) or len(ids) != len(set(ids)):
        raise ValueError("Expected four disjoint opposing loads")
    return out


def geometry():
    checked(PINS)
    doc, _ = p.locked(PINS[str(p.QUESTIONS)], PINS[str(p.TRAINING)])
    featured, old, driver, body = study.inputs()
    ref = body.build(old)
    _, parent_sha = c.reference(driver, ref)
    z, x, e = c.pose(Mesh(driver, body.base))
    stock = dict(
        z=pack(z, "u1"), xyz=pack(x, "<f8"), bonds=pack(e, "<u2"), sha256=fingerprint(z, x, e)
    )
    bank = {}
    counts = set()

    def collect(variant):
        z, x, e = c.pose(Mesh(driver, variant.part))
        for edge, y in zip(variant.caps.tolist(), x[len(variant.retained) :], strict=True):
            if not np.array_equal(bank.setdefault(tuple(edge), y), y):
                raise ValueError("Cap coordinates depend on the rest of the wheel")
        return fingerprint(z, x, e)

    if collect(ref) != parent_sha:
        raise ValueError("Unexpected reference pose")
    rows = []
    for j, query in enumerate(doc["panels"]["test"]):
        if query["id"] != f"test-{j // 2:03d}-{j % 2}" or (
            j % 2 and query["menu"] != rows[-1]["menu"]
        ):
            raise ValueError("Changed layout pair")
        record = dict(id=query["id"], cut=query["removed"], menu=query["menu"], sha256=[], drift=[])
        for fill in query["menu"]:
            variant, _ = study.reconstruct([*query["removed"], fill])
            record["sha256"].append(collect(variant))
            record["drift"].append(variant.checks["center_change_angstrom"])
            counts.add(len(variant.part.atoms))
        rows.append(record)
    if len(counts) != 1 or len(rows) != 160:
        raise ValueError("Unexpected set of layouts")
    paths = [x[1] for x in featured["chains"]]
    k = study.rule.REMOVALS
    data = dict(
        version=1,
        stock=stock,
        parent=c.rule.START,
        parent_sha256=parent_sha,
        driver_sha256=verify_driver(Mesh(driver, ref.part)),
        rim=rim_groups(body),
        old=old,
        atoms=counts.pop(),
        cut=paths[:k],
        fill=paths[k:],
        mass_mDa=study.rule.MASS,
        caps=[[a, b, x.tolist()] for (a, b), x in sorted(bank.items())],
        layouts=rows,
        cad_notice=c.NOTICE.read_text(),
    )
    recover(data)
    return data


def answers(data, plan, picks, result):
    """Join by layout and physical repair ID after the selections have been published."""
    from atompile import support_results as grade

    if plan != PINS[str(p.QUESTIONS)]:
        raise ValueError("Expected the gallery questions")
    doc = grade.locked(plan, picks, result)
    trial = p.inventory.read(p.PICKS, picks, p.LIMIT)
    votes = trial["decisions"]
    missing = {(r["id"], r["repair"]) for r in doc["missing"]}
    methods = ("native", "supervised", "fixed", "league", "ridge", "gain", "train-mean")
    players = {key: [] for key in methods}
    f, records = p.inventory.locked(doc["inventory"])
    designs = {tuple(d["paths"]): d["k_A2"] for d in records if d["status"] == "eligible"}
    for i, (row, target) in enumerate(zip(data["layouts"], doc["targets"], strict=True)):
        if target["id"] != row["id"] or votes["order"][i] != row["id"]:
            raise ValueError("Choices from different layouts")
        row["margins"] = target["margins"]
        row["angles"] = []
        for k in row["menu"]:
            level = designs[(*row["cut"], k)]
            angles = (
                None
                if level is None
                else [
                    [f["angles_mdeg"][axis + sign] * (a / b) for sign in ("+", "-")]
                    for axis, a, b in zip(p.AXES, f["k_A2"], level, strict=True)
                ]
            )
            row["angles"].append(angles)
        row["missing"] = [(row["id"], k) in missing for k in row["menu"]]
        for key in methods:
            players[key].append(row["menu"].index(votes["restoration"][key][i]))
        row["challenge"] = votes["diameter"]["league"][i]
    info = doc["by_pair"]["all"]
    data.update(
        players=players,
        axes=p.AXES,
        scale=p.SCALE,
        torque=p.cut.TORQUE,
        shared=doc["shared_best"],
        optimal={k: info["repair"][k]["optimal"] for k in methods},
        solved=info["repairs_in_band"],
        unresolved=len(missing),
    )
    return {
        **PINS,
        str(p.PICKS): picks,
        str(p.RESULT): result,
        str(p.RAW): trial["archive"],
        str(p.inventory.LIST): doc["inventory"],
        "src/atompile/support_results.py": doc["source"],
    }


def validate(data):
    """Check exported choices and all ties without importing the analysis code."""
    rows = data["layouts"]
    if (
        len(rows) != 160
        or len(data["shared"]) != 80
        or data["axes"] != list(p.AXES)
        or data["scale"] != p.SCALE
    ):
        raise ValueError("Expected all 80 pairs")
    solved = missing = 0
    by_player = {key: 0 for key in data["players"]}
    wins = []
    for i, r in enumerate(rows):
        if (
            r["menu"] != rows[i ^ 1]["menu"]
            or len(r["menu"]) != len(set(r["menu"]))
            or len(r["menu"]) != 4
        ):
            raise ValueError("Mismatched choices")
        values = []
        for vec, absent, axis, angles in zip(
            r["margins"], r["missing"], r["challenge"], r["angles"], strict=True
        ):
            if (
                len(vec) != 4
                or any(type(k) is not int or abs(k) > -p.FLOOR for k in vec)
                or axis not in p.SHIFTS
            ):
                raise ValueError("Bad directional margins")
            if absent and vec != [p.FLOOR] * 4:
                raise ValueError("A missing result got credit")
            if absent != (angles is None):
                raise ValueError("Missing result and angle data disagree")
            if angles is not None:
                if (
                    np.shape(angles) != (4, 2)
                    or not np.isfinite(angles).all()
                    or min(map(min, angles)) <= 0
                ):
                    raise ValueError("Missing a signed prediction")
                raw = [round(min(min(pair) - 20, 40 - max(pair)) * p.SCALE) for pair in angles]
                if [max(p.FLOOR, min(-p.FLOOR, x)) for x in raw] != vec:
                    raise ValueError("Predicted twists do not recover the grade")
            values.append(min(vec))
            solved += int(min(vec) >= 0)
            missing += int(absent)
        if len(values) != 4:
            raise ValueError("Expected four scores")
        wins.append({j for j, v in enumerate(values) if v == max(values)})
        for k, indices in data["players"].items():
            if (
                len(indices) != len(rows)
                or type(indices[i]) is not int
                or indices[i] not in p.SHIFTS
            ):
                raise ValueError("Bad repair choice")
            by_player[k] += int(indices[i] in wins[i])
    if (
        by_player != data["optimal"]
        or [bool(a & b) for a, b in zip(wins[::2], wins[1::2], strict=True)] != data["shared"]
        or solved != data["solved"]
        or missing != data["unresolved"]
    ):
        raise ValueError("The exported answers changed the outcome")


def build(picks, result):
    data = geometry()
    data["sources"] = answers(data, PINS[str(p.QUESTIONS)], picks, result)
    checked(data["sources"])
    payload = c.encode(data).strip()
    obj = json.loads(payload)
    validate(obj)
    raw = PREFIX + payload + b";\n"
    if len(raw) > 1_000_000 or b"<" in raw:
        raise ValueError("Unexpected page asset")
    note = dict(
        version=1,
        program=digest(Path(__file__)),
        sources=data["sources"],
        sha256=c.prior.movie.sha(raw),
        bytes=len(raw),
        wheels=recover(obj),
        sites=obj["atoms"],
        parent=obj["parent_sha256"],
        driver=obj["driver_sha256"],
        caps=len(obj["caps"]),
        players=obj["optimal"],
    )
    return raw, c.encode(note)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("geometry", "record", "verify"))
    parser.add_argument("--picks")
    parser.add_argument("--result")
    args = parser.parse_args()
    if args.mode == "geometry":
        data = geometry()
        print(len(data["layouts"]), data["atoms"], len(data["caps"]), len(c.encode(data)))
        return
    if not args.picks or not args.result:
        parser.error("Use the published SHA-256 of the choices and the graded report")
    blob, note = build(args.picks, args.result)
    c.prior.movie.once(OUTPUT, blob, args.mode == "verify")
    c.prior.movie.once(REPORT, note, args.mode == "verify")
    print(digest(OUTPUT), digest(REPORT), len(blob))


if __name__ == "__main__":
    main()
