"""Read the targeted training set and check its prompts, periodic images and force decisions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import contact_training as training
import numpy as np
import pyarrow.parquet as pq
from check_release import verify_files

from atompile import tasks
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot


def prompt(frame, center, site, environment):
    """Check axis orientation, neighbor order, displayed offsets and the local force with ASE."""
    i, j, delta = environment
    pick = i == center
    ids, vectors = j[pick], delta[pick]
    basis = np.array(site["basis"])
    if (
        not np.isfinite(basis).all()
        or not np.allclose(basis.T @ basis, np.eye(3), rtol=0, atol=2e-10)
        or np.linalg.det(basis) < 0
    ):
        raise ValueError("Invalid orthonormal basis")
    xyz = vectors @ basis
    r = np.linalg.norm(vectors, axis=1)
    radii = r.round(8)
    valid = radii <= 5
    x, y, z = xyz.round(8).T
    order = np.lexsort((z, y, x, radii))
    keep = order[valid[order]][:8]
    anchors = (abs(z) < 2e-8) & (y > 0)
    anchor = np.hypot(y, z) > 0.15 * r
    if (
        not np.any((abs(x - r) < 2e-8) & (r.round(7) == r.round(7).min()))
        or not np.any(anchors & anchor & (r.round(7) == r[anchor].round(7).min()))
        or ids[keep].tolist() != site["neighbor_indices"]
    ):
        raise ValueError("Wrong axes or missing neighbors")
    f = np.array(frame["forces_ev_a"][center])
    components = f @ basis
    if not np.allclose(components, site["components_ev_a"], atol=4e-9, rtol=0):
        raise ValueError("Incorrect force basis")
    return xyz[keep], r[keep], components


def check_prompt(q, frame, site, xyz, r, v):
    if (
        q["task"] != "force_local"
        or q["group"] != frame["group"]
        or q["source"] != frame["source"]
        or len(q["prompt"]) != 1
        or q["prompt"][0]["role"] != "user"
    ):
        raise ValueError("Different question")
    text = q["prompt"][0]["content"]
    lines = text.splitlines()
    if (
        tasks.fingerprint(text) != site["prompt_id"]
        or q["id"] != site["prompt_id"]
        or len(lines) != len(r) + 5
        or lines[0] != f"Choose the force direction on H at the origin ({frame['method']})."
        or lines[-2] != "A +x  B -x  C +y  D -y  E +z  F -z"
        or lines[-1] != "Return one letter."
    ):
        raise ValueError("Wrong prompt or choices")
    for k, line in enumerate(lines[3:-2]):
        atom, *values = line.split()
        z = frame["atomic_numbers"][site["neighbor_indices"][k]]
        if (
            atom != {1: "H", 6: "C"}[z]
            or len(values) != 4
            or not np.allclose(
                np.r_[xyz[k], r[k]] * 1000, np.asarray(values, int), atol=0.500001, rtol=0
            )
        ):
            raise ValueError("Different offset or radius")
    label = "ABCDEF"[int(np.argmax(np.column_stack((v, -v)).reshape(-1)))]
    if q["completion"] != [dict(role="assistant", content=label)]:
        raise ValueError("Incorrect force answer")
    return label


def check_rows(frames, sites, labels, hits):
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    table = {r["carbon_row"]: r for r in frames}
    questions = {q["id"]: q for q in labels}
    have = set()
    if (
        len(table) != len(frames)
        or set(table) != {r["row"] for r in hits}
        or len(questions) != len(labels)
    ):
        raise ValueError("Duplicate or incomplete frames or assigned prompts")
    stats = {"damped": Counter(), "opened": Counter()}
    prior = None
    for site, h in zip(sites, hits, strict=True):
        frame = table[h["row"]]
        c = h["hydrogen"]
        key = site["prompt_id"]
        if (
            site["hydrogen"] != c
            or site["carbon_row"] != h["row"]
            or frame["source"] != site["source"]
            or frame["geometry_sha256"] != site["geometry_sha256"]
            or frame["forces_ev_a"][c] != site["force_ev_a"]
            or frame["split"] != "train"
            or tasks.split_for(frame["group"]) != "train"
        ):
            raise ValueError("Different hydrogen or split")
        if prior != h["row"]:
            prior = h["row"]
            atoms = Atoms(
                numbers=frame["atomic_numbers"],
                positions=frame["positions_angstrom"],
                cell=frame["cell_angstrom"],
                pbc=frame["pbc"],
            )
            env = neighbor_list("ijD", atoms, 5.0000001)
        xyz, r, v = prompt(frame, c, site, env)
        if site["indices"] != [h["carbon_1"], h["carbon_2"]]:
            raise ValueError("Carbon identities changed")
        d = (
            atoms.positions[site["indices"]]
            + site["translations"] @ np.array(atoms.cell)
            - atoms.positions[c]
        )
        tri = np.array([np.linalg.norm(d[0]), np.linalg.norm(d[1]), np.linalg.norm(d[0] - d[1])])
        expected = np.floor(tri * 1e6 + 0.5).astype(int).tolist()
        if (
            site["edges_microangstrom"] != expected
            or expected != [h["h_c1"], h["h_c2"], h["c1_c2"]]
            or abs(site["outward_ev_a"] + np.dot(d[1] / tri[1], site["force_ev_a"])) > 1e-10
        ):
            raise ValueError("Incorrect edge or force projection")
        st = stats[site["preparation"]]
        st.update(
            sites=1,
            positive=int(site["outward_ev_a"] > 0),
            negative=int(site["outward_ev_a"] < 0),
            both_shown=int(set(site["indices"]).issubset(site["neighbor_indices"])),
            first_two=int(site["indices"] == site["neighbor_indices"][:2]),
        )
        largest, second, _ = sorted(abs(v), reverse=True)
        valid = (
            frame["source"] != "ani2x"
            and not frame["large_residual"]
            and 0.05 < np.linalg.norm(v) < 30
            and second <= 0.93 * largest
        )
        if valid:
            letter = check_prompt(questions[key], frame, site, xyz, r, v)
            if site["disposition"] != ("duplicate" if key in have else "selected"):
                raise ValueError("Incorrect duplicate resolution")
            if key not in have:
                st[letter] += 1
            have.add(key)
        elif site["disposition"] in ("duplicate", "selected"):
            raise ValueError("Invalid supervised example")
    if have != set(questions):
        raise ValueError("Unverified training label")
    return stats


def verify(root, sha256, parent=None):
    import ase

    m = verify_files(root, sha256)
    src = Snapshot(root, sha256=sha256)
    tables = {}
    for name, schema in training.TABLES.items():
        key, skip, n = next(src.shards(name, "train"))
        t = pq.read_table(root / key, use_threads=False)
        if skip or n != src.counts[name]["train"] or not t.schema.equals(schema):
            raise ValueError("Bad schema or shards")
        tables[name] = t
    d, hits = training.selected()
    if parent:
        raw = Snapshot(parent, sha256=d["settings"]["carbon"])
        if not training.get_frames(raw, hits).equals(tables["frames"]):
            raise ValueError("Frames differ from the Carbon training split")
    stats = check_rows(*(tables[k].to_pylist() for k in training.TABLES), hits)
    expected = training.summary(tables)
    if expected != json.loads((root / "provenance/contact-counts.json").read_bytes()) or m[
        "counts"
    ] != {k: dict(train=len(v)) for k, v in tables.items()}:
        raise ValueError("Summary disagrees")
    return dict(
        manifest=sha256,
        index=digest(training.INDEX),
        parent=bool(parent),
        ase=ase.__version__,
        planes=stats,
        verified=len(tables["supervised"]),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--carbon", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.out and any(
        x and a.out.resolve().is_relative_to(x.resolve()) for x in (a.snapshot, a.carbon)
    ):
        ap.error("Keep the report separate")
    result = verify(a.snapshot, a.sha256, a.carbon)
    print(result)
    if a.out:
        atomic_json(a.out, result)
