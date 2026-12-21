"""Recover two fixed rim-to-bushing contacts from every diagnostic mobile gear frame."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm import local_axes
from nanollm.gears import fragments

CONFIG = Path("configs/moving-contacts.json")
KEYS = ("study", "design", "pair_sha256")
TOPO = (
    *KEYS,
    "split",
    "driver_count",
    "atomic_numbers",
    "source_index",
    "reference_index",
    "bond_index",
    "bushing",
    "constrained",
)
META = (*KEYS, "split", "plan", "stage", "step", "time_ps", "checkpoint_sha256")
ARRAYS = ("positions_angstrom", "forces_ev_angstrom")
STAGES = ("bath", "driven")


def checked_config():
    cfg = json.loads(CONFIG.read_bytes())
    if cfg["split"] != "diagnostic" or cfg["contacts"] != {
        k: list(v) for k, v in fragments.CONTACTS.items()
    }:
        raise ValueError("Use the diagnostic split and canonical contacts")
    return cfg


def canonical(rows, cfg):
    design = cfg["canonical"]
    (r,) = [r for r in rows if r["study"] == design["study"] and r["design"] == design["design"]]
    n = design["driver_atoms"]
    if r["driver_count"] != n or r["source_index"][n:] != list(range(design["output_atoms"])):
        raise ValueError("Intact follower numbering changed")
    z = np.asarray(r["atomic_numbers"])
    return {
        name: fragments.topology(z, r["bond_index"], name, cfg["shell"]) for name in cfg["contacts"]
    }


def map_sites(row, reference, cfg):
    offset = row["driver_count"]
    first = cfg["canonical"]["driver_atoms"]
    tokens = row["source_index"][offset:]
    atoms = [k for k in tokens if k >= 0]
    if len(set(atoms)) != len(atoms) or max(atoms) >= cfg["canonical"]["output_atoms"]:
        raise ValueError("Unknown or repeated output site")
    remap = {i + first: j + offset for j, i in enumerate(tokens) if i >= 0}
    z = np.asarray(row["atomic_numbers"])
    graph, _ = fragments.neighbors(z, row["bond_index"])
    result = {}
    for name, t in reference.items():
        native = cfg["native"]
        src = [remap[i] for i in t["source"]]
        cuts = [[remap[i], remap[j]] for i, j in t["caps"]]
        expected = {i: set() for i in src}
        for a, b in t["edges"]:
            if b < native:
                expected[src[a]].add(src[b])
                expected[src[b]].add(src[a])
            elif cuts[b - native][0] != src[a]:
                raise ValueError("Unexpected cap anchor")
            else:
                expected[src[a]].add(cuts[b - native][1])
        if (
            len(src) != native
            or len(src) + len(cuts) != cfg["atoms"]
            or any(graph[k] != v for k, v in expected.items())
            or z[src].tolist() != t["numbers"][:native]
        ):
            raise ValueError("Changed fragment neighborhood")
        h, parent, near = [src[i] for i in t["center"]]
        if (
            graph[h] != {parent}
            or not row["bushing"][near]
            or row["bushing"][parent]
            or any(row["constrained"][i] for i in (h, parent, near))
        ):
            raise ValueError("Unverified mobile contact")
        result[name] = dict(
            source=src, caps=cuts, reference=[row["reference_index"][i] for i in src]
        )
    return result


def position(s, n):
    if not s.is_valid or len(s.values) != n or s.values.null_count:
        raise ValueError("Invalid site vector count")
    if not np.all(s.values.value_lengths().to_numpy() == 3):
        raise ValueError("Expected triples")
    a = s.values.flatten().to_numpy().reshape(n, 3)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite numbers")
    return a


def visible(x, ids, h, u, center):
    delta = x - x[h]
    keep = np.flatnonzero((np.sum(delta**2, axis=1) <= 5.00000001**2) & (np.arange(len(x)) != h))
    axes = local_axes.local(delta[keep])
    cut = local_axes.isolated(u, center)
    if axes is None or cut is None:
        return dict(valid_axes=False)
    order = keep[axes.order].tolist()
    j = cut.order.tolist()
    capped = any(i >= len(ids) for i in j)
    same = not capped and order == [ids[i] for i in j]
    return dict(valid_axes=True, shown=order, fragment_shown=j, cap_shown=capped, same_eight=same)


def scheduled(m, cfg):
    d = cfg["finite_difference"]
    f = cfg["pbe"]
    midpoint = m["stage"] == d["stage"] and abs(m["time_ps"] - d["time_ps"]) < 1e-10
    pbe = (
        m["study"] in f["studies"]
        and m["design"] == f["design"]
        and m["plan"] in f["plans"]
        and m["stage"] == f["stage"]
        and abs(m["time_ps"] - f["time_ps"]) < 1e-10
    )
    return dict(
        midpoint=midpoint,
        pbe=pbe,
        primary=m["stage"] == "driven" and m["time_ps"] > 0 and m["plan"] in ("warm-a", "warm-b"),
    )


def extract(data, cfg, dest):
    split = cfg["split"]
    rows = [
        row for b in data.batches("mobile_topology", split, columns=TOPO) for row in b.to_pylist()
    ]
    reference = canonical(rows, cfg)
    meta = {}
    for row in rows:
        key = tuple(row[k] for k in KEYS)
        if key in meta or row["split"] != split:
            raise ValueError("Incorrect topology")
        meta[key] = dict(
            **{k: row[k] for k in KEYS},
            atoms=len(row["atomic_numbers"]),
            driver=row["driver_count"],
            mappings=map_sites(row, reference, cfg),
        )
    if len(meta) != cfg["topologies"]:
        raise ValueError("Missing designs")
    timeline = defaultdict(list)
    frames = []
    records = []
    known = {}
    geoms = []
    full = []
    flags = Counter()
    for b in data.batches("mobile_frames", split, columns=META + ARRAYS, batch_size=8):
        for j, m in enumerate(b.select(META).to_pylist()):
            key = tuple(m[k] for k in KEYS)
            tp = meta[key]
            if m["stage"] not in STAGES or m["split"] != split:
                raise ValueError("Unknown condition")
            track = timeline[(key, m["plan"], m["stage"])]
            if (
                m["step"] < 0
                or (len(track) > 0 and m["step"] <= track[-1])
                or abs(m["time_ps"] - 0.1 * len(track)) > 1e-10
            ):
                raise ValueError("Motion out of sequence")
            track.append(m["step"])
            x, f = [position(b[k][j], tp["atoms"]) for k in ARRAYS]
            m.update(scheduled(m, cfg))
            for name, t in reference.items():
                mapping = tp["mappings"][name]
                src = mapping["source"]
                full.append(f[src])
                h = src[t["center"][0]]
                r = dict(frame=len(frames), contact=name)
                try:
                    u = fragments.coords(dict(t, **mapping), x)
                except ValueError as exc:
                    r.update(excluded=str(exc))
                else:
                    direction = fragments.outward(u, t)
                    h0 = t["center"][0]
                    other = np.delete(u, h0, axis=0)
                    gap = min(
                        np.min(np.linalg.norm(other - (u[h0] + direction * move), axis=1))
                        for move in (-cfg["move_angstrom"], 0, cfg["move_angstrom"])
                    )
                    if gap < cfg["clearance_angstrom"]:
                        r.update(excluded="H displacement too close")
                    else:
                        coord = np.asarray(u, dtype="<f8")
                        tag = hashlib.sha256(name.encode() + coord.tobytes()).hexdigest()
                        number = known.setdefault(tag, len(geoms))
                        if number == len(geoms):
                            geoms.append(coord)
                        elif not np.array_equal(geoms[number], coord):
                            raise ValueError("Geometry mismatch")
                        r.update(id=number, sha256=tag, **visible(x, src, h, u, h0))
                flags.update({k: 1 for k in ("valid_axes", "cap_shown", "same_eight") if r.get(k)})
                if "excluded" in r:
                    flags.update(excluded=1)
                records.append(r)
            frames.append(m)
            if len(frames) % 250 == 0:
                print(len(frames), "frames", len(geoms), "unique", dict(flags), flush=True)
    if (
        len(frames) != cfg["frames"]
        or len(records) != cfg["frames"] * len(reference)
        or sum(m["pbe"] for m in frames) != 4
        or sum(m["midpoint"] for m in frames) != 36
    ):
        raise ValueError("Incomplete schedule")
    for (_, _, stage), track in timeline.items():
        if len(track) != {"bath": 11, "driven": 61}[stage] or track[0] != 0:
            raise ValueError("Incomplete trajectory")
    files = {}
    for name, values in (("fragments.npy", geoms), ("forces.npy", full)):
        a = dest / name
        np.save(a, np.asarray(values, dtype="<f8"), allow_pickle=False)
        files[name] = digest(a)
    report = dict(
        config=cfg,
        code={
            p.name: digest(p)
            for p in [Path(__file__), Path(fragments.__file__), Path(local_axes.__file__), CONFIG]
        },
        files=files,
        reference=reference,
        topology=list(meta.values()),
        frames=frames,
        records=records,
        unique=len(known),
        summary=dict(flags),
    )
    atomic_json(dest / "inputs.json", report)
    print(
        len(records),
        "records",
        len(known),
        "unique",
        dict(flags),
        digest(dest / "inputs.json"),
        flush=True,
    )


def run(root, out):
    if out.resolve().is_relative_to(root.resolve()) or out.exists() or out.is_symlink():
        raise ValueError("Choose a fresh output outside the snapshot")
    cfg = checked_config()
    data = Snapshot(root, sha256=cfg["snapshot"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "verified"
        stage.mkdir()
        extract(data, cfg, stage)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.snapshot, a.out)
