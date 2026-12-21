"""Check the local composition of C-H-C matches in force calculations with extra elements."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import contact_sites as sites
import numpy as np
import pyarrow.parquet as pq
import wider_contacts as wide

from atompile import stream, tasks
from atompile.fetch import atomic_json, digest
from atompile.records import SYMBOLS
from nanollm import local_axes

KINDS = ("damped", "opened")
EXTRA = (
    "closest_element",
    "closest_other_angstrom",
    "others_in_eight",
    "carbons_shown",
    "valid_axes",
    "outward_ev_a",
)


def load(path):
    return json.loads(path.read_bytes())


def read(folder, split, d, plan):
    root = folder / split
    x = load(root / "report.json")
    t = x["totals"]
    index, data = root / (split + ".csv"), root / (split + ".parquet")
    if (
        x["plan"] != plan
        or x["carbon"] != d["splits"][split]["observations"]
        or digest(index) != x["locator"]
        or digest(data) != x["evidence"]
    ):
        raise ValueError("Changed mixed-site inputs")
    with index.open(newline="") as f:
        rows = [
            {k: v if k in wide.HEADER[:4] else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]
    frames = pq.ParquetFile(data)
    if (
        len(rows) != t.get("hits", 0)
        or frames.metadata.num_rows != t.get("hit_frames", 0)
        or not frames.schema_arrow.equals(stream.SCHEMA)
    ):
        raise ValueError("Different mixed-site counts")
    return rows, frames, x


def context(hit, frame, refs, limit):
    z = np.asarray(frame["atomic_numbers"])
    h = hit["hydrogen"]
    xyz = np.asarray(frame["positions_angstrom"])
    foreign = (z != 1) & (z != 6)
    if (
        not foreign.any()
        or z[h] != 1
        or frame["in_audit"] != (hit["split"] == "audit")
        or (hit["split"] != "audit" and frame["composition_split"] != hit["split"])
        or any(frame[k] != hit[k] for k in ("source", "lock_id", "frame_row", "geometry_sha256"))
    ):
        raise ValueError("Coordinates or assignment differ")
    if frame["force_origin"] != ("ani_reference" if frame["source"] == "ani2x" else "frame"):
        raise ValueError("Unverified force source")
    # Check the nearest two C atoms independently from the mixed structure.
    pbc = np.asarray(frame["pbc"], bool)
    cell = np.asarray(frame["cell_angstrom"] if pbc.any() else np.zeros((3, 3)))
    if pbc.any():
        independent = sites.reference(z, xyz, pbc, cell, 2.5)
        expected = independent[independent[:, 0] == h][0].tolist()
        if expected != [hit[k] for k in sites.FIELDS[4:]]:
            raise ValueError("ASE image disagreement")
    else:
        d = np.linalg.norm(xyz - xyz[h], axis=1)
        m = np.floor(d * 1e6 + 0.5).astype(np.int64)
        c = np.flatnonzero((z == 6) & (d <= 2.5))
        order = c[np.argsort(m[c], kind="stable")]
        if (
            order[:2].tolist() != [hit["carbon_1"], hit["carbon_2"]]
            or hit["h_c3"] != (m[order[2]] if len(order) > 2 else -1)
            or any(hit[a + k] for a in "ijk" for k in "12")
        ):
            raise ValueError("Different molecular neighborhood")
    shift = np.array([[hit[a + k] for a in "ijk"] for k in "12"])
    vectors = xyz[[hit["carbon_1"], hit["carbon_2"]]] - xyz[h] + shift @ cell
    edges = [*np.linalg.norm(vectors, axis=1), np.linalg.norm(vectors[0] - vectors[1])]
    micro = np.floor(np.array(edges) * 1e6 + 0.5).astype(np.int64)
    if micro.tolist() != [hit[k] for k in ("h_c1", "h_c2", "c1_c2")] or any(
        max(abs(micro - ref["edges"])) != hit[k] for k, ref in refs.items()
    ):
        raise ValueError("Different triangle")
    kinds = {k.split("-")[-1] for k in refs if hit[k] <= limit}
    if len(kinds) != 1:
        raise ValueError("Unidentified local geometry")
    kind = kinds.pop()
    force = np.array(frame["forces_ev_a"][h])
    if not np.isfinite(force).all():
        raise ValueError("Missing force")
    outward = round(float(-force @ vectors[1] / edges[1]), 8)
    env = tasks.neighbors(frame, h, limit=240000)
    record = dict(
        preparation=kind,
        closest_element=None,
        closest_other_angstrom=None,
        others_in_eight=None,
        carbons_shown=None,
        valid_axes=False,
        outward_ev_a=outward,
    )
    if env is None:
        return record
    ids, delta, r = env
    extra = np.flatnonzero(foreign[ids])
    if len(extra):
        j = extra[0]
        record.update(
            closest_element=SYMBOLS[z[ids[j]]], closest_other_angstrom=round(float(r[j]), 8)
        )
    axes = local_axes.local(delta)
    if axes is not None:
        shown = delta[axes.order]
        both = all(np.min(np.linalg.norm(shown - v, axis=1)) < 1e-6 for v in vectors)
        record.update(
            valid_axes=True, carbons_shown=both, others_in_eight=int(foreign[ids[axes.order]].sum())
        )
    return record


def summary(rows):
    valid = [r for r in rows if r["valid_axes"]]
    ch = [r for r in valid if r["carbons_shown"] and r["others_in_eight"] == 0]
    clean = [r for r in ch if r["closest_element"] is None]
    return dict(
        sites=len(rows),
        frames=len({r["ordinal"] for r in rows}),
        ordered_geometries=len({r["geometry_sha256"] for r in rows}),
        valid_axes=len(valid),
        carbons_shown=sum(r["carbons_shown"] for r in valid),
        visible_ch_only=len(ch),
        nothing_else_within_5=len(clean),
        positive=sum(r["outward_ev_a"] > 0 for r in rows),
        negative=sum(r["outward_ev_a"] < 0 for r in rows),
        nearest_other=dict(Counter(r["closest_element"] or "none" for r in valid)),
        sources=dict(Counter(r["source"] for r in rows)),
    )


def annotate(rows, frames, refs, cfg):
    count = 0
    limit = round(cfg["primary_angstrom"] * 1e6)
    position = 0
    for b in frames.iter_batches(batch_size=256, use_threads=False):
        for frame in b.to_pylist():
            if count >= len(rows):
                raise ValueError("Unreferenced frame")
            ordinal = rows[count]["ordinal"]
            if ordinal != position:
                raise ValueError("Changed ordinal")
            used = set()
            while count < len(rows) and rows[count]["ordinal"] == ordinal:
                r = rows[count]
                if r["hydrogen"] in used:
                    raise ValueError("Duplicate site")
                used.add(r["hydrogen"])
                r.update(context(r, frame, refs, limit))
                count += 1
            position += 1
    if count != len(rows):
        raise ValueError("Missing frames")


def run(root, folder, out):
    d = load(sites.CENSUS)
    refs = d["references"]
    cfg = d["settings"]
    plan = dict(
        parent=load(wide.META)["snapshot"],
        carbon=digest(sites.CENSUS),
        source=digest(Path(wide.__file__)),
        references=refs,
        threshold=cfg["primary_angstrom"],
    )
    audit = dict(plan=plan, splits={})
    all_sites = []
    by_source = io.StringIO()
    writer = csv.writer(by_source, lineterminator="\n")
    writer.writerow(
        [
            "split",
            "source",
            "preparation",
            "hydrogen",
            "mixed_h",
            "with_two_carbons",
            "sites",
            "frames",
            "valid_axes",
            "carbons_shown",
            "visible_ch_only",
            "nothing_else_within_5",
        ]
    )
    for split in d["splits"]:
        rows, frames, x = read(folder, split, d, plan)
        annotate(rows, frames, refs, cfg)
        group = defaultdict(list)
        for r in rows:
            group[r["source"], r["preparation"]].append(r)
        for name, ct in x["sources"].items():
            if not ct["mixed_h"]:
                continue
            for kind in KINDS:
                v = summary(group[name, kind])
                writer.writerow(
                    [
                        split,
                        name,
                        kind,
                        ct["hydrogen"],
                        ct["mixed_h"],
                        ct.get("with_pair", 0),
                        *[
                            v[k]
                            for k in (
                                "sites",
                                "frames",
                                "valid_axes",
                                "carbons_shown",
                                "visible_ch_only",
                                "nothing_else_within_5",
                            )
                        ],
                    ]
                )
        by_kind = {k: summary([r for r in rows if r["preparation"] == k]) for k in KINDS}
        for r in rows:
            r["row"] = r["ordinal"]
        all_sites.extend(rows)
        audit["splits"][split] = dict(
            counts=x["totals"], observations=x["additional"], matched_sites=x["locator"], **by_kind
        )
        print(
            split,
            len(rows),
            [(k, v["visible_ch_only"], v["nothing_else_within_5"]) for k, v in by_kind.items()],
            flush=True,
        )
        if rows:
            with (folder / split / "context.csv").open("w", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[*wide.HEADER, *refs, "preparation", *EXTRA],
                    extrasaction="ignore",
                    lineterminator="\n",
                )
                w.writeheader()
                w.writerows(rows)
    audit["fitting"] = sites.exposure(root, all_sites, cfg, refs)
    out.mkdir(exist_ok=True, parents=True)
    table = out / "wider-contacts.csv"
    table.write_text(by_source.getvalue())
    audit["table"] = digest(table)
    atomic_json(out / "wider-contacts.json", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if any(path.resolve().is_relative_to(a.parent.resolve()) for path in [a.data, a.out]):
        p.error("Keep derived files outside the snapshot")
    run(a.parent, a.data, a.out)
