"""Materialize matched hydrogen sites and a conservative local-force curriculum from Carbon."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import contact_sites as sites
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from check_release import verify_files

from atompile import carbon, force_policy, records, sft, tasks
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm import local_axes

INDEX = Path("reports/contact-sites.csv")
AUDIT = Path("reports/contact-sites.json")
CARD = Path("cards/contact-training.md")
FRAMES = pa.schema([pa.field("carbon_row", pa.int64()), *carbon.SCHEMA])
TEXT = pa.string()
SITE = pa.schema(
    dict(
        carbon_row=pa.int64(),
        hydrogen=pa.int32(),
        geometry_sha256=TEXT,
        source=TEXT,
        preparation=TEXT,
        indices=pa.list_(pa.int32()),
        translations=pa.list_(pa.list_(pa.int32())),
        edges_microangstrom=pa.list_(pa.int32()),
        error_microangstrom=pa.list_(pa.int32()),
        force_ev_a=pa.list_(pa.float32()),
        outward_ev_a=pa.float64(),
        neighbor_indices=pa.list_(pa.int32()),
        basis=pa.list_(pa.list_(pa.float64())),
        components_ev_a=pa.list_(pa.float64()),
        prompt_id=TEXT,
        disposition=TEXT,
    )
)
TABLES = {"frames": FRAMES, "sites": SITE, "supervised": sft.SCHEMA}


def selected():
    proof = json.loads(AUDIT.read_bytes())
    if digest(INDEX) != proof["sites"] or digest(sites.CENSUS) != proof["census"]:
        raise ValueError("Changed site index")
    d = json.loads(sites.CENSUS.read_bytes())
    with INDEX.open(newline="") as f:
        rows = [
            {k: v if k in sites.FIELDS[:3] else int(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]
    if sites.summarize(rows, d) != proof["summary"]:
        raise ValueError("Different match summary")
    return d, [r for r in rows if r["split"] == "train"]


def get_frames(parent, rows):
    ids = np.array(sorted({r["row"] for r in rows}), dtype=np.int64)
    if not len(ids) or ids[0] < 0 or ids[-1] >= parent.counts[carbon.NAME]["train"]:
        raise ValueError("Invalid training frame")
    chunks = []
    offset = 0
    for batch in parent.batches(carbon.NAME, "train", batch_size=2048):
        subset = ids[(ids >= offset) & (ids < offset + len(batch))]
        if len(subset):
            keep = batch.take(pa.array(subset - offset))
            if not keep.schema.equals(carbon.SCHEMA):
                raise ValueError("Invalid carbon schema")
            chunks.append(pa.record_batch([pa.array(subset), *keep.columns], schema=FRAMES))
        offset += len(batch)
    result = pa.Table.from_batches(chunks, schema=FRAMES).combine_chunks()
    if not np.array_equal(result["carbon_row"].to_numpy(), ids):
        raise ValueError("Incomplete carbon evidence")
    return result


def projection(frame, hit):
    z = frame["atomic_numbers"]
    c = hit["hydrogen"]
    f = np.array(frame["forces_ev_a"][c], float)
    nums = [hit["carbon_1"], hit["carbon_2"]]
    shifts = np.array([[hit[k + n] for k in ("i", "j", "k")] for n in ("1", "2")])
    if (
        z[c] != 1
        or any(z[i] != 6 for i in nums)
        or not np.isfinite(f).all()
        or np.any(shifts[:, ~np.asarray(frame["pbc"], bool)] != 0)
    ):
        raise ValueError("Wrong sites or lattice shifts")
    xyz = np.asarray(frame["positions_angstrom"])
    vectors = xyz[nums] - xyz[c]
    if shifts.any():
        vectors += shifts @ np.asarray(frame["cell_angstrom"])
    edges = list(np.linalg.norm(vectors, axis=1)) + [np.linalg.norm(vectors[0] - vectors[1])]
    micro = [int(np.floor(x * 1e6 + 0.5)) for x in edges]
    if micro != [hit["h_c1"], hit["h_c2"], hit["c1_c2"]] or not edges[1]:
        raise ValueError("Geometry differs from census")
    return nums, shifts.tolist(), micro, f, float(-vectors[1] @ f / edges[1])


def disposition(frame, f, components):
    if frame["large_residual"]:
        return "torque"
    if not force_policy.trusted(frame["source"]):
        return "v1_excluded_source"
    if components is None:
        return "no_local_frame"
    if not 0.05 < np.linalg.norm(f) < 30:
        return "magnitude"
    scores = sorted(abs(v) for v in components)
    if scores[1] > 0.93 * scores[2]:
        return "ambiguous"
    return "selected"


def make_site(frame, hit, refs, limit):
    if (
        frame["split"] != "train"
        or hit["split"] != "train"
        or frame["composition_split"] != "train"
        or tasks.split_for(frame["group"]) != "train"
        or frame["in_audit"]
        or frame["source"] != hit["source"]
        or frame["geometry_sha256"] != hit["geometry_sha256"]
        or frame["carbon_row"] != hit["row"]
        or frame["force_origin"] != ("ani_reference" if frame["source"] == "ani2x" else "frame")
    ):
        raise ValueError("Different split, label origin or example")
    nums, shifts, edges, f, sign = projection(frame, hit)
    errors = [
        max(abs(a - b) for a, b in zip(edges, v["edges"], strict=True)) for v in refs.values()
    ]
    kinds = {name.rsplit("-", 1)[1] for name, e in zip(refs, errors, strict=True) if e <= limit}
    if errors != [hit[name] for name in refs] or len(kinds) != 1:
        raise ValueError("Wrong contact reference")
    h = hit["hydrogen"]
    site = dict(
        carbon_row=hit["row"],
        hydrogen=h,
        source=hit["source"],
        geometry_sha256=hit["geometry_sha256"],
        preparation=kinds.pop(),
        indices=nums,
        translations=shifts,
        edges_microangstrom=edges,
        error_microangstrom=errors,
        force_ev_a=f.tolist(),
        outward_ev_a=round(sign, 10) + 0.0,
        components_ev_a=None,
        neighbor_indices=None,
        basis=None,
        prompt_id=None,
    )
    env = tasks.neighbors(frame, h, limit=240000)
    axes = local_axes.local(env[1]) if env is not None else None
    text = None
    if axes is not None:
        z = frame["atomic_numbers"]
        symbols = [records.SYMBOLS[z[i]] for i in env[0]]
        text = axes.render("H", symbols, frame["method"])
        site.update(
            components_ev_a=(np.round(f @ axes.basis, 10) + 0.0).tolist(),
            neighbor_indices=env[0][axes.order].tolist(),
            basis=(np.round(axes.basis, 10) + 0.0).tolist(),
            prompt_id=tasks.fingerprint(text),
        )
    site["disposition"] = disposition(frame, f, site["components_ev_a"])
    if site["disposition"] != "selected":
        return site, None
    v = np.array(site["components_ev_a"])
    a = int(abs(v).argmax())
    answer = local_axes.ACTIONS[2 * a + int(v[a] < 0)]
    return site, sft.conversation(
        site["prompt_id"], "force_local", frame["group"], frame["source"], text, answer
    )


def training(frame_table, hits, refs, limit):
    frames = {r["carbon_row"]: r for r in frame_table.to_pylist()}
    measured = []
    prompts = defaultdict(list)
    for hit in hits:
        site, conversation = make_site(frames[hit["row"]], hit, refs, limit)
        measured.append(site)
        if conversation is not None:
            prompts[site["prompt_id"]].append((site, conversation))
    examples = []
    for choices in prompts.values():
        if len({(c["group"], c["completion"][0]["content"]) for s, c in choices}) != 1:
            for s, _ in choices:
                s["disposition"] = "conflict"
        else:
            examples.append(choices[0][1])
            for s, _ in choices[1:]:
                s["disposition"] = "duplicate"
    if len(frames) != len(frame_table) or len(examples) != sum(
        s["disposition"] == "selected" for s in measured
    ):
        raise ValueError("Wrong frame or prompt count")
    return dict(
        frames=frame_table,
        sites=pa.Table.from_pylist(measured, schema=SITE),
        supervised=pa.Table.from_pylist(examples, schema=sft.SCHEMA),
    )


def summary(tables):
    rows = tables["sites"].to_pylist()
    answers = {r["id"]: r["completion"][0]["content"] for r in tables["supervised"].to_pylist()}

    def stats(items):
        picked = [r for r in items if r["disposition"] == "selected"]
        return dict(
            sites=len(items),
            geometries=len({r["geometry_sha256"] for r in items}),
            disposition=dict(Counter(r["disposition"] for r in items)),
            selected_sources=dict(Counter(r["source"] for r in picked)),
            answers=dict(Counter(answers[r["prompt_id"]] for r in picked)),
        )

    return dict(
        rows={k: len(v) for k, v in tables.items()},
        atoms=sum(tables["frames"]["n_atoms"].to_pylist()),
        all=stats(rows),
        **{k: stats([x for x in rows if x["preparation"] == k]) for k in ("damped", "opened")},
    )


def train(parent):
    d, hits = selected()
    if parent.sha256 != d["settings"]["carbon"]:
        raise ValueError("Changed carbon edition")
    frames = get_frames(parent, hits)
    return training(frames, hits, d["references"], round(d["settings"]["primary_angstrom"] * 1e6))


def build(root, out):
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a new folder outside the inputs")
    d = json.loads(sites.CENSUS.read_bytes())
    parent = Snapshot(root, sha256=d["settings"]["carbon"])
    tables = train(parent)
    result = summary(tables)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        scratch = Path(tmp)
        package = Package(scratch / "release", link_large=False)
        for name, t in tables.items():
            dest = scratch / (name + ".parquet")
            pq.write_table(t, dest, compression="zstd", compression_level=6, row_group_size=1024)
            package.table(name, "train", dest, rows=len(t))
        for file in carbon.NOTICES:
            key = "provenance/" + file
            package.add(parent.root / key, key, sha256=parent.files[key]["sha256"])
        for name, info in (
            ("selection", d["settings"]),
            ("references", d["references"]),
            ("counts", result),
        ):
            atomic_json(scratch / (name + ".json"), info)
            package.add(scratch / (name + ".json"), "provenance/contact-" + name + ".json")
        package.add(
            Path("third_party/Diamond_Machine_Parts.LICENSE"),
            "provenance/Diamond_Machine_Parts.LICENSE",
        )
        package.finish(
            CARD,
            "AtomPile Hydrogen Contacts",
            "supervised",
            dict(CARBON=parent.sha256, INDEX=digest(INDEX)),
        )
        manifest = digest(package.path / "manifest.json")
        verify_files(package.path, manifest)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        package.path.rename(out)
    return dict(
        **result,
        sha256=manifest,
        bytes=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("carbon", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.report and any(a.report.resolve().is_relative_to(x.resolve()) for x in (a.carbon, a.out)):
        p.error("Keep the report separate")
    result = build(a.carbon, a.out)
    print(result)
    if a.report:
        atomic_json(a.report, result)
