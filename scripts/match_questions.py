"""Build Matched Science groups with identical simple cues and balanced answers."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from atompile import science_rules as rules
from atompile import sft, tasks
from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint

BASE = Path(__file__).resolve().parents[1]
CFG = BASE / "configs/matched.json"
CARD = BASE / "cards/matched.md"
TABLE = "tasks_aligned"
SOURCE = Path("artifacts/snapshots/v1/atompile")
DEST = Path("artifacts/experiments/matched")
WIDTH = dict(species=4, force=6, population=2)
ADDRESS = ("id", "source", "object", "source_rows")
CREDITS = (
    "catalog.json",
    "objects.csv",
    "Diamond_Machine_Parts.LICENSE",
    "ani_reference.json",
    "ani_force_labels.json",
    "tasks_aligned.json",
)
TEXT = pa.string()
SCHEMA = {
    "matched_questions": pa.schema(
        dict(id=TEXT, task=TEXT, prompt=sft.CHAT, choices=pa.list_(TEXT))
    ),
    "matched_keys": pa.schema(
        dict(
            id=TEXT,
            task=TEXT,
            answer=TEXT,
            block=TEXT,
            group=TEXT,
            parent_id=TEXT,
            parent_row=pa.int64(),
            source=TEXT,
            object=TEXT,
            source_row=pa.int64(),
            details=TEXT,
            referenced=pa.bool_(),
            corrected=pa.bool_(),
        )
    ),
    "supervised": sft.SCHEMA,
}


def settings():
    cfg = json.loads(CFG.read_bytes())
    if (
        cfg["version"] != "matched-science-1"
        or cfg["table"] != TABLE
        or tuple(cfg["splits"]) != tasks.SPLITS
        or cfg["exclude"] != ["science_examples", "force_cartesian", "force_local"]
    ):
        raise ValueError("Changed cohort definition")
    return cfg


def read(snapshot, table, split, fields):
    for b in snapshot.batches(table, split, columns=list(fields), batch_size=4096):
        yield from zip(*(c.to_pylist() for c in b.columns), strict=True)


def hashed(text):
    return hashlib.sha256(text.encode("utf8")).digest()


def uniqueness(data, config):
    """Count masked questions without options, including those rejected later."""
    reserved = set()
    addresses = set()
    masks = set()
    for table in config["exclude"]:
        for split in data.counts[table]:
            for uid, src, obj, ids, t, text in read(
                data, table, split, (*ADDRESS, "task", "prompt")
            ):
                reserved.add(uid)
                addresses.update((src, obj, i) for i in ids)
                if t == "species":
                    masks.add(hashed(text.rsplit("\n", 2)[0]))
    repeated = set()
    seen = set()
    for split in tasks.SPLITS:
        for task, text in read(data, TABLE, split, ("task", "prompt")):
            if task == "species":
                key = hashed(text.rsplit("\n", 2)[0])
                if key in seen:
                    repeated.add(key)
                seen.add(key)
    receipt = dict(
        reserved_questions=len(reserved),
        reserved_rows=len(addresses),
        reserved_masks=len(masks),
        repeated_masks=len(repeated),
        distinct_masks=len(seen),
    )
    return (reserved, addresses, masks | repeated), receipt


def signature(task, src, body, options):
    """The matched text consists of everything except coordinate and distance fields."""
    lines = body.splitlines()
    if task == "population":
        left, right = rules.centers(options)
        symbols = [o.split()[2::2] for o in options]
        if left != right or not all(symbols):
            return None
        fixed = [body, left, symbols]
    else:
        symbols = [s.split()[0] for s in lines[2:]]
        fixed = [lines[:2], symbols]
        if task == "force":
            x, y, z = rules.xyz(lines[2])
            vals = (-x, x, -y, y, -z, z)
            if vals.count(max(vals)) != 1:
                return None
            fixed.append(vals.index(max(vals)))
    return bytes.fromhex(fingerprint([task, src, fixed]))


def candidates(data, split, blocked, seed):
    reserved, addresses, masks = blocked
    groups = {t: defaultdict(list) for t in WIDTH}
    counts = {t: Counter() for t in WIDTH}
    rows = read(data, TABLE, split, (*ADDRESS, "task", "prompt", "answer"))
    for i, (uid, src, obj, ids, t, text, answer) in enumerate(rows):
        if t not in WIDTH:
            continue
        stat = counts[t]
        stat["input"] += 1
        if len(ids) != 1:
            raise ValueError("Expected one frame per site question")
        if uid in reserved or (src, obj, ids[0]) in addresses:
            stat["prior"] += 1
            continue
        body, letters, options = rules.parts(text)
        if len(letters) != WIDTH[t] or answer not in letters or uid != tasks.fingerprint(text):
            raise ValueError("Unexpected parent menu or prompt")
        if t == "species" and hashed(body) in masks:
            stat["repeated_or_reserved_mask"] += 1
            continue
        signature_id = signature(t, src, body, options)
        if signature_id is None:
            stat["ineligible"] += 1
            continue
        label = options[letters.index(answer)] if t == "species" else answer
        groups[t][signature_id].append((hashed(f"{seed}/{uid}"), label, i))
        stat["eligible"] += 1
    return groups, counts


def pack(items, k):
    """Take one of each of the k most abundant remaining targets."""
    pool = defaultdict(list)
    for _, label, i in sorted(items, reverse=True):
        pool[label].append(i)
    while len(pool) >= k:
        take = sorted(pool, key=lambda s: (-len(pool[s]), s))[:k]
        yield {label: pool[label].pop() for label in take}
        for label in take:
            if not pool[label]:
                del pool[label]


def schedule(groups, counts, seed):
    selected = {}
    for task, group in groups.items():
        n = WIDTH[task]
        stat = counts[task]
        for signature_id, items in group.items():
            if len(items) < n:
                continue
            for j, indices in enumerate(pack(items, n)):
                b = fingerprint([seed, task, signature_id.hex(), j, sorted(indices.values())])
                opts = (
                    sorted(indices, key=lambda x: hashed(f"{seed}/{b}/{x}"))
                    if task == "species"
                    else None
                )
                stat["blocks"] += 1
                for label, index in indices.items():
                    if index in selected:
                        raise ValueError("Repeated parent row")
                    selected[index] = (task, b, opts, label)
                    stat["kept"] += 1
        stat["unmatched"] = stat["eligible"] - stat["kept"]
        if (
            stat["kept"] == 0
            or stat["kept"] != stat["blocks"] * n
            or stat["input"]
            != sum(
                stat[x] for x in ("prior", "repeated_or_reserved_mask", "ineligible", "eligible")
            )
        ):
            raise ValueError("Incomplete counts")
    return selected


def original_rows(data, split, selected):
    i = 0
    wanted = sorted(selected, reverse=True)
    for batch in data.batches(TABLE, split, batch_size=8192):
        end = i + len(batch)
        indices = []
        while wanted and wanted[-1] < end:
            indices.append(wanted.pop())
        if indices:
            part = batch.take(pa.array([j - i for j in indices], type=pa.int64()))
            for j, row in zip(indices, part.to_pylist(), strict=True):
                q = tasks.Example.read(row)
                if q.split != split or tasks.split_for(q.group) != split or len(q.source_rows) != 1:
                    raise ValueError("Wrong composition split")
                yield j, q
        i = end
    if wanted or i != data.counts[TABLE][split]:
        raise ValueError("Missing selected rows")


def replace_menu(q, opts, label):
    body, actions, orig = rules.parts(q.prompt)
    if len(opts) != 4 or len(set(opts)) != 4 or orig[actions.index(q.answer)] != label:
        raise ValueError("Wrong species")
    menu = "  ".join(f"{a} {v}" for a, v in zip(actions, opts, strict=True))
    return replace(
        q, prompt=body + "\n" + menu + "\nReturn one letter.", answer=actions[opts.index(label)]
    )


def materialize(data, split, selected):
    changes = {
        uid: (claim, corrected)
        for name, uid, ok, claim, corrected in read(
            data,
            "ani_force_labels",
            split,
            ("collection", "id", "eligible", "reference_answer", "different_answer"),
        )
        if name == "tasks" and ok
    }
    rows = []
    sources = defaultdict(Counter)
    for index, orig in original_rows(data, split, selected):
        task, block, menu, label = selected[index]
        if task != orig.task:
            raise ValueError("Changed target task")
        q = replace_menu(orig, menu, label) if task == "species" else orig
        aligned = task == "force" and q.source == "ani2x"
        if aligned != (orig.id in changes) or (aligned and q.answer != changes[orig.id][0]):
            raise ValueError("Changed force alignment")
        key = dict(
            id=q.id,
            task=task,
            answer=q.answer,
            block=block,
            group=q.group,
            parent_id=orig.id,
            parent_row=index,
            source=q.source,
            object=q.object,
            source_row=q.source_rows[0],
            details=q.details,
            referenced=aligned,
            corrected=aligned and changes[orig.id][1],
        )
        entry = dict(
            id=q.id,
            task=task,
            prompt=[dict(role="user", content=q.prompt)],
            choices=list(q.actions),
        )
        rows.append((entry, key, sft.single(q, "science") if split == "train" else None))
        sources[task][q.source] += 1
    if len(rows) != len(selected) or len({q[0]["id"] for q in rows}) != len(rows):
        raise ValueError("Inconsistent number of questions")
    rows.sort(key=lambda row: row[0]["id"])
    content = {
        name: [r[i] for r in rows]
        for i, name in enumerate(SCHEMA)
        if name != "supervised" or split == "train"
    }
    keys = content["matched_keys"]
    summary = dict(
        rows=len(rows),
        sources={k: dict(sorted(v.items())) for k, v in sorted(sources.items())},
        compositions=len({r["group"] for r in keys}),
        source_rows=len({(r["source"], r["object"], r["source_row"]) for r in keys}),
        referenced=sum(r["referenced"] for r in keys),
        corrected=sum(r["corrected"] for r in keys),
        changed_menu=sum(r["parent_id"] != r["id"] for r in keys),
        order=fingerprint([r["id"] for r in keys]),
    )
    return content, summary


def split_tables(data, split, config, blocked):
    seed = f"{config['seed']}/{split}"
    groups, counts = candidates(data, split, blocked, seed)
    selected = schedule(groups, counts, seed)
    del groups
    tables, summary = materialize(data, split, selected)
    summary["counts"] = {k: dict(v) for k, v in counts.items()}
    return tables, summary


def add_table(pkg, folder, name, split, rows):
    path = folder / f"{split}-{name}.parquet"
    table = pa.Table.from_pylist(rows, schema=SCHEMA[name])
    pq.write_table(table, path, compression="zstd", compression_level=6, row_group_size=2048)
    with pq.ParquetFile(path) as p:
        if not p.read().equals(table):
            raise ValueError("Failed to recover exact table")
    pkg.table(name, split, path, rows=len(rows))


def build(root, dest):
    config = settings()
    data = Snapshot(root, sha256=config["parent"])
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(data.root):
        raise FileExistsError("Choose a new folder outside the original snapshot")
    dest.parent.mkdir(parents=True, exist_ok=True)
    blocked, distinct = uniqueness(data, config)
    print("Excluded", distinct, flush=True)
    report = dict(config=config, uniqueness=distinct, partitions={})
    ids = set()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        scratch = Path(tmp)
        pkg = Package(scratch / "release", link_large=False)
        for split in config["splits"]:
            tables, meta = split_tables(data, split, config, blocked)
            new = {q["id"] for q in tables["matched_questions"]}
            if ids & new or new & blocked[0]:
                raise ValueError("Overlapping prompts")
            ids.update(new)
            report["partitions"][split] = meta
            print(
                split, meta["rows"], {k: v["kept"] for k, v in meta["counts"].items()}, flush=True
            )
            for name, rows in tables.items():
                add_table(pkg, scratch, name, split, rows)
            del tables, rows
        for name in CREDITS:
            key = "provenance/" + name
            pkg.add(referenced(data.root, data.files, key), key, sha256=data.files[key]["sha256"])
        atomic_json(scratch / "selection.json", report)
        pkg.add(scratch / "selection.json", "provenance/selection.json")
        pkg.finish(CARD, "AtomPile Matched Science", "matched_questions", dict(PARENT=data.sha256))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        pkg.path.rename(dest)
    return dict(
        sha256=digest(dest / "manifest.json"),
        rows=len(ids),
        bytes=sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()),
        files=sum(1 for f in dest.rglob("*") if f.is_file()),
        **report,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--report", type=Path, default=Path("reports/matched.json"))
    a = p.parse_args()
    if any(a.report.resolve().is_relative_to(p.resolve()) for p in (a.root, a.out)):
        p.error("Keep the report separate")
    result = build(a.root, a.out)
    atomic_json(a.report, result)
    print(result["rows"], result["bytes"], result["sha256"])
