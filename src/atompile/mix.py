"""Draw a reproducible, source-balanced training file from an AtomPile SFT edition."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict, deque
from heapq import heappush, heappushpop
from pathlib import Path

from . import exposure, sft
from .fetch import atomic_json, digest

VERSION = "atompile-mix-v1"


def rank(seed, purpose, identity):
    return hashlib.sha256(f"{VERSION}/{seed}/{purpose}/{identity}".encode()).digest()


def draw(bins, limit, seed):
    """Take one row per source per round. Exhausted sources drop out."""
    order = sorted(bins, key=lambda src: (rank(seed, "source", src), src))
    queue = deque((src, sorted(bins[src])) for src in order)
    for _ in range(limit):
        if not queue:
            break
        source, rows = queue.popleft()
        _, key = rows.pop()
        yield source, key
        if rows:
            queue.append((source, rows))


def select(parent, family, counts, limit, seed, seen):
    """Rank using the metadata or the common request before either motor is specified."""
    groups = defaultdict(lambda: defaultdict(list))
    tasks = Counter()
    sources = Counter()
    available = Counter()
    assemblies = {}
    windows = set()
    columns = ["id", "task", "source"]
    if family in ("machines", *sft.PROGRAMS):
        columns.append("prompt")
    for batch in exposure.batches(parent, family, sft.SCHEMA, columns):
        for row in batch.to_pylist():
            key, task, source = row["id"], row["task"], row["source"]
            raw = bytes.fromhex(key)
            if len(raw) != 32 or raw.hex() != key or raw in seen:
                raise ValueError("Invalid or repeated SFT ID")
            seen.add(raw)
            tasks[task] += 1
            sources[source] += 1
            available[task, source] += 1
            identity = key
            if task == "assembly":
                base, _ = exposure.program_key(row["prompt"][0]["content"], family)
                identity = base.hex()
                if identity in windows or source != "moore":
                    raise ValueError("Repeated or unexpected assembly request")
                windows.add(identity)
                assemblies[key] = identity
            # A source cannot contribute more than the limit for the entire task.
            heap = groups[task][source]
            item = (-int.from_bytes(rank(seed, "sample", identity)), key)
            if len(heap) < limit:
                heappush(heap, item)
            else:
                heappushpop(heap, item)
    if tasks != counts["tasks"] or sources != counts["sources"]:
        raise ValueError("Training rows differ from the SFT receipt")
    chosen = {}
    stats = {}
    for task, bins in sorted(groups.items()):
        kept = Counter()
        for source, key in draw(bins, limit, seed):
            kept[source] += 1
            chosen[key] = assemblies.get(key)
        stats[task] = dict(
            available=tasks[task],
            selected=kept.total(),
            sources={s: dict(available=available[task, s], selected=kept[s]) for s in sorted(bins)},
        )
    return chosen, stats, windows


def write_family(parent, family, chosen, seed, buf, offsets, labels, menus):
    """Read back the selected rows exactly, retaining the original supervision."""
    for batch in exposure.batches(parent, family, sft.SCHEMA):
        take = [i for i, key in enumerate(batch["id"].to_pylist()) if key in chosen]
        if not take:
            continue
        for row in batch.take(take).to_pylist():
            key = row["id"]
            base = chosen.pop(key)
            if base is not None:
                text = row["prompt"][0]["content"]
                request, menu = exposure.program_key(text, family)
                answer = row["completion"][0]["content"]
                if request.hex() != base or (
                    family in sft.PROGRAMS
                    and (answer not in menu or menus.setdefault(base, menu) != menu)
                ):
                    raise ValueError("Inconsistent assembly or menu")
                labels[family][base] = answer
            record = dict(row, family=family, assembly_key=base)
            payload = json.dumps(
                record, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
            )
            offsets.append((rank(seed, "order", key), buf.tell()))
            buf.write(payload.encode() + b"\n")
    if chosen:
        raise ValueError("Missing selected training rows")


def sample(parent, edition, folder, limit, seed):
    seen, windows = set(), None
    offsets, stats, menus = [], {}, {}
    labels = defaultdict(dict)
    # Only the selected byte offsets and metadata must fit in memory during the shuffle.
    with tempfile.TemporaryFile(dir=folder) as buf:
        for family in sft.SETS:
            if family not in parent.counts:
                continue
            chosen, stats[family], requests = select(
                parent, family, edition["groups"][family], limit, seed, seen
            )
            if requests:
                if windows is not None and windows != requests:
                    raise ValueError("Assembly curricula cover different requests")
                windows = requests
            write_family(parent, family, chosen, seed, buf, offsets, labels, menus)
        if not offsets:
            raise ValueError("No training conversations")
        selected = next(iter(labels.values()), {}).keys()
        if any(v.keys() != selected for v in labels.values()):
            raise ValueError("Selected assemblies differ across configurations")
        changed = None
        if all(f in labels for f in sft.PROGRAMS):
            changed = sum(labels["library"][k] != labels["powered"][k] for k in selected)
        train = folder / "train.jsonl"
        with train.open("xb") as stream:
            for _, offset in sorted(offsets):
                buf.seek(offset)
                stream.write(buf.readline())
    return dict(
        version=VERSION,
        sft=parent.sha256,
        parent=edition["parent"],
        seed=seed,
        per_task=limit,
        available=len(seen),
        selected=len(offsets),
        assembly_requests=len(selected),
        different_motor_targets=changed,
        groups=stats,
        sha256=digest(train),
        bytes=train.stat().st_size,
    )


def build(source, dest, *, per_task, seed=0, sha256=None):
    """Write shuffled JSON Lines and the selection record outside the original snapshot."""
    if type(per_task) is not int or per_task < 1 or type(seed) is not int:
        raise ValueError("Use a positive example count and an integer seed")
    source, dest = Path(source), Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("Write outside the SFT snapshot")
    parent = sft.Parent(source, sha256)
    edition = json.loads(parent.path("provenance/edition.json").read_bytes())
    if (
        edition["version"] != "atompile-sft-v1"
        or set(parent.counts) != set(edition["groups"])
        or set(parent.counts).difference(sft.SETS)
        or any(set(v) != {"train"} for v in parent.counts.values())
    ):
        raise ValueError("Expected a train-only AtomPile SFT edition")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".mix-") as directory:
        folder = Path(directory) / "mix"
        folder.mkdir()
        record = sample(parent, edition, folder, per_task, seed)
        atomic_json(folder / "selection.json", record)
        for name in ("catalog.json", "Diamond_Machine_Parts.LICENSE", "edition.json"):
            shutil.copyfile(parent.path("provenance/" + name), folder / name)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        folder.rename(dest)
    return record
