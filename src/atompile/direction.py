"""Local force questions paired with original Cartesian prompts and exact frames."""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from nanollm import local_axes as axes

from . import curriculum, evidence, force_policy, records, tasks
from .catalog import Catalog
from .fetch import atomic_json, digest

NAMES = ("train", "play", "validation", "test")
SCHEMA = pa.schema(
    {
        "id": pa.string(),
        "cartesian_id": pa.string(),
        "lock_id": pa.string(),
        "frame": pa.struct(list(records.SCHEMA)),
    },
    metadata={b"atompile": b"force-frame-v1"},
)
TABLES = {"local": "force_local", "cartesian": "force_cartesian", "frames": "force_frames"}


def split(role):
    return "train" if role == "play" else role


def setting(path):
    cfg = json.loads(path.read_bytes())
    if (
        cfg["version"] != "local-force-v1"
        or cfg.get("excluded_force_sources") != list(force_policy.QUARANTINE)
        or set(cfg["sizes"]) != set(NAMES)
        or not all(type(n) is int and n > 0 for n in cfg["sizes"].values())
    ):
        raise ValueError("Bad ablation plan")
    return cfg


def code():
    return {
        p.name: digest(p)
        for p in (
            Path(__file__),
            Path(axes.__file__),
            Path(tasks.__file__),
            Path(evidence.__file__),
            Path(force_policy.__file__),
        )
    }


def render(parent, row):
    """Make a geometry-only prompt before projecting the target into its axes."""
    if parent.task != "force":
        raise ValueError("Expected a Cartesian force example")
    info = json.loads(parent.details)
    c = info["center"]
    frame = tasks.neighbors(row, c, limit=240000)
    if frame is None:
        raise ValueError("No neighborhood for known site")
    indices, delta, _ = frame
    axes_here = axes.local(delta)
    if axes_here is None:
        return None
    z = row["atomic_numbers"]
    symbol = records.SYMBOLS[z[c]]
    symbols = [records.SYMBOLS[z[j]] for j in indices]
    text = axes_here.render(symbol, symbols, row["method"])
    force = np.array(row["forces_ev_a"][c])
    values = axes_here.moves @ force
    meta = dict(
        cartesian_id=parent.id,
        center=c,
        element=symbol,
        neighbor_indices=indices[axes_here.order].tolist(),
        local_to_file=axes_here.basis.T.tolist(),
        force_ev_a=force.tolist(),
        alignment=(values / np.linalg.norm(force)).tolist(),
    )
    return replace(
        parent,
        task="force_local",
        prompt=text,
        actions=axes.ACTIONS,
        answer=axes.ACTIONS[int(values.argmax())],
        details=json.dumps(meta, allow_nan=False, sort_keys=True, separators=(",", ":")),
    )


def key(ex):
    if len(ex.source_rows) != 1:
        raise ValueError("Expected a single frame")
    return ex.source, ex.object, ex.source_rows[0]


def excluded(folder, partition):
    frozen, proofs = evidence.inputs(folder, [partition])
    return {
        (ex.source, ex.object, i)
        for rows in frozen.values()
        for *_, ex in rows
        for i in ex.source_rows
    }, proofs


def pool(folder, report, partition, blocked):
    groups = defaultdict(list)
    counts = Counter()
    prefix = "Estimate the largest signed Cartesian force component on "
    for name, spec in sorted(report["files"].items()):
        if not name.startswith(partition + "/"):
            continue
        path = folder / name
        if digest(path) != spec["sha256"]:
            raise ValueError("Changed force curriculum")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, use_threads=False):
            for row in batch.filter(pc.equal(batch.column("task"), "force")).to_pylist():
                parent = tasks.Example.read(row)
                if (
                    parent.split != partition
                    or parent.task != "force"
                    or tasks.split_for(parent.group) != partition
                    or not parent.prompt.startswith(prefix)
                ):
                    raise ValueError("Unexpected Cartesian example")
                counts["considered"] += 1
                if key(parent) in blocked:
                    counts["excluded_frozen"] += 1
                    continue
                if not force_policy.trusted(parent.source):
                    counts["excluded_force_sources"] += 1
                    continue
                element = parent.prompt[len(prefix) :].split(" ", 1)[0]
                groups[(element in ("H", "C"), parent.source)].append(parent)
    if counts["considered"] != report["tasks"][partition]["force"]:
        raise ValueError("Incorrect coverage")
    return groups, counts


def balanced(groups, seed, limit):
    """Alternate C/H and other centers, cycling sources within each stratum."""
    queues = {True: deque(), False: deque()}
    for (hc, _name), group in sorted(groups.items()):
        group.sort(key=lambda ex: tasks.fingerprint(str(seed) + ex.id), reverse=True)
        queues[hc].append(group)
    for i in range(limit):
        queue = queues[i % 2 == 0] or queues[i % 2 != 0]
        if not queue:
            return
        group = queue.popleft()
        yield group.pop()
        if group:
            queue.append(group)


def sample(data, frozen, report, cfg, partition, reserved):
    blocked, proofs = excluded(frozen, partition)
    size = sum(v for k, v in cfg["sizes"].items() if split(k) == partition)
    groups, counts = pool(data / "tasks", report, partition, blocked)
    pool_rows = list(balanced(groups, cfg["seed"], (5 * size + 3) // 4))
    del groups
    shards = {(s.source.id, s.path): s for s in Catalog.load().shards}
    jobs = defaultdict(list)
    for i, ex in enumerate(pool_rows):
        shard = shards[ex.source, ex.object]
        if shard.source.role != "pool":
            raise ValueError("Invalid split source")
        jobs[shard.key].append((shard, "direction", i, ex))
    print(partition, counts, "replaying", len(pool_rows), "from", len(jobs), "objects", flush=True)
    generated = []
    sources = {}
    for j, batch in enumerate(jobs.values(), 1):
        for row, _ in evidence.part(data, batch, sources):
            i = row["ordinal"]
            parent = pool_rows[i]
            frame = row["frames"][0]
            ex = render(parent, frame)
            if ex is None:
                counts["ambiguous_axes"] += 1
                continue
            item = dict(id=ex.id, cartesian_id=parent.id, lock_id=row["lock_id"], frame=frame)
            generated.append((i, ex, parent, item))
        if j % 200 == 0:
            print(partition, "verified", j, len(generated), flush=True)
    identities = Counter(ex.id for _, ex, _, _ in generated)
    origins = Counter(key(ex) for _, ex, _, _ in generated)
    rows = [
        item
        for item in generated
        if identities[item[1].id] == 1 and origins[key(item[1])] == 1 and item[1].id not in reserved
    ]
    counts["duplicate"] = len(generated) - len(rows)
    counts["sampled"] = len(pool_rows)
    if len(rows) < size:
        raise ValueError(f"Insufficient eligible force examples {len(rows)}/{size}")
    rows.sort(key=lambda item: item[0])
    rows = rows[:size]
    rows.sort(key=lambda item: tasks.fingerprint(f"assign/{cfg['seed']}/{item[2].id}"))
    return rows, dict(counts=dict(counts), excluded=proofs, frame_tables=sources)


def stats(examples):
    meta = [json.loads(ex.details) for ex in examples]
    return dict(
        rows=len(examples),
        sources=dict(sorted(Counter(ex.source for ex in examples).items())),
        compositions=len({ex.group for ex in examples}),
        elements=dict(sorted(Counter(m["element"] for m in meta).items())),
        labels=dict(sorted(Counter(ex.answer for ex in examples).items())),
    )


def write(folder, role, rows):
    local, parents, frames = zip(*[r[1:] for r in rows], strict=True)
    paths = {k: folder / k / (role + ".parquet") for k in TABLES}
    curriculum.write(local, paths["local"])
    curriculum.write(parents, paths["cartesian"])
    paths["frames"].parent.mkdir(exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(frames, schema=SCHEMA),
        paths["frames"],
        row_group_size=256,
        compression="zstd",
    )
    return dict(**stats(local), files={k: digest(v) for k, v in paths.items()})


def build(data, frozen, report, config, folder, *, test=False):
    cfg = setting(config)
    corpus = json.loads(report.read_bytes())
    roles = ("test",) if test else NAMES[:-1]
    path = folder / ("test.json" if test else "fit.json")
    if path.exists():
        raise FileExistsError(path)
    info = dict(settings=cfg, code=code(), curriculum=digest(report), sampling={}, tables={})
    reserved = set()
    if test:
        record = check(folder)
        if record["settings"] != cfg or record["curriculum"] != digest(report):
            raise ValueError("Changed protocol after validation")
        reserved = {
            ex.id
            for k in NAMES[:-1]
            for ex in curriculum.examples([folder / "local" / f"{k}.parquet"])
        }
    for stage in sorted({split(k) for k in roles}):
        rows, proof = sample(data, frozen, corpus, cfg, stage, reserved)
        reserved.update(row[1].id for row in rows)
        info["sampling"][stage] = proof
        pos = 0
        for role in roles:
            if split(role) != stage:
                continue
            n = cfg["sizes"][role]
            info["tables"][role] = write(folder, role, rows[pos : pos + n])
            print(role, n, info["tables"][role]["labels"], flush=True)
            pos += n
        if pos != len(rows):
            raise ValueError("Inconsistent allocation")
    atomic_json(path, info)
    return info


def match(example, calculated):
    if calculated is None or replace(calculated, details=example.details) != example:
        raise ValueError("Force prompt or answer changed")
    left, right = json.loads(example.details), json.loads(calculated.details)
    for field in ("local_to_file", "alignment"):
        if not np.allclose(left.pop(field), right.pop(field), rtol=0, atol=1e-10):
            raise ValueError("Local reference frame or action alignment changed")
    if left != right:
        raise ValueError("Local force supervision changed")


def tab(folder, kind, role):
    if (folder / "provenance" / "direction").exists():
        return folder / "data" / TABLES[kind] / role / (role + ".parquet")
    return folder / kind / (role + ".parquet")


def check(folder, *, test=False, replay=False, frozen=None):
    roles = NAMES if test else NAMES[:-1]
    base = folder / "provenance" / "direction"
    if not base.is_dir():
        base = folder
    fit = json.loads((base / "fit.json").read_bytes())
    if (
        fit["code"] != code()
        or set(fit["tables"]) != set(NAMES[:-1])
        or fit["settings"].get("excluded_force_sources") != list(force_policy.QUARANTINE)
    ):
        raise ValueError("Changed force generator or development roles")
    meta = dict(fit)
    if test:
        last = json.loads((base / "test.json").read_bytes())
        if set(last["tables"]) != {"test"} or any(
            last[k] != fit[k] for k in ("code", "settings", "curriculum")
        ):
            raise ValueError("Incompatible test inputs")
        for k in ("sampling", "tables"):
            meta[k] = {**fit[k], **last[k]}
    seen, frames, parents, groups = set(), set(), set(), {}
    blocked = {}
    tokens = {(s.source.id, s.path): s.token for s in Catalog.load().shards}
    for role in roles:
        data = meta["tables"][role]
        paths = {k: tab(folder, k, role) for k in TABLES}
        if (
            any(not force_policy.trusted(name) for name in data["sources"])
            or data["files"] != {k: digest(v) for k, v in paths.items()}
            or data["rows"] != meta["settings"]["sizes"][role]
        ):
            raise ValueError("Wrong question files")
        if not replay:
            continue
        partition = split(role)
        if frozen and partition not in blocked:
            blocked[partition], proofs = excluded(frozen, partition)
            if proofs != meta["sampling"][partition]["excluded"]:
                raise ValueError("Wrong initial exclusion list")
        evidence_file = pq.ParquetFile(paths["frames"])
        if not evidence_file.schema_arrow.equals(SCHEMA):
            raise ValueError("Wrong force frame schema")
        exact = (r for chunk in evidence_file.iter_batches(256) for r in chunk.to_pylist())
        rows = list(curriculum.examples([paths["local"]]))
        cartesian = curriculum.examples([paths["cartesian"]])
        for ex, parent, raw in zip(rows, cartesian, exact, strict=True):
            row = raw["frame"]
            if (
                ex.split != partition
                or not force_policy.trusted(ex.source)
                or not force_policy.trusted(parent.source)
                or ex.id in seen
                or key(ex) in frames
                or parent.id in parents
                or key(ex) in blocked.get(partition, set())
                or groups.setdefault(ex.group, partition) != partition
                or raw["id"] != ex.id
                or raw["cartesian_id"] != parent.id
                or raw["lock_id"] != tokens[ex.source, ex.object]
            ):
                raise ValueError("Force split, origin or label collision")
            seen.add(ex.id)
            parents.add(parent.id)
            frames.add(key(ex))
            evidence.reproduce(parent, [row], None)
            match(ex, render(parent, row))
        if stats(rows) != {k: v for k, v in data.items() if k != "files"}:
            raise ValueError("Force counts changed")
    return meta


def add_release(package, folder):
    info = check(folder, test=True, replay=True)
    for role, data in info["tables"].items():
        for kind, name in TABLES.items():
            package.table(
                name, role, tab(folder, kind, role), rows=data["rows"], sha256=data["files"][kind]
            )
    for name in ("fit.json", "test.json"):
        package.add(folder / name, "provenance/direction/" + name)
