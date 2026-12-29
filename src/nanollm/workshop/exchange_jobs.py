"""Recoverable per-drawing equilibrium measurements with strict stage separation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import exchange_forces as f

g, table = f.g, f.table
api, c, q = g.api, g.c, g.q
ROOT = Path("runs/open-exchange")
REPORTS = {"train": Path("reports/exchange-train.json"), "test": Path("reports/exchange-test.json")}
FIT = Path("reports/exchange-fit.json")
DECISIONS = Path("reports/exchange-choices.json")
LOGITS = Path("reports/exchange-logits.json.gz")
MAX_ROW = 1_000_000


def sources():
    mods = [f, f.earlier, f.cr, f.cr.sectors, table]
    return {
        **g.sources(),
        **{mod.__name__: digest(Path(mod.__file__)) for mod in mods},
        __name__: digest(Path(__file__)),
    }


def deployment(pin, plan, rows):
    if not pin or digest(DECISIONS) != pin:
        raise ValueError("A published choice digest is required first")
    doc = json.loads(DECISIONS.read_bytes())
    checks = dict(
        version="exchange-choices-1",
        protocol=api.SPEC,
        inventory=plan,
        training=digest(REPORTS["train"]),
        fit=digest(FIT),
        logits=digest(LOGITS),
        ids=[r["id"] for r in rows],
    )
    if any(doc.get(k) != v for k, v in checks.items()):
        raise ValueError("Unexpected proposal source")
    return table.deployed(doc["answers"], rows)


def requests(stage, plan, choices):
    if stage not in q.PARTS or (stage == "train") != (choices is None):
        raise ValueError("Expected training without proposals or test with proposals")
    paired = g.read(plan)[stage]
    if not paired:
        raise ValueError("Empty split")
    if stage == "train":
        records = q.read(f.earlier.measurements("train"))
        before = {r["id"]: r for r in records}
        if len(before) != len(records) or len(before) != g.settings()["population"]["train"]:
            raise ValueError("Changed training controls")
        conditions = [dict(previous=before[parent["id"]]) for parent, _ in paired]
    else:
        required = deployment(choices, plan, [r for _, r in paired])
        conditions = [dict(required=inds) for inds in required]
    metadata = dict(
        version="open-exchange-loads-1",
        protocol=api.SPEC,
        stage=stage,
        inventory=plan,
        choices=choices,
        source=sources(),
    )
    return metadata, [(p, r, opt) for (p, r), opt in zip(paired, conditions, strict=True)]


def encode(tag, details, values):
    header = c.encode(dict(signature=tag, details=details))
    return len(header).to_bytes(4, "little") + header + values.astype("<i8", copy=False).tobytes()


def decode(raw, tag, row, settings):
    """Read a fixed signed integer table, with no executable serialization."""
    k = int.from_bytes(raw[:4], "little")
    n = len(row["pairs"])
    if not (1 <= k < MAX_ROW and len(raw) == 4 + k + n * 16 * 8 and len(raw) <= MAX_ROW):
        raise ValueError("Wrong physical record size")
    head = json.loads(raw[4 : 4 + k])
    meta = head["details"]
    chunk = raw[4 + k :]
    if (
        head["signature"] != tag
        or meta["id"] != row["id"]
        or meta["parent"] != row["parent"]
        or (meta["moves"] != n or meta["raw"] != hashlib.sha256(chunk).hexdigest())
    ):
        raise ValueError("Changed physical record")
    gains = table.validate(np.frombuffer(chunk, dtype="<i8").reshape(n, 16), n)
    if encode(tag, meta, gains) != raw:
        raise ValueError("Noncanonical physical record")
    rebuilt = meta["rebuilt"]
    direct = set(rebuilt)
    failed = [v[0] for v in meta["failed"]]
    expected = meta["repeated_controls"] + meta["near_rounding"] + failed + meta["revised"]
    if "required" in settings:
        expected += settings["required"] + table.best(gains)
    if meta["sensitive"] or "rebuild" in meta["transfer"]:
        expected += list(range(n))
    if (
        not rebuilt
        or not all(type(i) is int and 0 <= i < n for i in rebuilt)
        or sorted(direct) != rebuilt
        or not direct.issuperset(expected)
        or failed != np.flatnonzero(gains[:, 0] == table.FAILED).tolist()
        or any(reason not in f.NUMERICAL for _, reason in meta["failed"])
        or not 0 <= meta["max_relative_error"] <= f.TOLERANCE
        or not 0 <= meta["transfer"].get("parent_error", 0.0) <= f.TOLERANCE
    ):
        raise ValueError("Incomplete force checks")
    return meta, gains


def filename(root, stage, mode, row):
    uid = row["parent"]
    if (
        stage not in q.PARTS
        or mode not in ("record", "repeat")
        or len(uid) != 64
        or set(uid) - set("0123456789abcdef")
    ):
        raise ValueError("Unexpected path key")
    return root / "forces" / stage / mode / (uid + ".bin")


def raw_file(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_ROW:
        raise ValueError("Unexpected response file")
    return path.read_bytes()


def worker(job, root, stage, mode, tag, reserve):
    parent, row, settings = job
    path = filename(root, stage, mode, row)
    if not (path.exists() or path.is_symlink()):
        meta, gains = f.observe(parent, row, **settings)
        raw = encode(tag, meta, gains)
        decode(raw, tag, row, settings)
        g.BUDGET(path.parent, reserve, MAX_ROW)
        g.atomic(path, raw)
    data = raw_file(path)
    decode(data, tag, row, settings)
    if mode == "repeat" and data != raw_file(filename(root, stage, "record", row)):
        raise ValueError("Physical response did not repeat")
    return row["id"]


def generate(tasks, tag, root, stage, mode, reserve, workers):
    directory = filename(root, stage, mode, tasks[0][1]).parent
    directory.mkdir(parents=True, exist_ok=True)
    if directory.resolve() != root.resolve() / "forces" / stage / mode:
        raise ValueError("Expected nonsymlink working directory")
    g.BUDGET(
        directory, reserve, 2_000_000 + sum(30000 + 160 * len(r["pairs"]) for _, r, _ in tasks)
    )
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        expected = {}
        order = sorted(tasks, key=lambda job: -len(job[1]["pairs"]))
        for job in order:
            expected[pool.submit(worker, job, root, stage, mode, tag, reserve)] = job[1]["id"]
        for count, item in enumerate(as_completed(expected), start=1):
            if item.result() != expected[item]:
                raise ValueError("Wrong drawing")
            if count == len(order) or count % 8 == 0:
                print(mode, stage, count, "of", len(order), flush=True)


def collect(tasks, tag, root, stage, both):
    index = []
    measurements = []
    errors = Counter()
    sizes = Counter()
    maximum = 0.0
    for mode in ("record", "repeat") if both else ("record",):
        names = {filename(root, stage, mode, row) for _, row, _ in tasks}
        folder = next(iter(names)).parent
        if (
            folder.resolve() != root.resolve() / "forces" / stage / mode
            or len(names) != len(tasks)
            or names != set(folder.iterdir())
        ):
            raise ValueError("Unexpected measurement inventory")
    for parent, row, settings in tasks:
        raw = raw_file(filename(root, stage, "record", row))
        if both and raw != raw_file(filename(root, stage, "repeat", row)):
            raise ValueError("Physical response changed")
        details, gains = decode(raw, tag, row, settings)
        measurements.append(gains)
        n = len(gains)
        errors.update(reason for _, reason in details["failed"])
        sizes.update(
            parents=1,
            moves=n,
            reconstructed=len(details["rebuilt"]),
            earlier=len(details["repeated_controls"]),
            near=len(details["near_rounding"]),
            revised=len(details["revised"]),
            fallback=int("rebuild" in details["transfer"]),
            sensitive=int(details["sensitive"]),
            unresolved=len(details["failed"]),
            response_entries=16 * n,
            bytes=len(raw),
        )
        err = max(details["max_relative_error"], details["transfer"].get("parent_error", 0.0))
        maximum = max(maximum, err)
        index.append(
            dict(
                id=parent["id"],
                sha256=hashlib.sha256(raw).hexdigest(),
                moves=n,
                rebuilt=len(details["rebuilt"]),
                unresolved=len(details["failed"]),
            )
        )
    return dict(
        rows=index, summary=dict(sizes), stops=dict(errors), max_relative_error=maximum
    ), measurements


def execute(stage, mode, root, plan, choices, workers, reserve, output_reserve):
    target = REPORTS[stage]
    new = mode == "record"
    if mode not in ("record", "repeat", "check") or target.is_symlink() or target.exists() == new:
        raise ValueError("Use a new report to record or an existing one to repeat or check")
    meta, tasks = requests(stage, plan, choices)
    tag = q.fingerprint(meta)
    if mode != "check":
        generate(tasks, tag, root, stage, mode, reserve, workers)
    results, _ = collect(tasks, tag, root, stage, not new)
    data = (json.dumps(dict(**meta, **results), allow_nan=False, indent=2) + "\n").encode()
    if new:
        g.BUDGET(target.parent, output_reserve, len(data) + 10000)
        g.atomic(target, data)
    if target.read_bytes() != data:
        raise ValueError("Different measurement report")
    print(stage, mode, digest(target), results["summary"], results["max_relative_error"])


def load(root, stage, pin, plan, choices=None):
    """Revalidate both sets of raw outcomes before supplying any training labels."""
    path = REPORTS[stage]
    if digest(path) != pin:
        raise ValueError("Wrong measured panel")
    meta, tasks = requests(stage, plan, choices)
    result, matrices = collect(tasks, q.fingerprint(meta), root, stage, True)
    if c.encode(dict(**meta, **result)) != c.encode(json.loads(path.read_bytes())):
        raise ValueError("Unexpected physical receipt")
    return [(src, r, m) for (src, r, _), m in zip(tasks, matrices, strict=True)]
