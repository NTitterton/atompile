"""Archive predictions from direct completion and reconstruct the nine submissions.

Only the 48-by-128 inspection matrices omit scores. For each move we store
the best two permitted starts, the unrestricted winner, their exact scores
and a digest of the original full float32 matrix before any filtering.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import direct_events as d
from .fetch import digest

TOKENS = "ff3da972f73e64ef73bc8389e3d41b5337cfef5748b5f00cfcb8dcdb514fe17e"
PROOF = Path("reports/inkling-compact.json")
FIT = Path("reports/support-fit.json")
LIMIT = 36_000_000
TAGS = ("base", *d.PHASES)


def pin(h):
    if not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h):
        raise ValueError("Expected a full SHA-256")
    return h


def read(path, key, limit, *, archive=False):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > limit
        or digest(path) != pin(key)
    ):
        raise ValueError("Changed direct answer file " + path.name)
    with gzip.open(path, "rb") if archive else path.open("rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Oversize evidence")
    return json.loads(raw)


def names(model):
    if model not in d.MODELS:
        raise ValueError("Unknown model")
    return tuple(Path("reports") / ("direct-" + model + ext) for ext in (".json", ".json.gz"))


def prompt(model):
    names(model)
    receipt = read(d.TOKENS, TOKENS, 131072)
    if (
        receipt["protocol"] != d.PIN
        or receipt["questions"] != d.ARCHIVE
        or receipt["sources"]["library"] != digest(Path(d.__file__))
    ):
        raise ValueError("Different prompt code")
    return receipt["models"][model]


def plan(model, fit=None, proof=None):
    """Use the experiment fit receipts, without any outcome tables."""
    cfg = d.settings()
    note = prompt(model)
    job = dict(
        version="direct-players-1",
        model=model,
        inputs=TOKENS,
        protocol=d.PIN,
        questions=d.ARCHIVE,
        checkpoint=note["spec"],
        decoder=digest(Path(__file__)),
    )
    if model == "inkling":
        if fit is not None:
            raise ValueError("No adapter weights for Inkling")
        check = read(PROOF, proof, 50000)
        if (
            check["protocol"] != d.PIN
            or check["base"] != note["spec"]["revision"]
            or check["details"]["checked"] != 24461180928
            or check["count"] != 168
        ):
            raise ValueError("Missing compact baseline validation")
        return dict(job, proof=proof, weights={})
    if proof is not None:
        raise ValueError("Unexpected compact proof")
    support = read(FIT, fit, 1500000)
    tables = {"support": support}
    for key in ("inspection", "sign"):
        filename = f"reports/{key}-fit.json"
        tables[key] = read(Path(filename), cfg["sources"][filename], 1500000)
    oldfile = "reports/preserve-players-export.json"
    old = read(Path(oldfile), cfg["sources"][oldfile], 1500000)
    weights = {}
    for family, role, seed in cfg["groups"].values():
        for which in range(seed, seed + 3):
            for phase in d.PHASES:
                key = f"{family}/{role}/{phase}/{which}"
                if family == "preserve":
                    value = old["adapters"][f"{which}-{phase}"]
                else:
                    info = tables[family]["run"]["seeds"][str(which)]
                    value = info[phase]["adapters"][role]
                weights[key] = pin(value)
    if len(weights) != cfg["adapters"] or len(set(weights.values())) != len(weights):
        raise ValueError("Incomplete adapter roster")
    return dict(job, fit=fit, weights=weights)


def parts(model):
    docs = prompt(model)["tasks"]
    return [(k, i, a, b) for k in d.e.EVENTS for i, (a, b) in enumerate(docs[k]["blocks"])]


def part_name(split, i):
    d.e.definition(split)
    if not (type(i) is int and 0 <= i < 100):
        raise ValueError("Bad part number")
    return f"{split}-{i:02}"


def raw(x):
    return np.ascontiguousarray(x, dtype="<f4").tobytes()


def shortened(scores, mask):
    if (
        scores.shape[1:] != (48, 128)
        or mask.dtype != np.bool_
        or mask.shape != (len(scores), 128)
        or (mask.sum(1) < 2).any()
    ):
        raise ValueError("Need two legal starts")
    allowed = np.where(mask[:, None, :], scores, -np.inf)
    first = allowed.argmax(-1)
    np.put_along_axis(allowed, first[:, :, None], -np.inf, axis=2)
    second = allowed.argmax(-1)
    indices = np.stack([first, second, scores.argmax(-1)], axis=-1).astype("u1")
    values = np.take_along_axis(scores, indices, axis=2)
    return indices.tobytes() + raw(values)


def recover(data, mask):
    shape = (len(mask), 48, 3)
    n = int(np.prod(shape))
    if len(data) != n * 5:
        raise ValueError("Truncated inspection answers")
    ix = np.frombuffer(data, dtype="u1", count=n).reshape(shape)
    scores = np.frombuffer(data, dtype="<f4", offset=n).reshape(shape)
    a, b, c = ix.transpose(2, 0, 1)
    x, y, z = scores.transpose(2, 0, 1)
    if (
        ix.max() >= 128
        or not np.isfinite(scores).all()
        or (a == b).any()
        or not np.all(mask[np.arange(len(mask))[:, None, None], ix[:, :, :2]])
        or (x < y).any()
        or ((x == y) & (a > b)).any()
        or (x > z).any()
        or ((x == z) & (a < c)).any()
        or ((x != z) & (a == c)).any()
        or (mask[np.arange(len(mask))[:, None], c] != (a == c)).any()
    ):
        raise ValueError("Illegal inspection vote or inconsistent winners")
    return a.astype(np.int64), c.astype(np.int64)


def compress(split, rows, players, scores):
    if set(players) != set(scores) or len(scores) != len(players):
        raise ValueError("Unexpected player list")
    packed = {}
    for k in players:
        x = scores[k]
        mask = d.validate(split, rows, x)
        sha = hashlib.sha256(raw(x)).hexdigest()
        data = shortened(x, mask) if split == "inspect_test" else raw(x)
        decoded = base64.b64encode(data).decode("ascii")
        packed[k] = dict(sha256=sha, values=decoded)
        # libm implementations can differ in the last bit of exp(). Keep the
        # submitted float64 values too, so portable readers emit identical JSON.
        if d.e.definition(split).field in d.PROB:
            probabilities = d.decode(split, rows, x).astype("<f8", copy=False)
            packed[k]["votes"] = base64.b64encode(probabilities.tobytes()).decode("ascii")
    return packed


def unpack(split, rows, players, packed):
    if set(players) != set(packed) or len(packed) != len(players):
        raise ValueError("Missing direct player")
    out = {}
    shifts = {}
    for key in players:
        src = packed[key]
        fields = {"sha256", "values"}
        if d.e.definition(split).field in d.PROB:
            fields.add("votes")
        if set(src) != fields or not all(type(v) is str for v in src.values()):
            raise ValueError("Changed score record")
        sha = pin(src["sha256"])
        data = base64.b64decode(src["values"], validate=True)
        if split == "inspect_test":
            permitted, original = recover(data, d.legal(split, rows))
            shifts[key] = int((permitted != original).sum())
            out[key] = permitted
        else:
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("Wrong direct score hash")
            v = np.frombuffer(data, dtype="<f4").reshape(d.shape(split, len(rows)))
            choice = d.decode(split, rows, v)
            if "votes" in src:
                buf = base64.b64decode(src["votes"], validate=True)
                issued = np.frombuffer(buf, dtype="<f8").reshape(choice.shape)
                if (
                    not np.allclose(issued, choice, rtol=8 * np.finfo(float).eps, atol=0.0)
                    or (issued < 0).any()
                    or (issued > 1).any()
                ):
                    raise ValueError("Submitted probability disagrees with its logits")
                choice = issued
            out[key] = choice
    return out, shifts


def join(cfg, split, model, rows, blocks, note):
    """Recover all individual votes before computing a three-seed ensemble."""
    inventory = note["tasks"][split]
    keys = d.players(cfg, split, model)
    changes = {key: 0 for key in keys}
    out = {key: [] for key in keys}
    for i, (a, b) in enumerate(inventory["blocks"]):
        decoded, shifts = unpack(split, rows[a:b], keys, blocks[part_name(split, i)])
        for k, value in decoded.items():
            out[k].append(value)
            changes[k] += shifts.get(k, 0)
    answers = {k: np.concatenate(seq) for k, seq in out.items()}
    if model == "gpt-oss":
        for phase in d.PHASES:
            values = [answers[k] for k in keys if k.startswith(phase + "-")]
            answers[phase] = d.ensemble(split, values)
    lines = {k: d.lines(split, rows, x) for k, x in answers.items()}
    return lines, changes if split == "inspect_test" else {}


def checks(cfg, model, questions, values):
    note = prompt(model)
    if set(values) != {part_name(k, i) for k, i, _, _ in parts(model)}:
        raise ValueError("Different question batches")
    answer_hashes = {}
    constraints = {}
    for k in d.e.EVENTS:
        lines, shifts = join(cfg, k, model, questions(k), values, note)
        if shifts:
            constraints[k] = shifts
        answer_hashes[k] = {name: d.e.files.digest(v) for name, v in lines.items()}
    return dict(answers=answer_hashes, masked=constraints)


def verify(model, record, values):
    cfg = d.settings()
    job = record["job"]
    spec = plan(model, job.get("fit"), job.get("proof"))
    seq = parts(model)
    n = 10 if model == "gpt-oss" else 1
    total = prompt(model)["total"]
    keys = [part_name(k, i) for k, i, _, _ in seq]
    if (
        record["version"] != "direct-responses-1"
        or spec != job
        or set(values) != set(keys)
        or record["prompts"] != total["rows"]
        or record["scores"] != n * total["scores"]
        or record["sets"] != n
        or record["tokens"] != total["tokens"]
        or len(record["runs"]) != 2
        or set(record["runtime"]) != {"code", "platform"}
    ):
        raise ValueError("Different submitted players or record sizes")
    for order, run in enumerate(record["runs"]):
        if [x["name"] for x in run] != keys[:: -1 if order else 1]:
            raise ValueError("Missing or reordered prediction blocks")
        for (split, _i, a, b), item in zip(seq[:: -1 if order else 1], run, strict=True):
            table = values[item["name"]]
            if (
                item["rows"] != b - a
                or item["job"] != d.stamp(job)
                or item["runtime"] != d.stamp(record["runtime"])
                or item["inputs"] != prompt_digest(split, a, b)
                or item["reverse"] != bool(order)
                or item["seconds"] <= 0
                or not np.isfinite(item["seconds"])
                or item["digest"] != d.stamp(table)
                or item["players"] != list(d.players(cfg, split, model))[:: -1 if order else 1]
                or item["scores"] != {k: v["sha256"] for k, v in table.items()}
            ):
                raise ValueError("Incomplete score replay")
    return cfg


def prompt_digest(split, a, b):
    return d.stamp([d.e.definition(split).sha256, a, b])


def open_record(model, sha256):
    path, archive = names(model)
    record = read(path, sha256, 1500000)
    values = read(archive, record["archive"], LIMIT, archive=True)
    cfg = verify(model, record, values)
    return record, cfg, values


def replay(model, sha256, questions):
    record, cfg, values = open_record(model, sha256)
    observed = checks(cfg, model, questions, values)
    if observed != record["submissions"]:
        raise ValueError("Changed action decoding")
    return record
