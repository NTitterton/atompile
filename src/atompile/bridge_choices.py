"""Check the portable readouts of all 19 GPT-OSS players before the large search."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

from . import bridge_game as p
from .fetch import digest

MODELS = tuple((role, phase, seed) for role in p.ROLES for phase in p.STAGES for seed in p.SEEDS)
PER = 384
LIMIT = 1_200_000
stamp = p.tb.stamp
SIZES = tuple(min(PER, p.CONTEXTS - i) for i in range(0, p.CONTEXTS, PER))
SCORES = p.CONTEXTS * p.WIDTH * (1 + len(MODELS))


def source():
    return {m.__name__: digest(Path(m.__file__)) for m in (p, p.tb)} | {
        __name__: digest(Path(__file__)),
    }


def order(reverse):
    keys = ["base", *(f"{r}-{f}-{s}" for r, f, s in MODELS)]
    return list(reversed(keys)) if reverse else keys


def experiment(study, fit):
    training = p.tb.read(p.FIT, fit, p.LIMIT)
    cfg = training["plan"]
    prompts = p.tb.read(p.TOKENS, cfg["prompts"], p.LIMIT)
    data, inputs, bank = p.locked(study)
    steps = len(p.SEEDS) * len(p.STAGES) * p.EPOCHS
    if (
        training["version"] != "bridge-fit-1"
        or training["updates"] != steps
        or training["groups"] != steps * data["groups"]
        or training["examples"] != steps * data["groups"] * 4
        or training["adapters"] != len(MODELS)
        or not 0 <= training["error"] <= 1e-9
        or not 0 <= training["gradient_error"] <= 2e-9
        or cfg["protocol"] != p.PIN
        or cfg["inputs"] != study
        or cfg["interactions"] != prompts["interactions"]
        or cfg["metrics"] != list(p.LOSS)
        or cfg["roles"] != list(p.ROLES)
        or cfg["phases"] != list(p.STAGES)
        or cfg["examples"] != len(bank)
        or cfg["contexts"] != p.CONTEXTS
        or cfg["active"] != p.ACTIVE
        or prompts["protocol"] != p.PIN
        or prompts["interactions"] != data["interactions"]
        or prompts["markers"] != data["markers"]
        or prompts["groups"] != {k: v["plan"] for k, v in training["run"]["parts"].items()}
    ):
        raise ValueError("Different bridge fit")
    groups = prompts["groups"]
    if tuple(groups[str(j)]["tokens"]["rows"] for j in range(len(groups))) != SIZES:
        raise ValueError("Unexpected prompt counts")
    return inputs, bank, training, prompts


def pack(values, n):
    if type(n) is not int or n % p.BATCH or not 0 < n <= PER or set(values) != set(order(False)):
        raise ValueError("Missing model or wrong part size")
    out = {}
    for name, a in values.items():
        if a.dtype != np.float32 or a.shape != (n, p.WIDTH) or not np.isfinite(a).all():
            raise ValueError("Expected full GPT-OSS readouts")
        out[name] = base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")
    return out


def unpack(raw):
    shape = SIZES
    if set(raw) != {str(i) for i in range(len(shape))}:
        raise ValueError("Missing group")
    groups = []
    for i, n in enumerate(shape):
        group = {}
        for k, z in raw[str(i)].items():
            if not isinstance(z, str) or len(z) > 12288:
                raise ValueError("Unknown readout format")
            group[k] = np.frombuffer(base64.b64decode(z, validate=True), dtype="<f4").reshape(
                n, p.WIDTH
            )
        if pack(group, n) != raw[str(i)]:
            raise ValueError("Different score encoding")
        groups.append(group)
    return {k: np.concatenate([g[k] for g in groups]) for k in order(False)}


def read_archive(pin):
    raw = p.tb.read(p.RAW, pin, LIMIT, archive=True)
    if len(p.tb.encode(raw)) > LIMIT:
        raise ValueError("Oversized score archive")
    return raw


def paired(tables):
    """Take letters from one adapter and digits from the other, without padding removal."""
    if set(tables) != set(order(False)):
        raise ValueError("Missing readout table")
    for v in tables.values():
        if v.shape != (p.CONTEXTS, p.WIDTH) or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("Changed player score shape")
    result = {"base": tables["base"]}
    for phase in p.STAGES:
        for seed in p.SEEDS:
            key = f"{phase}-{seed}"
            design, attack = (tables[f"{r}-{key}"] for r in p.ROLES)
            result[key] = np.column_stack((design[:, :2], attack[:, 2:]))
    return result


def check_training(training, tables):
    expected = {"base": training["base"]}
    for phase in p.STAGES:
        for seed in p.SEEDS:
            expected[f"{phase}-{seed}"] = training["checks"][str(seed)][phase]["result"]
    values = paired(tables)
    if {k: p.pack(v, "<f4") for k, v in values.items()} != expected:
        raise ValueError("Fresh model scores differ from final training readouts")
    return values


def validate_runs(job, runs, archive, training, prompts):
    ids = tuple(range(len(SIZES)))
    if (
        len(runs) != 2
        or job["protocol"] != p.PIN
        or tuple(job["counts"]) != SIZES
        or set(archive) != {str(k) for k in ids}
        or any(len(row) != len(ids) for row in runs)
    ):
        raise ValueError("Two complete traversals required")
    for rev in range(2):
        group = runs[rev]
        indices = ids[::-1] if rev else ids
        for j, note in zip(indices, group, strict=True):
            peer = runs[0][j]
            prefix = note["prefix"]
            if (
                note["part"] != j
                or note["case"] != "pairs"
                or note["order"] != order(rev)
                or note["job"] != job
                or note["scores"] != stamp(archive[str(j)])
                or prefix["plan"] != prompts["groups"][str(j)]
                or note["tensor"] != peer["tensor"]
                or prefix["sha256"] != peer["prefix"]["sha256"]
                or prefix["sha256"] != training["run"]["parts"][str(j)]["sha256"]
                or len(prefix["sha256"]) != 64
            ):
                raise ValueError("Different traversals, activations or scores")
    return check_training(training, unpack(archive))


def verify(study, players):
    receipt = p.tb.read(p.PLAYERS, players, LIMIT)
    job = receipt["job"]
    if (
        receipt["version"] != "bridge-players-1"
        or job["study"] != study
        or receipt["scores"] != SCORES
        or receipt["reader"] != source()
    ):
        raise ValueError("Unrecognized score receipt")
    inputs, bank, training, prompts = experiment(study, job["training"])
    raw = read_archive(receipt["archive"])
    values = validate_runs(job, receipt["runs"], raw, training, prompts)
    return inputs, bank, values
