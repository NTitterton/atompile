"""Reconstruct source order and compare measured energy changes with local forces."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from nanollm import local_axes

from . import index, records, tasks
from .catalog import Catalog
from .fetch import atomic_json, digest, verify

SOURCE = Path("artifacts/atompile")
ROOT = SOURCE / "md22-motion"
PLAN = Path("configs/md22-motion.json")
WORK = Path("runs/md22-motion")
RAW = Path(".local/pile/raw")
VERSION = "md22-motion-v1"
TIME = "md22_sequence"
SITES = "md22_direction"
POLICIES = ("away", "radial", "placement", "force")
LEARNED = POLICIES[-2:]
T = pa.string()
D = pa.float64()
INT = pa.int32()
IDENTITY = dict(
    source=T,
    object=T,
    lock_id=T,
    source_row=pa.int64(),
    frame_row=pa.int64(),
    configuration=T,
    geometry_sha256=T,
    frame=INT,
)
INTERVAL = (
    "delta_energy_ev",
    "estimated_delta_ev",
    "residual_ev",
    "max_step_angstrom",
    "rms_step_angstrom",
)
SEQUENCE = pa.schema(
    dict(**IDENTITY, n_atoms=INT, energy_ev=D, next_frame=INT, **dict.fromkeys(INTERVAL, D))
)


def plan():
    cfg = json.loads(PLAN.read_bytes())
    if cfg["version"] != VERSION or tuple(cfg["direction"]["policies"]) != POLICIES:
        raise ValueError("Wrong motion study")
    return cfg


def permutation(values, name, n):
    """Return source row ordinals in frame order."""
    pattern = re.compile(re.escape(name) + r"_(0|[1-9][0-9]*)")
    frames = []
    for v in values:
        if not isinstance(v, list) or len(v) != 1 or not isinstance(v[0], str):
            raise ValueError("Expected one MD22 frame identifier")
        m = pattern.fullmatch(v[0])
        if not m:
            raise ValueError("Unexpected frame name")
        frames.append(int(m.group(1)))
    if sorted(frames) != list(range(n)):
        raise ValueError("Incomplete or repeated frame sequence")
    return np.argsort(frames)


def arrays(table, xyz, forces, n, count):
    if (
        len(table) != n
        or not np.all(records.lens(table["atomic_numbers"]) == count)
        or not all(records.exact_shape(table[k], count) for k in (xyz, forces))
    ):
        raise ValueError("Wrong trajectory shape")
    z = pc.list_flatten(table["atomic_numbers"]).to_numpy().reshape(n, count)
    if not np.all(z == z[0]) or set(z[0]) != {1, 6}:
        raise ValueError("Atom sequence changed")

    def vectors(k):
        a = pc.list_flatten(pc.list_flatten(table[k])).to_numpy().reshape(n, count, 3)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite site data")
        return a.astype(np.float32, copy=False)

    return z[0], vectors(xyz), vectors(forces)


def work(x, f, e):
    x, f, e = map(lambda a: np.asarray(a, dtype=np.float64), (x, f, e))
    if (
        x.shape != f.shape
        or x.ndim != 3
        or x.shape[-1] != 3
        or len(x) < 2
        or e.shape != (len(x),)
        or not all(np.isfinite(a).all() for a in (x, f, e))
    ):
        raise ValueError("Invalid motion")
    delta = np.diff(e)
    dx = np.diff(x, axis=0)
    distance2 = (dx * dx).sum(axis=2)
    estimate = -0.5 * ((f[1:] + f[:-1]) * dx).sum(axis=(1, 2))
    return dict(
        delta_energy_ev=delta,
        estimated_delta_ev=estimate,
        residual_ev=delta - estimate,
        max_step_angstrom=np.sqrt(distance2.max(axis=1)),
        rms_step_angstrom=np.sqrt(distance2.mean(axis=1)),
    )


def summary(values, threshold):
    actual = values["delta_energy_ev"]
    estimate = values["estimated_delta_ev"]
    residual = values["residual_ev"]
    keep = np.abs(actual) >= threshold
    return dict(
        intervals=len(actual),
        mae_ev=float(np.abs(residual).mean()),
        rmse_ev=float(np.sqrt(np.square(residual).mean())),
        mean_abs_delta_ev=float(np.abs(actual).mean()),
        median_rms_step_angstrom=float(np.median(values["rms_step_angstrom"])),
        max_step_angstrom=float(values["max_step_angstrom"].max()),
        sign_count=int(keep.sum()),
        sign_correct=int(np.count_nonzero(actual[keep] * estimate[keep] > 0)),
    )


def sequence(shard, cfg):
    spec = cfg["trajectories"][shard.source.id]
    n, count = spec["frames"], spec["atoms"]
    path = shard.local(RAW)
    verify(shard, path)
    original = (
        pq.ParquetFile(path)
        .read(
            columns=[
                "names",
                "configuration_id",
                "energy",
                "atomic_numbers",
                "positions",
                "atomic_forces",
            ]
        )
        .combine_chunks()
    )
    order = permutation(original["names"].to_pylist(), spec["name"], n)
    normalized = SOURCE / "frames" / shard.source.id / (shard.token[:16] + ".parquet")
    physical = pq.ParquetFile(normalized).read().combine_chunks()
    z, x, f = arrays(physical, "positions_angstrom", "forces_ev_a", n, count)
    energy = physical["energy_ev"].to_numpy()
    if (
        not all(
            np.array_equal(a, b)
            for a, b in zip(
                (z, x, f), arrays(original, "positions", "atomic_forces", n, count), strict=True
            )
        )
        or not np.array_equal(energy, original["energy"].to_numpy())
        or physical["configuration"].to_pylist() != original["configuration_id"].to_pylist()
        or not np.array_equal(physical["source_row"].to_numpy(), np.arange(n))
        or set(physical["source"].to_pylist()) != {shard.source.id}
        or set(physical["object"].to_pylist()) != {shard.path}
        or pc.any(pc.list_flatten(physical["pbc"])).as_py()
    ):
        raise ValueError("Source, site or row mismatch")
    method = set(physical["method"].to_pylist())
    if len(method) != 1 or not next(iter(method)):
        raise ValueError("Mixed or missing electronic method")
    rows = physical.take(pa.array(order)).combine_chunks().to_batches()[0]
    keys, groups, _, _ = index.batch_keys(rows)
    if len(set(groups)) != 1:
        raise ValueError("Chemical composition changed")
    step = work(x[order], f[order], energy[order])
    threshold = cfg["work"]["minimum_absolute_energy_ev_for_sign"]
    stats = dict(
        trajectory=summary(step, threshold),
        source_row=summary(work(x, f, energy), threshold),
        input=shard.checksum,
        frames_sha256=digest(normalized),
        method=next(iter(method)),
        composition=groups[0],
    )
    sequence_table = pa.table(
        dict(
            source=rows["source"],
            object=rows["object"],
            lock_id=pa.repeat(shard.token, n),
            source_row=rows["source_row"],
            frame_row=pa.array(order),
            configuration=rows["configuration"],
            geometry_sha256=index.hex_column(keys),
            frame=np.arange(n),
            n_atoms=rows["n_atoms"],
            energy_ev=rows["energy_ev"],
            next_frame=[*range(1, n), None],
            **{k: [*v.tolist(), None] for k, v in step.items()},
        ),
        schema=SEQUENCE,
    )
    return sequence_table, stats, (z, x[order], f[order])


def sample(rng, z, n, config):
    """Sample all frame and site indices without looking at positions or target forces."""
    blocks = np.array_split(np.arange(n), config["blocks_per_source"])
    for j, block in enumerate(blocks):
        frames = rng.choice(block, config["frames_per_block"], replace=False)
        for frame in sorted(frames.tolist()):
            for atom in config["atomic_numbers"]:
                sites = rng.choice(
                    np.flatnonzero(z == atom), config["sites_per_element"], replace=False
                )
                for site in sorted(sites.tolist()):
                    yield j, frame, site


def direction(info, block, center, z, positions, forces, method):
    row = dict(positions_angstrom=positions, pbc=[False] * 3)
    indices, delta, _ = tasks.neighbors(row, center, limit=240000)
    axes = local_axes.local(delta)
    if axes is None:
        raise ValueError("Undefined local axes in frozen sample")
    symbol = records.SYMBOLS[z[center]]
    text = axes.render(symbol, [records.SYMBOLS[z[k]] for k in indices], method)
    force = forces[center].astype(np.float64)
    norm = float(np.linalg.norm(force))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Undefined force in frozen sample")
    scores = axes.moves @ force / norm
    return dict(
        **{k: info[k] for k in IDENTITY},
        block=block,
        center=center,
        element=symbol,
        method=method,
        id=tasks.fingerprint(text),
        prompt=text,
        local_to_file=axes.basis.T.tolist(),
        force_ev_a=force.tolist(),
        alignment=scores.tolist(),
        answer=local_axes.ACTIONS[int(scores.argmax())],
    )


def study():
    cfg = plan()
    tables = []
    stats = {}
    questions = []
    config = cfg["direction"]
    rng = np.random.default_rng(config["seed"])
    for shard in Catalog.load().select(list(cfg["trajectories"])):
        table, measured, (z, x, f) = sequence(shard, cfg)
        tables.append(table)
        stats[shard.source.id] = measured
        rows = table.to_pylist()
        for j, i, site in sample(rng, z, len(rows), config):
            questions.append(direction(rows[i], j, site, z, x[i], f[i], measured["method"]))
    if set(stats) != set(cfg["trajectories"]) or len({q["id"] for q in questions}) != len(
        questions
    ):
        raise ValueError("Missing system or duplicate prompts")
    return pa.concat_tables(tables), stats, questions


def prompts(questions):
    return dict(
        plan=digest(PLAN), prompts=[dict(id=q["id"], prompt=q["prompt"]) for q in questions]
    )


def prepare():
    series, stats, questions = study()
    pack = prompts(questions)
    if (WORK / "prompts.json").exists() and pack != index.load(WORK / "prompts.json"):
        raise ValueError("Different question sequence")
    atomic_json(WORK / "prompts.json", pack)
    atomic_json(WORK / "order.json", stats)
    return dict(
        frames=len(series), sites=len(questions), prompts=digest(WORK / "prompts.json"), work=stats
    )


TRAIN = SOURCE / "direction/local/train.parquet"
MODELS = Path("artifacts/models")
REPORT = Path("reports/md22-motion.json")
ACT = local_axes.ACTIONS
EXPECTED = {
    "force": "01bf99a489ae26a59f3ebd6a4eaa82d6e7154f97cdf7cf9d11879207de97b8d2",
    "placement": "053d0cc11b9b70cd7f73fbca2236dfbeb71e8f2eba9f09645df65a4eef039c2c",
}
SAMPLE = pa.schema(
    dict(
        **IDENTITY,
        block=INT,
        center=INT,
        element=T,
        method=T,
        id=T,
        prompt=T,
        local_to_file=pa.list_(pa.list_(D)),
        force_ev_a=pa.list_(D),
        alignment=pa.list_(D),
        answer=T,
        **dict.fromkeys(POLICIES, T),
        placement_probability=pa.list_(D),
        placement_legal_mass=D,
        force_probability=pa.list_(D),
        force_legal_mass=D,
    )
)


def adapter(root, role):
    path = root / {"placement": "nanollm", "force": "nanollm-force"}[role]
    if digest(path / "adapter_model.safetensors") != EXPECTED[role]:
        raise ValueError("Expected the previously selected adapter")
    return dict(weights=EXPECTED[role], manifest=digest(path / "designer.json"))


def store(path, record):
    if path.exists():
        if index.load(path) != record:
            raise ValueError(f"Different record at {path}")
    else:
        atomic_json(path, record)


def scored(questions, radial, answers):
    """Attach blind calls to their unique unrounded physical targets."""
    data = []
    for q, label, *calls in zip(questions, radial, *(answers[k] for k in LEARNED), strict=True):
        if label not in ACT:
            raise ValueError("Unknown radial direction")
        row = dict(**q, away="B", radial=label)
        for role, pred in zip(LEARNED, calls, strict=True):
            p = np.array(pred["probability"], dtype=np.float64)
            if (
                pred["id"] != q["id"]
                or p.shape != (6,)
                or not np.all(p >= 0)
                or abs(p.sum() - 1) > 1e-8
                or not 0 <= pred["legal_mass"] <= 1 + 1e-8
            ):
                raise ValueError("Bad conditional direction or prompt identity")
            row[role] = ACT[int(p.argmax())]
            row[role + "_probability"] = p.tolist()
            row[role + "_legal_mass"] = pred["legal_mass"]
        data.append(row)
    return data


def resample(data, config):
    names = sorted({q["source"] for q in data})
    k = config["blocks_per_source"]
    expect = (
        config["frames_per_block"] * config["sites_per_element"] * len(config["atomic_numbers"])
    )
    n = k * len(names)
    unit = np.array([names.index(q["source"]) * k + q["block"] for q in data])
    if (
        min(unit) < 0
        or max(unit) >= n
        or not np.array_equal(np.bincount(unit, minlength=n), np.full(n, expect))
    ):
        raise ValueError("Incorrect trajectory block sample")
    params = config["bootstrap"]
    rng = np.random.default_rng(params["seed"])
    selected = (
        rng.integers(0, k, size=(params["draws"], len(names), k))
        + np.arange(len(names))[None, :, None] * k
    )

    def interval(delta):
        means = np.bincount(unit, weights=delta) / expect
        scores = means[selected].mean((1, 2))
        return dict(
            mean=float(np.mean(delta)),
            p05=float(np.quantile(scores, 0.05)),
            p95=float(np.quantile(scores, 0.95)),
        )

    return interval


def measure(data, config):
    values = np.asarray([row["alignment"] for row in data])
    target = values.argmax(1)
    if (
        values.shape != (len(data), 6)
        or not np.allclose(values[:, ::2], -values[:, 1::2])
        or not np.allclose(np.linalg.norm(values[:, ::2], axis=1), 1.0)
        or [q["answer"] for q in data] != [ACT[j] for j in target]
    ):
        raise ValueError("Incorrect alignment or preferred axis")
    groups = {"all": np.ones(len(data), dtype=bool)}
    for key in ("source", "element"):
        for name in sorted({q[key] for q in data}):
            groups[name] = np.array([q[key] == name for q in data])
    results = {}
    outputs = {}
    interval = resample(data, config)
    for role in POLICIES:
        predicted = np.array([ACT.index(row[role]) for row in data])
        match = predicted == target
        score = values[np.arange(len(data)), predicted]
        outputs[role] = dict(
            alignment=score, accuracy=match.astype(float), downhill=(score > 0).astype(float)
        )
        results[role] = {
            k: dict(
                sites=int(m.sum()),
                correct=int(match[m].sum()),
                positive=int((score[m] > 0).sum()),
                **{a: float(b[m].mean()) for a, b in outputs[role].items()},
            )
            for k, m in groups.items()
        }
    left, right = config["primary"]
    paired = {
        k: {metric: interval(y - outputs[k][metric]) for metric, y in outputs[left].items()}
        for k in (right, "radial", "away")
    }
    return dict(by_policy=results, force_minus=paired)


def evaluate(folder, models):
    sequence_table, history, questions = study()
    if prompts(questions) != index.load(folder / "prompts.json"):
        raise ValueError("The recorded input prompts do not match the reserved sample")
    signature = digest(folder / "prompts.json")
    control = index.load(folder / "radial.json")
    if (
        control["inputs"] != signature
        or control["training"] != digest(TRAIN)
        or control["algorithm"]
        != digest(Path(local_axes.__file__).parent / "directions/metrics.py")
    ):
        raise ValueError("Wrong radial reference")
    proofs = {}
    responses = {}
    for role in LEARNED:
        entry = index.load(folder / (role + ".json"))
        proof = entry["adapter"]
        if (
            entry["inputs"] != signature
            or entry["role"] != role
            or proof["weights"] != EXPECTED[role]
            or (models is not None and proof != adapter(models, role))
        ):
            raise ValueError("Model, role or sample changed")
        checks = entry["single_prompt_checks"]
        if [r["index"] for r in checks] != [0, len(questions) // 2, len(questions) - 1] or any(
            not 0 <= r["total_variation"] <= 1 or not isinstance(r["top_agrees"], bool)
            for r in checks
        ):
            raise ValueError("Missing individual prediction checks")
        proofs[role] = dict(**proof, single_prompt_checks=checks, budget=entry["budget"])
        responses[role] = entry["predictions"]
    rows = scored(questions, control["actions"], responses)
    summary = measure(rows, plan()["direction"])
    report = dict(
        version=VERSION,
        plan=digest(PLAN),
        prompts=signature,
        adapter=proofs,
        radial={k: v for k, v in control.items() if k != "actions"},
        work=history,
        samples=len(rows),
        scores=summary,
    )
    return sequence_table, pa.Table.from_pylist(rows, schema=SAMPLE), report


def consistent(a, b):
    """Allow cross-platform reductions to differ only far below reporting precision."""
    if isinstance(a, dict):
        return (
            isinstance(b, dict) and a.keys() == b.keys() and all(consistent(a[k], b[k]) for k in a)
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(consistent(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, float):
        return isinstance(b, float) and abs(a - b) <= 1e-10
    return type(a) is type(b) and a == b


def check(root=ROOT, models=None, *, computed=None):
    series, questions, report = computed if computed is not None else evaluate(root, models)
    if (
        not consistent(report, index.load(root / "report.json"))
        or index.load(root / "plan.json") != plan()
    ):
        raise ValueError("Incorrect movement or prediction summary")
    for name, true in ((TIME, series), (SITES, questions)):
        path = root / (name + ".parquet")
        with pq.ParquetFile(path) as reader:
            if not reader.schema_arrow.equals(true.schema) or reader.metadata.num_rows != len(true):
                raise ValueError("Incorrect trajectory table shape")
            if not consistent(true.to_pylist(), reader.read().to_pylist()):
                raise ValueError("Incorrect trajectory observations")
    return report


def publish(root=ROOT, models=MODELS):
    import shutil
    import tempfile

    result = evaluate(WORK, models)
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    root.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".motion-") as tmp:
        target = Path(tmp) / "study"
        target.mkdir()
        for key in ("placement", "force", "radial", "prompts"):
            shutil.copyfile(WORK / (key + ".json"), target / (key + ".json"))
        shutil.copyfile(PLAN, target / "plan.json")
        atomic_json(target / "report.json", result[2])
        for name, table in zip((TIME, SITES), result[:2], strict=True):
            pq.write_table(table, target / (name + ".parquet"), compression="zstd")
        check(target, models)
        target.rename(root)
    store(REPORT, result[2])
    return result[2]


def add_release(pkg, root):
    report = check(root)
    for source, stats in report["work"].items():
        matches = [
            item
            for key, item in pkg.files.items()
            if key.startswith(f"data/frames/audit/{source}-")
        ]
        if len(matches) != 1 or matches[0]["sha256"] != stats["frames_sha256"]:
            raise ValueError("Trajectory missing from staged frames")
    for name in (TIME, SITES):
        pkg.table(name, "audit", root / (name + ".parquet"))
    for key in ("plan", "prompts", "radial", "force", "placement", "report"):
        pkg.add(root / (key + ".json"), "provenance/md22-motion/" + key + ".json")
