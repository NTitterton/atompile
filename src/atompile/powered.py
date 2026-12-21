"""AtomPile steady-motor game with the same observations as the prescribed-speed library.

The portable audit rerates every duty, replays label selection and both policy
decisions, and compares all cards, game rewards and steering loads without a GPU.
"""

from __future__ import annotations

import gzip
import json
import shutil
import tempfile
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears.tournament import fingerprint
from nanollm.library import motor_analysis, motor_rank, motor_score, physical
from nanollm.library import powered as study
from nanollm.synthesis import space

from . import assemblies, coupled, edits, library
from .fetch import atomic_json, digest
from .integrated import same
from .tooth import BOOL, INT, REAL, TEXT, write

VERSION = "powered-tables-v1"
ROOT = Path("artifacts/atompile/powered")
read = physical.read
ROLES = (*study.TRAIN, *study.TEST)
MOTION = pa.schema(
    dict(
        **assemblies.KEYS,
        ordinal=INT,
        candidate=INT,
        challenge=INT,
        refined=BOOL,
        codes=pa.list_(TEXT, 5),
        driver_start=INT,
        follower_start=INT,
        span_angstrom=REAL,
        axial_angstrom=REAL,
        spacing_error_angstrom=REAL,
        axial_error_angstrom=REAL,
        sigma_multiplier=REAL,
        condition=TEXT,
        pitch_ps=REAL,
        load_pn_nm=REAL,
        support_nn=REAL,
        applied_torque_pn_nm=REAL,
        pitches=INT,
        dt_ps=REAL,
        ideal_work_ev=REAL,
        requested_steps=INT,
        **dict.fromkeys((*coupled.CONFIG, *coupled.RESULTS), REAL),
        steps=INT,
        status=TEXT,
        reason=TEXT,
        admissible=BOOL,
        credit=REAL,
        failures=pa.list_(TEXT),
    )
)
SCHEMAS = dict(
    powered_prompts=library.PROMPT,
    powered_scores=library.SCORE,
    powered_games=library.GAME,
    powered_motion=MOTION,
)
REQUESTS = dict(train=6912, play=768, validation=72, test=128)
COUNTS = dict(
    powered_prompts=REQUESTS,
    powered_scores={k: v * 16 for k, v in REQUESTS.items()},
    powered_motion=dict(train=36864, play=24576, validation=4608, test=10240),
    powered_games=dict(play=98304),
)
GENERAL = ("predictions.json", "report.json", "library.json")
PROOFS = GENERAL + tuple(
    f"{r}/{name}" for r in ROLES for name in ("protocol.json", "frozen.json", "blocks.jsonl.gz")
)


def capture(dest, training, report):
    """Compress the reduced observations, preserving the experiment's per-block hashes."""
    for name, p in zip(
        GENERAL,
        (training.root / "predictions.json", study.REPORT, study.MODEL / "library.json"),
        strict=True,
    ):
        shutil.copyfile(p, dest / name)
    if read(dest / "report.json") != report:
        raise ValueError("Different powered report")
    for role in ROLES:
        source = study.Panel.open(training.root, role, training.archive, create=False)
        folder = dest / role
        folder.mkdir()
        for f in ("protocol.json", "frozen.json"):
            shutil.copyfile(source.folder / f, folder / f)
        with (
            (folder / "blocks.jsonl.gz").open("wb") as stream,
            gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0, compresslevel=4) as out,
        ):
            for block in source.blocks():
                out.write(
                    json.dumps(block, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                )


def read_blocks(folder, role, plan, cfg, prior, archive, report):
    inputs = folder / role / "protocol.json"
    settings = read(inputs)
    key = digest(inputs)
    locked = folder / role / "frozen.json"
    proof = read(locked)
    info = report["physical"][role]
    if (
        settings["role"] != role
        or settings["plan"] != plan
        or settings["cfg"] != cfg
        or settings["prior"] != prior
        or settings["library"] != archive
        or settings["forecasts"] != (report["forecasts"] if role in study.TEST else None)
        or key != proof["signature"]
        or digest(locked) != info["receipt"]
        or (role in study.TRAIN and info["receipt"] != report["choice"]["tables"][role])
    ):
        raise ValueError("Changed motor trial protocol or inputs")
    requests = study.windows(role, plan, cfg, prior)
    count = steps = 0
    with gzip.open(folder / role / "blocks.jsonl.gz", "rt") as stream:
        for (i, q), line, sha in zip(requests, stream, proof["files"], strict=True):
            block = json.loads(line)
            if fingerprint(block) != sha:
                raise ValueError("Changed trajectory block")
            study.verify_result(block, study.specification(settings, key, i, q))
            for group in block["trials"]:
                count += len(group)
                steps += sum(r["steps"] for r in group)
            yield block
    if (
        count != proof["trials"]
        or count != info["trials"]
        or steps != proof["steps"]
        or steps != info["steps"]
        or len(requests) != info["windows"]
    ):
        raise ValueError("Changed motor trial counts")


def trials(block, role, plan, sizes):
    q = space.Request.read(block["request"])
    split = "test" if role in study.TEST else role
    challenges = plan[split]["cases"]
    for j, (p, group) in enumerate(zip(block["programs"], block["trials"], strict=True)):
        for raw, case, k in zip(group, block["conditions"], challenges, strict=True):
            motor_score.check_masses(raw, sizes, q.window, p)
            row = motor_score.diagnostics(raw, block, q, p, case, plan)
            row.pop("clamped")
            yield dict(
                **assemblies.keys(split, q),
                ordinal=block["index"],
                candidate=j,
                challenge=k,
                refined=role == "refine",
                codes=space.program_codes(p),
                driver_start=raw["request"]["start"],
                follower_start=raw["clock"],
                span_angstrom=raw["span_angstrom"],
                axial_angstrom=raw["axial_angstrom"],
                spacing_error_angstrom=raw["request"]["span_delta"],
                axial_error_angstrom=raw["request"]["axial_delta"],
                sigma_multiplier=raw["request"]["scale"],
                requested_steps=raw["requested_steps"],
                **row,
            )


def labels(source, role, values, archive, chosen):
    """The prescribed-speed targets are explicitly replaced, preserving every input."""
    table = pq.ParquetFile(source)
    split = assemblies.SPLITS[role]
    if table.schema_arrow != library.PROMPT or table.metadata.num_rows != len(values):
        raise ValueError("Wrong number of prompts or label schema")
    by_id = {fingerprint(q.record()): q for q in values}
    for block in table.iter_batches(batch_size=512):
        for item in block.to_pylist():
            q = by_id.pop(item["request_id"])
            keys = assemblies.keys(role, q)
            programs = [space.program_codes(p) for p in physical.programs(q.window, archive)]
            if (
                any(item[k] != v for k, v in keys.items())
                or programs != item["programs"]
                or len(programs) != 16
                or len(values[q]) != 16
            ):
                raise ValueError("Changed assembly observation or menu")
            j = max(range(16), key=values[q].__getitem__) if split == "train" else None
            prompt = dict(
                item,
                target_index=j,
                target=programs[j] if j is not None else None,
                target_utility=values[q][j] if j is not None else None,
            )
            ranks = chosen[item["request_id"]] if split == "test" else None
            yield (
                prompt,
                [
                    dict(
                        **keys,
                        candidate=i,
                        codes=codes,
                        in_library=True,
                        utility=u,
                        chosen_by=sorted(m for m, v in ranks.items() if v == i) if ranks else None,
                    )
                    for i, (codes, u) in enumerate(zip(programs, values[q], strict=True))
                ],
            )
    if by_id:
        raise ValueError("Orphaned motor label")


def controls(parent, reqs, archive):
    winners = {}
    for r in pq.read_table(parent / "library_scores-test.parquet").to_pylist():
        group = winners.setdefault(r["request_id"], {})
        for method in ("recommended", "restricted"):
            if method in r["chosen_by"]:
                if method in group or not r["in_library"]:
                    raise ValueError("Repeated earlier control")
                group[method] = r["candidate"]
    return [
        dict(
            index=i,
            request=q.record(),
            programs=physical.programs(q.window, archive),
            actions=winners[fingerprint(q.record())],
        )
        for i, q in enumerate(reqs)
    ]


def check_games(rows, values):
    """Test each duel's identity, two utilities and signed margin against the play table."""
    expected = {fingerprint(q.record()): (assemblies.keys("play", q), v) for q, v in values.items()}
    seen = set()
    for row in rows:
        rid = row["request_id"]
        keys, v = expected[rid]
        j, k = row["proposal"], row["rival"]
        epoch = row["epoch"]
        key = rid, epoch, row["duel"]
        if (
            key in seen
            or not 0 <= epoch < 8
            or not 0 <= row["duel"] < 16
            or not -1 <= row["rival_epoch"] <= epoch
            or any(row[name] != val for name, val in keys.items())
            or not 0 <= j < 16
            or not 0 <= k < 16
            or row["utility"] != v[j]
            or row["rival_utility"] != v[k]
        ):
            raise ValueError("Wrong assembly duel or score")
        seen.add(key)
        diff = v[j] - v[k]
        if row["payoff"] != float(np.float32(0.5 * np.sign(diff) + 0.5 * np.tanh(3 * diff))):
            raise ValueError("Changed motor duel payoff")
    if len(seen) != len(values) * 8 * 16:
        raise ValueError("Incomplete motor league")


def sources(folder, assembly, parent):
    report = read(folder / "report.json")
    forecast = read(folder / "predictions.json")
    adapter = read(folder / "library.json")
    earlier = read(parent / "forecast.json")
    archive = adapter["archive"]
    lock = report["choice"]
    if (
        report["version"] != "powered-program-v1"
        or report["plan"] != read(study.PLAN)
        or report["library"] != digest(parent / "manifest.json")
        or report["forecasts"] != digest(folder / "predictions.json")
        or forecast["plan"] != digest(study.PLAN)
        or forecast["parent"] != digest(parent / "forecast.json")
        or forecast["sha256"] != fingerprint(forecast["decisions"])
        or not forecast["parity"]
        or edits.archived_sha(forecast["parity"]) != earlier["parity"]
        or any(v["relative_error"] for v in forecast["parity"])
        or forecast["choice"] != lock
        or adapter["choice"] != lock
        or forecast["adapter"] != report["adapter"]
        or report["adapter"]["library.json"] != digest(folder / "library.json")
        or lock["tables"]["plan"] != digest(study.PLAN)
        or lock["archive"] != fingerprint(archive)
        or lock["archive"] != earlier["lock"]["archive"]
        or lock["settings"] != fingerprint(earlier["config"])
        or lock["origin"] != earlier["lock"]["origin"]
        or lock["contests"]["duels"] != 98304
        or digest(assembly / "manifest.json") != read(parent / "manifest.json")["source"]
    ):
        raise ValueError("Different policy, report, menu or library provenance")
    return (
        report,
        forecast,
        archive,
        earlier["config"],
        read(assembly / "manifest.json")["settings"],
    )


def records(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        yield from batch.to_pylist()


def materialize(folder, name, split, expected, files, *, create):
    key = f"{name}-{split}.parquet"
    path = folder / key
    size = COUNTS[name][split]
    schema = SCHEMAS[name]
    if create:
        write(path, expected, schema)
    else:
        for a, b in zip_longest(records(path), expected):
            if a != b:
                raise ValueError(f"Changed {name} {split} measurements or labels")
    t = pq.ParquetFile(path)
    if t.metadata.num_rows != size or t.schema_arrow != schema:
        raise ValueError("Wrong steady-torque partition or schema")
    files[key] = dict(
        config=name, split=split, rows=size, bytes=path.stat().st_size, sha256=digest(path)
    )


def process(folder, assembly, parent, training=None):
    create = training is not None
    report, seal, archive, cfg, prior = sources(folder, assembly, parent)
    plan = report["plan"]
    parts = motor_score.dimensions(assembly)
    files = {}
    decisions = seal["decisions"]
    actions = {fingerprint(d["request"]): d["actions"] for d in decisions}
    for role in (*study.TRAIN, "test"):
        split = assemblies.SPLITS[role]
        values = {}
        retained = {"test": [], "refine": []}

        def measure(stage=role, retained=retained, values=values):
            for source in study.TEST if stage == "test" else (stage,):
                blocks = read_blocks(folder, source, plan, cfg, prior, archive, report)
                for block in blocks:
                    yield from trials(block, source, plan, parts)
                    if source in retained:
                        retained[source].append(block)
                    if source != "refine":
                        for q, scores in motor_score.targets(block, source, prior):
                            if q in values:
                                raise ValueError("Duplicate powered prompt")
                            values[q] = scores

        def export(config, rows, split=split):
            materialize(folder, config, split, rows, files, create=create)

        export("powered_motion", measure())
        if role in study.TRAIN:
            key = report["choice"]["tables"][role + "_targets"]
            if fingerprint([[q.record(), v] for q, v in values.items()]) != key:
                raise ValueError("Changed training or validation targets")
        if role == "supervision" and motor_rank.fixed(values) != seal["constant"]:
            raise ValueError("Changed training-only fixed action")
        if role == "play":
            if create:
                export("powered_games", library.games(training))
            else:
                path = folder / "powered_games-play.parquet"
                if pq.ParquetFile(path).schema_arrow != library.GAME:
                    raise ValueError("Changed duel schema")
                files[path.name] = dict(
                    config="powered_games",
                    split="play",
                    rows=98304,
                    bytes=path.stat().st_size,
                    sha256=digest(path),
                )
            check_games(records(folder / "powered_games-play.parquet"), values)
        if role == "test":
            reqs = physical.operating_tests(cfg, prior)
            earlier = controls(parent, reqs, archive)
            new = motor_rank.decisions(
                edits.Dimensions(assembly),
                reqs,
                archive,
                seal["fields"],
                earlier,
                seal["constant"],
                seal["choice"]["recommended"],
            )
            if decisions != new:
                raise ValueError("Changed power policy scores or choices")
            stats = motor_analysis.summarize(
                plan, cfg, retained["test"], retained["refine"], decisions
            )
            speed = motor_analysis.speed_control(
                cfg,
                plan,
                retained["test"],
                decisions,
                records(parent / "library_motion-test.parquet"),
            )
            if not same(stats, report["results"]) or not same(speed, report["speed"]):
                raise ValueError("Different paired steady-torque report")
        origin = parent / f"library_prompts-{split}.parquet"
        rows = list(labels(origin, role, values, archive, actions))
        export("powered_prompts", (p for p, _ in rows))
        export("powered_scores", (v for _, scores in rows for v in scores))
        if create:
            print(split, len(values), "steady-torque questions", flush=True)
    return dict(
        version=VERSION,
        counts=COUNTS,
        files=files,
        parent=report["library"],
        proofs={k: digest(folder / k) for k in PROOFS},
    )


def validate(folder, assembly, parent):
    receipt = read(folder / "manifest.json")
    if receipt["proofs"] != {k: digest(folder / k) for k in PROOFS} or receipt != process(
        folder, assembly, parent
    ):
        raise ValueError("Different motor data or provenance")
    return receipt


def build(training, report, parent, dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        work = Path(scratch) / "powered"
        work.mkdir()
        capture(work, training, report)
        receipt = process(work, physical.ASSEMBLY, parent, training)
        atomic_json(work / "manifest.json", receipt)
        validate(work, physical.ASSEMBLY, parent)
        work.rename(dest)


def add_release(pkg, folder, assembly, parent):
    receipt = validate(folder, assembly, parent)
    for name, v in receipt["files"].items():
        pkg.table(v["config"], v["split"], folder / name, rows=v["rows"], sha256=v["sha256"])
    for path, sha in receipt["proofs"].items():
        pkg.add(folder / path, "provenance/powered/" + path, sha256=sha)
    pkg.add(folder / "manifest.json", "provenance/powered/manifest.json")
