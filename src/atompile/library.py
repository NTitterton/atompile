"""Publish complete program menus, supervised labels, motion, utilities and paired play."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears.tournament import fingerprint
from nanollm.library import physical
from nanollm.synthesis import questions, space

from . import assemblies as previous
from .fetch import atomic_json, digest
from .tooth import BOOL, INT, REAL, TEXT, write

VERSION = "whole-program-tables-v1"
LIBRARY = "assembly-library-v1"
N = 16
ROLES = ("supervision", "play", "validation", "test")
PROMPT = previous.REQUEST.append(pa.field("programs", pa.list_(pa.list_(TEXT, 5), N))).append(
    pa.field("target_index", INT)
)
SCORE = pa.schema(
    dict(
        **previous.KEYS,
        candidate=INT,
        codes=pa.list_(TEXT, 5),
        in_library=BOOL,
        utility=REAL,
        chosen_by=pa.list_(TEXT),
    )
)
GAME = pa.schema(
    dict(
        **previous.KEYS,
        epoch=INT,
        update=INT,
        duel=INT,
        rival_epoch=INT,
        proposal=INT,
        rival=INT,
        utility=REAL,
        rival_utility=REAL,
        payoff=REAL,
    )
)
SCHEMAS = dict(
    library_prompts=PROMPT,
    library_motion=previous.MEASUREMENT,
    library_scores=SCORE,
    library_games=GAME,
)
PROVENANCE = (
    "library.json",
    "report.json",
    "forecast.json",
    "test.parquet",
    "test.json",
    "protocol.json",
    "screen.json",
    "supervision.json",
    "play.json",
    "validation.json",
)


def sizes(report):
    count = dict(train=6912, play=768, validation=72, test=128)
    costs = report["test"]
    if (
        report["version"] != LIBRARY
        or not count["test"] * N <= costs["programs"] <= count["test"] * (N + 2)
        or costs["physical"] != 4 * costs["programs"]
        or report["familiar"]["requests"] != 96
        or report["reversed"]["requests"] != 32
        or report["choice"]["contests"]["duels"] != 98304
    ):
        raise ValueError("Unexpected library coverage")
    return dict(
        library_prompts=count,
        library_motion=dict(
            train=72 * 65 * 3 + 1152 * N * 3,
            play=768 * N * 3,
            validation=72 * N * 4,
            test=costs["physical"],
        ),
        library_scores={k: n * N if k != "test" else costs["programs"] for k, n in count.items()},
        library_games=dict(play=98304),
    )


def prompts(study, role, observations, domain):
    group = study.groups.get(role)
    for i, item in enumerate(previous.prompts(observations, domain)):
        req = observations[i].request
        programs = physical.programs(req.window, study.archive)
        item["programs"] = [space.program_codes(p) for p in programs]
        j = int(group.target[i]) if role == "supervision" else None
        # Discard the label from the old five-field teacher, even in serialized details.
        item["target"] = item["programs"][j] if j is not None else None
        item["target_utility"] = float(group.rewards[i, j]) if j is not None else None
        item["target_index"] = j
        if (
            observations[i].role != role
            or len(programs) != N
            or group is not None
            and (group.request[i] != req or group.programs[i].tolist() != programs)
        ):
            raise ValueError("Mismatched program menu")
        yield item


def scores(study, role):
    if role != "test":
        group = study.groups[role]
        for req, menu, values in zip(
            group.request, group.programs.tolist(), group.rewards.tolist(), strict=True
        ):
            for j, (program, u) in enumerate(zip(menu, values, strict=True)):
                if not -1 <= u <= 1.000001:
                    raise ValueError("Invalid utility")
                yield dict(
                    **previous.keys(role, req),
                    candidate=j,
                    codes=space.program_codes(program),
                    in_library=True,
                    utility=u,
                    chosen_by=None,
                )
        return
    folder = study.root / "test"
    for i, row in enumerate(physical.read(folder / "actions.json")):
        req = space.Request.read(row["request"])
        trials = physical.read(folder / f"window-{i:03d}.json")["row"]
        if trials["request"] != row["request"] or row["programs"] != [
            t["program"] for t in trials["attempts"]
        ]:
            raise ValueError("Test decisions changed")
        for j, attempt in enumerate(trials["attempts"]):
            yield dict(
                **previous.keys(role, req),
                candidate=j,
                codes=space.program_codes(attempt["program"]),
                in_library=j < N,
                utility=attempt["utility"],
                chosen_by=sorted(k for k, v in row["actions"].items() if v == j),
            )


def motions(study, role, domain):
    """Only physical integrations. The six supervision goals share a canonical measurement."""
    cfg = study.cfg
    folder = study.root / role
    if role == "test":
        from nanollm.library.testset import verify_episode

        choices = physical.read(folder / "actions.json")
        requests = physical.operating_tests(cfg, physical.read(physical.PREVIOUS))
        for i, entry in enumerate(choices):
            row = physical.read(folder / f"window-{i:03d}.json")["row"]
            yield from verify_episode(cfg, domain, requests, row, entry, i)
        return
    if role == "supervision":
        yield from motions(study, "screen", domain)
    dest = "supervision" if role == "screen" else role
    metrics = {**cfg, dest: cfg[role]}
    for i, sha in enumerate(physical.read(folder / "frozen.json")["blocks"]):
        block = physical.read(folder / f"case-{i:04d}.json")["block"]
        req = space.Request.read(block["request"])
        if (
            block["index"] != i
            or fingerprint(block) != sha
            or physical.stresses(cfg, req, role, i) != block["conditions"]
            or role != "screen"
            and physical.programs(req.window, study.archive) != block["programs"]
        ):
            raise ValueError("Incomplete library measurement")
        for j, (program, data) in enumerate(zip(block["programs"], block["physical"], strict=True)):
            attempt = dict(program=program, outcomes=data, utility=space.robustness(data))
            yield from previous.runs(
                metrics,
                domain,
                dest,
                req,
                j,
                attempt,
                "nomination" if role == "screen" else "library",
                block["conditions"],
            )


def games(study):
    pool = study.groups["play"]
    values = pool.rewards.tolist()
    folder = study.root / "rl"
    for index in range(physical.read(folder / "result.json")["updates"]):
        trial = physical.read(folder / "matches" / f"step-{index:04d}.json")
        for b in trial["batches"]:
            for i, k, left, right, returns in zip(
                b["requests"], b["opponent"], b["left"], b["right"], b["reward"], strict=True
            ):
                for j, (a, r, payoff) in enumerate(zip(left, right, returns, strict=True)):
                    x, y = values[i][a], values[i][r]
                    expected = np.float32(0.5 * np.sign(x - y) + 0.5 * np.tanh(3 * (x - y)))
                    if float(expected) != payoff:
                        raise ValueError("Wrong signed margin in recorded game")
                    yield dict(
                        **previous.keys("play", pool.request[i]),
                        epoch=trial["epoch"],
                        update=index,
                        duel=j,
                        rival_epoch=k,
                        proposal=a,
                        rival=r,
                        utility=x,
                        rival_utility=y,
                        payoff=payoff,
                    )


def build(study, report, adapter, dest):
    if dest.exists():
        raise FileExistsError(dest)
    expected = sizes(report)
    domain = space.Domain()
    root = study.root
    proofs = {
        "library.json": adapter / "library.json",
        "report.json": root / "test/results.json",
        "forecast.json": root / "test/forecast.json",
        "protocol.json": root / "test/protocol.json",
        "test.json": root / "questions/test.json",
        "test.parquet": root / "questions/test.parquet",
        **{role + ".json": root / role / "frozen.json" for role in physical.ROLES},
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "programs"
        work.mkdir()
        files = {}
        for role in ROLES:
            split = previous.SPLITS[role]
            rows = (
                study.groups[role].rows
                if role != "test"
                else questions.examples([proofs["test.parquet"]])
            )
            obs = [questions.Observation.read(e, domain) for e in rows]
            jobs = dict(
                library_prompts=prompts(study, role, obs, domain),
                library_scores=scores(study, role),
                library_motion=motions(study, role, domain),
            )
            if role == "play":
                jobs["library_games"] = games(study)
            for name, records in jobs.items():
                key = f"{name}-{split}.parquet"
                stats = write(work / key, records, SCHEMAS[name])
                if stats["rows"] != expected[name][split]:
                    raise ValueError("Wrong number of library rows")
                files[key] = dict(**stats, config=name, split=split)
                print(key, stats["rows"], flush=True)
        for name, path in proofs.items():
            shutil.copyfile(path, work / name)
        atomic_json(
            work / "manifest.json",
            dict(
                version=VERSION,
                counts=expected,
                files=files,
                source=digest(physical.ASSEMBLY / "manifest.json"),
                provenance={k: digest(p) for k, p in proofs.items()},
                choice=report["choice"],
            ),
        )
        validate(work, physical.ASSEMBLY)
        work.rename(dest)


def validate(folder, assembly):
    meta = physical.read(folder / "manifest.json")
    if (
        meta["version"] != VERSION
        or meta["source"] != digest(assembly / "manifest.json")
        or meta["provenance"] != {k: digest(folder / k) for k in PROVENANCE}
    ):
        raise ValueError("Wrong library release inputs")
    report = physical.read(folder / "report.json")
    choice = meta["choice"]
    lib = physical.read(folder / "library.json")
    proof = physical.read(folder / "forecast.json")
    expected = sizes(report)
    origin = physical.read(assembly / "manifest.json")["decision"]
    if (
        meta["counts"] != expected
        or choice != report["choice"]
        or choice != lib["choice"]
        or choice != proof["lock"]
        or lib["archive_sha256"] != fingerprint(lib["archive"])
        or choice["archive"] != lib["archive_sha256"]
        or choice["origin"] != origin["alternatives"][origin["recommended"]]["sha256"]
        or choice["tables"] != {r: digest(folder / (r + ".json")) for r in physical.ROLES}
        or digest(folder / "library.json") != report["adapter"]["library.json"]
        or digest(folder / "test.parquet") != proof["prefixes"]["recipe"]["input_sha256"]
        or digest(folder / "test.json") != proof["requests"]
        or digest(folder / "protocol.json") != report["protocol"]
        or digest(folder / "forecast.json") != physical.read(folder / "protocol.json")["forecast"]
    ):
        raise ValueError("Different program library or training lineage")
    want = {f"{k}-{s}.parquet": (k, s) for k, sub in expected.items() for s in sub}
    if set(meta["files"]) != set(want):
        raise ValueError("Incomplete program partitions")
    for file, (name, split) in want.items():
        info = meta["files"][file]
        path = folder / file
        table = pq.ParquetFile(path)
        if (
            (info["config"], info["split"]) != (name, split)
            or expected[name][split] != info["rows"]
            or info["rows"] != table.metadata.num_rows
            or table.schema_arrow != SCHEMAS[name]
            or digest(path) != info["sha256"]
            or path.stat().st_size != info["bytes"]
            or set(table.read(columns=["split"])["split"].to_pylist()) != {split}
        ):
            raise ValueError("Wrong library schema or split")
    return meta


def add_release(pkg, folder, assembly):
    meta = validate(folder, assembly)
    for k, v in meta["files"].items():
        pkg.table(v["config"], v["split"], folder / k, rows=v["rows"], sha256=v["sha256"])
    for k, sha in meta["provenance"].items():
        pkg.add(folder / k, "provenance/library/" + k, sha256=sha)
    pkg.add(folder / "manifest.json", "provenance/library/manifest.json")
