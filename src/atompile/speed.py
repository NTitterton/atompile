"""Pack row-combination geometry, development matches and reserved higher-speed trials."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import mount_game, mount_report, speed, speed_search, speed_test

from . import confirmation, tooth
from .fetch import atomic_json, digest
from .tooth import read, write

SEARCH = pa.schema(
    [
        *tooth.CASES,
        pa.field("operation", pa.string()),
        pa.field("operation_probability", pa.float64()),
        pa.field("selected", pa.bool_()),
        pa.field("credit", pa.float64()),
    ],
    metadata={b"atompile": b"row-policy-v1"},
)
SHAPES = "surface_rows"
TRAIN = "row_search"
TEST = "row_holdout"


def survey_rows(root):
    folder = root / "survey"
    recipe = folder / "recipe.json"
    info = read(recipe)
    config = info["environment"]["plan"]
    programs = info["programs"]
    signature = digest(recipe)
    cases = info["cases"]
    scores = read(folder / "ranking.json")["scores"]
    n = len(cases)
    stride = config["survey"]["block"]
    for i in range(0, len(programs), stride):
        batch = programs[i : i + stride]
        work = [(p, c, "survey", False) for p in batch for c in cases]
        measurements = tooth.metrics(folder / f"survey-{i:04d}.json", signature, work)
        for j, p in enumerate(batch):
            values = measurements[n * j : n * (j + 1)]
            rating = scores[i + j]
            if rating["program"] != p or not speed.compatible(
                dict(program=p, **speed.summarize(values)), rating
            ):
                raise ValueError("Wrong single-rotor credit")
            for row in tooth.episode(
                config,
                signature,
                "one_rotor",
                "survey",
                p,
                cases,
                values,
                i + j,
                seed=config["survey"]["seed"],
            ):
                yield dict(row, episode_utility=rating["credit"], credit=mount_game.credit(row))


def development_rows(root, stage):
    folder = root / "search"
    recipe = folder / "recipe.json"
    spec = read(recipe)
    config = spec["environment"]["plan"]
    plan = spec["plan"]
    signature = digest(recipe)
    for arm in plan["arms"]:
        data = folder / arm
        seed = plan[stage]["seed"]
        if stage == "training":
            log = read(data / "training.json")
            for h in log["history"]:
                cases = h["trials"]
                n = len(cases)
                step = h["step"]
                programs = [
                    p for game in zip(h["incumbents"], h["challengers"], strict=True) for p in game
                ]
                work = [(p, c, stage, False) for p in programs for c in cases]
                metrics = tooth.metrics(data / f"train-{step:03d}.json", signature, work)
                for i, p in enumerate(programs):
                    rows = metrics[n * i : n * (i + 1)]
                    match = i // 2
                    k = h["operations"][match]
                    selected = int(h["rewards"][match] > 0) == i % 2
                    reward = h["rewards"][match] * (1 if i % 2 else -1)
                    if (
                        selected
                        and h["winners"][match] != p
                        or speed_search.value(rows) != h["scores"][i]
                    ):
                        raise ValueError("Inconsistent duel result")
                    for r in tooth.episode(
                        config,
                        signature,
                        arm,
                        stage,
                        p,
                        cases,
                        rows,
                        i,
                        seed=seed,
                        epoch=step,
                        reward=reward,
                    ):
                        yield dict(
                            r,
                            episode_utility=h["scores"][i],
                            operation=spec["index"][k],
                            operation_probability=h["probabilities"][k],
                            selected=selected,
                            credit=mount_game.credit(r),
                        )
        else:
            ranking = read(data / (stage + ".json"))
            cases = ranking["cases"]
            parents = (
                read(data / "training.json")["finalists"]
                if stage == "qualification"
                else [
                    q["program"]
                    for q in read(data / "qualification.json")["ranking"][: plan[stage]["first"]]
                ]
            )
            survivors = plan["selection"]["first"] if stage == "qualification" else 1
            winners = [q["program"] for q in ranking["ranking"][:survivors]]
            for i, p in enumerate(parents):
                work = [(p, c, stage, False) for c in cases]
                rows = tooth.metrics(data / f"{stage}-{i:03d}.json", signature, work)
                value = speed_search.value(rows, screen=True)
                if not any(r["program"] == p and r["score"] == value for r in ranking["ranking"]):
                    raise ValueError("Inconsistent speed selection")
                for r in tooth.episode(config, signature, arm, stage, p, cases, rows, i, seed=seed):
                    yield dict(
                        r, episode_utility=value, credit=mount_game.credit(r), selected=p in winners
                    )


def statistics(description, signature, results):
    plan = description["plan"]
    suites = description["suites"]
    full = suites["confirm"]
    short = [full[0]] + [r for r in full[1:] if r["trial"]["pitch_ps"] <= plan["fast_limit_ps"]]
    fast = {k: [obs[c["index"]] for c in short] for k, obs in results["confirm"].items()}
    selected = description["choices"]
    return dict(
        recipe=signature,
        primary=plan["primary"],
        choices=selected,
        groups=suites["groups"],
        fast=confirmation.compare(fast, short, plan),
        all_speeds=confirmation.compare(results["confirm"], full, plan),
        integration=confirmation.stability(results, description),
        repeats={
            stage: confirmation.compare(results[stage], suites[stage], plan)
            for stage in ("refine", "long")
        },
        distinct_runs={
            stage: len({tuple(selected[k]) for k in records}) * len(suites[stage])
            for stage, records in results.items()
        },
    )


def expected_counts(archive):
    study = archive["study"]
    search = archive["search"]
    n = len(search["arms"])
    train = search["training"]
    out = {
        SHAPES: dict(
            reference=len(archive["library"]["driver"]) + len(archive["library"]["follower"])
        ),
        TRAIN: dict(
            survey=(2 * len(archive["library"]["driver"]) - 1)
            * len(study["survey"]["pitch"])
            * len(study["survey"]["load"]),
            training=n * train["rounds"] * train["members"] * 2 * 2 * len(train["pitch"]),
        ),
        TEST: {},
    }
    for stage in ("qualification", "selection"):
        cfg = search[stage]
        out[TRAIN][stage] = (
            n * cfg["first"] * (1 + cfg["repeats"] * len(cfg["pitch"]) * len(cfg["load"]))
        )
    desc = archive["holdout"]
    for stage in desc["plan"]["protocol"]:
        arms = desc["choices"] if stage == "confirm" else desc["plan"]["subset"]
        out[TEST][stage] = len(arms) * len(desc["suites"][stage])
    return out


def recover(folder, archive):
    desc = archive["holdout"]
    if (
        archive["version"] != "row-search-v1"
        or archive["producer"] != digest(Path(__file__))
        or desc["population"] != digest(Path(speed_search.__file__))
        or desc["geometry"] != digest(Path(speed.__file__))
        or desc["script"] != digest(Path(speed_test.__file__))
        or desc["suites"] != speed_test.suite(desc["plan"], archive["study"]["variation"])
        or any(
            desc["choices"][k] != v["program"] for k, v in archive["selection"]["chosen"].items()
        )
    ):
        raise ValueError("Inconsistent high-speed experiment")
    results = {}
    for config, splits in expected_counts(archive).items():
        for split, count in splits.items():
            file = folder / config / (split + ".parquet")
            meta = archive["files"][config][split]
            table = pq.ParquetFile(file)
            if (
                table.metadata.num_rows != count
                or count != meta["rows"]
                or not table.schema_arrow.equals(
                    {SHAPES: tooth.EDIT, TRAIN: SEARCH, TEST: confirmation.SCHEMA}[config]
                )
                or digest(file) != meta["sha256"]
            ):
                raise ValueError("Inconsistent shape or motion table")
            if config == TEST:
                results[split] = confirmation.read_cases(
                    file, meta, split, desc, archive["test_signature"]
                )
    return statistics(desc, archive["test_signature"], results)


def validate(folder, archive):
    mount_report.compare_lock(archive["report"], recover(folder, archive))


def build(root, dest, study, search, plan):
    if dest.exists():
        raise FileExistsError(dest)
    survey = speed.survey(root / "survey", study, 1, verify=True)
    speed_search.run(root / "search", study, search, 1, verify=True)
    desc, signature, results = speed_test.run(root, study, search, plan, 1, verify=True)
    archive = dict(
        version="row-search-v1",
        producer=digest(Path(__file__)),
        study=study,
        search=search,
        library=read(root / "search" / "recipe.json")["geometry"],
        selection=read(root / "search" / "locked.json"),
        survey=survey,
        holdout=desc,
        test_signature=signature,
        files={SHAPES: {}, TRAIN: {}, TEST: {}},
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        parent = Path(temp) / "study"
        for name in archive["files"]:
            (parent / name).mkdir(parents=True)
        shapes = tooth.rotor_rows(speed.FullArena(study))
        archive["files"][SHAPES]["reference"] = write(
            parent / SHAPES / "reference.parquet", shapes, tooth.EDIT
        )
        for stage in ("survey", "training", "qualification", "selection"):
            records = survey_rows(root) if stage == "survey" else development_rows(root, stage)
            archive["files"][TRAIN][stage] = write(
                parent / TRAIN / (stage + ".parquet"), records, SEARCH
            )
        for stage, rows in results.items():
            records = confirmation.emit(desc, rows, signature, stage)
            archive["files"][TEST][stage] = write(
                parent / TEST / (stage + ".parquet"), records, confirmation.SCHEMA
            )
        archive["report"] = recover(parent, archive)
        file = parent / "manifest.json"
        atomic_json(file, archive)
        validate(parent, read(file))
        parent.rename(dest)
    return archive


def add_release(package, folder, confirmation_folder):
    manifest = folder / "manifest.json"
    data = read(manifest)
    previous = read(confirmation_folder / "manifest.json")["experiment"]
    if (
        previous["choices"]["mix1"] != data["study"]["anchor"]
        or previous["cfg"]["source"] != data["study"]["source"]
        or previous["cfg"]["duty"] != data["study"]["duty"]
    ):
        raise ValueError("Wrong starting gear family")
    validate(folder, data)
    for k, splits in expected_counts(data).items():
        if set(splits) != set(data["files"][k]):
            raise ValueError("Unknown speed study partition")
        for split, n in splits.items():
            meta = data["files"][k][split]
            package.table(
                k, split, folder / k / (split + ".parquet"), rows=n, sha256=meta["sha256"]
            )
    package.add(manifest, "provenance/row_search.json")
