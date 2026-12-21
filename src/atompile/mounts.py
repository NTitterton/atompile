"""Package a paired stress game on the same atom-indexed rotors as the tooth study."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import mount_game as game
from nanollm.gears import mount_report, tournament

from .fetch import atomic_json, digest
from .tooth import CASES, episode, read, write

SKIP = {"arm", "seed", "epoch", "episode", "opponent", "match_return", "episode_utility"}
SCHEMA = pa.schema(
    [
        pa.field("program_id", pa.int32()),
        pa.field("stratum", pa.int32()),
        pa.field("credit", pa.float64()),
        *(field for field in CASES if field.name not in SKIP),
    ]
)


def table_rows(stage, cfg, identity, spec, lock, ids, suite, results):
    targets = (
        [r["program"] for r in spec["entrants"]] if stage == "development" else lock["programs"]
    )
    trials = [r["trial"] for r in suite["cases"]]
    for program, measurements in zip(targets, results, strict=True):
        idx = ids.index(program)
        rows = episode(cfg, identity, "", stage, program, trials, measurements, idx)
        for case, row in zip(suite["cases"], rows, strict=True):
            yield dict(
                program_id=idx,
                stratum=case["stratum"],
                credit=game.credit(row),
                **{k: v for k, v in row.items() if k not in SKIP},
            )


def build(base, root, dest, plan):
    if dest.exists():
        raise FileExistsError("Use a fresh target directory")
    cfg, spec, lock, suites, runs = mount_report.check(base, root, plan)
    identity = digest(root / "recipe.json")
    summary = {
        stage: mount_report.assessment(suites[stage], runs[stage], lock, plan)
        for stage in game.STAGES[1:]
    }
    ids = [r["program"] for r in spec["entrants"]]
    ids.extend(p for p in lock["programs"] if p not in ids)
    development = np.array([[game.credit(r) for r in rows] for rows in runs["development"]])
    payoffs = game.payoff(
        development, [c["stratum"] for c in suites["development"]["cases"]], plan["weights"]
    )
    report = dict(
        recipe_sha256=identity,
        lock_sha256=digest(root / "locked.json"),
        plan=plan,
        tooth_lock=spec["tooth_lock"],
        decision=lock,
        development=dict(
            candidates=len(development),
            trials=development.size,
            regimes=suites["development"]["regimes"],
            pure_value=float(payoffs.min(1).max()),
            largest_challenger_weight=float(max(lock["challenger"])),
            strongest_challenger=int(np.argmax(lock["challenger"])),
        ),
        uncertainty=dict(
            draws=plan["paired"]["draws"],
            percentiles=[5, 95],
            unit="matched operating condition",
            strata="load and signs of both errors",
            nominal_fixed=True,
            weights_fixed=True,
        ),
        **summary,
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".game-") as tmp:
        path = Path(tmp) / "data"
        path.mkdir()
        files = {}
        for stage in game.STAGES:
            values = table_rows(
                stage,
                {**cfg, **plan["protocol"]},
                identity,
                spec,
                lock,
                ids,
                suites[stage],
                runs[stage],
            )
            files[stage] = write(path / (stage + ".parquet"), values, SCHEMA)
        manifest = dict(
            recipe=spec,
            programs=ids,
            suites=suites,
            files=files,
            duty=cfg["duty"],
            source_tables={stage: tournament.fingerprint(runs[stage]) for stage in game.STAGES},
            **report,
        )
        atomic_json(path / "manifest.json", manifest)
        path.rename(dest)
    return report


def validate_table(path, record, info, stage):
    suite = info["suites"][stage]
    mode = info["plan"]["protocol"][stage]
    if suite != game.conditions(info["plan"], stage):
        raise ValueError("Different stress suite")
    programs = (
        [e["program"] for e in info["recipe"]["entrants"]]
        if stage == "development"
        else info["decision"]["programs"]
    )
    table = pq.ParquetFile(path)
    n = len(programs) * len(suite["cases"])
    if (
        record["rows"] != n
        or table.metadata.num_rows != n
        or table.schema_arrow != SCHEMA
        or record["bytes"] != path.stat().st_size
        or record["sha256"] != digest(path)
    ):
        raise ValueError("Changed game table")
    rows = iter(table.read().to_pylist())
    keys = ["driver_edit", "follower_edit", "span_angstrom", "axial_angstrom", "registration"]
    for move in programs:
        idx = info["programs"].index(move)
        for j, case in enumerate(suite["cases"]):
            row = next(rows)
            trial = case["trial"]
            expected = dict(
                split=stage,
                program_id=idx,
                challenge=j,
                stratum=case["stratum"],
                start_tooth=trial["start"],
                spacing_error_angstrom=trial.get("span_delta", 0),
                axial_error_angstrom=trial.get("axial_delta", 0),
                sigma_multiplier=trial.get("scale", 1),
                cold_start=trial.get("cold", False),
                dt_ps=mode["dt"],
                requested_pitches=mode["pitches"],
                load_pn_nm=trial.get("load_pn_nm", info["duty"]["load"]),
                pitch_ps=trial.get("pitch_ps", info["duty"]["pitch"]),
                support_nn=info["duty"]["support"],
                credit=game.credit(row),
                recipe_sha256=info["recipe_sha256"],
            )
            if [row[k] for k in keys] != move or any(row[k] != v for k, v in expected.items()):
                raise ValueError("Wrong machine, trial or credit")
    return n


def add_release(package, folder, teeth):
    proof = folder / "manifest.json"
    info = read(proof)
    original = read(teeth / "manifest.json")
    recipe = info["recipe"]
    if (
        recipe["tooth_recipe"] != original["recipe_sha256"]
        or recipe["tooth_lock"] != original["lock_sha256"]
        or recipe["baselines"]
        != {k: v["program"] for k, v in original["decision"]["selected"].items()}
        or info["source_tables"]["development"] != info["decision"]["development_digest"]
        or info["plan"] != recipe["plan"]
        or info["duty"] != original["recipe"]["plan"]["duty"]
        or len(set(map(tuple, info["programs"]))) != len(info["programs"])
        or set(info["files"]) != set(game.STAGES)
    ):
        raise ValueError("Incompatible game and tooth study")
    for stage in game.STAGES:
        record = info["files"][stage]
        path = folder / (stage + ".parquet")
        count = validate_table(path, record, info, stage)
        package.table("mount_game", stage, path, rows=count, sha256=record["sha256"])
    package.add(proof, "provenance/mount_game.json")
