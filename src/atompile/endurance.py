"""Audit secondary numerical checks on a fixed tournament without reselection."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from nanollm.gears import endurance, league, tooth_report
from nanollm.synthesis.outcomes import paired, resample, work

from .fetch import atomic_json, digest
from .tooth import CASES, episode, read, write

STAGES = ("half", "quarter", "ten_turns")


def prefix_repeat(one, ten, pitches):
    """Check that identical early exits are reproduced by the longer simulation."""
    if len(one) != len(ten) or not one:
        raise ValueError("Inconsistent condition lists")
    if any(
        (
            r["status"] != "completed"
            and any(r[k] != s[k] for k in ("steps", "status", "admissible"))
        )
        or (r["status"] == "completed" and s["steps"] < r["steps"])
        for r, s in zip(one, ten, strict=True)
    ):
        raise ValueError("The prefix of a long run changed")
    counts = []
    for trial in ten:
        if trial["status"] == "unseated":
            counts.append(0)
            continue
        offset = 0.5 if trial["cold_start"] else 0.0
        progress = trial["elapsed_ps"] / trial["pitch_ps"] - offset
        turns = max(0, int(np.floor((progress + 1e-9) / pitches)))
        if trial["status"] != "completed" and abs(progress / pitches - turns) < 1e-10:
            turns = max(0, turns - 1)
        if not 0 <= turns <= 10 or (turns == 10) != (trial["status"] == "completed"):
            raise ValueError("Invalid cycle count")
        counts.append(turns)
    survival = [sum(n >= k for n in counts) for k in range(1, 11)]
    if survival[0] != sum(v["status"] == "completed" for v in one):
        raise ValueError("First-turn completion mismatch")
    return dict(
        survived_each_turn=survival,
        passed_one_and_ten=sum(
            a["admissible"] and b["admissible"] for a, b in zip(one, ten, strict=True)
        ),
        mean_whole_turns=float(np.mean(counts)),
    )


def matched(first, second):
    comparison = tooth_report.sensitivity(first, second)
    comparison.update(
        passed_both=sum(
            x["admissible"] and y["admissible"] for x, y in zip(first, second, strict=True)
        ),
        pass_to_fail=sum(
            x["admissible"] and not y["admissible"] for x, y in zip(first, second, strict=True)
        ),
        fail_to_pass=sum(
            y["admissible"] and not x["admissible"] for x, y in zip(first, second, strict=True)
        ),
    )
    return comparison


def summary(conditions, runs):
    strata = [
        "nominal" if not i else ("mount" if i % 3 == 1 else "mixed")
        for i, _ in enumerate(conditions)
    ]
    draws = resample(strata, label="tooth-evaluation")
    output = {}
    for stage, group in runs.items():
        checks = {}
        for left, right in tooth_report.COMPARE:
            a, b = (tooth_report.values(group[key]) for key in (left, right))
            checks[left + "_vs_" + right] = {key: paired(a[key], b[key], draws) for key in a}
        output[stage] = dict(
            comparisons=checks,
            methods={k: dict(score=league.summarize(v), energy=work(v)) for k, v in group.items()},
        )
    all_pass = {}
    follow = {}
    for key in runs["primary"]:
        a, b, c, d = (runs[name][key] for name in ("primary", *STAGES))
        stable = [all(v["admissible"] for v in row) for row in zip(a, b, c, strict=True)]
        total = [all(v["admissible"] for v in row) for row in zip(a, b, c, d, strict=True)]
        all_pass[key] = total
        follow[key] = dict(
            primary_half=matched(a, b),
            half_quarter=matched(b, c),
            primary_quarter=matched(a, c),
            passed_three_steps=sum(stable),
            passed_three_steps_and_ten_turns=sum(total),
            extension=prefix_repeat(b, d, 16),
        )
    comparisons = {
        left + "_vs_" + right: paired(all_pass[left], all_pass[right], draws)
        for left, right in tooth_report.COMPARE
    }
    return dict(
        trials=output,
        robust=follow,
        all_checks_contrasts=comparisons,
        bootstrap=dict(
            draws=4096,
            unit="paired operating condition",
            strata=["nominal", "mount", "mixed"],
            nominal_fixed=True,
            percentiles=[5, 95],
        ),
    )


def collect(stage, cfg, identity, info, results):
    plan = {**cfg, "evaluation": info["procedure"]["stages"][stage]}
    for i, (key, move) in enumerate(info["programs"].items()):
        rows = episode(plan, identity, key, "evaluation", move, info["conditions"], results[key], i)
        for row in rows:
            yield dict(row, split=stage)


def build(base, folder, dest):
    if dest.exists():
        raise FileExistsError("Use a new target directory")
    cfg = read(base / "recipe.json")["plan"]
    identity = digest(folder / "recipe.json")
    recipe = read(folder / "recipe.json")
    prior = read(base / "results.json")
    if (
        recipe["source"] != digest(Path(endurance.__file__))
        or recipe["original"] != digest(base / "recipe.json")
        or recipe["tests"] != digest(base / "results.json")
        or recipe["locked"] != digest(base / "locked.json")
        or recipe["conditions"] != prior["conditions"]
        or recipe["programs"] != {k: v["program"] for k, v in prior["results"].items()}
    ):
        raise ValueError("Numerical checks do not match the locked tournament")
    runs = {"primary": {key: v["measurements"] for key, v in prior["results"].items()}}
    runs.update({stage: endurance.read_stage(folder, recipe, stage, prior) for stage in STAGES})
    measurements = summary(recipe["conditions"], runs)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".checks-") as tmp:
        path = Path(tmp) / "checks"
        path.mkdir()
        files = {}
        for stage in STAGES:
            files[stage] = write(
                path / (stage + ".parquet"),
                collect(stage, cfg, identity, recipe, runs[stage]),
                CASES,
            )
        out = dict(recipe=recipe, recipe_sha256=identity, files=files, **measurements)
        atomic_json(path / "manifest.json", out)
        path.rename(dest)
    return out


def add_release(package, folder, teeth):
    proof = folder / "manifest.json"
    info = read(proof)
    original = read(teeth / "manifest.json")
    recipe = info["recipe"]
    if (
        recipe["original"] != original["recipe_sha256"]
        or recipe["locked"] != original["lock_sha256"]
        or recipe["conditions"] != league.challenges(original["recipe"]["plan"], "evaluation")
        or any(
            recipe["programs"][k] != v["program"]
            for k, v in original["decision"]["selected"].items()
        )
        or set(info["files"]) != set(STAGES)
    ):
        raise ValueError("Different source tournament")
    n = len(recipe["conditions"]) * len(recipe["programs"])
    for stage in STAGES:
        record = info["files"][stage]
        path = folder / (stage + ".parquet")
        table = pq.ParquetFile(path)
        mode = recipe["procedure"]["stages"][stage]
        values = table.read(
            columns=["split", "recipe_sha256", "dt_ps", "requested_pitches", "arm", "challenge"]
        )
        if (
            table.schema_arrow != CASES
            or record["rows"] != n
            or path.stat().st_size != record["bytes"]
            or set(values["split"].to_pylist()) != {stage}
            or set(values["recipe_sha256"].to_pylist()) != {info["recipe_sha256"]}
            or set(values["dt_ps"].to_pylist()) != {mode["dt"]}
            or set(values["requested_pitches"].to_pylist()) != {mode["pitches"]}
            or set(zip(values["arm"].to_pylist(), values["challenge"].to_pylist(), strict=True))
            != {(k, j) for k in recipe["programs"] for j in range(len(recipe["conditions"]))}
        ):
            raise ValueError("Unexpected resolution test")
        package.table("endurance", stage, path, rows=n, sha256=record["sha256"])
    package.add(proof, "provenance/endurance.json")
