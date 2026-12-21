"""Measure prospective gear comparisons, keeping all starts, failures and energy terms."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import confirmation as study
from nanollm.gears import mount_game as game
from nanollm.gears import mount_report
from nanollm.synthesis.outcomes import work

from .fetch import atomic_json, digest
from .mounts import SKIP
from .tooth import CASES, FLOATS, episode, read, write

SCHEMA = pa.schema(
    [
        pa.field("design", pa.string()),
        pa.field("stratum", pa.int32()),
        pa.field("credit", pa.float64()),
        *(f for f in CASES if f.name not in SKIP),
    ],
    metadata={b"atompile": b"prospective-mount-v1"},
)


def matched(a, b, draws, levels):
    """Compare two machines under the identical ordered stress conditions."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (
        a.ndim != 1
        or a.shape != b.shape
        or draws.ndim != 2
        or draws.shape[1] != len(a)
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Unmatched stress exposures")
    d = a - b
    lower, upper = np.quantile(d[draws].mean(axis=1), levels)
    return dict(
        n=len(d),
        difference=float(d.mean()),
        low=float(lower),
        high=float(upper),
        wins=int((d > 0).sum()),
        ties=int((d == 0).sum()),
        losses=int((d < 0).sum()),
    )


def compare(records, cases, plan):
    """Analyze the stresses only. Nominal metrics appear separately."""
    scenario = cases[1:]
    groups = np.array([r["stratum"] for r in scenario])
    cold = np.array([r["trial"]["cold"] for r in scenario])
    n = len(scenario)
    selection = plan["uncertainty"]
    draws = mount_report.indices(groups, selection).reshape(selection["draws"], n)
    split = {}
    measures = {}
    for name, rows in records.items():
        if len(rows) != n + 1 or cases[0]["stratum"] != -1:
            raise ValueError("Incomplete confirmation")
        stress = rows[1:]
        accepted = np.asarray([r["admissible"] for r in stress], bool)
        credit = np.array([game.credit(r) for r in stress])
        measures[name] = dict(
            passed=accepted,
            credit=credit,
            finished=np.array([r["status"] == "completed" for r in stress]),
        )
        breakdown = []
        for label in range(max(groups) + 1):
            keep = groups == label
            breakdown.append(
                dict(
                    group=label,
                    passes=int(accepted[keep].sum()),
                    n=int(keep.sum()),
                    credit=float(credit[keep].mean()),
                )
            )
        split[name] = dict(
            nominal=rows[0],
            stress=work(stress),
            passes=int(accepted.sum()),
            pass_fraction=float(accepted.mean()),
            credit=float(credit.mean()),
            weakest_group_credit=min(r["credit"] for r in breakdown),
            groups=breakdown,
            cold_passes=int(accepted[cold].sum()),
            cold_starts=int(cold.sum()),
            warm_passes=int(accepted[~cold].sum()),
            warm_starts=int((~cold).sum()),
        )
    differences = {}
    for a, b in plan["contrasts"]:
        if a not in measures or b not in measures:
            continue
        out = {
            m: matched(measures[a][m], measures[b][m], draws, selection["interval"])
            for m in measures[a]
        }
        common = measures[a]["passed"] & measures[b]["passed"]
        out["both_passed"] = int(common.sum())
        if common.any():
            for name, cat in ((a, "left"), (b, "right")):
                matched_rows = [r for r, k in zip(records[name][1:], common, strict=True) if k]
                out[cat + "_common_work"] = work(matched_rows)
        differences[a + "_vs_" + b] = out
    return dict(stresses=n, designs=split, contrasts=differences)


def stability(results, description):
    gets = description["suites"]
    out = {}
    for stage in ("refine", "long"):
        out[stage] = {}
        for name, values in results[stage].items():
            before = [results["confirm"][name][r["index"]] for r in gets[stage][1:]]
            state = np.array([r["admissible"] for r in before])
            revised = np.array([r["admissible"] for r in values[1:]])
            out[stage][name] = dict(
                n=len(state),
                first=int(state.sum()),
                revised=int(revised.sum()),
                lost=int((state & ~revised).sum()),
                gained=int((~state & revised).sum()),
                changed=[
                    r["index"]
                    for r, mask in zip(gets[stage][1:], state != revised, strict=True)
                    if mask
                ],
            )
    return out


def emit(description, scores, key, stage):
    cases = description["suites"][stage]
    for name, values in scores.items():
        program = description["choices"][name]
        rows = episode(
            description["cfg"], key, name, stage, program, [r["trial"] for r in cases], values, 0
        )
        for case, r in zip(cases, rows, strict=True):
            r["challenge"] = case["index"]
            yield dict(
                design=name,
                stratum=case["stratum"],
                credit=game.credit(r),
                **{k: v for k, v in r.items() if k not in SKIP},
            )


def read_cases(file, meta, stage, desc, signature):
    if meta["sha256"] != digest(file) or meta["bytes"] != file.stat().st_size:
        raise ValueError("Changed confirmation table")
    table = pq.ParquetFile(file)
    cases = desc["suites"][stage]
    plan = desc["plan"]
    names = list(desc["choices"]) if stage == "confirm" else plan["subset"]
    if (
        not table.schema_arrow.equals(SCHEMA)
        or table.metadata.num_rows != meta["rows"]
        or meta["rows"] != len(names) * len(cases)
    ):
        raise ValueError("Missing trials")
    duty = desc["cfg"]["duty"]
    mode = plan["protocol"][stage]
    scores = {}
    rows = table.read().to_pylist()
    it = iter(rows)
    for name in names:
        scores[name] = []
        program = desc["choices"][name]
        for case in cases:
            r = next(it)
            trial = case["trial"]
            values = {
                k: r[k] for k in ("steps", "utility", "status", "admissible", "accurate", *FLOATS)
            }
            if r["reason"] is not None:
                values["reason"] = r["reason"]
            if r["status"] != "unseated":
                duration = r["pitch_ps"] * (mode["pitches"] + 0.5 * r["cold_start"])
                values.update(
                    clock=(program[4] - r["start_tooth"]) % 16,
                    span_angstrom=r["span_angstrom"] + r["spacing_error_angstrom"],
                    axial_angstrom=r["axial_angstrom"] + r["axial_error_angstrom"],
                    pitch_ps=r["pitch_ps"],
                    cold_start=r["cold_start"],
                    load_pn_nm=r["load_pn_nm"],
                    requested_pitches=r["requested_pitches"],
                    dt_ps=float(duration / np.ceil(duration / mode["dt"])),
                    sigma_multiplier=r["sigma_multiplier"],
                )
            mount_report.verify_trial(values, program, trial, mode, duty)
            scores[name].append(values)
    if list(emit(desc, scores, signature, stage)) != rows:
        raise ValueError("Changed confirmation program or trial")
    return scores


def summarize(desc, data, key):
    stages = {
        stage: compare(data[stage], desc["suites"][stage], desc["plan"]) for stage in study.STAGES
    }
    return dict(
        recipe_sha256=key,
        prior_game_lock=desc["prior_game_lock"],
        programs=desc["choices"],
        plan=desc["plan"],
        regimes=desc["suites"]["regimes"],
        steps=sum(
            r["steps"] for results in data.values() for rows in results.values() for r in rows
        ),
        stability=stability(data, desc),
        **stages,
    )


def build(base, game_root, folder, config, dest):
    if dest.exists():
        raise FileExistsError(dest)
    desc, values = study.run(base, game_root, config, folder)
    signature = digest(folder / "recipe.json")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "trial"
        out.mkdir()
        tables = {}
        recovered = {}
        for stage in study.STAGES:
            path = out / (stage + ".parquet")
            info = write(path, emit(desc, values[stage], signature, stage), SCHEMA)
            tables[stage] = info
            recovered[stage] = read_cases(path, info, stage, desc, signature)
        result = summarize(desc, recovered, signature)
        atomic_json(out / "manifest.json", dict(files=tables, experiment=desc, report=result))
        out.rename(dest)
    return result


def add_release(package, folder, game_folder):
    path = folder / "manifest.json"
    report = read(path)
    earlier = read(game_folder / "manifest.json")
    spec = report["experiment"]
    signature = report["report"]["recipe_sha256"]
    if (
        spec["prior_game_lock"] != earlier["lock_sha256"]
        or spec["prior_game"] != earlier["recipe_sha256"]
        or spec["producer"] != digest(Path(study.__file__))
        or spec["choices"] != study.programs(earlier["decision"]["choices"])
        or spec["suites"] != study.suite(spec["plan"])
        or spec["cfg"]["duty"] != earlier["duty"]
        or set(report["files"]) != set(study.STAGES)
        or any(spec["cfg"][k] != spec["plan"]["protocol"][k] for k in study.STAGES)
    ):
        raise ValueError("Different gear nomination or confirmation panel")
    recovered = {}
    for stage in study.STAGES:
        file = folder / (stage + ".parquet")
        info = report["files"][stage]
        recovered[stage] = read_cases(file, info, stage, spec, signature)
        package.table("gear_confirmation", stage, file, rows=info["rows"], sha256=info["sha256"])
    repeated = summarize(spec, recovered, signature)
    mount_report.compare_lock(report["report"], repeated)
    package.add(path, "provenance/gear_confirmation.json")
