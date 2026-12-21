"""Archive continuous S16–S32 drives and verify their work at each turn boundary."""

from __future__ import annotations

import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import dynamics, large, tournament
from nanollm.gears import long_drive as ld
from nanollm.synthesis import outcomes

from . import duty
from .fetch import atomic_json, digest

ROOT = Path("artifacts/atompile/long-drive")
REPORT = Path("reports/long-drive.json")
TABLE = "long_drive"
TEXT, REAL, COUNT, FLAG = pa.string(), pa.float64(), pa.int32(), pa.bool_()
SUMMARY = pa.struct(dict(**duty.METRICS, peak_step=COUNT))
POINT = pa.struct(dict(step=COUNT, **dict.fromkeys(ld.duty.COLUMNS, REAL)))
SCHEMA = pa.schema(
    dict(
        design=TEXT,
        mode=TEXT,
        setup=COUNT,
        driver_edit=COUNT,
        follower_edit=COUNT,
        start=COUNT,
        clock=COUNT,
        span_angstrom=REAL,
        axial_angstrom=REAL,
        sigma_multiplier=REAL,
        dt_ps=REAL,
        pitch_ps=COUNT,
        load_pn_nm=COUNT,
        support_nn=REAL,
        target_turns=COUNT,
        inertia_amu_a2=REAL,
        status=TEXT,
        reason=TEXT,
        passed=FLAG,
        credit=REAL,
        whole=SUMMARY,
        cycles=pa.list_(SUMMARY),
        samples=pa.list_(POINT),
        sha256=TEXT,
    )
)


def metadata(study, key, parts):
    mode, i, arm = key
    plan, c = study["plan"], study["setups"][i]
    a, b, d, z, j = study["programs"][arm]
    dt, _, _ = ld.grid(plan, mode)
    return dict(
        design=arm,
        mode=mode,
        setup=i,
        driver_edit=a,
        follower_edit=b,
        start=c["start"],
        clock=(j - c["start"]) % 32,
        span_angstrom=d + c["span"],
        axial_angstrom=z + c["axial"],
        sigma_multiplier=c["scale"],
        dt_ps=dt,
        pitch_ps=plan["pitch_ps"],
        load_pn_nm=c["load"],
        support_nn=plan["support_nn"],
        target_turns=plan["cycles"],
        inertia_amu_a2=parts[arm.split("_")[1]]["output_inertia"],
    )


def record(study, key, parts, entry):
    r = entry["result"]
    return dict(
        **metadata(study, key, parts),
        status=r["status"],
        reason=r.get("reason"),
        passed=r["passed"],
        credit=r["credit"],
        whole=r["whole"],
        cycles=r["cycles"],
        samples=[
            dict(step=i, **dict(zip(ld.duty.COLUMNS, point, strict=True)))
            for i, point in zip(r["indices"], r["samples"], strict=True)
        ],
        sha256=entry["digest"],
    )


def check_boundaries(row, plan):
    """Test all saved angles and turn boundaries against the imposed motion."""
    if row["whole"] is None:
        return
    cold = row["mode"] == "cold"
    pitch = row["pitch_ps"]
    rate = math.copysign(math.tau / (16 * pitch), row["load_pn_nm"])
    samples = row["samples"]
    t = np.asarray([p["time_ps"] for p in samples])
    a = np.asarray([p["drive_rad"] for p in samples])
    b = np.asarray([p["output_rad"] for p in samples])
    error = np.asarray([p["phase_teeth"] for p in samples])
    travel = t
    if cold:
        travel = np.where(
            t < pitch, 0.5 * (t - pitch / np.pi * np.sin(np.pi * t / pitch)), t - pitch / 2
        )
    phase = (b - math.pi) * 32 / math.tau - (row["clock"] + 0.5) + a * 16 / math.tau
    if (
        not np.allclose(a, rate * travel, atol=1e-10, rtol=0)
        or not np.allclose(error, phase, atol=1e-10, rtol=0)
        or not math.isclose(samples[0]["omega_rad_ps"], 0 if cold else -rate / 2, abs_tol=1e-12)
        or any(p["reaction_nn"] < 0 or p["min_r_over_sigma"] < 0 for p in samples)
    ):
        raise ValueError("Inconsistent drive, registration or contact")
    by_step = {p["step"]: p for p in samples}
    _, ends, _ = ld.grid(plan, row["mode"])
    inertia = row["inertia_amu_a2"] * dynamics.INERTIA_CONVERSION

    def check_segment(metrics, start, target):
        end = start + metrics["steps"]
        duty.check_work(
            metrics, by_step[start], by_step[end], inertia, target - start, row["support_nn"]
        )
        section = [p for p in samples if start <= p["step"] <= end]
        peak = max(section, key=lambda p: p["reaction_nn"])
        if (
            peak["step"] - start != metrics["peak_step"]
            or peak["reaction_nn"] != metrics["peak_reaction_nn"]
            or max(abs(p["phase_teeth"]) for p in section) > metrics["peak_phase_teeth"] + 1e-10
            or min(p["min_r_over_sigma"] for p in section) < metrics["min_r_over_sigma"] - 1e-10
            or metrics["positive_work_ev"] + 1e-8 < metrics["net_work_ev"]
        ):
            raise ValueError("Contradictory peak, clearance or supplied work")

    check_segment(row["whole"], 0, ends[-1])
    for i, metrics in enumerate(row["cycles"]):
        check_segment(metrics, ends[i - 1] if i else 0, ends[i])


def recover(row, study, key, parts):
    if any(row[k] != value for k, value in metadata(study, key, parts).items()):
        raise ValueError("Unexpected design or installation")
    fields = ("status", "passed", "credit", "cycles", "whole")
    result = {k: row[k] for k in fields}
    if row["reason"] is not None:
        if result["status"] != "unseated":
            raise ValueError("Unexpected seating failure")
        result["reason"] = row["reason"]
    points = row["samples"]
    result.update(
        indices=[p["step"] for p in points],
        samples=[[p[k] for k in ld.duty.COLUMNS] for p in points],
    )
    if tournament.fingerprint(result) != row["sha256"]:
        raise ValueError("Changed trajectory or metrics")
    ld.check(result, study["plan"], key[0])
    check_boundaries(row, study["plan"])
    return result


def mean(values):
    return math.fsum(values) / len(values) if len(values) else None


def describe(rows, turns):
    """Track missing or aborted turns separately, holding the pass denominator fixed."""
    eligible = [r for r in rows if r["passed"]]
    by_turn = []
    for i in range(turns):
        observed = [r["cycles"][i] for r in rows if len(r["cycles"]) > i]
        accepted = [x for x in observed if x["admissible"]]
        by_turn.append(
            dict(
                turn=i + 1,
                started=len(observed),
                completed=sum(x["status"] == "completed" for x in observed),
                passed=len(accepted),
                passed_so_far=sum(
                    len(r["cycles"]) > i and all(x["admissible"] for x in r["cycles"][: i + 1])
                    for r in rows
                ),
                delivery_on_all_turn_passes=mean(
                    [r["cycles"][i]["delivery_fraction"] for r in eligible]
                ),
                peak_nn_on_all_turn_passes=mean(
                    [r["cycles"][i]["peak_reaction_nn"] for r in eligible]
                ),
            )
        )
    return dict(
        attempts=len(rows),
        status=dict(Counter(r["status"] for r in rows)),
        passed=len(eligible),
        whole_only_gate=sum(bool(r["whole"] and r["whole"]["admissible"]) for r in rows),
        lost_after_first=by_turn[0]["passed"] - len(eligible),
        credit=mean([r["credit"] for r in rows]),
        delivery_on_passes=mean([r["whole"]["delivery_fraction"] for r in eligible]),
        peak_nn_on_passes=mean([r["whole"]["peak_reaction_nn"] for r in eligible]),
        by_turn=by_turn,
    )


def bootstrap(plan, cases):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    groups = []
    for load in plan["loads"]:
        indices = [i for i, c in enumerate(cases) if c["load"] == load]
        if not indices:
            raise ValueError("Missing signed load")
        groups.append(rng.choice(indices, (plan["draws"], len(indices))))
    return np.concatenate(groups, axis=1)


def common(a, b, draws=None):
    """Re-select the shared passes in each resample. Keep empty draws visible."""
    both = np.array([x["passed"] and y["passed"] for x, y in zip(a, b, strict=True)])
    values = np.asarray(
        [
            [x["whole"]["delivery_fraction"] if ok else 0 for x, ok in zip(rows, both, strict=True)]
            for rows in (a, b)
        ]
    )
    diff = values[0] - values[1]
    result = dict(
        shared=int(both.sum()),
        left=mean(values[0, both]),
        right=mean(values[1, both]),
        difference=mean(diff[both]),
    )
    if draws is not None:
        count = both[draws].sum(1)
        valid = count > 0
        estimates = diff[draws].sum(1)[valid] / count[valid]
        lo, hi = np.quantile(estimates, (0.05, 0.95)).tolist() if len(estimates) else (None, None)
        result.update(p05=lo, p95=hi, empty_draws=int((~valid).sum()))
    return result


def compare(left, right, draws):
    return dict(
        credit=outcomes.paired([x["credit"] for x in left], [x["credit"] for x in right], draws),
        pass_fraction=outcomes.paired(
            [x["passed"] for x in left], [x["passed"] for x in right], draws
        ),
        common_delivery=common(left, right, draws),
    )


def sensitivity(warm, other):
    same = [x["passed"] == y["passed"] for x, y in zip(warm, other, strict=True)]
    return dict(
        matched=len(warm),
        agreement=sum(same),
        warm_pass=sum(x["passed"] for x in warm),
        repeat_pass=sum(x["passed"] for x in other),
        warm_credit=mean([x["credit"] for x in warm]),
        repeat_credit=mean([x["credit"] for x in other]),
        common_delivery=common(warm, other),
    )


def summarize(study, sha, archive):
    plan = study["plan"]
    left, right, *controls = plan["arms"]
    turns = plan["cycles"]

    def select(mode, cases):
        return {k: [archive[mode, c["setup"], k] for c in cases] for k in plan["arms"]}

    cases = study["setups"]
    warm = select("warm", cases)
    paired = bootstrap(plan, cases)
    comparisons = {
        f"{left}_vs_{k}": compare(warm[left], warm[k], paired) for k in (right, *controls)
    }
    by_load = {}
    for load in plan["loads"]:
        pieces = select("warm", [c for c in cases if c["load"] == load])
        by_load[str(load)] = {k: describe(seq, turns) for k, seq in pieces.items()}
    repeats = [c for c in cases if c["repeated"]]
    base = select("warm", repeats)
    checks = {}
    for mode in ("half", "cold"):
        seq = select(mode, repeats)
        checks[mode] = {
            k: dict(sensitivity(base[k], rows), repeat=describe(rows, turns))
            for k, rows in seq.items()
        }
    return dict(
        version=plan["version"],
        recipe=sha,
        parent=plan["predecessor_sha256"],
        rows=len(archive),
        steps=sum((r["whole"] or {}).get("steps", 0) for r in archive.values()),
        samples=sum(len(r["indices"]) for r in archive.values()),
        measured=tournament.fingerprint(
            [tournament.fingerprint(archive[key]) for key in ld.tasks(study)]
        ),
        summary={k: describe(rows, turns) for k, rows in warm.items()},
        paired=comparisons,
        primary=comparisons[f"{left}_vs_{right}"]["credit"],
        by_load=by_load,
        checks=checks,
        bootstrap=dict(
            draws=plan["draws"],
            seed=plan["bootstrap_seed"],
            unit="installation",
            strata="signed load",
            percentiles=[5, 95],
        ),
    )


def check(folder, *, portable=False):
    """Check archived bytes, recompute all gates and rebuild the paired estimates."""
    info = large.read(folder / "manifest.json")
    study = large.read(folder / "recipe.json")
    table = folder / f"{TABLE}.parquet"
    sha = digest(folder / "recipe.json")
    expected = ld.recipe()
    if portable:
        # The two hashes remain pinned by the original recipe in the external report.
        # A table audit runs no dynamics, so the local kernel may target another OS.
        for name in ("_contact.so", "_trajectory.so"):
            expected["experiment"]["source"][name] = study["experiment"]["source"][name]
    file = pq.ParquetFile(table)
    if (
        expected != study
        or info["recipe"] != sha
        or info["writer"] != digest(Path(__file__))
        or info["table"] != dict(rows=file.metadata.num_rows, sha256=digest(table))
        or not file.schema_arrow.equals(SCHEMA)
    ):
        raise ValueError("Different study or long-drive table")
    parts = large.read(ld.PARENT)["parts"]
    archive = {}
    keys = iter(ld.tasks(study))
    for batch in file.iter_batches(batch_size=16):
        for row in batch.to_pylist():
            key = next(keys, None)
            if key is None:
                raise ValueError("Extra motion")
            archive[key] = recover(row, study, key, parts)
    if next(keys, None) is not None:
        raise ValueError("Missing motion")
    if summarize(study, sha, archive) != info["report"]:
        raise ValueError("Different long-drive summary")
    return info


def build(root=ld.ROOT, dest=ROOT):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    study, rows = ld.collect(root, 2, verify=True)
    source = root / "recipe.json"
    sha = digest(source)
    report = summarize(study, sha, {key: r["result"] for key, r in rows.items()})
    parts = large.read(ld.PARENT)["parts"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".drive-") as base:
        stage = Path(base) / "study"
        stage.mkdir()
        shutil.copyfile(source, stage / source.name)
        table = stage / f"{TABLE}.parquet"
        keys = list(ld.tasks(study))
        with pq.ParquetWriter(table, SCHEMA, compression="zstd") as writer:
            for i in range(0, len(keys), 16):
                data = [record(study, k, parts, rows[k]) for k in keys[i : i + 16]]
                writer.write_table(pa.Table.from_pylist(data, schema=SCHEMA))
        atomic_json(
            stage / "manifest.json",
            dict(
                recipe=sha,
                writer=digest(Path(__file__)),
                table=dict(rows=len(rows), sha256=digest(table)),
                report=report,
            ),
        )
        check(stage)
        stage.rename(dest)
    return report


def add_release(package, folder):
    info = check(folder)
    package.table(TABLE, "diagnostic", folder / f"{TABLE}.parquet", **info["table"])
    for name in ("recipe.json", "manifest.json"):
        package.add(folder / name, "provenance/long-drive/" + name)
