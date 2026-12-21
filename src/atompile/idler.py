"""Complete coupled-transmission league, validation and independent matched tests."""

from __future__ import annotations

import math
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm import replay
from nanollm.transmission import dynamics as dyn
from nanollm.transmission import play

from . import idler_replay
from .fetch import atomic_json, digest

TABLE = "idler_motion"
ROOT = Path("artifacts/atompile/idler")
SPLITS = ("train", "validation", "test")
SCALARS = (
    "elapsed_ps",
    "dt_ps",
    "peak_phase_teeth",
    "min_r_over_sigma",
    "peak_reaction_nn",
    "motor_peak_pn_nm",
    "positive_work_ev",
    "net_work_ev",
    "load_work_ev",
    "delta_energy_ev",
    "energy_error_ev",
    "energy_error_fraction",
    "delivery_fraction",
)
SCHEMA = pa.schema(
    dict(
        split=pa.string(),
        stage=pa.string(),
        label=pa.string(),
        arm=pa.string(),
        seed=pa.int64(),
        epoch=pa.int16(),
        candidate=pa.int16(),
        case=pa.int16(),
        duel=pa.int16(),
        side=pa.string(),
        opponent_epoch=pa.int16(),
        payoff=pa.float64(),
        program=pa.list_(pa.int16()),
        requested_pitches=pa.int16(),
        requested_dt_ps=pa.float64(),
        start=pa.int16(),
        cold=pa.bool_(),
        scale=pa.float64(),
        pitch_ps=pa.float64(),
        load_pn_nm=pa.float64(),
        support_nn=pa.float64(),
        span_angstrom=pa.list_(pa.float64()),
        axial_angstrom=pa.list_(pa.float64()),
        status=pa.string(),
        reason=pa.string(),
        steps=pa.int32(),
        accurate=pa.bool_(),
        admissible=pa.bool_(),
        credit=pa.float64(),
        utility=pa.float64(),
        ratio_fractions=pa.list_(pa.float64()),
        phase_peaks=pa.list_(pa.float64()),
        reaction_peaks_nn=pa.list_(pa.float64()),
        seated_phases=pa.list_(pa.float64()),
        **dict.fromkeys(SCALARS, pa.float64()),
    )
)


def counts(cfg):
    search, choose, test = (cfg[k] for k in ("search", "selection", "test"))
    n = len(cfg["arms"]) * len(search["seeds"])
    return dict(
        train=n * search["rounds"] * search["duels"] * 2 * 3,
        validation=n
        * (
            choose["shortlist"] * len(play.panel(choose, "qualify"))
            + choose["finalists"] * len(play.panel(choose, "cycle"))
        ),
        test=(n + 4) * len(play.panel(test, "test"))
        + (len(cfg["arms"]) + 4) * 2 * len(play.panel(test, "refine")),
    )


def summarize(rows):
    n = len(rows)
    passing = [r for r in rows if r["admissible"]]
    # Keep floating-point summaries identical when readers use Python 3.11.
    work = math.fsum(r["load_work_ev"] for r in passing)
    cost = math.fsum(r["positive_work_ev"] + max(0.0, -r["delta_energy_ev"]) for r in passing)
    return dict(
        attempts=n,
        passed=len(passing),
        accurate=sum(r["accurate"] for r in rows),
        rate=len(passing) / n,
        credit=math.fsum(r["credit"] for r in rows) / n,
        aggregate_delivery=work / cost if cost else None,
        status=dict(Counter(r["status"] for r in rows)),
        steps=sum(r["steps"] for r in rows),
    )


def bootstrap(delta, p, cases):
    """Paired seed and case resampling. Share the case draw across seeds."""
    if delta.ndim != 2 or delta.shape[1] != len(cases) or not np.isfinite(delta).all():
        raise ValueError("Need a complete matrix of paired observations")
    n = p["resamples"]
    rng = np.random.default_rng(p["seed"] + 1024)
    seed = rng.integers(delta.shape[0], size=(n, delta.shape[0], 1))
    groups = [np.flatnonzero([d.load == load for d in cases]) for load in p["load"]]
    if sum(map(len, groups)) != len(cases) or min(map(len, groups)) < 1:
        raise ValueError("Missing load block")
    case = np.hstack([rng.choice(ix, size=(n, len(ix))) for ix in groups])
    draws = delta[seed, case[:, None, :]].mean(axis=(1, 2))
    lo, hi = map(float, np.quantile(draws, p["interval"]))
    return dict(
        estimate=float(delta.mean()),
        low=lo,
        high=hi,
        by_seed=delta.mean(axis=1).tolist(),
        wins=int((delta > 0).sum()),
        ties=int((delta == 0).sum()),
        losses=int((delta < 0).sum()),
    )


def score(cfg, results):
    p = cfg["test"]
    cases = play.panel(p, "test")
    grouped = {
        arm: [results["test"][f"{arm}-{s}"] for s in cfg["search"]["seeds"]] for arm in cfg["arms"]
    }
    pairs = [
        ("model_play", "uniform_play"),
        ("model_play", "model"),
        ("uniform_play", "uniform"),
        ("model", "uniform"),
    ]
    comparisons = {}
    for left, right in pairs:
        values = {}
        for metric in ("credit", "admissible"):

            def matrix(label, metric=metric):
                return np.asarray([[r[metric] for r in batch] for batch in grouped[label]], float)

            values[metric] = bootstrap(matrix(left) - matrix(right), p, cases)
        comparisons[left + "_vs_" + right] = values
    return dict(
        arms={k: summarize([r for batch in rows for r in batch]) for k, rows in grouped.items()},
        comparisons=comparisons,
        stages={
            k: {label: summarize(rows) for label, rows in batches.items()}
            for k, batches in results.items()
        },
    )


def course_rows(batch, split, stage, label, arm=None, seed=None, round_info=None):
    spec = batch["definition"]
    for i, (program, outcomes) in enumerate(zip(spec["programs"], batch["rows"], strict=True)):
        _, _, _, x, z, _, y, w, _ = program
        for k, (case, r) in enumerate(zip(spec["cases"], outcomes, strict=True)):
            extra = {}
            if round_info:
                j = i // 2
                extra = dict(
                    epoch=round_info["epoch"],
                    duel=j,
                    side="opponent" if i % 2 else "current",
                    opponent_epoch=round_info["opponents"][j],
                    payoff=(1 - 2 * (i % 2)) * round_info["payoffs"][j],
                )
            span = [
                base + dyn.SPACING[index] + case[f"dx{j}"]
                for j, (base, index) in enumerate(zip(dyn.CENTERS, [x, y], strict=True), 1)
            ]
            axial = [dyn.AXIAL[z] + case["dz1"], dyn.AXIAL[w] + case["dz2"]]
            yield dict(
                split=split,
                stage=stage,
                label=label,
                arm=arm,
                seed=seed,
                candidate=i,
                case=k,
                program=program,
                requested_pitches=spec["pitches"],
                requested_dt_ps=spec["dt"],
                start=case["start"],
                cold=case["cold"],
                scale=case["scale"],
                pitch_ps=case["pitch"],
                load_pn_nm=case["load"],
                support_nn=case["support"],
                span_angstrom=span,
                axial_angstrom=axial,
                utility=play.utility(r),
                **extra,
                **r,
            )


def rows(root, split, cfg, receipt):
    by_label = {f"{a}-{s}": (a, s) for a in cfg["arms"] for s in cfg["search"]["seeds"]}
    if split == "test":
        for stage in ("test", "refine", "endurance"):
            names = receipt["programs"] if stage == "test" else receipt["subset"]
            for key in names:
                batch = play.load(root / "test" / stage / (key + ".json"))
                yield from course_rows(batch, split, stage, key, *by_label.get(key, (None, None)))
        return
    for label, (arm, seed) in by_label.items():
        directory = root / arm / str(seed)
        if split == "train":
            for record in play.load(directory / "selection.json")["rounds"]:
                batch = play.load(directory / f"round-{record['epoch']:02}.json")
                yield from course_rows(batch, split, "game", label, arm, seed, record)
        else:
            for key in ("qualify", "cycle"):
                yield from course_rows(
                    play.load(directory / (key + ".json")), split, key, label, arm, seed
                )


def check(table, split, cfg, receipt, report):
    if table.schema != SCHEMA or len(table) != counts(cfg)[split]:
        raise ValueError("Unexpected idler layout or row count")
    entries = table.to_pylist()
    channels = set()
    matches = Counter()
    heldout = {}
    panels = {
        stage: play.panel(cfg[key], stage)
        for key, stages in (
            ("selection", ("qualify", "cycle")),
            ("test", ("test", "refine", "endurance")),
        )
        for stage in stages
    }
    disturbances = {}
    for r in entries:
        stage = r["stage"]
        key = (stage, r["label"], r["epoch"], r["candidate"], r["case"])
        if key in channels or r["split"] != split or len(r["program"]) != 9:
            raise ValueError("Repeated or mislabeled observation")
        channels.add(key)
        if not (
            r["start"] % 2 == int(split == "test")
            and r["admissible"] <= r["accurate"]
            and r["support_nn"] == 8.0
        ):
            raise ValueError("Mismatched setup")
        duty = dyn.Duty(
            load=r["load_pn_nm"],
            pitch=r["pitch_ps"],
            start=r["start"],
            cold=r["cold"],
            scale=r["scale"],
        )
        cmd = r["program"]
        if any(not 0 <= i < count for i, count in zip(cmd[3:], (9, 7, 16) * 2, strict=True)):
            raise ValueError("Invalid mount")
        if split == "train":
            center_key = r["seed"], r["epoch"], r["case"]
            offsets = [
                round(s - d - dyn.SPACING[k], 6)
                for s, d, k in zip(r["span_angstrom"], dyn.CENTERS, cmd[3::3], strict=True)
            ]
            offsets += [
                round(s - dyn.AXIAL[k], 6)
                for s, k in zip(r["axial_angstrom"], cmd[4::3], strict=True)
            ]
            duty_key = (duty, *offsets)
            if disturbances.setdefault(center_key, duty_key) != duty_key:
                raise ValueError("Opponents did not receive matched disturbances")
            protocol = cfg["search"]
        else:
            case = panels[stage][r["case"]]
            spans = [
                dyn.CENTERS[0] + dyn.SPACING[cmd[3]] + case.dx1,
                dyn.CENTERS[1] + dyn.SPACING[cmd[6]] + case.dx2,
            ]
            heights = [dyn.AXIAL[cmd[4]] + case.dz1, dyn.AXIAL[cmd[7]] + case.dz2]
            if (
                case.start != duty.start
                or case.cold != duty.cold
                or case.load != duty.load
                or case.pitch != duty.pitch
                or case.scale != duty.scale
                or r["span_angstrom"] != spans
                or r["axial_angstrom"] != heights
            ):
                raise ValueError("Mismatched test conditions")
            protocol = (
                cfg[split]["cycle" if stage == "test" else stage]
                if split == "test"
                else cfg["selection"][stage]
            )
        if (protocol["dt"], protocol["pitches"]) != (r["requested_dt_ps"], r["requested_pitches"]):
            raise ValueError("Wrong integration protocol")
        play.check_result(r, duty, protocol)
        if not math.isclose(r["utility"], play.utility(r)):
            raise ValueError("Invalid idler utility")
        if split == "train":
            if (
                stage != "game"
                or r["duel"] != r["candidate"] // 2
                or r["side"] != ("current" if r["candidate"] % 2 == 0 else "opponent")
                or not 0 <= r["opponent_epoch"] <= r["epoch"]
                or not -1 <= r["payoff"] <= 1
            ):
                raise ValueError("Invalid opponent or reward")
            mkey = (r["label"], r["epoch"], r["duel"], r["case"])
            matches[mkey] += r["payoff"]
        elif split == "test":
            if r["program"] != receipt["programs"][r["label"]]:
                raise ValueError("Tested a different transmission")
            batch = heldout.setdefault(stage, {}).setdefault(r["label"], [])
            if r["case"] != len(batch):
                raise ValueError("Expected matched order of test conditions")
            batch.append(r)
        elif stage not in ("qualify", "cycle"):
            raise ValueError("Wrong validation partition")
    if any(value != 0.0 for value in matches.values()) or len(matches) * 2 not in (0, len(table)):
        raise ValueError("Unpaired game")
    if heldout and score(cfg, heldout) != report["results"]:
        raise ValueError("Different held-out measurements")


def build(root, dest=ROOT, recordings=play.RECORDINGS, briefs=play.BRIEFS):
    if dest.exists():
        raise FileExistsError(dest)
    recipe = play.load(root / "recipe.json")
    cfg = recipe["plan"]
    if cfg != play.plan():
        raise ValueError("Expected the frozen study")
    receipt = play.lock(cfg, root, play.space.Domain(), False, recordings, briefs)
    results = play.evaluate(root, cfg, receipt, None)
    report = dict(
        version=cfg["version"],
        objective=cfg["objective"],
        locked=digest(root / "locked.json"),
        selection=receipt,
        predictions=play.load(root / "predictions.json"),
        counts=counts(cfg),
        results=score(cfg, results),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "idler"
        folder.mkdir()
        atomic_json(folder / "recipe.json", recipe)
        atomic_json(folder / "report.json", report)
        for record in cfg["recordings"]:
            atomic_json(folder / (record + ".json"), play.load(recordings / (record + ".json")))
        for split in SPLITS:
            table = pa.Table.from_pylist(list(rows(root, split, cfg, receipt)), schema=SCHEMA)
            file = folder / (split + ".parquet")
            pq.write_table(table, file, compression="zstd")
            check(pq.ParquetFile(file).read(), split, cfg, receipt, report)
        atomic_json(folder / "manifest.json", {p.name: digest(p) for p in sorted(folder.iterdir())})
        folder.rename(dest)
    return report


def audit(folder, cad_sha):
    files = play.load(folder / "manifest.json")
    cfg = play.plan()
    json_names = ["recipe.json", "report.json"] + [k + ".json" for k in cfg["recordings"]]
    if set(files) != set(json_names + [k + ".parquet" for k in SPLITS]):
        raise ValueError("Incomplete idler study")
    recipe = play.load(folder / "recipe.json")
    report = play.load(folder / "report.json")
    receipt = report["selection"]
    if (
        recipe["plan"] != cfg
        or recipe["sources"] != play.provenance()
        or recipe["reference"] != cad_sha
        or report["version"] != cfg["version"]
        or receipt["recipe"] != files["recipe.json"]
        or report["counts"] != counts(cfg)
    ):
        raise ValueError("Changed program, CAD or protocol")
    if any(digest(folder / k) != v for k, v in files.items()):
        raise ValueError("Changed idler study file")
    policies = []
    for name in cfg["recordings"]:
        doc = play.load(folder / (name + ".json"))
        policy = replay.Recorded.open(
            folder / (name + ".json"), "assembly", doc["observations"]["request"]
        )
        if (
            files[name + ".json"] != report["predictions"]["recordings"][name]
            or [policy.data["weights_sha256"], policy.data["adapter_sha256"]]
            != report["predictions"]["weights"]
        ):
            raise ValueError("Wrong transmission model")
        policies.append(policy)
    tables = {}
    for split in SPLITS:
        table = pq.ParquetFile(folder / (split + ".parquet")).read()
        check(table, split, cfg, receipt, report)
        tables[split] = table
    idler_replay.verify(
        cfg, report, policies, tables["train"].to_pylist(), tables["validation"].to_pylist()
    )
    return files, json_names, report


def add_release(package, folder):
    files, json_names, report = audit(
        folder, package.files["data/cad/reference/reference.parquet"]["sha256"]
    )
    package.add(folder / "manifest.json", "provenance/idler/manifest.json")
    for name in json_names:
        package.add(folder / name, "provenance/idler/" + name, sha256=files[name])
    for split in SPLITS:
        name = split + ".parquet"
        path = folder / name
        package.table(TABLE, split, path, rows=report["counts"][split], sha256=files[name])
