"""Link each fixed motor measurement to its rotor geometry and recorded motion."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa

from atompile import integrity
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import archive, league, package
from nanollm.rival import evaluation as ev
from nanollm.workshop import constant_motor as study
from nanollm.workshop import constant_results as analysis
from nanollm.workshop import fixed_gears, permanent_results

NAME = "fixed-torque"
DEST = Path("artifacts/experiments") / NAME
CARD = Path("cards") / (NAME + ".md")
RECEIPT = Path("reports") / (NAME + "-dataset.json")
AUDIT = Path("reports") / (NAME + "-audit.json")


def sources():
    return {
        **fixed_gears.inputs(),
        "fixed-torque.json": study.CONFIG,
        "effects.json": analysis.REPORT,
        "fixed-gears-dataset.json": fixed_gears.RECEIPT,
    }


def code():
    return {
        Path(m.__file__).name: digest(Path(m.__file__))
        for m in (study, analysis, fixed_gears, permanent_results, archive, package)
    }


KEYS = dict(id=pa.string(), design=pa.string())
BASE = dict(**KEYS, case=pa.string())
METRICS = tuple(
    k for k in study.audit.RESULTS if k not in ("peak_motor_torque_pn_nm", "rms_motor_torque_pn_nm")
)
PANELS = pa.schema(
    dict(
        **KEYS,
        build=archive.BUILD,
        installation=archive.STRESS,
        passed=pa.int8(),
        mean_credit=pa.float64(),
    )
)
MEASUREMENTS = pa.schema(
    dict(
        **BASE,
        driver_start=pa.int8(),
        clock=pa.int8(),
        cold=pa.bool_(),
        requested_steps=pa.int32(),
        steps=pa.int32(),
        pitches=pa.int16(),
        **dict.fromkeys(
            (
                "span_angstrom",
                "axial_angstrom",
                "pitch_ps",
                "load_pn_nm",
                "scale",
                "support_nn",
                "target_driver_rad_ps",
                "torque_pn_nm",
                "driver_inertia_ev_ps2",
                "follower_inertia_ev_ps2",
                "ideal_work_ev",
                "drag_ev_ps",
                "dt_ps",
            ),
            pa.float64(),
        ),
        **dict.fromkeys(METRICS, pa.float64()),
        admissible=pa.bool_(),
        credit=pa.float64(),
        failures=pa.list_(pa.string()),
        reason=pa.string(),
        status=pa.string(),
        motion_start=pa.int32(),
        samples=pa.int16(),
    )
)
MOTION = pa.schema(
    dict(**BASE, step=pa.int32(), **dict.fromkeys(study.torque.COLUMNS, pa.float64()))
)


def views(stage, i, record, builds, stress, offset):
    name = fixed_gears.key(stage, i)
    panels = []
    launches = []
    samples = []
    for label, b in zip(study.LABELS, builds, strict=True):
        trials = record["measurements"][label]
        info = dict(id=name, design=label)
        panels.append(
            dict(
                **info,
                build=asdict(b),
                installation=asdict(stress),
                passed=sum(t["result"]["admissible"] for t in trials),
                mean_credit=math.fsum(t["result"]["credit"] for t in trials) / 4,
            )
        )
        for case, t in zip(archive.CASES, trials, strict=True):
            result = t["result"]
            req = result["request"]
            key = dict(**info, case=case)
            row = {
                k: result[k]
                for k in (
                    "clock",
                    "span_angstrom",
                    "axial_angstrom",
                    "cold",
                    "requested_steps",
                    "steps",
                    "pitches",
                    "target_driver_rad_ps",
                    "torque_pn_nm",
                    "driver_inertia_ev_ps2",
                    "follower_inertia_ev_ps2",
                    "ideal_work_ev",
                    "drag_ev_ps",
                    "dt_ps",
                    "admissible",
                    "credit",
                    "failures",
                    "status",
                )
            }
            launches.append(
                dict(
                    **key,
                    **row,
                    driver_start=req["start"],
                    pitch_ps=req["pitch_ps"],
                    load_pn_nm=req["loads"][0],
                    scale=req["scale"],
                    support_nn=req["support_nn"],
                    **{k: result.get(k) for k in (*METRICS, "reason")},
                    motion_start=offset + len(samples),
                    samples=len(t["steps"]),
                )
            )
            for step, z in zip(t["steps"], t["motion"], strict=True):
                samples.append(
                    dict(**key, step=step, **dict(zip(study.torque.COLUMNS, z, strict=True)))
                )
    return panels, launches, samples


def tables(root, parent, pin):
    actual = analysis.measure(root, parent, pin)
    compare_lock(package.read(analysis.REPORT), actual)
    panels = []
    launches = []
    samples = []
    records = []
    for stage in study.PANELS:
        _, builds, cases, measured = analysis.read(root, stage)
        for i, (row, stress) in enumerate(zip(measured, cases, strict=True)):
            values = views(stage, i, row, builds, stress, len(samples))
            for buf, new in zip((panels, launches, samples), values, strict=True):
                buf.extend(new)
            records.append(archive.record(fixed_gears.key(stage, i), row))
    if (
        len(samples) != actual["samples"]
        or len(launches) != actual["launches"]
        or len(panels) * 4 != len(launches)
        or len(records) * 3 != len(panels)
    ):
        raise ValueError("Incorrect number of torque records")
    for key, rows, schema in (
        ("panels", panels, PANELS),
        ("measurements", launches, MEASUREMENTS),
        ("motion", samples, MOTION),
    ):
        if any(set(r) != set(schema.names) for r in rows):
            raise ValueError("Unexpected fields for " + key)
        yield key, pa.Table.from_pylist(rows, schema=schema)
    yield "evaluations", archive.rows_to_table("evaluations", records)


def prepare(folder, root, parent, pin):
    pkg = Package(folder, link_large=False)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, table in tables(root, parent, pin):
        package.store(pkg, name, "test", "test", table)
    pkg.finish(CARD, "AtomPile Fixed Torque", "panels", {k: turn_live.CAD[k] for k in joint.KEYS})
    return dict(
        **integrity.verify(folder, sha256=digest(folder / "manifest.json")),
        counts=dict(pkg.totals),
        parent=pin,
        scripts=code(),
        package=digest(Path(__file__)),
        card=digest(CARD),
        sources={k: digest(p) for k, p in sources().items()},
    )


def audit(folder, sha, parent, pin):
    integrity.verify(folder, sha256=sha)
    db = Snapshot(folder, sha256=sha)
    if any(digest(folder / "provenance" / k) != digest(p) for k, p in sources().items()):
        raise ValueError("Different settings, source or endpoints")

    def stored(k):
        return pa.Table.from_batches(list(db.batches(k, "test")))

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        ids = (
            (stage, i)
            for stage in study.PANELS
            for i in range(study.settings()["panels"][stage][0])
        )
        for (stage, i), row in zip(ids, stored("evaluations").to_pylist(), strict=True):
            record = archive.restore(row, fixed_gears.key(stage, i))
            league.store(ev.record_path(root / stage, i), record)
        verified = {}
        for k, expected in tables(root, parent, pin):
            if not package.equivalent(k, expected, stored(k)):
                raise ValueError("Different " + k + " values")
            verified[k] = dict(test=len(expected))
    if verified != db.counts:
        raise ValueError("Unexpected split or configuration")
    return dict(
        dataset=sha,
        parent=pin,
        counts=verified,
        package=digest(Path(__file__)),
        effects=digest(analysis.REPORT),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["build", "audit"])
    p.add_argument("--folder", type=Path, default=DEST)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--fixed", type=Path, default=fixed_gears.FOLDER)
    p.add_argument("--fixed-sha256", required=True)
    p.add_argument("--sha256")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.action == "build":
        if a.sha256 or a.verify or a.folder.exists() or a.folder.is_symlink() or RECEIPT.exists():
            p.error("Build into a new dataset directory and receipt")
        a.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            staging = Path(tmp) / NAME
            record = prepare(staging, a.root, a.fixed, a.fixed_sha256)
            staging.rename(a.folder)
        atomic_json(RECEIPT, record)
        print(record["sha256"])
    else:
        if not a.sha256:
            p.error("Supply the digest of the torque archive")
        record = audit(a.folder, a.sha256, a.fixed, a.fixed_sha256)
        league.ensure(AUDIT, record, verify=a.verify)
        print(record["counts"])


if __name__ == "__main__":
    main()
