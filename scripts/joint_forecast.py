"""Turn checked energy and force samples into proposed mountings. No measured work is used."""

from __future__ import annotations

import argparse
import io
from dataclasses import asdict
from pathlib import Path

import fast_tables
import joint_records as rec
import joint_scans as scans
import joint_stock
import numpy as np
import pyarrow.parquet as pq

from atompile.fetch import digest
from nanollm.gears import fast_command, fast_picker, joint, motion_language, turn_live
from nanollm.gears import joint_motion as jm
from nanollm.gears.tournament import fingerprint

FORECAST = Path("reports/joint-forecasts.json")
MOUNTS = Path("reports/joint-mounts.json")


def identity():
    mods = [joint, jm, scans, fast_tables, fast_tables.ft, fast_tables.fe]
    files = [Path(m.__file__) for m in mods] + [Path(__file__), fast_tables.ft.CODE]
    return dict(
        protocol=joint.PIN,
        menu=joint.MENU_PIN,
        scans=digest(scans.REPORT),
        stock=fast_command.PIN,
        repeated_stock=digest(joint_stock.OUT),
        physics=digest(turn_live.RECIPES),
        code={f.name: digest(f) for f in files},
    )


def forecast(root):
    info = scans.verified(root)
    audit = joint_stock.verify_report()
    if info["plan"] != audit["run"]:
        raise ValueError("Another build produced the stock audit")
    data = np.empty(jm.SHAPE, np.float64)
    cfg = rec.load(turn_live.RECIPES)["cases"]
    total = 0
    rows = []
    for m, cuts in enumerate(joint.catalog()):
        params = fast_tables.ft.Pair.read(joint.pair(cuts))
        for col, k in enumerate(joint.surface.CLOCKS):
            z = scans.field(root, info, m, k)
            if m == 0:
                # Keep the intact baseline exactly as published. Check the independent
                # same-build repeat too, without mixing contact values across the two.
                repeated, count, clamped = fast_tables.estimate(z, joint.PAIR, params, cfg)
                observed = audit["grids"][col]
                if (
                    clamped
                    or count != observed["repeat_steps"]
                    or jm.ta.array_key(repeated) != observed["repeat"]
                ):
                    raise ValueError("Different repeat forecast")
                z = joint_stock.original(z, k, audit)
            values, ticks, clipped = fast_tables.estimate(z, joint.PAIR, params, cfg)
            del z
            if clipped:
                raise ValueError("An offset fell outside the S8-H16 scan")
            data[m, :, :, col] = values
            rows.append(
                dict(
                    program=m,
                    clock=k,
                    params=asdict(params),
                    ticks=ticks,
                    readings=jm.ta.array_key(values),
                    count=int(values[..., 0].size),
                )
            )
            total += ticks
        if not m:
            stored = fast_command.grid().data[jm.PAIR_INDEX]
            if not np.array_equal(stored, data[0]):
                delta = abs(stored - data[0])
                raise ValueError(
                    f"Stock changed across {np.any(delta > 0, axis=-1).sum()} estimates"
                )
        print(m, cuts, total, flush=True)
    return jm.Bank(data), dict(
        **identity(),
        steps=total,
        rows=rows,
        count=joint.N * jm.ROWS,
        observations=jm.ta.array_key(data),
    )


def check_receipt(path, report):
    proof = rec.load(report)
    if {k: proof[k] for k in identity()} != identity() or proof["bytes"] != path.stat().st_size:
        raise ValueError("Different forecast protocol")
    bank = jm.Bank.open(path, sha256=proof["sha256"])
    if proof["observations"] != jm.ta.array_key(bank.data):
        raise ValueError("Unexpected forecast readings")
    return bank


def store(root, path, report, verify):
    if not verify and (path.exists() or report.exists()):
        raise FileExistsError("Choose new outputs or use --verify")
    bank, proof = forecast(root)
    if not verify:
        buf = io.BytesIO()
        pq.write_table(
            bank.table(),
            buf,
            compression="zstd",
            compression_level=8,
            use_dictionary=["program", "driver_cut", "follower_cut", "mesh", "setting", "status"],
            row_group_size=jm.ROWS,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(buf.getvalue())
    proof.update(bytes=path.stat().st_size, sha256=digest(path))
    rec.ensure(report, proof, not verify)
    if not np.array_equal(check_receipt(path, report).data, bank.data):
        raise ValueError("Changed forecast file")
    print(proof["count"], proof["steps"], proof["bytes"], proof["sha256"])


def proposals(records, picks, physical):
    rows = []
    for r, moves, controls in zip(records, picks, physical, strict=True):
        rows.append(
            dict(
                id=r["id"],
                position=r["position"],
                codes=[jm.ta.CODES[c] for c in moves],
                best=[[int(m), jm.ta.CODES[c]] for m, c in controls],
            )
        )
    return rows


def inputs(report):
    cfg = joint.settings()
    policy = cfg["menu"]["selector"]
    return dict(
        protocol=joint.PIN,
        menu=joint.MENU_PIN,
        forecasts=digest(report),
        prompts=jm.turn_exam.QUESTIONS,
        states=jm.turn_head.PIN,
        selector=policy,
        weights=digest(motion_language.path(policy)),
        code={
            Path(m.__file__).name: digest(Path(m.__file__))
            for m in (
                jm,
                fast_picker,
                motion_language,
                fast_picker.static,
                fast_picker.static.base,
                jm.coordinate_inputs,
            )
        },
        controls=cfg["physical_controls"],
    )


def validate(book, records):
    seen = set()
    pool = [(0,), *joint.LIBRARIES.values()]
    for r, row in zip(records, book, strict=True):
        if (
            row["id"] != r["id"]
            or row["position"] != r["position"]
            or row["id"] in seen
            or set(row) != {"id", "position", "codes", "best"}
            or len(row["codes"]) != joint.N
            or any(s not in jm.ta.CODES for s in row["codes"])
            or len(row["best"]) != len(pool)
            or any(
                type(m) is not int or m not in choices or c not in jm.ta.CODES
                for (m, c), choices in zip(row["best"], pool, strict=True)
            )
        ):
            raise ValueError("Invalid mounting or query alignment")
        seen.add(row["id"])


def read(path=MOUNTS, report=FORECAST):
    records, _ = jm.questions()
    doc = rec.load(path)
    book = doc["rows"]
    if (
        doc["source"] != inputs(report)
        or doc["choices"] != fingerprint(book)
        or doc["requests"] != len(records)
        or doc["proposals"] != len(records) * joint.N
    ):
        raise ValueError("Different first stage")
    validate(book, records)
    return records, book


def select(bank, report, path, verify):
    records, hidden = jm.questions()
    picks, physical, gaps = jm.propose(bank, [r["prompt"] for r in records], hidden)
    book = proposals(records, picks, physical)
    validate(book, records)
    # Numerical probabilities are diagnostic. A second host must reproduce every decision.
    proof = dict(
        source=inputs(report),
        choices=fingerprint(book),
        requests=len(records),
        proposals=picks.size,
        rows=book,
    )
    if not verify:
        if path.exists():
            raise FileExistsError("Use --verify for existing proposals")
        rec.ensure(path, proof, True)
    expected = read(path, report)[1]
    if expected != book:
        diff = [r["id"] for r, t in zip(book, expected, strict=True) if r != t]
        raise ValueError(f"Different placements on {len(diff)} prompts, starting with {diff[:2]}")
    print(picks.size, physical.shape, proof["choices"], "minimum placement margin", gaps.min())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("forecast", "select"))
    parser.add_argument("--root", type=Path, default=scans.ROOT)
    parser.add_argument("--table", type=Path, default=jm.TABLE)
    parser.add_argument("--report", type=Path, default=FORECAST)
    parser.add_argument("--mounts", type=Path, default=MOUNTS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.stage == "forecast":
        store(args.root, args.table, args.report, args.verify)
    else:
        select(check_receipt(args.table, args.report), args.report, args.mounts, args.verify)
