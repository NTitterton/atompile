"""Reconstruct the design game and compare both directions on the same installations."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter
from pathlib import Path

import bidirectional as study
import parking_results as parking
import reducer_report as earlier
import starting_results as launch

from atompile.fetch import atomic_json, digest
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN

base = study.base
REPORT = "bidirectional.json"
ARCHIVE = "bidirectional-runs.json.gz"
TABLE = "bidirectional.csv"
SIGNS = ("positive", "negative")
CONTRASTS = (
    ("overall", "reference"),
    ("opposed", "parallel"),
    ("flipped_parallel", "parallel"),
    ("opposed", "flipped_opposed"),
)


def roles(cfg, selected):
    result = {"reference": cfg["reference"], "overall": selected["winner"]}
    for face, choices in selected["choices"].items():
        policy = choices[0]
        result[face] = policy
        other = next(arm for arm in study.ARMS if arm != face)
        result["flipped_" + face] = [other, *policy[1:]]
    return result


def pair(a, b):
    x, y = a["run"], b["run"]
    values = [base.drive.value(r) for r in (x, y)]
    t = a["trial"]
    return dict(
        index=a["index"],
        placement=[t[k] for k in ("start", "dx", "dz", "scale")],
        both=x["admissible"] and y["admissible"],
        floor=min(values),
        mean=sum(values) * 0.5,
        training=study.objective(*values),
        positive=x,
        negative=y,
    )


def profile(rows):
    passed = [r for r in rows if r["both"]]
    return dict(
        n=len(rows),
        both=len(passed),
        indices=[r["index"] for r in passed],
        floor=base.audit.avg(r["floor"] for r in rows),
        mean=base.audit.avg(r["mean"] for r in rows),
        training=base.audit.avg(r["training"] for r in rows),
        on_passes=base.audit.avg(r["floor"] for r in passed),
        **{k: base.audit.summary([r[k] for r in rows]) for k in SIGNS},
    )


def contrast(cfg, x, y, *, interval=False):
    pairs = list(zip(x, y, strict=True))
    if not pairs or any(
        a["index"] != b["index"] or a["placement"] != b["placement"] for a, b in pairs
    ):
        raise ValueError("Different installations")
    shared = [(a, b) for a, b in pairs if a["both"] and b["both"]]
    wins = [a["index"] for a, b in pairs if a["both"] and not b["both"]]
    losses = [b["index"] for a, b in pairs if b["both"] and not a["both"]]
    stats = dict(
        n=len(x),
        gained=wins,
        lost=losses,
        common=len(shared),
        difference=base.audit.avg(a["floor"] - b["floor"] for a, b in pairs),
        on_common=base.audit.avg(a["floor"] - b["floor"] for a, b in shared),
        left_common=base.audit.avg(a["floor"] for a, _ in shared),
        right_common=base.audit.avg(b["floor"] for _, b in shared),
        mean_difference=base.audit.avg(a["mean"] - b["mean"] for a, b in pairs),
        changed_signs={
            k: sum(a[k]["admissible"] != b[k]["admissible"] for a, b in pairs) for k in SIGNS
        },
    )
    if interval:
        stats["interval"] = parking.interval(
            cfg, [r["floor"] for r in x], [r["floor"] for r in y], [r["placement"][0] for r in x]
        )
    return stats


def panel(cfg, stage, rows, names):
    final = stage == "test"
    groups = names if final else {k: v for k, v in names.items() if not k.startswith("flipped")}
    joined = {}
    for a, b in study.paired(rows):
        joined.setdefault((a["trial"]["dt"], tuple(a["policy"])), []).append(pair(a, b))
    frames = study.cases(cfg, stage)
    summary = {}
    choices = {}
    for i, dt in enumerate(cfg[stage]["dt_ps"]):
        label = str(dt)
        data = {k: joined[dt, tuple(p)] for k, p in groups.items()}
        if any([r["index"] for r in v] != list(frames) for v in data.values()):
            raise ValueError("Lost or permuted starts")
        results = {k: profile(v) for k, v in data.items()}
        contrasts = {
            a + "_minus_" + b: contrast(cfg, data[a], data[b], interval=final)
            for a, b in CONTRASTS
            if a in groups and b in groups
        }
        summary[label] = dict(results=results, contrasts=contrasts)
        if i:
            summary[label]["versus_first_step"] = {
                k: contrast(cfg, v, choices[k]) for k, v in data.items()
            }
        choices = data
    return summary


def compare_starting(rows, cfg, reports):
    """The zero parking parallel layout uses the same coordinates and native run as the control."""
    launch.verify(reports)
    raw = json.loads(gzip.decompress((reports / launch.ARCHIVE).read_bytes()))
    original = {
        (r["index"], r["starts"][0]["run"]["request"]["loads"][0]): r["starts"][0]["run"]
        for r in raw["rows"]
        if r["seating"] == "free" and r["trial"]["dt"] == 0.01
    }
    actual = {
        (r["index"], r["run"]["request"]["loads"][0]): r["run"]
        for r in rows
        if r["policy"] == cfg["reference"]
    }
    if len(original) != 18 or original.keys() != actual.keys():
        raise ValueError("Lost reference runs")
    return dict(
        n=len(original),
        identical=sum(actual[k] == v for k, v in original.items()),
        changed_grades=sum(actual[k]["admissible"] != v["admissible"] for k, v in original.items()),
        action_matches=sum(
            actual[k].get("action_sha256") == v.get("action_sha256") for k, v in original.items()
        ),
        report=digest(reports / launch.REPORT),
    )


def flat(stage, rows, names):
    for a, b in study.paired(rows):
        trial = a["trial"]
        face, d, h, s, p = a["policy"]
        readings = pair(a, b)
        for r in (a, b):
            m = r["run"]
            fields = launch.flatten(
                (trial["dt"], m["request"]["loads"][0], "free", "at-rest", r["index"]), r
            )
            yield dict(
                stage=stage,
                orientation=face,
                span=d,
                axial=h,
                stagger=s,
                parking=p,
                roles=" ".join(k for k, v in names.items() if r["policy"] == v)
                if stage in ("test", "duration")
                else "",
                pitches=trial["pitches"],
                tooth=trial["start"],
                dx=trial["dx"],
                dz=trial["dz"],
                scale=trial["scale"],
                **fields,
                passed_both=readings["both"],
                minimum_delivery=readings["floor"],
                pair_utility=readings["training"],
                actual_input_turns=m.get("driver_turns"),
                actual_output_turns=m.get("follower_turns"),
                peak_motor_pn_nm=m.get("peak_motor_pn_nm"),
                mean_gain=m.get("mean_gain"),
                contact_error=r.get("isolation_error"),
                initial_angle_rad=r.get("initial_angle_rad"),
                **{
                    f"peak_nn_{j + 1}": r["peaks"][j]["peak_reaction_nn"] if "peaks" in r else None
                    for j in range(3)
                },
            )


def peak_audit(cfg, selected, rows, bench):
    """Rebuild the whole machine and evaluate all recorded peak poses against both pairs."""
    for j, row in zip(study.jobs(cfg, "duration", selected), rows, strict=True):
        blocks = base.audit.peaks(row)
        if not blocks:
            continue
        _, whole, _, _, q = study.machine(bench, j)
        mesh = bench.meshes[j.task[2].design.program]
        for block in blocks:
            a, b, d, z = block["pose"]
            visible = whole.contacts([a, b, d, z], scale=q.scale)
            unclocked = (a + mesh.driver.period * j.task[2].start, b, d, z)
            direct = j.tracks().independent(mesh, unclocked, scale=q.scale)
            if any(
                not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-8)
                for x, y in zip(visible, direct, strict=True)
            ):
                raise ValueError("Unexpected contact at reaction peak")
            # The input shaft has no translation. The contact alone gives its reaction.
            input_nn = math.hypot(*direct[1:4]) * EV_PER_ANGSTROM_TO_NN
            if input_nn > block["peak_reaction_nn"] + 1e-7 or (
                block["support"] == "input" and abs(input_nn - block["peak_reaction_nn"]) > 1e-7
            ):
                raise ValueError("Unexpected force at recorded peak")


def summarize(cfg, records, reports, bench=None):
    prior = None
    stages = study.STAGES[: len(records)]
    if tuple(records) != stages or stages[-1] not in ("shortlist", "selection", "test", "duration"):
        raise ValueError("Incorrect stage order")
    result = dict(protocol=digest(study.PLAN), stages={})
    rows = {}
    for key in stages:
        data = records[key]
        if key in ("shortlist", "selection"):
            source = "development" if key == "shortlist" else "validation"
            rebuilt = study.decide(cfg, key, records[source], prior)
            if data["choices"] != rebuilt["choices"] or not earlier.same(data, rebuilt):
                raise ValueError("Changed self-play or validation selection")
            result[key] = data
            prior = data
        else:
            study.audit(cfg, key, data, prior)
            rows[key] = data["rows"]
            result["stages"][key] = dict(
                trials=len(rows[key]),
                fused_only=sum(
                    "initial_angle_rad" in r
                    and r["initial_angle_rad"]
                    != study.seated_angles(r["run"]["clock"], r["run"]["initial_phase_teeth"])[0]
                    for r in rows[key]
                ),
                steps=sum(r["run"]["steps"] for r in rows[key]),
                status=dict(Counter(r["run"]["status"] for r in rows[key])),
                max_contact_error=max(
                    (r["isolation_error"] for r in rows[key] if "isolation_error" in r),
                    default=None,
                ),
                plan=study.fingerprint(data["plan"]),
            )
    result["trials"] = sum(x["trials"] for x in result["stages"].values())
    result["steps"] = sum(x["steps"] for x in result["stages"].values())
    result["reference"] = compare_starting(rows["development"], cfg, reports)
    names = roles(cfg, records["selection"]) if "selection" in records else {}
    result["roles"] = names
    for stage in ("test", "duration"):
        if stage in rows:
            result[stage] = panel(cfg, stage, rows[stage], names)
    if "duration" in rows and bench is not None:
        peak_audit(cfg, prior, rows["duration"], bench)
    f = io.StringIO(newline="")
    writer = None
    for key, batch in rows.items():
        for entry in flat(key, batch, names):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(entry), lineterminator="\n")
                writer.writeheader()
            writer.writerow(entry)
    return result, f.getvalue().encode()


def build(root, reports, out, through, verify, contacts, snapshot=study.fb.SNAPSHOT):
    cfg = study.settings()
    if verify:
        raw = json.loads(gzip.decompress((out / ARCHIVE).read_bytes()))
    else:
        raw = {
            key: base.read(root / (key + ".json"))
            for key in study.STAGES[: study.STAGES.index(through) + 1]
        }
    if tuple(raw)[-1] != through:
        raise ValueError("Unexpected final stage")
    bench = base.drive.fw.Bench(snapshot, cfg["snapshot"]) if contacts else None
    result, table = summarize(cfg, raw, reports, bench)
    if not verify:
        out.mkdir(exist_ok=True, parents=True)
        with (
            (out / ARCHIVE).open("wb") as f,
            gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=6) as g,
        ):
            g.write(json.dumps(raw, allow_nan=False, separators=(",", ":")).encode())
        (out / TABLE).write_bytes(table)
    result.update(archive=digest(out / ARCHIVE), readings=digest(out / TABLE))
    if not verify:
        atomic_json(out / REPORT, result)
    if base.read(out / REPORT) != result or (out / TABLE).read_bytes() != table:
        raise ValueError("Published results differ")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--root", type=Path, default=study.RUNS)
    p.add_argument(
        "--snapshot", type=Path, default=study.fb.SNAPSHOT, help="Full v1 or the --rotors tables"
    )
    p.add_argument(
        "--through", choices=("shortlist", "selection", "test", "duration"), default="duration"
    )
    p.add_argument("--verify", action="store_true")
    p.add_argument("--contacts", action="store_true")
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.root.resolve()) or args.out.resolve().is_relative_to(
        args.snapshot.resolve()
    ):
        p.error("Keep the report separate from the measurements and snapshot")
    info = build(
        args.root, args.reports, args.out, args.through, args.verify, args.contacts, args.snapshot
    )
    print(
        info["trials"],
        "trials",
        info["steps"],
        "steps",
        info["reference"]["identical"],
        "matching controls",
    )
    if "test" in info:
        for dt, entry in info["test"].items():
            print(dt, entry["contrasts"]["overall_minus_reference"])
