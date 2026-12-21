"""Audit pairwise results for a change of whole tooth register on a common shaft."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import tooth_game as study
import two_way_results as pairs

from atompile.fetch import atomic_json, digest
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN

base = study.base
rig = study.rig
REPORT = "tooth-index.json"
ARCHIVE = "tooth-index-runs.json.gz"
TABLE = "tooth-index.csv"


def roles(cfg, decision):
    return dict(
        reference=cfg["reference"],
        overall=decision["choices"],
        static=[study.static.check(base.read(study.static.OUTPUT))],
    )


def sectors(rows):
    # Only runs that exceed the absolute phase bound enter the peak-location histogram.
    hist = Counter()
    for r in rows:
        m = r["run"]
        if "phase" in m["failures"]:
            if m["peak_phase_teeth"] <= 0.3:
                raise ValueError("Missing phase excursion")
            hist[int(r["trace"]["follower_pitch"])] += 1
    return dict(failures=sum(hist.values()), in_sector=hist[11], peaks=[hist[i] for i in range(32)])


def panel(cfg, stage, rows, names):
    final = stage == "test"
    candidates = names if final else {k: v for k, v in names.items() if k != "static"}
    groups = defaultdict(list)
    for a, b in rig.paired(rows):
        groups[a["trial"]["dt"], a["policy"][0]].append((a, b))
    frames = list(study.cases(cfg, stage))
    result = {}
    first = None
    for dt in cfg[stage]["dt_ps"]:
        raw = {k: groups[dt, v[0]] for k, v in candidates.items()}
        batch = {k: [pairs.pair(x, y) for x, y in v] for k, v in raw.items()}
        if any([r["index"] for r in v] != frames for v in batch.values()):
            raise ValueError("Wrong paired launch order")
        summary = {k: pairs.profile(v) for k, v in batch.items()}
        contrasts = {
            "overall_minus_reference": pairs.contrast(
                cfg, batch["overall"], batch["reference"], interval=final
            )
        }
        if final:
            for other in ("overall", "reference"):
                contrasts["static_minus_" + other] = pairs.contrast(
                    cfg, batch["static"], batch[other], interval=True
                )
        angles = {
            k: {sign: sectors([p[i] for p in rows]) for i, sign in enumerate(pairs.SIGNS)}
            for k, rows in raw.items()
        }
        entry = dict(results=summary, contrasts=contrasts, sectors=angles)
        if first is not None:
            entry["versus_first_step"] = {
                k: pairs.contrast(cfg, v, first[k]) for k, v in batch.items()
            }
        else:
            first = batch
        result[str(dt)] = entry
    return result


def continuations(full, extended):
    def key(r):
        trial = dict(r["trial"])
        trial.pop("pitches")
        return study.fingerprint(
            [r["policy"], r["index"], trial, r["setting"], r["run"]["request"]]
        )

    previous = {key(r): r for r in full}
    seen = set()
    counted = steps = 0
    for row in extended:
        address = key(row)
        if address in seen or address not in previous:
            raise ValueError("Unexpected extension")
        seen.add(address)
        old = previous[address]
        if old["trial"]["pitches"] != 32 or row["trial"]["pitches"] != 96:
            raise ValueError("Unexpected durations")
        if old["run"]["status"] == "unseated":
            if row["run"]["status"] != "unseated" or row["run"]["reason"] != old["run"]["reason"]:
                raise ValueError("Seating changed")
            continue
        short = old["trace"]
        if short["prefix_steps"] != old["run"]["steps"] or any(
            short[k] != row["trace"][k] for k in ("prefix_steps", "prefix_sha256")
        ):
            raise ValueError("First cycle changed")
        counted += 1
        steps += short["prefix_steps"]
    return dict(comparisons=len(seen), seated=counted, identical_steps=steps)


def flat(stage, rows, names):
    for a, b in rig.paired(rows):
        trial = a["trial"]
        joined = pairs.pair(a, b)
        for r in (a, b):
            m = r["run"]
            fields = pairs.launch.flatten(
                (trial["dt"], m["request"]["loads"][0], "free", "at-rest", r["index"]), r
            )
            roles = " ".join(
                k
                for k, v in names.items()
                if r["policy"] == v and (stage == "test" or stage == "duration" and k != "static")
            )
            t = r.get("trace", {})
            yield dict(
                stage=stage,
                register=r["policy"][0],
                roles=roles,
                pitches=trial["pitches"],
                tooth=trial["start"],
                dx=trial["dx"],
                dz=trial["dz"],
                scale=trial["scale"],
                **fields,
                passed_both=joined["both"],
                minimum_delivery=joined["floor"],
                pair_utility=joined["training"],
                signed_peak_teeth=t.get("phase_teeth"),
                peak_at_output_pitch=t.get("follower_pitch"),
                peak_phase_step=t.get("at_peak"),
                actual_output_turns=m.get("follower_turns"),
                contact_error=r.get("isolation_error"),
                initial_angle_rad=r.get("initial_angle_rad"),
                **{
                    f"peak_nn_{j + 1}": r["peaks"][j]["peak_reaction_nn"] if "peaks" in r else None
                    for j in range(3)
                },
            )


def peak_audit(cfg, selected, rows, bench):
    """Check both track sums and all-site contact at each maximum."""
    for j, row in zip(study.jobs(cfg, "duration", selected), rows, strict=True):
        blocks = base.audit.peaks(row)
        if not blocks:
            continue
        _, whole, _, _, q = rig.machine(bench, j)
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
                raise ValueError("Unexpected contact at measured peak")
            reaction = math.hypot(*direct[1:4]) * EV_PER_ANGSTROM_TO_NN
            if (
                reaction > block["peak_reaction_nn"] + 1e-7
                or block["support"] == "input"
                and abs(reaction - block["peak_reaction_nn"]) > 1e-7
            ):
                raise ValueError("Wrong peak reaction")


def summarize(cfg, records, reports, bench=None):
    sequence = study.STAGES[: len(records)]
    if (
        not sequence
        or tuple(records) != sequence
        or sequence[-1] not in ("shortlist", "selection", "test", "duration")
    ):
        raise ValueError("Invalid version of the study")
    out = dict(protocol=study.static.PIN, static=digest(study.static.OUTPUT), stages={})
    rows = {}
    prior = None
    for key, data in records.items():
        if key in ("shortlist", "selection"):
            source = "development" if key == "shortlist" else "validation"
            rebuilt = study.decide(cfg, key, records[source], prior)
            if data["choices"] != rebuilt["choices"] or not pairs.earlier.same(data, rebuilt):
                raise ValueError("Changed selection")
            out[key] = prior = data
        else:
            study.audit(cfg, key, data, prior)
            values = rows[key] = data["rows"]
            info = dict(
                trials=len(values),
                steps=sum(r["run"]["steps"] for r in values),
                status=dict(Counter(r["run"]["status"] for r in values)),
                max_contact_error=max(
                    (r["isolation_error"] for r in values if "isolation_error" in r), default=None
                ),
                plan=study.fingerprint(data["plan"]),
            )
            out["stages"][key] = info
    for name in ("trials", "steps"):
        out[name] = sum(x[name] for x in out["stages"].values())
    out["reference"] = pairs.compare_starting(rows["development"], cfg, reports)
    names = out["roles"] = roles(cfg, records["selection"]) if "selection" in records else {}
    for phase in ("test", "duration"):
        if phase in rows:
            out[phase] = panel(cfg, phase, rows[phase], names)
    if "duration" in rows:
        out["continuation"] = continuations(rows["test"], rows["duration"])
        if bench is not None:
            peak_audit(cfg, prior, rows["duration"], bench)
    buf = io.StringIO(newline="")
    writer = None
    for phase, batch in rows.items():
        for row in flat(phase, batch, names):
            if writer is None:
                writer = csv.DictWriter(buf, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    return out, buf.getvalue().encode()


def build(root, reports, out, through, verify, contacts, snapshot=study.fb.SNAPSHOT):
    cfg = study.static.settings()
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
