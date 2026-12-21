"""Measure retention of reverse-drive performance and support peaks across three turns."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import parking_duration as study

from atompile.fetch import atomic_json, digest

scoring = study.scoring
ARCHIVE = "parked-duration-runs.json.gz"
TABLE = "parked-duration.csv"
REPORT = "parked-duration.json"


def transition(first, last):
    a, b = set(first["passed_ids"]), set(last["passed_ids"])
    return dict(
        retained=sorted(a & b),
        lost=sorted(a - b),
        gained=sorted(b - a),
        change=last["score"] - first["score"],
    )


def load_limits(rows):
    sets = [set() for _ in range(3)]
    peaks = [[] for _ in range(3)]
    completed = 0
    for row in rows:
        blocks = scoring.grades.peaks(row)
        if not blocks:
            continue
        completed += 1
        for i, block in enumerate(blocks):
            peaks[i].append(block["peak_reaction_nn"])
            if block["over_limit"]:
                sets[i].add(row["index"])
    if len({r["index"] for r in rows}) != len(rows):
        raise ValueError("Do not pool repeated installations")
    a, b, c = sets
    return dict(
        completed=completed,
        overload_by_turn=[sorted(s) for s in sets],
        first_overload_by_turn=[sorted(a), sorted(b - a), sorted(c - (a | b))],
        peak_nn=[max(p, default=None) for p in peaks],
    )


def flat(rows, before):
    controls = {(r["index"], r["run"]["dt_ps"]): r for r in rows if r["offset"] == 0}
    for r, old in zip(rows, before, strict=True):
        run = r["run"]
        extra, adjusted = scoring.surcharge(r, controls[r["index"], run["dt_ps"]])
        z = scoring.grades.original.flat("duration", r)
        z.pop("controller")
        z["host"] = "Mac"
        fields = {}
        for k in scoring.grades.peaks(r):
            suffix = str(k["interval"])
            for key in (
                "peak_reaction_nn",
                "over_limit",
                "time_ps",
                "support",
                "output_turns_at_peak",
            ):
                fields[f"{key}_{suffix}"] = k[key]
        yield dict(
            index=r["index"],
            offset=r["offset"],
            reused=r["index"] < 4,
            previous_sha256=study.fingerprint(old),
            previous_pass=old["run"]["admissible"],
            previous_score=scoring.grades.study.value(old["run"]),
            first_pitch_progress=r.get("first_pitch_progress"),
            initial_contact_ev=r.get("initial_contact_ev"),
            surcharge_ev=extra,
            with_surcharge=adjusted,
            delivery_with_failures=scoring.grades.study.value(run),
            result_sha256=study.fingerprint(r),
            **z,
            **fields,
        )


def summarize(data, reports):
    design = study.design(reports)
    _, cfg, _, prior, keep = design
    rows = study.verify(data, design)
    old = prior["test"]["rows"]
    ref = study.read(reports / scoring.REPORT)["test"]
    conditions = cfg["cases"]
    outcomes = {}
    for dt in cfg["test"]["dt_ps"]:
        results = scoring.analyze(cfg, "test", dt, rows, conditions)
        for name, offset in conditions.items():
            chosen = [r for r in rows if r["offset"] == offset and r["run"]["dt_ps"] == dt]
            detail = results[name]
            detail["change_from_first"] = transition(ref[str(dt)][name], detail)
            detail["supports"] = load_limits(chosen)
        outcomes[str(dt)] = results
    coarse, fine = outcomes.values()
    agreement = {
        k: dict(
            pass_both=sorted(set(coarse[k]["passed_ids"]) & set(fine[k]["passed_ids"])),
            retained_both=sorted(
                set(coarse[k]["change_from_first"]["retained"])
                & set(fine[k]["change_from_first"]["retained"])
            ),
            switch=sorted(set(coarse[k]["passed_ids"]) ^ set(fine[k]["passed_ids"])),
        )
        for k in conditions
    }
    info = dict(
        script=digest(Path(__file__)),
        design=digest(study.CONFIG),
        parent=digest(reports / scoring.REPORT),
        plan=data["id"],
        rows=data["sha256"],
        count=len(rows),
        reused=len(keep),
        steps=sum(q["run"]["steps"] for q in rows),
        new_steps=sum(q["run"]["steps"] for q in rows if q["index"] >= 4),
        results=outcomes,
        agreement=agreement,
    )
    return info, scoring.energy.flat(list(flat(rows, old)))


def verify(folder):
    recap = study.read(folder / REPORT)
    if digest(folder / TABLE) != recap["csv"] or digest(folder / ARCHIVE) != recap["archive"]:
        raise ValueError("Different duration results")
    with gzip.open(folder / ARCHIVE, "rt") as f:
        info, table = summarize(json.load(f), folder)
    if (
        recap != dict(**info, archive=recap["archive"], csv=recap["csv"])
        or table != (folder / TABLE).read_bytes()
    ):
        raise ValueError("Failed to replay all starts")
    return recap


def save(root, folder):
    source = study.read(root / "extended.json")
    recap, table = summarize(source, folder)
    if any((folder / key).exists() for key in (REPORT, ARCHIVE, TABLE)):
        raise FileExistsError("Use --verify for saved results")
    (folder / TABLE).write_bytes(table)
    with (
        (folder / ARCHIVE).open("xb") as buf,
        gzip.GzipFile(filename="", fileobj=buf, mode="wb", compresslevel=6, mtime=0) as gz,
    ):
        gz.write(json.dumps(source, allow_nan=False, separators=(",", ":")).encode())
    atomic_json(
        folder / REPORT, dict(**recap, csv=digest(folder / TABLE), archive=digest(folder / ARCHIVE))
    )
    return verify(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=study.RUNS)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = verify(a.reports) if a.verify else save(a.raw, a.reports)
    print(result["count"], result["reused"], result["new_steps"], result["agreement"])
