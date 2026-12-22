"""Measure complete rotations at fixed joint proposals with hidden installation errors."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import joint_forecast as forecast
import joint_records as rec

from atompile.fetch import digest
from nanollm.gears import joint, transfer
from nanollm.gears import joint_trials as trial
from nanollm.gears.tournament import fingerprint

BASE = Path("runs/joint")
REPORTS = Path("reports")
FIT = REPORTS / "joint-fit.json"
LOCK = REPORTS / "joint-lock.json"


def report(stage):
    return REPORTS / f"joint-{stage}.json"


def archive(stage):
    return REPORTS / f"joint-{stage}.json.gz"


def prerequisites():
    return dict(
        protocol=joint.PIN,
        menu=joint.MENU_PIN,
        mounts=digest(forecast.MOUNTS),
        train=digest(report("train")),
        validation=digest(report("validation")),
        fit=digest(FIT),
    )


def selections(records, study):
    """Require the same prespecified test choices across all test and refinement runs."""
    doc = rec.load(LOCK)
    rows = doc["rows"]
    if doc["source"] != prerequisites() or doc["decisions"] != fingerprint(rows):
        raise ValueError("Changed model or unsealed test choices")
    out = {}
    for r, i in zip(rows, trial.indices(records, "test", study), strict=True):
        if r["id"] != records[i]["id"] or set(r) != {"id", *joint.LIBRARIES}:
            raise ValueError("Different test request")
        for name, allowed in joint.LIBRARIES.items():
            if (
                list(r[name]) != study["controls"]
                or r[name]["intact"] != 0
                or r[name]["first_edit"] != allowed[1]
                or any(type(k) is not int or k not in allowed for k in r[name].values())
            ):
                raise ValueError("Invalid program in test manifest")
        out[i] = r["suggested"]["league"]
    return out


@dataclass(frozen=True)
class Panel:
    stage: str
    records: list
    proposals: list
    indices: list
    dt: float
    tests: dict
    jobs: list
    source: dict

    @classmethod
    def plan(cls, stage):
        study, recipe = trial.protocol()
        records, book = forecast.read()
        idx = trial.indices(records, stage, study)
        # All 320 errors are distinct. No test motion can be silently recycled from training.
        if len({tuple(trial.errors(r["id"], study).values()) for r in records}) != len(records):
            raise ValueError("Duplicate installation errors")
        choices = selections(records, study) if stage in trial.FINAL else {}
        cases = {i: trial.cases(records[i], study, recipe) for i in idx}
        jobs = [(i, p, c) for i in idx for p, c in trial.choices(book[i], choices.get(i))]
        if len(set(jobs)) != len(jobs):
            raise ValueError("Unexpected duplicate simulation")
        paths = [Path(m.__file__) for m in (trial, trial.turn_live, joint, rec)] + [Path(__file__)]
        src = dict(
            stage=stage,
            protocol=joint.PIN,
            menu=joint.MENU_PIN,
            placements=digest(forecast.MOUNTS),
            sealed=digest(LOCK) if stage in trial.FINAL else None,
            order=fingerprint(jobs),
            positions=len(jobs),
            requests=len(idx),
            settings=fingerprint(cases),
            launches=4 * len(jobs),
            code={**transfer.source_hashes(), **{f.name: digest(f) for f in paths}},
        )
        return cls(stage, records, book, idx, trial.timestep(stage, study), cases, jobs, src)

    def measure(self, job):
        i, p, c = job
        row = self.records[i]
        b = trial.brief(row)
        return dict(
            id=row["id"],
            program=p,
            code=c,
            conditions=self.tests[i],
            dt_ps=self.dt,
            results={
                name: trial.simulate(b, c, p, case, self.dt) for name, case in self.tests[i].items()
            },
        )

    def check(self, job, r):
        i, p, c = job
        row = self.records[i]
        b = trial.brief(row)
        if (
            r["id"] != row["id"]
            or r["program"] != p
            or r["code"] != c
            or r["conditions"] != self.tests[i]
            or r["dt_ps"] != self.dt
            or tuple(r["results"]) != trial.jm.ta.CASES
        ):
            raise ValueError("Changed joint measurement or missing trial")
        for name, z in r["results"].items():
            trial.validate(z, b, c, p, self.tests[i][name], self.dt)
        fingerprint(r)


def path_for(root, job):
    i, p, c = job
    return root / f"{i:03d}-{p:02d}-{c}.json"


def summary(panel, build, rows):
    return dict(
        **panel.source,
        solver=build,
        steps=sum(z["steps"] for r in rows for z in r["results"].values()),
        readings=fingerprint(rows),
        sha256=digest(archive(panel.stage)),
    )


def read(stage):
    panel = Panel.plan(stage)
    proof = rec.load(report(stage))
    data = archive(stage)
    if digest(data) != proof["sha256"]:
        raise ValueError("Different joint archive")
    with gzip.open(data, "rb") as stream:
        bundle = json.load(stream)
    rows = bundle["rows"]
    if bundle["plan"]["source"] != panel.source or proof != summary(
        panel, bundle["plan"]["build"], rows
    ):
        raise ValueError("Different joint measurements")
    for job, row in zip(panel.jobs, rows, strict=True):
        panel.check(job, row)
    return panel, dict(zip(panel.jobs, rows, strict=True))


def run(panel, workers):
    root = BASE / panel.stage
    meta = dict(source=panel.source, build=transfer.compiled())
    token = fingerprint(meta)
    # Create each edited mesh once before allocating concurrent integrators.
    for k in range(joint.N):
        trial.geometry(k)

    def one(job, create):
        dest = path_for(root, job)
        if create and not dest.exists():
            record = panel.measure(job)
            panel.check(job, record)
            rec.ensure(dest, dict(run=token, row=record, checksum=fingerprint(record)), True)
        data = rec.load(dest)
        if data["run"] != token or data["checksum"] != fingerprint(data["row"]):
            raise ValueError("Incorrect trial digest or provenance")
        panel.check(job, data["row"])
        return data["row"]

    rows = rec.collect(root, meta, panel.jobs, one, workers)
    if workers:
        return
    if len(list(root.glob("*.json"))) != len(panel.jobs) + 1:
        raise ValueError("Unexpected trial count")
    out = archive(panel.stage)
    if not out.exists():
        payload = json.dumps(
            dict(plan=meta, rows=rows), allow_nan=False, separators=(",", ":")
        ).encode()
        with (
            out.with_suffix(".partial").open("wb") as fp,
            gzip.GzipFile(filename="", fileobj=fp, mode="wb", mtime=0) as gz,
        ):
            gz.write(payload)
        out.with_suffix(".partial").replace(out)
    proof = summary(panel, meta["build"], rows)
    rec.ensure(report(panel.stage), proof, True)
    read(panel.stage)
    print(proof["launches"], proof["steps"], proof["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=trial.STAGES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--workers", type=int, choices=range(1, 13))
    mode.add_argument("--read", action="store_true")
    mode.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if a.read:
        scope, outcomes = read(a.stage)
        print(len(scope.indices), len(outcomes) * 4, digest(report(a.stage)))
    else:
        scope = Panel.plan(a.stage)
        print(scope.stage, len(scope.indices), scope.source["launches"], scope.source["order"])
        if a.workers or a.verify:
            run(scope, a.workers or 0)
