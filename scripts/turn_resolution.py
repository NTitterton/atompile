"""Repeat locked Full Turns placements on an independent build at shorter time steps."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import joint_records as rec
import robust_turns as rt
import turn_view as tv

from atompile.fetch import digest
from nanollm.gears import parts, transfer, turn_live
from nanollm.gears.tournament import fingerprint

CONFIG = Path("configs/turn-resolution.json")
PIN = "ed10e8235f8fc38efec7c4fd17d948b7e7916c4d583ea3d28e5e43c8695ed849"
DATA = Path("artifacts/experiments/full-turns")
ROOT = Path("runs/turn-resolution")
OUT = Path("reports/turn-resolution-runs.json.gz")
COLUMNS = (
    "mesh",
    "span_angstrom",
    "axial_angstrom",
    "clock",
    "pitch_ps",
    "load_pn_nm",
    "cold_start",
    "sigma_multiplier",
    "requested_pitches",
    "dt_ps",
)


def setup(row):
    k = rt.Setup(*(row[n] for n in COLUMNS))
    if k.token != row["token"] or k.dt != 0.005 or k.pitches != 16:
        raise ValueError("Unexpected physical setting")
    return k


def steps(cfg, index, row, entry):
    example = cfg["examples"]
    if index in example["indices"] and entry in example["programs"]:
        return example["steps_fs"]
    if row["cohort"] != cfg["cohort"] or row["mesh"] != cfg["mesh"]:
        return []
    values = list(cfg["steps_fs"])
    if row["position"] in cfg["quarter"]["positions"]:
        values.append(cfg["quarter"]["dt_fs"])
    return values


@dataclass
class Plan:
    config: dict
    rows: list
    entries: dict
    links: dict
    original: dict
    mesh: parts.Mesh
    jobs: dict
    source: dict

    @classmethod
    def load(cls, folder=DATA):
        if digest(CONFIG) != PIN:
            raise ValueError("Different refinement plan")
        cfg = rec.load(CONFIG)
        if folder and digest(folder / "manifest.json") != cfg["snapshot"]:
            raise ValueError("Expected the original Full Turns snapshot")
        q, d, m, ref = tv.source("test", folder)
        lock, policies = tv.policies(False, [r["id"] for r in q])
        if ref != cfg["measurements"] or lock != cfg["entries"]:
            raise ValueError("Scores or entries changed")
        entries = {k: v for k, _, v in policies if k in cfg["programs"]}
        if set(entries) != set(cfg["programs"]):
            raise ValueError("Missing a locked policy")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            turn_live.setup(root, cfg["mesh"])
            mesh = parts.Mesh.parse(cfg["mesh"], root / parts.REFERENCE)
        # An integration can serve several requests. Keep the original stable address
        # for every claimant so the limits can be applied to each one independently.
        jobs, links, original = {}, {}, {}
        for i in sorted(range(len(q)), key=lambda i: i + 1 not in cfg["examples"]["indices"]):
            r = q[i]
            if r["mesh"] != mesh.key:
                continue
            brief = rt.MovingBrief(**json.loads(r["details"]))
            for name in cfg["programs"]:
                sizes = steps(cfg, i + 1, r, name)
                if not sizes:
                    continue
                code = entries[name][i]
                a = tv.ta.CODES.index(code)
                motions = list(map(int, d["motion"][i, a]))
                links[i, name] = motions
                for j, idx in enumerate(motions):
                    if idx not in original:
                        original[idx] = m.slice(idx, 1).to_pylist()[0]
                    key = setup(original[idx])
                    if key.mesh != mesh.key:
                        raise ValueError("Unexpected gear pair")
                    passed = bool(d["passed"][i, a, j])
                    if passed and original[idx]["delivery_fraction"] != d["delivery"][i, a, j]:
                        raise ValueError("Grade no longer matches the original trajectory")
                    for dt in sizes:
                        new = replace(key, dt=dt / 1000)
                        jobs.setdefault((idx, dt), (new, brief))
        if len(set(k.token for k, _ in jobs.values())) != len(jobs):
            raise ValueError("Duplicate trajectory")
        if sum(q[i]["cohort"] == "reserved" for i, _ in links) != 112 * len(entries):
            raise ValueError("Wrong request cohort")
        src = dict(
            protocol=PIN,
            assembly=mesh.key,
            launches=len(jobs),
            settings=fingerprint([k.token for k, b in jobs.values()]),
            source={
                **transfer.source_hashes(),
                **{
                    Path(f).name: digest(Path(f))
                    for f in (__file__, rt.__file__, rec.__file__, tv.__file__, turn_live.__file__)
                },
            },
        )
        return cls(cfg, q, entries, links, original, mesh, jobs, src)

    def validate(self, results):
        if len(results) != len(self.jobs):
            raise ValueError("Incomplete repeats")
        for (ident, (key, brief)), r in zip(self.jobs.items(), results, strict=True):
            if r["slot"] != list(ident) or r["setup"] != key.token:
                raise ValueError("Reordered measurement")
            rt.regrade(r["raw"], key, brief, self.mesh)


def read(plan):
    with gzip.open(OUT, "rb") as fp:
        data = json.load(fp)
    if data["context"]["source"] != plan.source or data["digest"] != fingerprint(data["rows"]):
        raise ValueError("Refinement study differs")
    plan.validate(data["rows"])
    return data["context"]["build"], {tuple(z["slot"]): z["raw"] for z in data["rows"]}


def run(plan, workers):
    ctx = dict(source=plan.source, build=transfer.compiled())
    token = fingerprint(ctx)

    def one(job, create):
        key, brief = plan.jobs[job]
        value = rt.record(ROOT, token, key, brief, plan.mesh, create=create)
        return dict(slot=list(job), setup=key.token, raw=value)

    records = rec.collect(ROOT, ctx, list(plan.jobs), one, workers)
    if workers:
        return
    if len(list(ROOT.glob("*.json"))) != len(plan.jobs) + 1:
        raise ValueError("Unexpected additional trials")
    plan.validate(records)
    out = dict(context=ctx, digest=fingerprint(records), rows=records)
    if not OUT.exists():
        with (
            OUT.with_suffix(".partial").open("wb") as stream,
            gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed,
        ):
            compressed.write(json.dumps(out, separators=(",", ":"), allow_nan=False).encode())
        OUT.with_suffix(".partial").replace(OUT)
    if read(plan) != (ctx["build"], {tuple(r["slot"]): r["raw"] for r in records}):
        raise ValueError("Different repeated launches")
    print(OUT, digest(OUT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--workers", type=int, choices=range(1, 13))
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--read", action="store_true")
    args = parser.parse_args()
    plan = Plan.load(args.dataset)
    print(Counter(t for _, t in plan.jobs), plan.source["settings"], flush=True)
    if args.read:
        print(len(read(plan)[1]), digest(OUT))
    elif args.workers or args.verify:
        run(plan, args.workers or 0)
