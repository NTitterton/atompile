"""Test-only 4:1 transfer tables. Keep measurements, model choices and rewards separate."""

from __future__ import annotations

import gzip
import json
import math
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from nanollm import replay
from nanollm.gears.dynamics import INERTIA_CONVERSION
from nanollm.library.arena import Arena
from nanollm.synthesis.space import program_codes
from nanollm.transmission import reducer as r
from nanollm.transmission import reducer_policy as policy

from . import assemblies, library, powered, reducer_report, rotors
from .fetch import atomic_json, digest
from .integrated import same
from .tooth import write
from .torque import close

REPORT = Path("reports/four-to-one.json")
SCHEMAS = dict(
    reducer_parts=("reference", assemblies.ROTOR, 8),
    reducer_prompts=("test", library.PROMPT, 64),
    reducer_motion=("test", powered.MOTION, 5120),
    reducer_scores=("test", library.SCORE, 1024),
)


def path_for(config):
    return f"{config}-{SCHEMAS[config][0]}.parquet"


def proofs(plan):
    yield from ("observations.json", "sealed.json")
    for role in plan["roles"]:
        yield f"predictions/{role}/assembly.json"
        for index in range(64):
            yield f"predictions/{role}/{index:02d}.json"


def capture(source, dest, plan):
    for name in proofs(plan):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    with gzip.GzipFile(
        filename=str(dest / "trials.jsonl.gz"), mode="wb", mtime=0, compresslevel=6
    ) as stream:
        for key, *_ in policy.schedule(plan):
            raw = policy.filename(source, key)
            stream.write(
                json.dumps(r.read(raw), allow_nan=False, separators=(",", ":")).encode() + b"\n"
            )


def rotor_rows():
    menu = {"S8": {}, "S32": {}}
    for (key, code), v in r.shapes().items():
        menu[key][code] = v
    return assemblies.rotors(SimpleNamespace(parts=menu))


def validate_shapes(path, reference):
    entries = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
        (row,) = batch.to_pylist()
        v = rotors.variant(row)
        key = f"{row['part']}/{row['edit']}"
        if key in entries or key not in reference or row["split"] != "reference":
            raise ValueError("Wrong 4:1 part")
        part = v.part
        mass = np.where(part.atoms.numbers == 1, 1.008, 12.011)
        meta = reference[key]
        if (
            meta["source"] != part.origin
            or meta["operations"] != list(v.recipe)
            or meta["atoms"] != len(mass)
            or meta["caps"] != len(v.caps)
            or meta["removed"] != len(v.removed)
        ):
            raise ValueError("Changed edit provenance")
        close(meta["mass"], mass.sum() * INERTIA_CONVERSION)
        close(
            meta["offset"], np.linalg.norm(np.average(part.atoms.xyz[:, :2], weights=mass, axis=0))
        )
        close(meta["moment"], part.inertia * INERTIA_CONVERSION)
        entries[key] = meta
    if entries != reference:
        raise ValueError("Missing 4:1 part")
    return entries


def questions(plan, observations):
    for i, (w, obs) in enumerate(
        zip(r.installations(plan), observations["observations"], strict=True)
    ):
        yield dict(
            **assemblies.keys("test", r.request(plan, w)),
            ordinal=i,
            center_distance_angstrom=w.span,
            center_axial_angstrom=w.axial,
            load_pn_nm=w.load,
            pitch_ps=w.pitch,
            support_nn=plan["support_nn"],
            goal=plan["goal"],
            reference_status=obs["reading"]["status"],
            prompt=obs["prompt"],
            legal_codes=replay.groups(r.menus(plan)),
            programs=[program_codes(p) for p in observations["menu"]],
            target=None,
            target_utility=None,
            target_index=None,
        )


def trials(dest, plan, parts, lock):
    seal = r.fingerprint(lock)
    with gzip.open(dest / "trials.jsonl.gz", "rt") as fp:
        for job, line in zip(policy.schedule(plan), fp, strict=True):
            (refine, i, j), w, move, cases = job
            measured = policy.decode(json.loads(line), job, plan, parts, seal)
            for k, (case, row) in enumerate(zip(cases.values(), measured, strict=True)):
                row.pop("clamped")
                yield dict(
                    **assemblies.keys("test", r.request(plan, w)),
                    ordinal=i,
                    candidate=j,
                    challenge=k,
                    refined=refine,
                    codes=program_codes(move),
                    driver_start=case.start,
                    follower_start=(move[4] - case.start) % 32,
                    span_angstrom=w.span + case.span_delta,
                    axial_angstrom=w.axial + case.axial_delta,
                    spacing_error_angstrom=case.span_delta,
                    axial_error_angstrom=case.axial_delta,
                    sigma_multiplier=case.scale,
                    requested_steps=round(row["pitches"] * case.pitch_ps / row["dt_ps"]),
                    **row,
                )


def scores(plan, motion, lock):
    roles = lock["roles"]
    it = iter(row for row in motion if not row["refined"])
    for i, w in enumerate(r.installations(plan)):
        for j, move in enumerate(r.programs(plan)):
            values = []
            for k in range(4):
                row = next(it)
                if (row["ordinal"], row["candidate"], row["challenge"]) != (i, j, k):
                    raise ValueError("Wrong score ordering")
                values.append(row["credit"])
            yield dict(
                **assemblies.keys("test", r.request(plan, w)),
                candidate=j,
                codes=program_codes(move),
                in_library=True,
                utility=math.fsum(values) / 4,
                chosen_by=sorted(role for role, info in roles.items() if info["choices"][i] == j),
            )
    if next(it, None) is not None:
        raise ValueError("Extra score measurements")


def rows_and_report(folder, plan):
    data, lock = policy.sealed(folder)
    parts = validate_shapes(folder / path_for("reducer_parts"), data["parts"])
    motion = list(trials(folder, plan, parts, lock))
    rows = dict(
        reducer_prompts=list(questions(plan, data)),
        reducer_motion=motion,
        reducer_scores=list(scores(plan, motion, lock)),
    )
    Arena("test", rows["reducer_prompts"], rows["reducer_scores"])
    report = reducer_report.compare(plan, lock, motion)
    report["seal"] = r.fingerprint(lock)
    return rows, report


def export(source, dest):
    plan = r.config()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    policy.sealed(source, native=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".reducer-") as tmp:
        folder = Path(tmp) / "paired"
        capture(source, folder, plan)
        files = {}

        def table(name, rows):
            files[name] = write(folder / path_for(name), rows, SCHEMAS[name][1])

        table("reducer_parts", rotor_rows())
        rows, report = rows_and_report(folder, plan)
        for name, values in rows.items():
            table(name, values)
        atomic_json(folder / "report.json", report)
        atomic_json(folder / "protocol.json", plan)
        proof = {
            n: digest(folder / n)
            for n in (*proofs(plan), "report.json", "protocol.json", "trials.jsonl.gz")
        }
        atomic_json(folder / "manifest.json", dict(tables=files, provenance=proof))
        if check(folder, external=None) != report:
            raise ValueError("4:1 report changed after export")
        r.save_once(REPORT, report)
        folder.rename(dest)


def check(folder, *, external=None):
    plan = r.config()
    info = r.read(folder / "manifest.json")
    proof = info["provenance"]
    if (
        set(info["tables"]) != set(SCHEMAS)
        or set(proof) != {*proofs(plan), "report.json", "protocol.json", "trials.jsonl.gz"}
        or any(digest(folder / k) != sha for k, sha in proof.items())
        or r.read(folder / "protocol.json") != plan
    ):
        raise ValueError("Mismatched 4:1 release")
    for key, (_, schema, count) in SCHEMAS.items():
        path = folder / path_for(key)
        table = pq.ParquetFile(path)
        if (
            table.metadata.num_rows != count
            or not table.schema_arrow.equals(schema)
            or info["tables"][key]
            != dict(rows=count, sha256=digest(path), bytes=path.stat().st_size)
        ):
            raise ValueError(f"Changed {key} table")
    examples, report = rows_and_report(folder, plan)
    for key, expected in examples.items():
        if pq.ParquetFile(folder / path_for(key)).read().to_pylist() != expected:
            raise ValueError(f"Different {key} from audit")
    saved = r.read(folder / "report.json")
    if not same(report, saved) or external is not None and r.read(external) != saved:
        raise ValueError("Changed 4:1 report")
    return saved


def add_release(package, folder):
    check(folder, external=REPORT)
    info = r.read(folder / "manifest.json")
    for key, (split, _, count) in SCHEMAS.items():
        package.table(
            key, split, folder / path_for(key), rows=count, sha256=info["tables"][key]["sha256"]
        )
    for name in (*info["provenance"], "manifest.json"):
        package.add(
            folder / name, "provenance/reducer/" + name, sha256=info["provenance"].get(name)
        )


def benchmark(snapshot, *, sha256=None):
    """Read just the scores and prompts for one round of held-out evaluation."""
    path = Path(snapshot)
    root = path / "manifest.json"
    if sha256 is not None and digest(root) != sha256:
        raise ValueError("Different snapshot")
    info = r.read(root)

    def rows(key):
        name = path_for(key)
        if "tables" in info:
            src = path / name
            expected = info["tables"][key]["sha256"]
        else:
            rel = f"data/{key}/test/{name}"
            expected = info["files"][rel]["sha256"]
            src = path / rel
        if digest(src) != expected:
            raise ValueError("Changed benchmark")
        table = pq.ParquetFile(src)
        if table.metadata.num_rows != SCHEMAS[key][2]:
            raise ValueError("Partial benchmark")
        return table.read().to_pylist()

    return Arena("test", rows("reducer_prompts"), rows("reducer_scores"))
