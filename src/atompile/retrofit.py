"""Unseen-shape interventions at the exact mounts in the held-out drive evaluation."""

from __future__ import annotations

import math
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import moving, retrofit, retrofit_policy, transfer
from nanollm.gears import retrofit_study as lab

from . import cycles
from .fetch import atomic_json, digest

TABLE = "gear_retrofits"
SCHEMA = pa.schema(
    [
        *cycles.SCHEMA,
        pa.field("panel", pa.string()),
        pa.field("driver_edit", pa.int16()),
        pa.field("follower_edit", pa.int16()),
        pa.field("atom_count", pa.int32()),
    ]
)
TRACES = ("study.json", "policy.json", "locked.json", "report.json", "observations.json")


def assignment(recipe, ranks, picks, screen):
    owners = defaultdict(list)
    for anchor, entries in recipe["arms"].items():
        for i, r in enumerate(entries):
            prefix = anchor + "/"
            if screen:
                for arm, menu in retrofit_policy.candidates(r, anchor, ranks, i).items():
                    for j, cut in enumerate(menu):
                        owners[i, r["move"], tuple(cut)].append(f"{prefix}{arm}/{j + 1}")
            else:
                for method, choice in picks[anchor][i].items():
                    owners[i, r["move"], tuple(choice["cuts"])].append(prefix + method)
    return dict(owners)


def measurements(plan, owners, data, short):
    if owners.keys() != data.keys():
        raise ValueError("Missing or extra measured edit")
    for k in sorted(owners):
        i, action, cuts = k
        question = plan["requests"][i]
        b = transfer.MovingBrief(**question["brief"])
        m = retrofit.fixed_mount(b, action)
        mesh = retrofit.mesh(b.mesh, cuts)
        atoms = len(mesh.driver.atoms) + len(mesh.follower.atoms)
        pitches = moving.PITCHES if short else math.lcm(mesh.driver.teeth, mesh.follower.teeth)
        for name, trial, step in retrofit.conditions(plan, question, action, short):
            r = data[k][name]
            yield dict(
                split="test",
                id=question["id"],
                case=name,
                action=action,
                policies=owners[k],
                mesh=b.mesh,
                goal=b.goal,
                support_nn=b.support,
                clock=m.clock,
                span_angstrom=m.span + trial.get("span_delta", 0),
                axial_angstrom=m.axial + trial.get("axial_delta", 0),
                pitch_ps=trial.get("pitch_ps", b.pitch),
                load_pn_nm=trial.get("load_pn_nm", b.load),
                dt_ps=r.get("dt_ps", step),
                requested_pitches=pitches,
                cold_start=trial.get("cold", False),
                sigma_multiplier=trial.get("scale", 1),
                panel="short" if short else "cycle",
                driver_edit=cuts[0],
                follower_edit=cuts[1],
                atom_count=atoms,
                **{
                    field: r.get(field)
                    for field in (
                        "status",
                        "reason",
                        "steps",
                        "admissible",
                        "accurate",
                        "utility",
                        *moving.METRICS,
                    )
                },
            )


def check(folder, plan):
    hashes = transfer.read(folder / "manifest.json")
    if set(hashes) != {*TRACES, "trials.parquet"} or any(
        digest(folder / name) != sha for name, sha in hashes.items()
    ):
        raise ValueError("Changed retrofit files")
    recipe, policy, locked, report, observations = [transfer.read(folder / name) for name in TRACES]
    if (
        recipe != lab.prepare(report["config"], plan, report["plan"])
        or hashes["policy.json"] != report["policy"]
        or hashes["locked.json"] != report["lock"]
        or hashes["study.json"] != report["study"]
        or locked["study"] != report["study"]
        or locked["policy"] != report["policy"]
        or locked["short"] != report["short"]
        or locked["rule"] != digest(Path(retrofit_policy.__file__))
        or policy["study"] != report["study"]
        or len(observations) != policy["observations"]
        or lab.identity({k: r["sha256"] for k, r in observations.items()}) != policy["files_sha256"]
        or any(
            lab.identity(r["content"]["observations"]) != r["content"]["sha256"]
            for r in observations.values()
        )
    ):
        raise ValueError("Inconsistent proposal or selection receipt")
    f = pq.ParquetFile(folder / "trials.parquet")
    if not f.schema_arrow.equals(SCHEMA):
        raise ValueError("Wrong retrofit schema")
    expected = {}
    seen = set()
    accepted = Counter()
    n = Counter()
    steps = Counter()
    for panel in ("short", "cycle"):
        is_short = panel == "short"
        owners = assignment(recipe, policy["rankings"], locked["selections"], is_short)
        for (i, action, cuts), methods in owners.items():
            q = plan["requests"][i]
            for key, _, _ in retrofit.conditions(plan, q, action, is_short):
                expected[panel, q["id"], action, *cuts, key] = methods
    for batch in f.iter_batches(4096):
        for r in batch.to_pylist():
            panel = r["panel"]
            key = panel, r["id"], r["action"], r["driver_edit"], r["follower_edit"], r["case"]
            if (
                r["split"] != "test"
                or not r["policies"]
                or key in seen
                or r["policies"] != expected.get(key)
                or r["admissible"]
                and (
                    not r["accurate"]
                    or r["status"] != "completed"
                    or r["delivery_fraction"] is None
                )
            ):
                raise ValueError("Incorrect retrofit trial or controller")
            seen.add(key)
            n[panel] += 1
            steps[panel] += r["steps"]
            if panel == "cycle" and r["case"] != "half_step" and r["admissible"]:
                accepted.update(r["policies"])
    for key, label in (("short", "short"), ("cycle", "cycles")):
        if (n[key], steps[key]) != (report[label]["simulations"], report[label]["steps"]):
            raise ValueError("Missing retrofit steps")
    if seen != expected.keys() or any(
        accepted[arm + "/" + k] != v["overall"]["passed"]
        for arm, group in report["anchors"].items()
        for k, v in group["policies"].items()
    ):
        raise ValueError("Incorrect count of retrofit trials")
    return hashes, f.metadata.num_rows


def build(dest, root, plan, recipe, ranks, picks, short, long, outcome):
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "staged"
        staging.mkdir()
        for name in TRACES[:3]:
            shutil.copyfile(root / name, staging / name)
        atomic_json(staging / "report.json", outcome)
        files = {}
        for key in lab.inputs(recipe, stock=True):
            path = root / "observations" / (lab.keyname(key) + ".json")
            files[path.name] = dict(sha256=digest(path), content=transfer.read(path))
        atomic_json(staging / "observations.json", files)
        with pq.ParquetWriter(staging / "trials.parquet", SCHEMA, compression="zstd") as writer:
            for flag, data in ((True, short), (False, long)):
                group = assignment(recipe, ranks, picks, flag)
                values = []
                for row in measurements(plan, group, data, flag):
                    values.append(row)
                    if len(values) >= 4096:
                        writer.write_table(pa.Table.from_pylist(values, schema=SCHEMA))
                        values.clear()
                if values:
                    writer.write_table(pa.Table.from_pylist(values, schema=SCHEMA))
        atomic_json(
            staging / "manifest.json", {p.name: digest(p) for p in sorted(staging.iterdir())}
        )
        check(staging, plan)
        staging.rename(dest)


def add_release(pkg, folder):
    parent = pkg.path / "provenance/cycles/plan.json"
    if not parent.is_file() or transfer.read(folder / "study.json")["plan"] != digest(parent):
        raise ValueError("Include the matching placement cycles before the edited trials")
    hashes, n = check(folder, transfer.read(parent))
    pkg.add(folder / "manifest.json", "provenance/retrofit/manifest.json")
    for name in TRACES:
        pkg.add(folder / name, "provenance/retrofit/" + name, sha256=hashes[name])
    pkg.table(TABLE, "test", folder / "trials.parquet", rows=n, sha256=hashes["trials.parquet"])
