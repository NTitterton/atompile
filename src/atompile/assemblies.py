"""Publish the five-field rotor study with explicit label and rollout boundaries."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import kinetic
from nanollm.gears.parts import REFERENCE
from nanollm.gears.tournament import fingerprint
from nanollm.synthesis import questions, space, teachers

from .fetch import atomic_json, digest
from .tooth import BOOL, FLOATS, INT, REAL, TEXT, write

# Source indices here refer to the two individual CAD parts, not the 83,540-site
# beam assembly used by the separate single-pair experiment.
ROTOR = pa.schema(
    dict(
        split=TEXT,
        part=TEXT,
        teeth=INT,
        edit=INT,
        source_id=TEXT,
        operations=pa.list_(TEXT),
        mass_da=REAL,
        inertia_amu_a2=REAL,
        atomic_numbers=pa.list_(pa.int8()),
        positions_angstrom=pa.list_(pa.list_(REAL, 3)),
        edges=pa.list_(pa.list_(INT, 2)),
        source_index=pa.list_(INT),
        deleted=pa.list_(INT),
        cap_bond_source=pa.list_(pa.list_(INT, 2)),
    )
)
KEYS = dict(split=TEXT, request_id=TEXT, window_id=TEXT, pair=TEXT)
REQUEST = pa.schema(
    dict(
        **KEYS,
        ordinal=INT,
        center_distance_angstrom=REAL,
        center_axial_angstrom=REAL,
        load_pn_nm=INT,
        pitch_ps=INT,
        support_nn=INT,
        goal=TEXT,
        reference_status=TEXT,
        prompt=TEXT,
        legal_codes=pa.list_(pa.list_(TEXT)),
        target=pa.list_(TEXT),
        target_utility=REAL,
    )
)
SCORES = pa.schema(
    dict(
        **KEYS,
        candidate=INT,
        codes=pa.list_(TEXT, 5),
        utility=REAL,
        admissible=BOOL,
        chosen=BOOL,
    )
)
MEASUREMENT = pa.schema(
    dict(
        **KEYS,
        method=TEXT,
        epoch=INT,
        candidate=INT,
        opponent=INT,
        challenge=INT,
        codes=pa.list_(TEXT, 5),
        driver_edit=INT,
        follower_edit=INT,
        registration=INT,
        driver_start=INT,
        follower_start=INT,
        span_angstrom=REAL,
        axial_angstrom=REAL,
        spacing_error_angstrom=REAL,
        axial_error_angstrom=REAL,
        load_pn_nm=REAL,
        pitch_ps=REAL,
        support_nn=REAL,
        goal=TEXT,
        sigma_multiplier=REAL,
        cold_start=BOOL,
        requested_pitches=INT,
        dt_ps=REAL,
        steps=INT,
        status=TEXT,
        reason=TEXT,
        **{key: REAL for key in FLOATS},
        accurate=BOOL,
        admissible=BOOL,
        utility=REAL,
        episode_utility=REAL,
        match_return=REAL,
    )
)
SCHEMAS = dict(
    assembly_parts=ROTOR,
    assembly_prompts=REQUEST,
    assembly_scores=SCORES,
    assembly_motion=MEASUREMENT,
)
SPLITS = dict(supervision="train", play="play", validation="validation", test="test")


def rotors(domain):
    for part in sorted(domain.parts):
        for key, v in sorted(domain.parts[part].items()):
            rotor = v.part
            source = np.r_[v.retained, np.full(len(v.caps), -1, dtype=int)]
            if len(source) != len(rotor.atoms) or len(set(v.removed) & set(v.retained)):
                raise ValueError("Invalid rotor provenance")
            yield dict(
                split="reference",
                part=part,
                teeth=rotor.teeth,
                edit=key,
                source_id=rotor.origin,
                operations=list(v.recipe),
                mass_da=v.manifest()["mass_da"],
                inertia_amu_a2=rotor.inertia,
                atomic_numbers=rotor.atoms.numbers.tolist(),
                positions_angstrom=rotor.atoms.xyz.tolist(),
                edges=rotor.bonds.tolist(),
                source_index=source.tolist(),
                deleted=v.removed.tolist(),
                cap_bond_source=v.caps.tolist(),
            )


def write_parts(path, domain):
    rows = 0
    with pq.ParquetWriter(path, ROTOR, compression="zstd") as writer:
        for item in rotors(domain):
            writer.write_table(pa.Table.from_pylist([item], schema=ROTOR))
            rows += 1
    if rows != 88:
        raise ValueError("Expected 44 shapes for each of the two gears")
    return dict(rows=rows, sha256=digest(path), bytes=path.stat().st_size)


def keys(role, req):
    return dict(
        split=SPLITS[role],
        request_id=fingerprint(req.record()),
        window_id=fingerprint(asdict(req.window)),
        pair=req.window.pair,
    )


def prompts(observations, domain):
    for i, r in enumerate(observations):
        req, w = r.request, r.request.window
        yield dict(
            **keys(r.role, req),
            ordinal=i,
            center_distance_angstrom=w.span,
            center_axial_angstrom=w.axial,
            load_pn_nm=w.load,
            pitch_ps=w.pitch,
            support_nn=req.support,
            goal=req.goal,
            reference_status=r.reference["status"],
            prompt=questions.prompt(req, r.reference),
            legal_codes=[
                [f"{k}{j:02d}" for j in field] for k, field in enumerate(domain.choices(w.pair))
            ],
            target=space.program_codes(r.program) if r.program is not None else None,
            target_utility=r.teacher_utility,
        )


def check_supervision(row, best, score, ref):
    """Preserve stored prompts and winner scores across CPU math libraries."""

    def same_score(saved, computed):
        return (
            math.isfinite(saved)
            and math.isfinite(computed)
            and abs(saved - computed) <= 2 * max(math.ulp(saved), math.ulp(computed))
        )

    if (
        tuple(best) != row.program
        or row.reference != {**ref, "utility": row.reference["utility"]}
        or not same_score(row.reference["utility"], ref["utility"])
        or not same_score(row.teacher_utility, score["utility"])
    ):
        raise ValueError("Changed supervision target")


def label_rows(cfg, domain, folder, observations):
    expected = {obs.request: obs for obs in observations}
    for window, programs, metrics in teachers.read_competitions(cfg, domain, folder):
        for req, best, score, ref in teachers.winners(cfg, window, programs, metrics):
            row = expected.pop(req)
            check_supervision(row, best, score, ref)
            for i, (p, r) in enumerate(zip(programs, metrics, strict=True)):
                rating = space.rerate(r, req.support, req.goal)
                if p == best:
                    rating["utility"] = row.teacher_utility
                elif i == 0:
                    rating["utility"] = row.reference["utility"]
                yield dict(
                    **keys("supervision", req),
                    candidate=i,
                    codes=space.program_codes(p),
                    utility=rating["utility"],
                    admissible=rating["admissible"],
                    chosen=p == best,
                )
    if expected:
        raise ValueError("Unlabeled request")


def verify_measurement(req, vals, step, pitches, where):
    if not np.isfinite(vals["utility"]) or not -1 <= vals["utility"] <= 1.000001:
        raise ValueError("Nonfinite or invalid reward")
    if vals["status"] == "unseated":
        if vals["steps"] or vals["utility"] != -1 or vals["accurate"] or vals["admissible"]:
            raise ValueError("Invalid unseated trial")
        return
    expected = math.ceil(where["pitch_ps"] * (pitches + 0.5 * where["cold_start"]) / step)
    for k, v in where.items():
        if not np.isclose(vals[k], v, atol=1e-10, rtol=1e-10):
            raise ValueError(f"Incorrect condition {k}")
    if (
        vals["steps"] > expected
        or (vals["status"] == "completed" and vals["steps"] != expected)
        or not 0 < vals["dt_ps"] <= step + 1e-12
        or vals["requested_pitches"] != pitches
    ):
        raise ValueError("Inconsistent steps")
    values = {
        k: np.asarray(v if v is not None else np.nan)
        for k, v in vals.items()
        if k not in ("status", "mesh")
    }
    values.update(
        state=np.asarray(kinetic.STATES.index(vals["status"])),
        completion=np.asarray(vals["steps"] / expected),
    )
    score, passed, accurate = kinetic.assess(values, req.support, req.goal)
    if (
        not np.isclose(score, vals["utility"], atol=1e-10, rtol=0)
        or bool(passed) != vals["admissible"]
        or bool(accurate) != vals["accurate"]
    ):
        raise ValueError("Inconsistent trajectory utility")


def runs(
    cfg,
    domain,
    role,
    req,
    candidate,
    attempt,
    method,
    cases,
    *,
    epoch=None,
    opponent=None,
    reward=None,
):
    program = attempt["program"]
    _, mount = domain.build(req.window, program)
    stage = cfg[role]
    step = stage["dt"]
    pitches = stage["pitches"]
    if pitches == "cycle":
        pitches = math.lcm(*(int(s[1:]) for s in req.window.pair.split("-")))
    results = attempt["outcomes"]
    if not results or not np.isclose(
        attempt["utility"], space.robustness(results), atol=1e-12, rtol=0
    ):
        raise ValueError("Changed episode utility")
    follower = int(req.window.pair.split("-")[1][1:])
    identity = keys(role, req)
    for j, (case, obs) in enumerate(zip(cases, results, strict=True)):
        start = case.get("start", 0)
        dx, dz = case.get("span_delta", 0), case.get("axial_delta", 0)
        conditions = dict(
            span_angstrom=mount.span + dx,
            axial_angstrom=mount.axial + dz,
            clock=(mount.clock - start) % follower,
            load_pn_nm=case.get("load_pn_nm", req.load),
            pitch_ps=case.get("pitch_ps", req.pitch),
            sigma_multiplier=case.get("scale", 1.0),
            cold_start=case.get("cold", False),
        )
        verify_measurement(req, obs, step, pitches, conditions)
        clock = conditions.pop("clock")
        yield dict(
            **identity,
            method=method,
            epoch=epoch,
            candidate=candidate,
            opponent=opponent,
            challenge=j,
            codes=space.program_codes(program),
            driver_edit=program[0],
            follower_edit=program[1],
            registration=mount.clock,
            driver_start=start,
            follower_start=clock,
            **conditions,
            spacing_error_angstrom=dx,
            axial_error_angstrom=dz,
            support_nn=req.support,
            goal=req.goal,
            requested_pitches=pitches,
            dt_ps=obs.get("dt_ps", step),
            steps=obs["steps"],
            status=obs["status"],
            reason=obs.get("reason"),
            **{k: obs.get(k) for k in FLOATS},
            accurate=obs["accurate"],
            admissible=obs["admissible"],
            utility=obs["utility"],
            episode_utility=attempt["utility"],
            match_return=reward,
        )


def teaching_runs(cfg, domain, source):
    for window, programs, metrics in teachers.read_competitions(cfg, domain, source):
        req = space.Request(
            window, cfg["supervision"]["support"][0], cfg["supervision"]["goals"][0]
        )
        for i, (p, r) in enumerate(zip(programs, metrics, strict=True)):
            proposal = dict(program=p, utility=r["utility"], outcomes=[r])
            yield from runs(cfg, domain, "supervision", req, i, proposal, "sample", [{}])


def validation_runs(cfg, domain, source):
    for phase in ("sft", "rl"):
        for epoch in range(cfg[phase]["epochs"] + 1):
            rows = teachers.load(source / phase / f"validation-{epoch}.json")
            for row in rows:
                req = space.Request.read(row["request"])
                (attempt,) = row["attempts"]
                yield from runs(
                    cfg,
                    domain,
                    "validation",
                    req,
                    0,
                    attempt,
                    phase,
                    row["conditions"],
                    epoch=epoch,
                )


def play_runs(cfg, domain, root):
    from nanollm.posttrain.arena import duel

    signature = digest(root / "rl/recipe.json")
    n = cfg["rl"]["rivals"]
    for file in sorted((root / "rl/matches").glob("match-*.json")):
        data = teachers.load(file)
        rows = data["episodes"]
        indices = [r["index"] for r in rows]
        proposals = [[a["program"] for a in row["attempts"]] for row in rows]
        (epoch,) = [
            e
            for e in range(cfg["rl"]["epochs"])
            if fingerprint(dict(inputs=signature, epoch=e, indices=indices, proposals=proposals))
            == data["key"]
        ]
        for row in rows:
            req = space.Request.read(row["request"])
            attempts = row["attempts"]
            left, right = np.split(np.array([a["utility"] for a in attempts]), 2)
            returns = np.concatenate(duel(left, right))
            for i, attempt in enumerate(attempts):
                yield from runs(
                    cfg,
                    domain,
                    "play",
                    req,
                    i,
                    attempt,
                    "policy" if i < n else "opponent",
                    row["conditions"],
                    epoch=epoch + 1,
                    opponent=(i + n) % (2 * n),
                    reward=float(returns[i]),
                )


def heldout_runs(cfg, domain, root, requests, choice):
    from nanollm.synthesis import final, select

    base = root / "test"
    report = teachers.load(base / "results.json")
    proof = teachers.load(base / "recipe.json")
    key = digest(base / "recipe.json")
    if (
        report["choice"] != choice
        or report["recipe"] != key
        or proof["choice"] != choice
        or report["requests"] != len(requests)
        or proof["methods"] != list(final.METHODS)
        or proof["requests"] != digest(root / "questions/test.json")
    ):
        raise ValueError("Changed held-out decisions")
    specs = [r.request for r in requests]
    proposals = []
    trial_count = 0
    for name, sha in sorted(report["runs"]["files"].items()):
        if Path(name).name != name or not name.startswith("block-") or not name.endswith(".json"):
            raise ValueError("Invalid test filename")
        path = base / name
        data = teachers.load(path)
        rows = data["rows"]
        moves = [[p["program"] for p in r["attempts"]] for r in rows]
        ids = [r["index"] for r in rows]
        if (
            digest(path) != sha
            or data["sha256"] != fingerprint(rows)
            or data["inputs"] != fingerprint(dict(key=key, indices=ids, programs=moves))
        ):
            raise ValueError("Changed held-out measurements")
        for row, programs in zip(rows, moves, strict=True):
            index = len(proposals)
            select.check_episode(row, specs, cfg, "test", index, 0)
            proposals.append(programs)
            for i, (method, attempt) in enumerate(zip(final.METHODS, row["attempts"], strict=True)):
                yield from runs(
                    cfg, domain, "test", specs[index], i, attempt, method, row["conditions"]
                )
                trial_count += len(row["conditions"])
    if (
        len(proposals) != len(requests)
        or proof["programs"] != fingerprint(proposals)
        or trial_count != report["runs"]["attempted"]
    ):
        raise ValueError("Wrong final program count")


def catalog(cfg, counts, complete):
    earlier = set(["train", "play", "validation"])
    expected = dict(
        assembly_parts={"reference": 88},
        assembly_prompts={split: counts[split] for split in sorted(earlier)},
        assembly_scores={"train": counts["train"] * cfg["supervision"]["programs"]},
        assembly_motion={
            "train": len(cfg["training_pairs"])
            * cfg["supervision"]["windows_per_pair"]
            * cfg["supervision"]["programs"]
        },
    )
    if complete:
        expected["assembly_prompts"]["test"] = counts["test"]
        expected["assembly_motion"].update(
            validation=counts["validation"]
            * (cfg["sft"]["epochs"] + cfg["rl"]["epochs"] + 2)
            * (1 + cfg["validation"]["stresses"]),
            play=counts["play"]
            * cfg["rl"]["epochs"]
            * 2
            * cfg["rl"]["rivals"]
            * (cfg["play"]["stresses"] + 1),
            test=counts["test"] * 7 * (cfg["test"]["stresses"] + 1),
        )
    return expected


def build(root, dest, cfg, *, complete=True):
    if dest.exists():
        raise FileExistsError("Choose a fresh table folder")
    domain = space.Domain()
    roles = questions.ROLES if complete else questions.ROLES[:-1]
    choice = None
    if complete:
        from nanollm.synthesis import select

        choice = select.verify(root, cfg)
    receipts = {}
    seen = set()
    rows = {}
    for role in roles:
        lock = root / "locked.json" if role == "test" else None
        partition = questions.read(cfg, domain, root / "questions", role, lock=lock)
        recipe = teachers.load(root / "questions" / (role + ".json"))
        receipts[role] = recipe
        if recipe["receipt"]["reference"] != digest(REFERENCE):
            raise ValueError("Changed Moore geometry")
        windows = {r.request.window for r in partition}
        if not windows or windows & seen:
            raise ValueError("Missing partition or repeated window")
        seen.update(windows)
        rows[SPLITS[role]] = partition
    for key in cfg["training_pairs"]:
        if (
            digest(root / "teachers" / key / "manifest.json")
            != receipts["supervision"]["teachers"][key]
        ):
            raise ValueError("Incorrect teacher manifest")
    counts = {k: len(v) for k, v in rows.items()}
    expected = catalog(cfg, counts, complete)
    proofs = {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".assembly-") as scratch:
        folder = Path(scratch) / "tables"
        folder.mkdir()

        def add(name, split, data):
            path = folder / (name + "-" + split + ".parquet")
            info = (
                write_parts(path, domain)
                if name == "assembly_parts"
                else write(path, data, SCHEMAS[name])
            )
            if info["rows"] != expected[name][split]:
                raise ValueError("Incomplete assembly partition")
            proofs[path.name] = dict(config=name, split=split, **info)
            print(path.name, info["rows"], flush=True)

        store_contexts(root, folder, cfg, receipts, choice)
        add("assembly_parts", "reference", None)
        for split, records in rows.items():
            add("assembly_prompts", split, prompts(records, domain))
        add("assembly_scores", "train", label_rows(cfg, domain, root / "teachers", rows["train"]))
        add("assembly_motion", "train", teaching_runs(cfg, domain, root / "teachers"))
        if complete:
            add("assembly_motion", "play", play_runs(cfg, domain, root))
            add("assembly_motion", "validation", validation_runs(cfg, domain, root))
            add("assembly_motion", "test", heldout_runs(cfg, domain, root, rows["test"], choice))
        report = dict(
            version="assembly-tables-v1",
            complete=complete,
            decision=choice,
            counts=expected,
            settings=cfg,
            source=digest(REFERENCE),
            file_sha256=digest(Path(__file__)),
            questions=receipts,
            files=proofs,
            training=teachers.load(root / "teachers/recipe.json"),
            fitting=teachers.load(root / "sft/recipe.json") if complete else None,
            test_recipe=teachers.load(root / "test/recipe.json") if complete else None,
        )
        atomic_json(folder / "manifest.json", report)
        folder.rename(dest)
    return report


def store_contexts(root, folder, cfg, receipts, choice):
    """Keep the exact inputs used to cache hidden states, apart from the training tables."""
    dest = folder / "inputs"
    dest.mkdir()
    atomic_json(dest / "config.json", cfg)
    if choice:
        shutil.copyfile(root / "locked.json", dest / "locked.json")
    for role in receipts:
        for suffix in ("json", "parquet"):
            file = f"{role}.{suffix}"
            shutil.copyfile(root / "questions" / file, dest / file)
    validate_contexts(dest, cfg, receipts, choice)


def validate_contexts(folder, cfg, receipts, choice):
    roles = list(questions.ROLES)
    if not choice:
        roles.remove("test")
    if (
        set(receipts) != set(roles)
        or teachers.load(folder / "config.json") != cfg
        or choice
        and teachers.load(folder / "locked.json") != choice
    ):
        raise ValueError("Changed assembly input selection")
    names = ["config.json"] + (["locked.json"] if choice else [])
    for role in roles:
        proof = receipts[role]
        path = folder / (role + ".parquet")
        if (
            teachers.load(folder / (role + ".json")) != proof
            or proof["settings"] != fingerprint(cfg)
            or proof["role"] != role
            or proof["lock"] != (digest(folder / "locked.json") if role == "test" else None)
            or digest(path) != proof["sha256"]
            or pq.ParquetFile(path).metadata.num_rows != proof["count"]
        ):
            raise ValueError("Mismatched archived assembly inputs")
        names.extend([role + ".parquet", role + ".json"])
    return names


def add_release(package, folder, reference):
    meta = folder / "manifest.json"
    info = json.loads(meta.read_bytes())
    counts = {SPLITS[r]: q["count"] for r, q in info["questions"].items()}
    complete = info["complete"]
    expected = catalog(info["settings"], counts, complete)
    if (
        info["version"] != "assembly-tables-v1"
        or info["source"] != digest(reference)
        or bool(info["decision"]) != complete
        or expected != info["counts"]
    ):
        raise ValueError("Incorrect assembly snapshot or source")
    pending = {(name, split) for name, labels in expected.items() for split in labels}
    for key, record in info["files"].items():
        cfg, split = record["config"], record["split"]
        if (cfg, split) not in pending or key != cfg + "-" + split + ".parquet":
            raise ValueError("Unexpected assembly partition")
        path = folder / key
        table = pq.ParquetFile(path)
        if (
            table.schema_arrow != SCHEMAS[cfg]
            or set(table.read(columns=["split"])["split"].to_pylist()) != {split}
            or record["rows"] != expected[cfg][split]
            or path.stat().st_size != record["bytes"]
        ):
            raise ValueError("Invalid assembly rows or schema")
        package.table(cfg, split, path, rows=record["rows"], sha256=record["sha256"])
        pending.remove((cfg, split))
    if pending:
        raise ValueError("Missing assembly partitions")
    names = validate_contexts(
        folder / "inputs", info["settings"], info["questions"], info["decision"]
    )
    for name in names:
        package.add(folder / "inputs" / name, "provenance/assembly-inputs/" + name)
    package.add(meta, "provenance/assembly.json")
