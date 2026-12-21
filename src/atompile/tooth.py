"""Audit and package the separate tooth-editing case study as machine-readable tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import league, tournament
from nanollm.gears.compliance import bushing_mask

from .fetch import atomic_json, digest

INT, REAL, TEXT, BOOL = pa.int32(), pa.float64(), pa.string(), pa.bool_()
EDIT = pa.schema(
    dict(
        split=TEXT,
        source_sha256=TEXT,
        rotor=TEXT,
        part=TEXT,
        teeth=INT,
        edit=INT,
        operations=pa.list_(TEXT),
        atomic_numbers=pa.list_(pa.int8()),
        positions_angstrom=pa.list_(pa.list_(REAL, 3)),
        edges=pa.list_(pa.list_(INT, 2)),
        assembly_index=pa.list_(INT),
        cap_bond_source=pa.list_(pa.list_(INT, 2)),
        deleted_assembly_indices=pa.list_(INT),
        bushing=pa.list_(BOOL),
        mass_da=REAL,
        inertia_amu_a2=REAL,
        radius_angstrom=REAL,
        center_change_angstrom=REAL,
        min_cap_hh_angstrom=REAL,
        min_cap_nonbond_hc_angstrom=REAL,
    )
)
FLOATS = (
    "elapsed_ps",
    "initial_phase_teeth",
    "ratio_fraction",
    "peak_phase_teeth",
    "phase_std_teeth",
    "min_r_over_sigma",
    "peak_reaction_nn",
    "peak_motor_torque_pn_nm",
    "rms_motor_torque_pn_nm",
    "positive_work_ev",
    "net_work_ev",
    "load_work_ev",
    "delta_energy_ev",
    "energy_error_ev",
    "energy_error_fraction",
    "delivery_fraction",
)
CASES = pa.schema(
    dict(
        split=TEXT,
        recipe_sha256=TEXT,
        arm=TEXT,
        seed=INT,
        epoch=INT,
        episode=INT,
        opponent=INT,
        challenge=INT,
        driver_edit=INT,
        follower_edit=INT,
        span_angstrom=REAL,
        axial_angstrom=REAL,
        registration=REAL,
        start_tooth=INT,
        spacing_error_angstrom=REAL,
        axial_error_angstrom=REAL,
        load_pn_nm=REAL,
        pitch_ps=REAL,
        sigma_multiplier=REAL,
        cold_start=BOOL,
        dt_ps=REAL,
        requested_pitches=INT,
        support_nn=REAL,
        status=TEXT,
        reason=TEXT,
        steps=INT,
        **dict.fromkeys(FLOATS, REAL),
        accurate=BOOL,
        admissible=BOOL,
        utility=REAL,
        episode_utility=REAL,
        match_return=REAL,
    )
)


def rotor_rows(arena):
    source = arena.source
    fixed = bushing_mask(source)
    start = 0
    for name, choices, original in (
        ("driver", arena.a, source.driver_ids),
        ("follower", arena.b, source.follower_ids),
    ):
        mask = fixed[start : start + len(original)]
        start += len(original)
        for edit, variant in choices.items():
            part = variant.part
            checks = variant.manifest()
            ids = np.r_[original[variant.retained], np.full(len(variant.caps), -1, int)]
            if len(ids) != len(part.atoms):
                raise ValueError("Lost site mapping")
            yield dict(
                split="reference",
                source_sha256=source.report["source_sha256"],
                rotor=name,
                part=part.key,
                teeth=part.teeth,
                edit=edit,
                operations=list(variant.recipe),
                atomic_numbers=part.atoms.numbers.tolist(),
                positions_angstrom=part.atoms.xyz.tolist(),
                edges=part.bonds.tolist(),
                assembly_index=ids.tolist(),
                cap_bond_source=original[variant.caps].tolist(),
                deleted_assembly_indices=original[variant.removed].tolist(),
                bushing=variant.fixed(mask).tolist(),
                mass_da=checks["mass_da"],
                inertia_amu_a2=part.inertia,
                radius_angstrom=part.radius,
                center_change_angstrom=checks["center_change_angstrom"],
                min_cap_hh_angstrom=checks.get("min_new_hh"),
                min_cap_nonbond_hc_angstrom=checks.get("min_new_nonbond_hc"),
            )


def read(path):
    return json.loads(path.read_bytes())


def metrics(path, identity, work):
    record = read(path)
    values = record["metrics"]
    if (
        len(values) != len(work)
        or record["arguments"] != tournament.fingerprint(dict(identity=identity, work=work))
        or record["sha256"] != tournament.fingerprint(values)
    ):
        raise ValueError(f"Input or measurements changed for {path}")
    return values


def episode(
    cfg,
    signature,
    arm,
    stage,
    move,
    conditions,
    values,
    idx,
    *,
    seed=None,
    epoch=None,
    reward=None,
    refine=False,
):
    plan = cfg[stage]
    a, b, span, axial, reg = move
    refs = cfg["duty"]
    score = league.utility(values) if not refine else None
    for j, (case, m) in enumerate(zip(conditions, values, strict=True)):
        if m["admissible"] and not m["accurate"] or not -1 <= m["utility"] <= 1:
            raise ValueError("Invalid motion score")
        yield dict(
            split="refinement" if refine else stage,
            recipe_sha256=signature,
            arm=arm,
            seed=seed,
            epoch=epoch,
            episode=idx,
            opponent=idx ^ 1 if stage == "training" else None,
            challenge=j,
            driver_edit=a,
            follower_edit=b,
            span_angstrom=span,
            axial_angstrom=axial,
            registration=reg,
            start_tooth=case["start"],
            spacing_error_angstrom=case.get("span_delta", 0),
            axial_error_angstrom=case.get("axial_delta", 0),
            load_pn_nm=case.get("load_pn_nm", refs["load"]),
            pitch_ps=case.get("pitch_ps", refs["pitch"]),
            sigma_multiplier=case.get("scale", 1),
            cold_start=case.get("cold", False),
            dt_ps=plan["dt"] * (0.5 if refine else 1),
            requested_pitches=plan["pitches"],
            support_nn=refs["support"],
            status=m["status"],
            reason=m.get("reason"),
            steps=m["steps"],
            **{k: m.get(k) for k in FLOATS},
            accurate=m["accurate"],
            admissible=m["admissible"],
            utility=m["utility"],
            episode_utility=score,
            match_return=reward,
        )


def replay_train(root, arena, signature, arm):
    cfg, plan = arena.cfg, arena.cfg["training"]
    folder = root / arm
    report = read(folder / "training.json")
    if report["identity"] != [signature, arm]:
        raise ValueError("Trial identity mismatch")
    for seed in plan["seeds"]:
        pol = league.Policy(cfg, arena.codes, arm)
        records = report["curves"][str(seed)]
        if len(records) != plan["rounds"]:
            raise ValueError("Incomplete fit")
        for epoch, row in enumerate(records):
            moves, indices = pol.propose(seed, epoch)
            tests = league.challenges(cfg, "training", seed=seed, epoch=epoch)
            work = [
                (move, c, "training", False) for i, move in enumerate(moves) for c in tests[i // 2]
            ]
            path = folder / f"train-{seed}-{epoch:03d}.json"
            if row["proposals"] != moves or row["digest"] != digest(path):
                raise ValueError("Training choices or motion record changed")
            samples = metrics(path, [signature, arm], work)
            n = len(tests[0])
            groups = [samples[j : j + n] for j in range(0, len(samples), n)]
            score = [league.utility(group) for group in groups]
            reward = pol.feedback(indices, score, epoch + 1)
            if (
                score != row["score"]
                or not np.allclose(reward, row["returns"])
                or not all(
                    np.allclose(a, b)
                    for a, b in zip(pol.probabilities(), row["policies"], strict=True)
                )
            ):
                raise ValueError("Failed to replay self-play")
            for i, move in enumerate(moves):
                yield from episode(
                    cfg,
                    signature,
                    arm,
                    "training",
                    move,
                    tests[i // 2],
                    groups[i],
                    i,
                    seed=seed,
                    epoch=epoch + 1,
                    reward=float(reward[i]),
                )


def replay_selection(root, arena, signature, arm, stage):
    cfg = arena.cfg
    folder = root / arm
    report = read(folder / (stage + ".json"))
    panel = league.challenges(cfg, stage)
    previous = "training" if stage == "qualification" else "qualification"
    expected = [
        v["program"] for v in read(folder / (previous + ".json"))["records"][: cfg[stage]["count"]]
    ]
    if (
        report["conditions"] != panel
        or report["identity"] != [signature, arm]
        or sorted(expected) != sorted(item["program"] for item in report["records"])
    ):
        raise ValueError("Unexpected qualification or selection results")
    for row in report["records"]:
        move = row["program"]
        i = expected.index(move)
        work = [(move, c, stage, False) for c in panel]
        path = folder / f"{stage}-{i:03d}.json"
        values = metrics(path, [signature, arm], work)
        if digest(path) != row["digest"] or league.utility(values) != row["utility"]:
            raise ValueError("Changed selection measurements")
        yield from episode(cfg, signature, arm, stage, move, panel, values, i)


def replay_test(root, arena, signature, refine):
    cfg = arena.cfg
    outcome = read(root / "results.json")
    decision = read(root / "locked.json")
    identity = digest(root / "locked.json")
    panel = league.challenges(cfg, "evaluation")
    if (
        outcome["lock"] != identity
        or outcome["conditions"] != panel
        or decision["signature"] != signature
    ):
        raise ValueError("Changed evaluation configuration")
    if refine:
        panel = panel[: cfg["evaluation"]["refine_count"]]
    for i, (arm, rec) in enumerate(outcome["results"].items()):
        if not arm.replace("_", "").isalnum():
            raise ValueError("Unrecognized arm")
        move = rec["program"]
        if arm in decision["selected"] and move != decision["selected"][arm]["program"]:
            raise ValueError("Evaluation does not match locked proposal")
        path = root / (("refined-" if refine else "holdout-") + arm + ".json")
        work = [(move, c, "evaluation", refine) for c in panel]
        values = metrics(path, identity, work)
        if values != rec["half_step" if refine else "measurements"]:
            raise ValueError("Changed evaluation results")
        yield from episode(cfg, signature, arm, "evaluation", move, panel, values, i, refine=refine)


def write(path, records, schema):
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(".partial")
    count = 0
    with pq.ParquetWriter(temp, schema, compression="zstd") as stream:
        batch = []
        for row in records:
            batch.append(row)
            count += 1
            if len(batch) >= (4 if schema == EDIT else 2048):
                stream.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch.clear()
        if batch:
            stream.write_table(pa.Table.from_pylist(batch, schema=schema))
    if not count or pq.ParquetFile(temp).metadata.num_rows != count:
        raise ValueError("Missing site or game data")
    temp.replace(path)
    return dict(rows=count, sha256=digest(path), bytes=path.stat().st_size)


def build_tables(root: Path, dest: Path):
    recipe = read(root / "recipe.json")
    cfg = recipe["plan"]
    signature = digest(root / "recipe.json")
    if recipe != tournament.version(cfg):
        raise ValueError("Reconstruct these tables using the recorded simulator build")
    arena = tournament.Arena(cfg)
    if arena.describe() != read(root / "actions.json"):
        raise ValueError("Different CAD actions")
    if not (root / "locked.json").is_file() or not (root / "results.json").is_file():
        raise ValueError("Wait until selection and evaluation are complete")
    tournament.lock(root, cfg, signature)
    dest.mkdir(exist_ok=False, parents=True)
    files = {}
    files["rotors"] = write(dest / "rotors.parquet", rotor_rows(arena), EDIT)
    files["training"] = write(
        dest / "training.parquet",
        (r for arm in cfg["arms"] for r in replay_train(root, arena, signature, arm)),
        CASES,
    )
    for stage in ("qualification", "selection"):
        files[stage] = write(
            dest / (stage + ".parquet"),
            (
                r
                for arm in cfg["arms"]
                for r in replay_selection(root, arena, signature, arm, stage)
            ),
            CASES,
        )
    for refine in (False, True):
        key = "refinement" if refine else "evaluation"
        files[key] = write(
            dest / (key + ".parquet"), replay_test(root, arena, signature, refine), CASES
        )
    proof = dict(
        recipe=recipe,
        recipe_sha256=signature,
        decision=read(root / "locked.json"),
        lock_sha256=digest(root / "locked.json"),
        files=files,
    )
    atomic_json(dest / "manifest.json", proof)
    return files
