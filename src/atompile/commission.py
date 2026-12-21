"""Reusable sensor prompts, all motor alternatives and the actual sampled games."""

from __future__ import annotations

import math
import shutil
import tempfile
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.mechanics import EV_TO_PN_NM
from nanollm.transmission import commission as trial
from nanollm.transmission import commission_choices as policy
from nanollm.transmission import radial

from . import commission_report, coupled, large_motor
from .fetch import atomic_json, digest
from .integrated import same
from .torque import close

ROOT = Path("artifacts/atompile/commission")
REPORT = Path("reports/commission.json")
TEXT, INT, FLOAT, FLAG = pa.string(), pa.int32(), pa.float64(), pa.bool_()
SPLIT = dict(supervision="train", play="play", validation="validation", test="test")
PROOF = ("recipe.json", "fit.json", "sealed.json", "duels.json", "designer.json")
PROMPT = pa.schema(
    dict(
        split=TEXT,
        setup=INT,
        prompt=TEXT,
        actions=pa.list_(TEXT),
        answer=TEXT,
        span_angstrom=FLOAT,
        axial_angstrom=FLOAT,
        load_pn_nm=INT,
        observation_sha256=TEXT,
    )
)
GAME = pa.schema(
    dict(
        epoch=INT,
        setup=INT,
        match=INT,
        left=TEXT,
        right=TEXT,
        opponent=INT,
        left_utility=FLOAT,
        right_utility=FLOAT,
        reward=FLOAT,
    )
)
MOTION = pa.schema(
    dict(
        split=TEXT,
        setup=INT,
        mode=TEXT,
        code=TEXT,
        driver_edit=INT,
        follower_edit=INT,
        start=INT,
        sigma_multiplier=FLOAT,
        load_pn_nm=INT,
        pitch_ps=INT,
        support_nn=INT,
        utility=FLOAT,
        sha256=TEXT,
        span_angstrom=FLOAT,
        axial_angstrom=FLOAT,
        clock=INT,
        requested_steps=INT,
        dt_ps=FLOAT,
        cold=FLAG,
        pitches=INT,
        ratio=FLOAT,
        torque_pn_nm=FLOAT,
        gain=FLOAT,
        ideal_work_ev=FLOAT,
        **dict.fromkeys((*coupled.CONFIG, *coupled.RESULTS), FLOAT),
        status=TEXT,
        reason=TEXT,
        steps=INT,
        admissible=FLAG,
        failures=pa.list_(TEXT),
        credit=FLOAT,
    )
)
SCHEMA = dict(commission_prompts=PROMPT, commission_motion=MOTION, commission_duels=GAME)
SIZE = {
    "commission_prompts": dict(train=128, play=96, validation=32, test=64),
    "commission_motion": dict(train=2432, play=1824, validation=608, test=1792),
    "commission_duels": dict(play=12288),
}


def paths():
    for table, counts in SIZE.items():
        for split, n in counts.items():
            yield table, split, n, f"{table}-{split}.parquet"


def record(spec, key, d):
    role, i, mode, code = key
    move, start, pt, _ = trial.request(spec, key)
    return dict(
        split=SPLIT[role],
        setup=i,
        mode=mode,
        code=code,
        driver_edit=move[0],
        follower_edit=move[1],
        start=start,
        sigma_multiplier=pt.scale,
        load_pn_nm=pt.loads[0],
        pitch_ps=pt.pitch_ps,
        support_nn=pt.support_nn,
        utility=trial.utility(d),
        sha256=trial.fingerprint(d),
        **{k: d.get(k) for k in MOTION.names[MOTION.names.index("span_angstrom") :]},
    )


def recover(spec, key, row, parts):
    """Restore the original types, including missing measurements and initialization failures."""
    move, _, pt, n = trial.request(spec, key)
    d = {k: row[k] for k in MOTION.names[MOTION.names.index("span_angstrom") :]}
    d["version"] = "torque-and-support-v1"
    d["request"] = dict(asdict(pt), loads=list(pt.loads))
    if d["status"] == "unseated":
        for field in coupled.RESULTS:
            if d.pop(field) is not None:
                raise ValueError("Unexpected result for an unseated drive")
    elif d.pop("reason") is not None:
        raise ValueError("Reason on a seated pair")
    trial.verify(spec, key, d)
    if row != record(spec, key, d):
        raise ValueError("Reconstructed trial, hash, or program differs")
    a = parts["S16", move[0]]
    b = parts["S32", move[1]]
    close(d["driver_inertia_ev_ps2"], a["inertia"])
    close(d["follower_inertia_ev_ps2"], b["inertia"])
    rate = math.copysign(math.tau / (16 * pt.pitch_ps), pt.loads[0])
    close(d["target_driver_rad_ps"], rate)
    close(d["drag_ev_ps"], abs(pt.loads[0] / (0.5 * rate)) / EV_TO_PN_NM)
    close(d["stroke_angstrom"], radial.STROKE)
    close(d["mass_ev_ps2_a2"], b["mass"])
    close(d["centroid_offset_angstrom"], b["offset"])
    close(d["spring_ev_a2"], d["stiffness_n_m"] / radial.TO_NEWTON_PER_METER)
    close(d["damping_ev_ps_a2"], 2 * d["damping_ratio"] * math.sqrt(b["mass"] * d["spring_ev_a2"]))
    close(d["ideal_work_ev"], abs(pt.loads[0]) * math.tau * n / 32 / EV_TO_PN_NM)
    return d


def questions(spec, dataset, lookup):
    for role in trial.ROLES:
        for c in spec["windows"][role]:
            i = c["window"]
            obs = lookup[role, i, "read", "111"]
            answer = None
            if role == "supervision":
                u = dataset.rewards[role][i]
                if u.max() > u.min():
                    answer = trial.CODES[int(u.argmax())]
            yield dict(
                split=SPLIT[role],
                setup=i,
                actions=list(trial.CODES),
                answer=answer,
                prompt=policy.prompt(c, obs),
                span_angstrom=c["span"],
                axial_angstrom=c["axial"],
                load_pn_nm=c["load"],
                observation_sha256=trial.fingerprint(obs),
            )


def matches(games, rewards):
    remaining = {(k + 1, i) for k in range(8) for i in range(96)}
    for g in games:
        k = g["epoch"]
        i = g["window"]
        if (k, i) not in remaining or len(g["left"]) != 16:
            raise ValueError("Unexpected duel group")
        remaining.remove((k, i))
        for j, (a, b, h, r) in enumerate(
            zip(g["left"], g["right"], g["opponent"], g["reward"], strict=True)
        ):
            if (
                not all(type(x) is int for x in (a, b, h))
                or min(a, b) < 0
                or max(a, b) >= len(trial.CODES)
                or not -1 <= h < k
            ):
                raise ValueError("Invalid program or opponent")
            x, y = map(float, rewards[i, [a, b]])
            delta = x - y
            expected = 0.5 * (((x > y) - (x < y)) + math.tanh(3 * delta))
            if not math.isclose(r, expected, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("Invalid payoff")
            yield dict(
                epoch=k,
                setup=i,
                match=j,
                left=trial.CODES[a],
                right=trial.CODES[b],
                opponent=h,
                left_utility=x,
                right_utility=y,
                reward=r,
            )
    if remaining:
        raise ValueError("Incomplete self-play")


def scores(spec, lookup):
    prompts = {}
    rewards = {}
    for role in trial.ROLES:
        windows = spec["windows"][role]
        prompts[role] = [
            policy.prompt(c, lookup[role, c["window"], "read", "111"]) for c in windows
        ]
        if role != "test":
            rewards[role] = np.array(
                [
                    [trial.utility(lookup[role, i, "warm", code]) for code in trial.CODES]
                    for i in range(len(windows))
                ]
            )
    fixed = trial.CODES[int(rewards["supervision"].mean(0).argmax())]
    proofs = {
        "/".join(map(str, key)): trial.fingerprint(lookup[key])
        for key in trial.schedule(spec, False)
    }
    return policy.Data(prompts, rewards, proofs, fixed)


def check(folder, *, parts=large_motor.PARTS, external=None, create=False):
    spec, fit, seal, games, design = [trial.read(folder / x) for x in PROOF]
    provenance = {k: digest(folder / k) for k in PROOF}
    p = trial.plan()
    if (
        p != spec["plan"]
        or spec["windows"] != {r: trial.windows(p, r) for r in trial.ROLES}
        or fit["recipe"] != provenance["recipe.json"]
        or seal["recipe"] != fit["recipe"]
        or seal["fit"] != provenance["fit.json"]
        or fit["duels"] != provenance["duels.json"]
        or seal["designer"] != provenance["designer.json"]
        or design["choice"]["format"] != p["version"]
        or design["choice"]["fit"] != seal["fit"]
        or design["choice"]["recommended"] != fit["choice"]["recommended"]
    ):
        raise ValueError("Changed reference data or training receipts")
    dims = large_motor.dimensions(parts)
    tables = {}
    raw = defaultdict(list)
    for table, split, n, name in paths():
        src = folder / name
        reader = pq.ParquetFile(src)
        if reader.metadata.num_rows != n or not reader.schema_arrow.equals(SCHEMA[table]):
            raise ValueError("Bad schema or incomplete commissioning export")
        rows = reader.read().to_pylist()
        if any(r.get("split", split) != split for r in rows):
            raise ValueError("Incorrect split")
        raw[table].extend(rows)
        tables[name] = dict(rows=n, sha256=digest(src))
    rows = raw["commission_motion"]
    lookup = {}
    roles = {v: k for k, v in SPLIT.items()}
    valid = {k for test in (False, True) for k in trial.schedule(spec, test)}
    for r in rows:
        key = roles[r["split"]], r["setup"], r["mode"], r["code"]
        if key not in valid:
            raise ValueError("Extra or duplicate trial")
        valid.remove(key)
        lookup[key] = recover(spec, key, r, dims)
    if valid:
        raise ValueError("Missing measurements")
    data = scores(spec, lookup)
    policy.check_predictions(seal, data, fit)
    if raw["commission_prompts"] != list(questions(spec, data, lookup)):
        raise ValueError("Changed sensor reading or teacher")
    if raw["commission_duels"] != list(matches(games, data.rewards["play"])):
        raise ValueError("Different self-play outcomes")
    report = commission_report.summarize(spec, rows, fit, seal)
    if create:
        atomic_json(folder / "report.json", report)
    saved = trial.read(folder / "report.json")
    if not same(report, saved) or external is not None and trial.read(external) != saved:
        raise ValueError("Changed commissioning report")
    provenance["report.json"] = digest(folder / "report.json")
    manifest = dict(
        tables=tables, provenance=provenance, parts=digest(parts / "large_parts.parquet")
    )
    if create:
        atomic_json(folder / "manifest.json", manifest)
    if trial.read(folder / "manifest.json") != manifest:
        raise ValueError("Incorrect commission manifest")
    return saved


def tables(spec, lookup, games):
    data = scores(spec, lookup)
    outputs = defaultdict(list)
    for key, d in lookup.items():
        outputs["commission_motion", SPLIT[key[0]]].append(record(spec, key, d))
    for question in questions(spec, data, lookup):
        outputs["commission_prompts", question["split"]].append(question)
    outputs["commission_duels", "play"] = list(matches(games, data.rewards["play"]))
    return outputs


def build(root=trial.ROOT, dest=ROOT, model=policy.MODEL):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    spec = trial.read(root / "recipe.json")
    stamp = digest(root / "recipe.json")
    seal = policy.locked(root, spec, stamp, model=model)
    lookup = {
        k: trial.result(root, k, spec, stamp, seal if test else None)
        for test in (False, True)
        for k in trial.schedule(spec, test)
    }
    outputs = tables(spec, lookup, trial.read(root / "duels.json"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "commission"
        folder.mkdir()
        for name in PROOF:
            shutil.copyfile((model if name == "designer.json" else root) / name, folder / name)
        for table, split, _, name in paths():
            pq.write_table(
                pa.Table.from_pylist(outputs[table, split], schema=SCHEMA[table]),
                folder / name,
                compression="zstd",
            )
        report = check(folder, create=True)
        folder.rename(dest)
    return report


def add_release(package, folder, parts):
    check(folder, parts=parts, external=REPORT)
    info = trial.read(folder / "manifest.json")
    for table, split, _, name in paths():
        package.table(table, split, folder / name, **info["tables"][name])
    for name in (*info["provenance"], "manifest.json"):
        package.add(
            folder / name, "provenance/commission/" + name, sha256=info["provenance"].get(name)
        )
