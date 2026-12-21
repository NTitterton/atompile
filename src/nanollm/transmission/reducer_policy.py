"""Seal predictions independently of any full-cycle data, then run resumable measurements."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

from atompile import coupled as audit
from atompile.fetch import atomic_json, digest
from atompile.torque import close
from nanollm import replay
from nanollm.library import ranking
from nanollm.mechanics import EV_TO_PN_NM

from . import radial
from . import reducer as r


def receipt(root, observations):
    """Recover the three recommended policies from their per-measurement token probabilities."""
    plan = r.config()
    actions = r.menus(plan)
    menus = replay.groups(actions)
    roles = {}
    lineage = {}
    for role in plan["roles"]:
        folder = root / "predictions" / role
        meta = r.read(folder / "assembly.json")
        choice = meta["choice"]
        model = (meta["model"], meta["revision"])
        if (
            meta["format"] != "assembly-v1"
            or model[0] != "gpt-oss"
            or model != (choice["model"], choice["revision"])
            or ("archive" in choice) != (role != "assembly")
            or ("plan" in choice.get("tables", {})) != (role == "motor")
            or role != "assembly"
            and (choice["origin"], *model) != lineage["assembly"]
        ):
            raise ValueError("Wrong policy lineage")
        checkpoint = choice["recommended"]
        lineage[role] = (choice["alternatives"][checkpoint]["sha256"], *model)
        manifest = digest(folder / "assembly.json")
        weights = meta["files"]["adapter_model.safetensors"]
        indices = []
        files = []
        for i, entry in enumerate(observations["observations"]):
            path = folder / f"{i:02d}.json"
            rec = replay.Recorded.open(path, "assembly", entry["request"])
            data = rec.data
            if (
                (data["model"], data["revision"]) != model
                or data["checkpoint"] != checkpoint
                or data["adapter_sha256"] != manifest
                or data["weights_sha256"] != weights
            ):
                raise ValueError("Wrong adapter in recording")
            fields = rec.validate(entry["prompt"], menus)
            table = ranking.distribution(actions, [v["logp"] for v in fields], observations["menu"])
            indices.append(ranking.best(table))
            files.append(digest(path))
        roles[role] = dict(
            checkpoint=checkpoint,
            adapter_sha256=manifest,
            weights_sha256=weights,
            records=files,
            choices=indices,
        )
    return dict(plan=r.LOCK, observations=r.fingerprint(observations), roles=roles)


def predict(root, models, motor):
    """A single GPT-OSS session supplies all 192 predictions."""
    from nanollm.session import DesignSession

    data = r.check_observations(root)
    plan = r.config()
    menus = replay.groups(r.menus(plan))
    if (root / "trials").exists():
        raise ValueError("Do not change predictions after beginning full trials")
    with DesignSession(models, motor_path=motor) as session:
        for role in plan["roles"]:
            designer = session[role]
            manifest = session.directory(role) / "assembly.json"
            folder = root / "predictions" / role
            # Keep the original JSON bytes. The model manifest is part of the hashed input.
            target = folder / "assembly.json"
            folder.mkdir(exist_ok=True, parents=True)
            if not target.exists():
                with target.open("xb") as stream:
                    stream.write(manifest.read_bytes())
            if digest(manifest) != digest(target):
                raise ValueError("Cannot resume with different weights")
            for i, entry in enumerate(data["observations"]):
                path = folder / f"{i:02d}.json"
                if not path.exists():
                    replay.record(
                        designer,
                        "assembly",
                        entry["request"],
                        entry["prompt"],
                        menus,
                        manifest,
                        path,
                    )
                if (i + 1) % 16 == 0:
                    print(role, i + 1, "of", len(data["observations"]), flush=True)
    lock = receipt(root, data)
    r.save_once(root / "sealed.json", lock)
    print("Sealed", r.fingerprint(lock))


def sealed(root, *, native=False):
    data = r.check_observations(root, native=native)
    lock = r.read(root / "sealed.json")
    if lock != receipt(root, data):
        raise ValueError("The locked recommendations changed")
    return data, lock


def verify_trial(motion, w, program, point, case, plan, parts):
    """Match the exact driven geometry, then independently recompute the work and all gates."""
    (load,) = point.loads
    pitch = point.pitch_ps
    duration = pitch * plan["pitches"]
    steps = round(duration / point.dt_ps)
    if (
        motion["version"] != "torque-and-support-v1"
        or motion["request"] != r.settings(point)
        or motion["ratio"] != 0.25
        or motion["gain"] != 1
        or motion["clock"] != (program[4] - point.start) % 32
        or motion["cold"] != (case == "reverse")
        or motion["pitches"] != plan["pitches"]
        or motion["requested_steps"] != steps
        or not 0 <= motion["steps"] <= steps
        or motion["stiffness_n_m"] != plan["stiffness_n_m"]
        or motion["damping_ratio"] != plan["damping_ratio"]
        or motion["stroke_angstrom"] != radial.STROKE
        or motion["status"] == "unseated"
        and motion["reason"] not in r.duty.UNSEATED
        or motion["status"] != "unseated"
        and not abs(motion["initial_phase_teeth"]) <= 0.35
    ):
        raise ValueError("Changed 4:1 motion settings")
    d = parts[f"S8/{program[0]}"]
    f = parts[f"S32/{program[1]}"]
    spring = plan["stiffness_n_m"] / radial.TO_NEWTON_PER_METER
    expected = dict(
        dt_ps=point.dt_ps,
        span_angstrom=w.span + point.span_delta,
        axial_angstrom=w.axial + point.axial_delta,
        torque_pn_nm=load / 4,
        ideal_work_ev=abs(load) * math.tau / EV_TO_PN_NM,
        target_driver_rad_ps=math.copysign(math.tau / (pitch * 8), load),
        drag_ev_ps=abs(load) * pitch * 32 / (math.tau * EV_TO_PN_NM),
        spring_ev_a2=spring,
        mass_ev_ps2_a2=f["mass"],
        centroid_offset_angstrom=f["offset"],
        driver_inertia_ev_ps2=d["moment"],
        follower_inertia_ev_ps2=f["moment"],
        damping_ev_ps_a2=2 * plan["damping_ratio"] * math.sqrt(spring * f["mass"]),
    )
    for key, value in expected.items():
        close(motion[key], value)
    row = dict(
        condition="rest" if motion["cold"] else "warm",
        pitch_ps=pitch,
        load_pn_nm=load,
        support_nn=point.support_nn,
        clamped=False,
        applied_torque_pn_nm=motion["torque_pn_nm"],
        **{
            k: motion[k]
            for k in (
                *audit.CONFIG,
                "pitches",
                "dt_ps",
                "ideal_work_ev",
                "status",
                "steps",
                "admissible",
                "credit",
                "failures",
            )
        },
        **{k: motion.get(k) for k in (*audit.RESULTS, "reason")},
    )
    audit.verify(row, teeth=(8, 32))
    return row


def schedule(plan):
    for refine in (False, True):
        for i, w in enumerate(r.installations(plan)):
            if refine and i % 8 not in plan["refine_slots"]:
                continue
            cases = r.conditions(plan, i, refine=refine)
            for j, move in enumerate(r.programs(plan)):
                yield (refine, i, j), w, move, cases


def filename(root, key):
    refine, i, j = key
    return root / "trials" / ("half" if refine else "base") / f"{i:02d}-{j:02d}.json"


def block(root, job, plan, parts, seal, *, create):
    key, w, move, cases = job
    path = filename(root, key)
    meta = dict(seal=seal, key=list(key), program=move)
    if create and not path.exists():
        entries = {
            label: r.simulate(plan, w, move, point, label)[0] for label, point in cases.items()
        }
        result = dict(**meta, trajectories=entries)
        atomic_json(path, dict(rows=result, sha256=r.fingerprint(result)))
    return decode(r.read(path), job, plan, parts, seal)


def decode(saved, job, plan, parts, seal):
    key, w, move, cases = job
    meta = dict(seal=seal, key=list(key), program=move)
    raw = saved["rows"]
    trials = raw["trajectories"]
    if (
        r.fingerprint(raw) != saved["sha256"]
        or raw != dict(**meta, trajectories=trials)
        or list(trials) != plan["cases"]
    ):
        raise ValueError("Changed 4:1 trial record")
    return [
        verify_trial(trials[case], w, move, point, case, plan, parts)
        for case, point in cases.items()
    ]


def evaluate(root, workers, *, verify=False, limit=None):
    if workers < 1 or limit is not None and (limit < 1 or verify):
        raise ValueError("Expected positive workers and a complete verification")
    plan = r.config()
    observations, choice = sealed(root, native=True)
    seal = r.fingerprint(choice)
    count = steps = 0
    tasks = schedule(plan)

    def run(job):
        return block(root, job, plan, observations["parts"], seal, create=not verify)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(run, islice(tasks, limit)):
            count += len(result)
            steps += sum(x["steps"] for x in result)
            if count % 64 == 0:
                print(count, "trials", steps, "steps", flush=True)
    print(count, "verified", steps, "steps")
