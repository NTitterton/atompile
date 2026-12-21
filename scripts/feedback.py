"""Select a feedback drive and compare it with fixed and replayed torque on matched starts."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import reducer_match as base
import reducer_policy as policy

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.transmission import governor as motor

PLAN = Path("configs/reducer-feedback.json")
RUNS = Path("runs/reducer-feedback")
SNAPSHOT = Path("artifacts/snapshots/v1/atompile")
PHASES = ("development", "shortlist", "validation", "selection", "profile", "test", "duration")
OPEN = (1, 0, 0)


def settings():
    trial = base.read(PLAN)
    parent = base.setup()
    if (
        trial["version"] != "reducer-feedback-v1"
        or any(trial[k] != parent[k] for k in ("snapshot", "commands", "support_limit_nn"))
        or trial["feedback"]["min"] != 0
        or trial["feedback"]["max"] != motor.CAP
        or len(menu(trial)) != 30
        or len(set(menu(trial))) != 30
        or trial["profile"]["indices"] != [0, 5, 7]
        or len(
            {trial[k]["seed"] for k in ("validation", "test")}
            | {parent[k]["seed"] for k in ("validation", "test")}
        )
        != 4
    ):
        raise ValueError("Wrong 4:1 experiment or seed reuse")
    return trial


def menu(cfg):
    c = cfg["feedback"]
    return list(
        (i, s, r)
        for i, s, r in product(c["interval_ps"], c["speed"], c["relative"])
        if [s, r] != c["omit"]
    )


def selected(prior):
    """Require the scheduled policy to come entirely from the earlier selection."""
    cfg = base.setup()
    folder = prior / "selection.json"
    saved = base.read(folder)
    if saved != policy.decision(cfg, prior, "selection") or saved["choices"]["scheduled"][
        0
    ] not in [list(p) for p in base.policies(cfg, "scheduled")]:
        raise ValueError("Mismatched scheduled choice")
    base.choices(cfg, "test", prior)
    return tuple(saved["choices"]["scheduled"][0]), digest(folder)


@dataclass(frozen=True)
class Experiment:
    arm: str
    control: tuple
    task: tuple
    profile: tuple | None = None

    def contract(self):
        return dict(
            **base.drive.schedule_record(self.task),
            arm=self.arm,
            control=list(self.control),
            playback=motor.signature(self.profile) if self.profile is not None else None,
        )


def schedule(cfg, setting, phase, controls=(), profiles=None):
    if phase in ("development", "profile"):
        trials = base.frames(base.setup(), "development")
        if phase == "profile":
            trials = {k: trials[k] for k in cfg[phase]["indices"]}
    else:
        trials = base.frames(dict(base="B", wheel="S32", **cfg), phase)
    if phase == "development":
        combinations = [("scheduled", OPEN), *(("active", c) for c in menu(cfg))]
    elif phase in ("validation", "profile"):
        combinations = [("active", t) for t in controls]
    else:
        combinations = [
            (s, controls[0] if s in ("active", "tape") else OPEN) for s in cfg[phase]["arms"]
        ]
    d = cfg[phase]
    for dt in [d["dt_ps"]] if phase == "profile" else d["dt_ps"]:
        for arm, c in combinations:
            for i, t in trials.items():
                active = base.action(cfg, setting, t)
                if arm == "maximum":
                    active = (*active[:-1], motor.CAP)
                job = base.job(active, i, t, dt, d["pitches"])
                tape = None
                if arm == "tape":
                    load = job[2].request().loads[0]
                    tape = tuple(profiles[load])
                yield Experiment(arm, c, job, tape)


def profile_values(traces, trial, report, length):
    """One sample per interval. On an early stop use the scheduled gain for future samples."""
    stride = trial.stride(report["dt_ps"], report["requested_steps"])
    values = [] if traces is None else traces[:-1:stride, -1].tolist()
    if (
        len(values) > length
        or len(values) != report.get("readings", 0)
        or report["requested_steps"] != length * stride
        or values
        and motor.signature(values) != report["action_sha256"]
    ):
        raise ValueError("Incomplete control trace")
    return values + [report["gain"]] * (length - len(values))


def measure(bench, job, save_profile=False):
    (k, z, g), _, t = job.task
    active, whole, gap, mount, q = bench.machine(t)
    c = motor.Governor(*job.control)
    m, trace = motor.run(
        active,
        mount,
        q,
        c,
        stiffness=k,
        zeta=z,
        gain=g,
        cold=t.condition == "reverse",
        pitches=t.pitches,
        profile=job.profile,
        record=save_profile or t.pitches == 96,
    )
    r = dict(
        **job.contract(),
        run=m,
        condition=t.condition,
        axial_gap=gap,
        atoms=len(whole.driver.atoms) + len(whole.follower.atoms),
        passive_sites=len(whole.driver.atoms) - len(active.driver.atoms),
    )
    if save_profile:
        length = round(t.pitches * q.pitch_ps / c.interval_ps)
        r["commands"] = profile_values(trace, c, m, length)
    if t.pitches == 96 and m["status"] == "completed":
        r["peaks"] = base.drive.fine.peaks(whole, trace[:, :-1], m)
    return r


def constant(observed, prior):
    """Same initial conditions, equations and measurements as the layout control."""
    if prior["torque_pn_nm"] != observed["bias_torque_pn_nm"]:
        raise ValueError("Changed command")
    for k, v in prior.items():
        if k in ("version", "torque_pn_nm"):
            continue
        value = observed.get(k)
        if k not in observed or (
            not math.isclose(v, value, abs_tol=2e-9, rel_tol=2e-9)
            if isinstance(v, float)
            else v != value
        ):
            raise ValueError(
                f"Open loop differs from the previous simulation at {k}: {value} vs {v}"
            )


def check(job, r):
    base.audit.row_check(job.task, r)
    m = r["run"]
    ctrl = motor.Governor(*job.control)
    d = job.contract()
    if (
        d != {k: r[k] for k in d}
        or m["controller"] != asdict(ctrl)
        or m["version"] != "governed-support-v1"
        or m["profile_sha256"] != d["playback"]
        or m["bias_torque_pn_nm"] != 0.25 * m["request"]["loads"][0] * m["gain"]
    ):
        raise ValueError("Changed controller or installation")
    if m["status"] == "unseated":
        if m["steps"] != 0 or m["admissible"]:
            raise ValueError("Unseated drive in motion")
        return
    stride = ctrl.stride(m["dt_ps"], m["requested_steps"])
    if (
        m["readings"] != math.ceil(m["steps"] / stride)
        or not 0 <= m["zero_steps"] + m["capped_steps"] <= m["steps"]
    ):
        raise ValueError("Wrong number of commands")
    if (
        m["steps"]
        and not 0
        <= m["minimum_gain"]
        <= m["mean_gain"] + 1e-10
        <= m["maximum_gain"] + 2e-10
        <= motor.CAP + 3e-10
    ):
        raise ValueError("Out-of-bounds motor gain")
    if (
        m["peak_motor_pn_nm"] > abs(m["request"]["loads"][0]) * m["ratio"] * motor.CAP + 1e-10
        or m["positive_work_ev"] < max(m["net_work_ev"], 0.0) - 1e-8
    ):
        raise ValueError("Motor limit or accounting violated")
    if job.profile is not None:
        gains = np.resize(job.profile, m["readings"])
        if m["action_sha256"] != motor.signature(gains):
            raise ValueError("Different replay")
    if (
        job.arm in ("scheduled", "maximum")
        and m["steps"]
        and (m["minimum_gain"] != m["gain"] or m["maximum_gain"] != m["gain"])
    ):
        raise ValueError("Open-loop action changed")


def sources():
    files = [
        Path(v)
        for v in (
            __file__,
            base.__file__,
            policy.__file__,
            motor.__file__,
            Path(motor.__file__).with_suffix(".c"),
            Path(motor.__file__).with_name("chain.c"),
            policy.game.__file__,
        )
    ]
    return {p.name: digest(p) for p in files}


def prerequisites(cfg, root, phase):
    inputs = {"protocol": digest(PLAN)}
    if phase == "development":
        return inputs, [], None
    group = "shortlist" if phase == "validation" else "selection"
    prev = "development" if group == "shortlist" else "validation"
    k = 3 if group == "shortlist" else 1
    path = root / (group + ".json")
    choice = base.read(path)
    if (
        choice["input"] != digest(root / (prev + ".json"))
        or choice["phase"] != group
        or choice["protocol"] != inputs["protocol"]
        or choice["code"] != sources()
    ):
        raise ValueError("Policy came from another training phase")
    selected = [tuple(v) for v in choice["choices"]]
    if len(selected) != k or len(set(selected)) != k or not set(selected) <= set(menu(cfg)):
        raise ValueError("Unknown controller")
    inputs[group] = digest(path)
    if phase in ("validation", "profile"):
        return inputs, selected, None
    saved = verified(cfg, root, "profile", choice["layout"], choice["prior"])
    inputs["profile"] = digest(root / "profile.json")
    profiles = {}
    for r in saved["rows"]:
        m = r["run"]
        q = tuple(motor.playback(r["commands"]).tolist())
        n = m.get("readings", 0)
        if (
            len(q) * selected[0][0] != cfg["profile"]["pitches"] * m["request"]["pitch_ps"]
            or n
            and motor.signature(q[:n]) != m["action_sha256"]
            or any(v != m["gain"] for v in q[n:])
        ):
            raise ValueError("Different command recording")
        profiles[m["request"]["loads"][0]] = q
    if list(profiles) != cfg["commands"]:
        raise ValueError("Incomplete recording")
    return inputs, selected, profiles


def prepare(cfg, root, phase, layout, prior):
    inputs, controls, profiles = prerequisites(cfg, root, phase)
    jobs = list(schedule(cfg, layout, phase, controls, profiles))
    n = dict(development=279, validation=51, profile=3, test=264, duration=36)[phase]
    hashes = [fingerprint(j.contract()) for j in jobs]
    if len(jobs) != n or len(set(hashes)) != n:
        raise ValueError("Wrong setup count")
    if controls:
        key = "shortlist" if phase == "validation" else "selection"
        parent = base.read(root / (key + ".json"))
        if tuple(parent["layout"]) != tuple(layout) or parent["prior"] != prior:
            raise ValueError("Controls were trained on another layout")
    plan = dict(
        phase=phase,
        inputs=inputs,
        layout=list(layout),
        prior=prior,
        code=sources(),
        order=fingerprint(hashes),
    )
    return jobs, plan


def verified(cfg, root, phase, layout, prior):
    jobs, plan = prepare(cfg, root, phase, layout, prior)
    record = base.read(root / (phase + ".json"))
    meta = record["plan"]
    if (
        plan != {k: meta[k] for k in plan}
        or record["id"] != fingerprint(meta)
        or record["sha256"] != fingerprint(record["rows"])
    ):
        raise ValueError("Trial results changed")
    base.audit.source_checks(cfg, meta, "development")
    for j, r in zip(jobs, record["rows"], strict=True):
        check(j, r)
    return record


def decision(cfg, root, phase, layout, prior):
    if phase not in ("shortlist", "selection"):
        raise ValueError("Can only learn on development and validation")
    first = phase == "shortlist"
    prev = "development" if first else "validation"
    collection = verified(cfg, root, prev, layout, prior)
    controls = menu(cfg) if first else prerequisites(cfg, root, prev)[1]
    columns = {k: [] for k in controls}
    for r in collection["rows"]:
        if r["arm"] == "active":
            col = columns[tuple(r["control"])]
            if r["index"] != len(col):
                raise ValueError("Out-of-order controller returns")
            col.append(base.drive.value(r["run"]))
    values = list(columns.values())
    best, details = (
        policy.solve(cfg["training"], controls, values)
        if first
        else policy.compare(controls, values)
    )
    return dict(
        phase=phase,
        protocol=digest(PLAN),
        input=digest(root / (prev + ".json")),
        code=sources(),
        layout=list(layout),
        prior=prior,
        choices=best,
        detail=details,
    )


def run(a):
    cfg = settings()
    layout, prior = selected(a.prior)
    phase = a.phase
    root = a.out
    dest = root / (phase + ".json")
    if phase in ("shortlist", "selection"):
        result = decision(cfg, root, phase, layout, prior)
        base.drive.store(dest, result)
        print(phase, result["choices"], digest(dest), flush=True)
        return
    jobs, plan = prepare(cfg, root, phase, layout, prior)
    ctx = base.drive.context(cfg)
    plan.update(**ctx, binary=digest(motor.LIBRARY))
    stamp = fingerprint(plan)
    folder = root / "records" / stamp
    print(phase, stamp, len(jobs), "measurements", layout, flush=True)
    if a.plan:
        return
    base.drive.store(folder / "plan.json", plan)
    bench = base.drive.fw.Bench(a.snapshot, cfg["snapshot"])
    earlier = (
        base.index(base.verified(base.setup(), "development", a.prior))
        if phase == "development"
        else {}
    )

    def simulate(job):
        path = folder / (fingerprint(job.contract()) + ".json")
        if not path.exists():
            if a.verify:
                raise FileNotFoundError(path)
            r = measure(bench, job, phase == "profile")
            check(job, r)
            base.drive.store(path, dict(id=stamp, row=r, sha256=fingerprint(r)))
        v = base.read(path)
        r = v["row"]
        if v["id"] != stamp or fingerprint(r) != v["sha256"]:
            raise ValueError("Broken simulation receipt")
        check(job, r)
        if earlier and job.arm == "scheduled":
            constant(r["run"], earlier[base.signed(job.task)]["run"])
        return r

    status = Counter()
    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, r in enumerate(pool.map(simulate, jobs), 1):
            status[r["run"]["status"]] += 1
            status["passes"] += int(r["run"]["admissible"])
            rows.append(r)
            if i % 9 == 0 or i == len(jobs):
                print(phase, i, "of", len(jobs), dict(status), flush=True)
    base.drive.store(dest, dict(plan=plan, id=stamp, sha256=fingerprint(rows), rows=rows))
    verified(cfg, root, phase, layout, prior)
    print(phase, digest(dest), sum(r["run"]["steps"] for r in rows), "steps")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=PHASES)
    p.add_argument("--out", type=Path, default=RUNS)
    p.add_argument("--prior", type=Path, default=base.RUNS)
    p.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(q.resolve()) for q in (a.prior, a.snapshot)):
        p.error("Keep outputs outside the training archive and snapshot")
    run(a)
