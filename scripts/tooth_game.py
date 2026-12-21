"""Select one gear index by self-play and test paired launches on new installations."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import tooth_static as static

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

rig = static.previous
base, fb, gv = rig.base, rig.fb, rig.gv
STAGES = rig.STAGES
PLAN = static.PLAN
RUNS = Path("runs/tooth-index")


def cases(cfg, stage):
    if stage == "development":
        return base.frames(cfg, stage)
    if stage not in ("validation", "test", "duration"):
        raise ValueError("Unknown installation set")
    validating = stage == "validation"
    if validating:
        # Keep the nominal case, then two independent complete blocks of eight.
        spec = dict(cfg, test=dict(cfg["test"], seed=cfg[stage]["seed"]))
        generated = rig.park.frames(spec, "test")
        nominal = base.drive.Trial("B", base.drive.fw.CASES["B"], cfg["wheel"])
        return dict(enumerate([nominal, *generated[: 8 * cfg[stage]["blocks"]]]))
    return rig.cases(cfg, stage)


def indices(cfg, stage, decision):
    if stage == "development" and decision is None:
        return list(range(cfg["registers"]))
    if (
        stage not in ("validation", "test", "duration")
        or not decision
        or (
            decision["protocol"] != static.PIN
            or decision["phase"] != ("shortlist" if stage == "validation" else "selection")
        )
    ):
        raise ValueError("Unexpected tooth selection")
    options = decision["choices"]
    if (
        len(options) != (3 if stage == "validation" else 1)
        or any(type(k) is not int or k <= 0 or k >= cfg["registers"] for k in options)
        or len(set(options)) != len(options)
    ):
        raise ValueError("Invalid choices")
    if stage == "validation":
        return sorted(options)
    values = {0, *options}
    if stage == "test":
        values.add(static.check(base.read(static.OUTPUT)))
    return sorted(values)


class ClockedTrial(base.drive.Trial):
    """Use all eight starts. The rig places the starting tooth in the CAD coordinates."""

    def request(self):
        if type(self.start) is not int or not 0 <= self.start < 8:
            raise ValueError("Unknown driver tooth")
        # stack_screen.build rotates the driver and flywheel by this start
        # and applies the opposite shift to the follower mount. The resulting
        # launch is always at zero displacement in the rotated frame.
        return base.drive.Trial.request(replace(self, start=0))


class Job(rig.Job):
    def tracks(self):
        return static.indexing.IndexedTracks(self.policy[0])


def jobs(cfg, stage, decision=None):
    spec = cfg[stage]
    for dt, (i, t), k, load in product(
        spec["dt_ps"], cases(cfg, stage).items(), indices(cfg, stage, decision), cfg["loads"]
    ):
        design = cfg["span"], cfg["height"], None, *cfg["support"], cfg["gain"]
        rotated = ClockedTrial(**vars(t))
        task = base.job(
            design, i, replace(rotated, setup=0 if load > 0 else 7), dt, spec["pitches"]
        )
        j = Job((k,), task)
        trial = task[2]
        q = trial.request()
        if (
            trial.design.program != cfg["program"]
            or trial.wheel != cfg["wheel"]
            or q.loads != (load,)
            or q.pitch_ps != cfg["pitch_ps"]
            or q.support_nn != cfg["support_limit_nn"]
            or (j.tracks().height, j.tracks().stagger) != (cfg["height"], cfg["stagger"])
        ):
            raise ValueError("Wrong machine or drive")
        yield j


def trace_summary(tr, m):
    """Fingerprint the common time window, including the end state but no future action."""
    dt = m["dt_ps"]
    span = round(4800 / dt)
    n = min(len(tr) - 1, span)
    v = hashlib.sha256()
    v.update(np.ascontiguousarray(tr[:n], dtype="<f8"))
    v.update(np.ascontiguousarray(tr[n, :-1], dtype="<f8"))
    stop = int(np.argmax(np.abs(tr[:, 13])))
    return dict(
        prefix_steps=n,
        prefix_sha256=v.hexdigest(),
        at_peak=stop,
        driver_rad=float(tr[stop, 1]),
        follower_rad=float(tr[stop, 2]),
        phase_teeth=float(tr[stop, 13]),
        follower_pitch=float(tr[stop, 2] / (math.tau / 32) % 32),
    )


def measure(bench, j, control):
    (k, z, g), _, t = j.task
    active, whole, gap, mount, q = rig.machine(bench, j)
    m, tr = gv.run(
        active,
        mount,
        q,
        gv.Governor(*control),
        stiffness=k,
        zeta=z,
        gain=g,
        cold=True,
        pitches=t.pitches,
        record=True,
    )
    original = bench.meshes[t.design.program]
    track = j.tracks()
    out = dict(
        **j.contract(),
        atoms=len(whole.driver.atoms) + len(whole.follower.atoms),
        wheel_gap=gap,
        track_gap=track.gap(original),
        run=m,
        **rig.initial(whole, m, tr),
    )
    if tr is not None:
        out.update(
            trace=trace_summary(tr, m),
            isolation_error=rig.screen.check(track, original, whole, q, t, m, tr),
        )
        if t.pitches == 96 and m["status"] == "completed":
            out["peaks"] = base.drive.fine.peaks(whole, tr[:, :-1], m)
    return out


def check(j, row, control):
    rig.check(j, row, control)
    m = row["run"]
    if m["status"] == "unseated":
        if "trace" in row:
            raise ValueError("Unexpected trajectory")
        return
    t = row["trace"]
    b = m["clock"] + 0.5 + 16
    e = t["driver_rad"] / (math.tau / 8) + t["follower_rad"] / (math.tau / 32) - b
    if (
        t["prefix_steps"] != min(m["steps"], round(4800 / m["dt_ps"]))
        or not re.fullmatch("[0-9a-f]{64}", t["prefix_sha256"])
        or not 0 <= t["at_peak"] <= m["steps"]
        or not math.isclose(e, t["phase_teeth"], rel_tol=0, abs_tol=1e-10)
        or abs(t["phase_teeth"]) != m["peak_phase_teeth"]
        or t["follower_pitch"] != t["follower_rad"] / (math.tau / 32) % 32
    ):
        raise ValueError("Inconsistent peak position or first-cycle receipt")


def decide(cfg, phase, data, previous=None):
    training = phase == "shortlist"
    stage = "development" if training else "validation"
    if phase not in ("shortlist", "selection") or data["plan"]["stage"] != stage:
        raise ValueError("Only development and validation may select policies")
    scores = {}
    for a, b in rig.paired(data["rows"]):
        pos = a["policy"][0], a["index"]
        if pos in scores:
            raise ValueError("Duplicate index and installation")
        scores[pos] = rig.objective(base.drive.value(a["run"]), base.drive.value(b["run"]))
    pool = indices(cfg, stage, previous)
    mounts = list(cases(cfg, stage))
    if set(scores) != set(product(pool, mounts)):
        raise ValueError("Incomplete design game")
    menu = [(k,) for k in pool if k != 0]
    table = [[scores[k, i] for i in mounts] for (k,) in menu]
    if training:
        choices, detail = fb.policy.solve(cfg["training"], menu, table)
    else:
        choices, detail = fb.policy.compare(menu, table)
    return dict(
        phase=phase,
        protocol=static.PIN,
        input=fingerprint(data),
        choices=[k for (k,) in choices],
        detail=detail,
    )


def protocol(stage, order, decision):
    files = {
        **rig.source_files(),
        **static.identities(),
        Path(__file__).name: digest(Path(__file__)),
    }
    return dict(
        stage=stage,
        protocol=static.PIN,
        selection=fingerprint(decision),
        order=fingerprint([j.contract() for j in order]),
        control=files,
        static=digest(static.OUTPUT) if stage == "test" else None,
    )


def audit(cfg, stage, data, decision):
    plan = data["plan"]
    order = list(jobs(cfg, stage, decision))
    base.audit.source_checks(cfg, plan, "development")
    if (
        any(plan[k] != v for k, v in protocol(stage, order, decision).items())
        or not all(
            re.fullmatch("[0-9a-f]{64}", v) for v in (*plan["sources"].values(), plan["governor"])
        )
        or data["sha256"] != fingerprint(data["rows"])
    ):
        raise ValueError("Changed integration protocol or results")
    for j, row in zip(order, data["rows"], strict=True):
        check(j, row, cfg["feedback"])
    if 2 * sum(1 for _ in rig.paired(data["rows"])) != len(order):
        raise ValueError("Missing launch")


def measured(cfg, stage, root, decision, workers, verify, snapshot=fb.SNAPSHOT):
    order = list(jobs(cfg, stage, decision))
    meta = dict(
        **protocol(stage, order, decision), **base.drive.context(cfg), governor=digest(gv.LIBRARY)
    )
    token = fingerprint(meta)
    here = root / stage / token
    print(stage, token, len(order), "trials", flush=True)
    if verify:
        if base.read(here / "plan.json") != meta:
            raise ValueError("Changed schedule")
    else:
        here.mkdir(parents=True, exist_ok=True)
        with (here / ".init").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            base.drive.store(here / "plan.json", meta)
    bench = None if verify else base.drive.fw.Bench(snapshot, cfg["snapshot"])

    def one(j):
        name = fingerprint(j.contract())
        dest = here / (name + ".json")
        if not verify and not dest.exists():
            with (here / ("." + name + ".lock")).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return None
                if not dest.exists():
                    row = measure(bench, j, cfg["feedback"])
                    check(j, row, cfg["feedback"])
                    base.drive.store(dest, dict(context=token, sha256=fingerprint(row), row=row))
        item = base.read(dest)
        row = item["row"]
        if item["context"] != token or item["sha256"] != fingerprint(row):
            raise ValueError("Run changed")
        check(j, row, cfg["feedback"])
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(one, order):
            if row is None:
                continue
            rows.append(row)
            if not len(rows) % 8:
                print(len(rows), "of", len(order), "checked here", flush=True)
    print(len(rows), "checked in this process")
    if verify:
        data = dict(plan=meta, sha256=fingerprint(rows), rows=rows)
        audit(cfg, stage, data, decision)
        base.drive.store(root / (stage + ".json"), data)
        print("Verified", stage, fingerprint(data))


def previous(cfg, stage, root):
    result = None
    for phase, source in (("shortlist", "development"), ("selection", "validation")):
        if stage == source:
            return result
        data = base.read(root / (source + ".json"))
        audit(cfg, source, data, result)
        result = decide(cfg, phase, data, result)
        path = root / (phase + ".json")
        if stage == phase:
            base.drive.store(path, result)
            print(phase, result["choices"], fingerprint(result), flush=True)
            return result
        if base.read(path) != result:
            raise ValueError("The saved policy differs from the game")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--out", type=Path, default=RUNS)
    p.add_argument(
        "--snapshot", type=Path, default=fb.SNAPSHOT, help="Full v1 or the --rotors tables"
    )
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cfg = static.settings()
    prior = previous(cfg, args.stage, args.out)
    if args.stage not in ("shortlist", "selection"):
        measured(cfg, args.stage, args.out, prior, args.workers, args.verify, args.snapshot)
