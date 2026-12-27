"""Pair steady-torque measurements by installation with the same prescribed-speed cases."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint
from nanollm.rival import archive, endurance, league, results
from nanollm.rival import evaluation as ev

from . import constant_motor as motor
from . import fixed_gears, permanent

REPORT = Path("reports/fixed-torque.json")
PAIRS = (("trained", "original"), ("trained", "rule"), ("original", "rule"))


def transition(before, after):
    """Cross-tabulate the binary decision on exactly the same physical starts."""
    if before.shape != after.shape or before.dtype != bool or after.dtype != bool:
        raise ValueError("Unequal panels")
    return dict(
        both=int((before & after).sum()),
        before_only=int((before & ~after).sum()),
        after_only=int((after & ~before).sum()),
        neither=int((~before & ~after).sum()),
    )


def paired(a, b, take, pct):
    if a.shape != b.shape or len(a) != take.shape[1]:
        raise ValueError("Unpaired installations")
    return results.paired(a.astype(float), b.astype(float), take, pct)


def scores(trials):
    if not trials or any(len(group) != 4 for group in trials):
        raise ValueError("Expected all four starts")
    flat = [m for group in trials for m in group]

    def column(key, default=0.0):
        return np.asarray([r.get(key, default) for r in flat]).reshape(-1, 4)

    ok = column("admissible")
    credit = column("credit")
    useful = column("load_work_ev")
    paid = column("positive_work_ev") + np.maximum(-column("delta_energy_ev"), 0.0)
    ideal = column("ideal_work_ev")
    if (
        ok.dtype != bool
        or np.any(credit[~ok] != 0)
        or np.any(paid[ok] <= 0)
        or np.any(ideal <= 0)
        or not np.isfinite(paid + ideal + useful + credit).all()
        or not np.allclose(
            credit[ok], np.minimum(1.0, useful[ok] / ideal[ok]), atol=1e-11, rtol=1e-10
        )
    ):
        raise ValueError("Unexpected work credit")
    return dict(
        pass_rate=ok,
        complete=ok.all(1, keepdims=True),
        credit=credit,
        useful=useful,
        supply=paid,
        travel=column("throughput"),
        ideal=ideal,
    )


def summary(trials, z, prior):
    done = [r for case in trials for r in case if r["status"] == "completed"]
    ok = z["pass_rate"]
    all_rows = [r for case in trials for r in case]

    def describe(group):
        return dict(
            count=len(group),
            mean_speed=float(np.mean([v["throughput"] for v in group])) if group else None,
            mean_work_vs_ideal=float(np.mean([v["work_vs_ideal"] for v in group]))
            if group
            else None,
        )

    return dict(
        passes=int(ok.sum()),
        complete=int(z["complete"].sum()),
        by_case=dict(zip(archive.CASES, ok.sum(axis=0).tolist(), strict=True)),
        status=dict(Counter(r["status"] for r in all_rows)),
        failures=dict(Counter(k for r in all_rows for k in r["failures"])),
        completed=describe(done),
        successful=describe([r for r in done if r["admissible"]]),
        below_tenth=sum(r["throughput"] < 0.1 for r in done),
        credit=float(z["credit"].mean()),
        from_prescribed=transition(prior, ok),
        installations_from_prescribed=transition(prior.all(axis=1), ok.all(axis=1)),
    )


def common(a, b, take, pct):
    ok = a["pass_rate"] & b["pass_rate"]
    n = int(ok.sum())
    values = dict(starts=n, installations=int(ok.any(axis=1).sum()))
    if not n:
        return dict(**values, left=None, right=None, change=None)

    def energy(v):
        work, supply, ideal, speed = [
            np.where(ok, v[k], 0.0).sum(axis=1) for k in ("useful", "supply", "ideal", "travel")
        ]
        if np.any(supply[ok.any(axis=1)] <= 0):
            raise ValueError("Successful launches require a supply")
        estimate = dict(
            load_ev=float(work.sum()),
            supply_ev=float(supply.sum()),
            fraction=float(work.sum() / supply.sum()),
            work_vs_ideal=float(work.sum() / ideal.sum()),
            mean_speed=float(speed.sum() / n),
        )
        total = supply[take].sum(axis=1)
        good = total > 0
        return estimate, work[take].sum(axis=1)[good] / total[good], good

    left, aa, keep = energy(a)
    right, bb, valid = energy(b)
    if not np.array_equal(keep, valid):
        raise ValueError("Inconsistent paired bootstrap")
    change = dict(
        fraction=left["fraction"] - right["fraction"],
        draws=len(aa),
        interval=np.percentile(aa - bb, pct).tolist() if len(aa) else None,
    )
    return dict(**values, left=left, right=right, change=change)


def panel(records, prior, cfg):
    take = results.draw(len(records), cfg)
    pct = cfg["percentiles"]
    scores_by_label = {}
    arms = {}
    for k in motor.LABELS:
        trials = [[r["result"] for r in row["measurements"][k]] for row in records]
        z = scores(trials)
        scores_by_label[k] = z
        arms[k] = summary(trials, z, prior[k])
    comparisons = {}
    for a, b in PAIRS:
        left, right = scores_by_label[a], scores_by_label[b]
        statistics = {
            key: paired(left[key], right[key], take, pct)
            for key in ("complete", "pass_rate", "credit")
        }
        comparisons[a + "-" + b] = dict(**statistics, common=common(left, right, take, pct))
    return dict(
        installations=len(records),
        launches=len(records) * len(arms) * 4,
        steps=sum(
            t["result"]["steps"] for r in records for g in r["measurements"].values() for t in g
        ),
        samples=sum(
            len(t["steps"]) for r in records for g in r["measurements"].values() for t in g
        ),
        arms=arms,
        paired=comparisons,
    ), scores_by_label


def old(folder, stage, book):
    spec = permanent.panel(stage, book)
    raw, stamp = endurance.read(permanent.directory(folder, stage), stage, spec)
    outcomes = {}
    for label in motor.LABELS:
        (i,) = spec[0]["groups"][label]
        outcomes[label] = np.array([[r["admissible"] for r in rows[i]] for rows in raw])
    return spec, stamp, outcomes


def read(root, stage):
    spec, builds, tests = motor.plan(stage)
    key = fingerprint(spec)
    folder = root / stage
    requested = [ev.record_path(folder, i) for i in range(len(tests))]
    if set(folder.glob("*.json.gz")) != set(requested):
        raise ValueError("Incomplete torque records")
    rows = []
    for i, (path, stress) in enumerate(zip(requested, tests, strict=True)):
        row = league.restore(path)
        motor.verify(row, key, i, builds, stress, spec["mode"])
        rows.append(row)
    return spec, builds, tests, rows


def measure(root, fixed, sha):
    cfg = motor.settings()
    if sha != cfg["data"]:
        raise ValueError("Use the specified Fixed Gears measurements")
    settings = permanent.settings()["analysis"]
    book = permanent.locked(permanent.SEAL, cfg["selection"])
    panels = {}
    common_host = None
    with TemporaryDirectory() as tmp:
        original = Path(tmp)
        fixed_gears.recover(Snapshot(fixed, sha256=sha), "test", original)
        for stage in motor.PANELS:
            base, stamp, flags = old(original, stage, book)
            new, builds, tests, rows = read(root, stage)
            if (
                tests != base[2]
                or new["parent"] != fingerprint(base[0])
                or any(
                    b != base[1][base[0]["groups"][k][0]]
                    for k, b in zip(motor.LABELS, builds, strict=True)
                )
            ):
                raise ValueError("Different builds or installations")
            if common_host is None:
                common_host = rows[0]["run"]
                league.consistent(common_host["launch"])
            if any(row["run"] != common_host for row in rows):
                raise ValueError("Different simulation hosts")
            data, stats = panel(rows, flags, settings)
            if stage == "test":
                initial = stats
                initial_stress = tests
            else:
                if tests != initial_stress[: len(tests)]:
                    raise ValueError("Sensitivity panel is not the planned prefix")
                data["from_test"] = {
                    label: {
                        key: transition(initial[label][key][: len(tests)], stats[label][key])
                        for key in ("complete", "pass_rate")
                    }
                    for label in motor.LABELS
                }
            panels[stage] = dict(
                plan=fingerprint(new),
                prior=stamp["inputs"],
                inputs=fingerprint([fingerprint(x) for x in rows]),
                **data,
            )
    totals = {
        key: sum(data[key] for data in panels.values()) for key in ("launches", "steps", "samples")
    }
    if totals["launches"] != cfg["launches"]:
        raise ValueError("Unscheduled launch count")
    return dict(
        protocol=motor.PIN,
        selection=cfg["selection"],
        fixed=sha,
        analysis=digest(Path(__file__)),
        host=common_host,
        **totals,
        panels=panels,
    )
