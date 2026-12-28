"""Evaluate the selected two-drive machines with paired, installation-level intervals."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np

from nanollm.rival import archive

from . import tooth_rows as rows
from . import two_drives as study

REPORT = Path("reports/two-drives.json")
PRIMARY = ("new", "catalog")
# The last three contrasts and new-remount allow either part of the
# intervention to be assessed with the other part held at each setting.
CONTRASTS = (
    PRIMARY,
    ("new", "mount"),
    ("new", "model"),
    ("new", "known"),
    ("new", "opening"),
    ("catalog", "mount"),
    ("model", "opening"),
    ("model", "known"),
    ("new", "ancestor"),
    ("new", "remount"),
    ("new", "recut"),
    ("recut", "ancestor"),
    ("remount", "ancestor"),
)


def drive_table(data, drive):
    """Recover credit from measured work and keep the denominator of every failure."""
    if not data or any(len(group) != 4 for group in data) or drive not in rows.DRIVES:
        raise ValueError("Expected a full set of launches per drive")
    flat = [r for group in data for r in group]

    def column(k):
        return np.array([v.get(k) or 0.0 for v in flat], float).reshape(-1, 4)

    ok = np.array([v["admissible"] for v in flat]).reshape(-1, 4)
    torque = drive == "torque"
    credit = column("credit")
    work = column("load_work_ev")
    supply = column("positive_work_ev") + np.maximum(-column("delta_energy_ev"), 0)
    target = column("ideal_work_ev") if torque else supply
    if (
        ok.dtype != bool
        or np.any(credit[~ok] != 0.0)
        or not np.isfinite(work + supply + target + credit).all()
        or (supply[ok] <= 0).any()
        or (work[ok] < 0).any()
        or (target[ok] <= 0).any()
    ):
        raise ValueError("Invalid supply or credit")
    earned = work[ok] / target[ok]
    if torque:
        earned = np.minimum(1.0, earned)
    if not np.allclose(earned, credit[ok], rtol=1e-10, atol=1e-11):
        raise ValueError("Different work credit")
    values = dict(
        ok=ok,
        credit=credit,
        work=work,
        supply=supply,
        complete=ok.all(1),
        pass_rate=ok.mean(1),
        mean_credit=credit.mean(1),
        score=(credit.mean(1) + credit.min(1)) / 2,
    )
    if torque:
        values.update(ideal=target, travel=column("throughput"))
    return values


def relative(a, b):
    return dict(
        both=int((a & b).sum()),
        left_only=int((a & ~b).sum()),
        right_only=int((b & ~a).sum()),
        neither=int((~a & ~b).sum()),
    )


def summarize(data):
    drives = {d: drive_table([c[d] for c in data], d) for d in rows.DRIVES}
    left, right = drives.values()
    ok = left["ok"] & right["ok"]
    rate = (left["pass_rate"] + right["pass_rate"]) / 2
    complete = ok.all(1)
    features = dict(
        complete=complete,
        pass_rate=rate,
        score=(complete + rate) / 2,
        work_tiebreak=(left["credit"] * right["credit"]).mean(1),
    )
    if not np.allclose(
        np.column_stack((features["score"], features["work_tiebreak"])),
        [rows.score(c) for c in data],
        atol=1e-13,
        rtol=1e-13,
    ):
        raise ValueError("The selection score disagrees with the measured work")
    stats = dict(
        score=float(features["score"].mean()),
        complete=int(complete.sum()),
        passes=int((rate * 8).sum()),
        both_by_case=dict(zip(archive.CASES, ok.sum(0).tolist(), strict=True)),
        all_four=relative(left["complete"], right["complete"]),
    )
    for name, t in drives.items():
        group = [r for c in data for r in c[name]]
        passes = t["ok"]
        item = dict(
            complete=int(t["complete"].sum()),
            passes=int(passes.sum()),
            by_case=dict(zip(archive.CASES, passes.sum(0).tolist(), strict=True)),
            status=dict(Counter(r["status"] for r in group)),
            failures=dict(
                Counter(k for r in group for k in r["failed" if name == "speed" else "failures"])
            ),
            mean_credit=float(t["mean_credit"].mean()),
            score=float(t["score"].mean()),
        )
        if name == "torque":
            done = [r for r in group if r["status"] == "completed"]
            item["completed_mean_output_turns"] = (
                float(
                    np.mean(
                        [-math.copysign(1, r["torque_pn_nm"]) * r["follower_turns"] for r in done]
                    )
                )
                if done
                else None
            )
            item["completed_mean_speed"] = (
                float(np.mean([r["throughput"] for r in done])) if done else None
            )
        stats[name] = item
    return stats, dict(**features, **drives)


def contrast(a, b, take, pct):
    if a.shape != b.shape or a.ndim != 1 or take.shape[1] != len(a):
        raise ValueError("Pair whole installations")
    diff = a.astype(float) - b.astype(float)
    return dict(
        left=float(a.mean()),
        right=float(b.mean()),
        delta=float(diff.mean()),
        higher=int((diff > 0).sum()),
        lower=int((diff < 0).sum()),
        interval=np.percentile(diff[take].mean(1), pct).tolist(),
    )


def shared(a, b, take, pct):
    valid = a["ok"] & b["ok"]
    count = int(valid.sum())
    out = dict(starts=count, installations=int(valid.any(1).sum()))
    if not count:
        return dict(**out, left=None, right=None, change=None)
    rates = []
    for name, t in (("left", a), ("right", b)):

        def total(field, table=t):
            return np.where(valid, table[field], 0.0).sum(axis=1)

        load, supply = total("work"), total("supply")
        info = dict(
            load_ev=float(load.sum()),
            supply_ev=float(supply.sum()),
            fraction=float(load.sum() / supply.sum()),
        )
        if "travel" in t:
            info.update(
                mean_speed=float(total("travel").sum() / count),
                work_vs_ideal=float(load.sum() / total("ideal").sum()),
            )
        out[name] = info
        cost = supply[take].sum(1)
        rates.append(load[take].sum(1)[cost > 0] / cost[cost > 0])
    difference = rates[0] - rates[1]
    out["change"] = dict(
        draws=len(difference),
        fraction=out["left"]["fraction"] - out["right"]["fraction"],
        interval=np.percentile(difference, pct).tolist() if len(difference) else None,
    )
    return out


def compare(a, b, take, pct):
    out = {
        key: contrast(a[key], b[key], take, pct)
        for key in ("complete", "pass_rate", "score", "work_tiebreak")
    }
    for name in rows.DRIVES:
        x, y = a[name], b[name]
        out[name] = {
            key: contrast(x[key], y[key], take, pct)
            for key in ("complete", "pass_rate", "score", "mean_credit")
        }
        out[name]["common"] = shared(x, y, take, pct)
    return out


class Panel:
    """Restore aliases only after the physical candidates have all been checked."""

    def __init__(self):
        self.stage = None
        self.data = {}

    def schedule(self, stage, groups):
        if (
            self.stage is not None
            or stage not in study.PANELS
            or any(len(x) != 1 for x in groups.values())
        ):
            raise ValueError("Expected one fixed design per label")
        self.stage = stage
        self.designs = study.unique(groups)
        self.roles = {label: self.designs.index(v[0].design) for label, v in groups.items()}

    def __call__(self, stage, i, j, design, stress, pair):
        if (
            stage != self.stage
            or self.designs[j] != design
            or stress != study.installations()[stage][i]
            or (i, j) in self.data
        ):
            raise ValueError("Duplicate or unmatched measurement")
        self.data[i, j] = pair

    def report(self, stamp):
        cfg = study.settings()["analysis"]
        n = cfg["panels"][self.stage][0]
        if len(self.data) != n * len(self.designs) or stamp["launches"] != 8 * len(self.data):
            raise ValueError("Incomplete two-drive panel")
        computed = [
            summarize([self.data[i, j] for i in range(n)]) for j in range(len(self.designs))
        ]
        take = np.random.default_rng(cfg["resampling"]).integers(n, size=(cfg["draws"], n))
        pairs = {
            a + "-" + b: compare(
                computed[self.roles[a]][1], computed[self.roles[b]][1], take, cfg["percentiles"]
            )
            for a, b in CONTRASTS
        }
        return dict(
            stamp=stamp,
            members=self.roles,
            results={k: computed[j][0] for k, j in self.roles.items()},
            paired=pairs,
        )


def panel(root, stage, sha):
    output = Panel()
    stamp = study.evaluate(root, stage, sha, emit=output)
    return output.report(stamp)


def measure(root, sha):
    panels = {stage: panel(root, stage, sha) for stage in study.PANELS}
    return dict(
        protocol=study.PIN,
        selection=sha,
        primary=panels["test"]["paired"]["-".join(PRIMARY)]["complete"],
        panels=panels,
    )
