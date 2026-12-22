"""Grade the locked S8-H16 choices and the two fixed swaps on common installations."""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joint_launch as lab
import joint_records as rec
import numpy as np

from atompile.fetch import digest
from nanollm.gears import joint
from nanollm.gears import joint_trials as trial

RESULT = Path("reports/joint-design.json")
CSV = Path("reports/joint-design.csv")
CASES = trial.jm.ta.CASES
PHYSICAL = ("best_intact", "best_suggested", "best_matched")
SWAPS = ("restore_teeth", "restore_mount")


def rounded(x):
    return round(float(x), 10)


def strata(panel):
    return [(b.load, b.pitch) for b in map(trial.brief, (panel.records[i] for i in panel.indices))]


def paired_draws(groups, setup):
    """One index matrix shared by every policy, metric and condition."""
    rng = np.random.default_rng(setup["seed"])
    ids = np.empty((setup["bootstrap"], len(groups)), np.int64)
    for g in sorted(set(groups)):
        idx = np.array([i for i, key in enumerate(groups) if key == g])
        ids[:, idx] = rng.choice(idx, size=(len(ids), len(idx)), replace=True)
    return ids


def contrast(v, draws, setup):
    delta = np.asarray(v, np.float64)
    if delta.shape != (draws.shape[1],) or not np.isfinite(delta).all():
        raise ValueError("Invalid paired statistic")
    lo, hi = np.percentile(delta[draws].mean(-1), setup["interval"])
    return dict(
        delta=rounded(delta.mean()),
        interval=[rounded(lo), rounded(hi)],
        better=int((delta > 0).sum()),
        worse=int((delta < 0).sum()),
        tied=int((delta == 0).sum()),
    )


@dataclass(frozen=True)
class Entry:
    choices: list
    credit: np.ndarray
    passed: np.ndarray
    measured: list

    @classmethod
    def read(cls, panel, outcomes, choices):
        selected = [outcomes[i, m, c] for i, (m, c) in zip(panel.indices, choices, strict=True)]
        z = [[r["results"][k] for k in CASES] for r in selected]
        value = np.array([[v["credit"] for v in r] for r in z], float)
        passed = np.array([[v["admissible"] for v in r] for r in z], bool)
        trial.utility(value)
        if value.shape != passed.shape or (value[~passed] != 0).any():
            raise ValueError("Invalid failure credit")
        return cls(choices, value, passed, z)

    def metrics(self):
        return dict(
            utility=trial.utility(self.credit),
            delivery=self.credit.mean(-1),
            worst=self.credit.min(-1),
            complete=self.passed.all(-1).astype(float),
            launches=self.passed.mean(-1),
        )

    def profile(self):
        count = Counter(p for p, c in self.choices)
        values = self.metrics()
        return dict(
            requests=len(self.choices),
            programs=[count[i] for i in range(joint.N)],
            complete=int(self.passed.all(-1).sum()),
            passed=int(self.passed.sum()),
            distribution=np.bincount(self.passed.sum(-1), minlength=5).tolist(),
            conditions={
                k: dict(
                    passed=int(self.passed[:, i].sum()), delivery=rounded(self.credit[:, i].mean())
                )
                for i, k in enumerate(CASES)
            },
            means={k: rounded(a.mean()) for k, a in values.items()},
            status=dict(sorted(Counter(v["status"] for r in self.measured for v in r).items())),
            failures=dict(
                sorted(
                    Counter(
                        reason for r in self.measured for v in r for reason in v["failed"]
                    ).items()
                )
            ),
        )


def compare(a, b, draws, setup):
    left = a.metrics()
    right = b.metrics()
    same = a.passed & b.passed
    return dict(
        **{k: contrast(left[k] - right[k], draws, setup) for k in left},
        shared_passes=int(same.sum()),
        shared_delivery=[rounded(z.credit[same].mean()) if same.any() else None for z in (a, b)],
        same_decisions=sum(x == y for x, y in zip(a.choices, b.choices, strict=True)),
        same_program=sum(x[0] == y[0] for x, y in zip(a.choices, b.choices, strict=True)),
        same_mount=sum(x[1] == y[1] for x, y in zip(a.choices, b.choices, strict=True)),
    )


def order(panel, outcomes, study, decisions):
    """Include the hindsight choice among eight proposals only, separate from every policy."""
    if study["physical_controls"] != list(PHYSICAL):
        raise ValueError("Unexpected search baselines")
    idx = panel.indices
    entries = {}
    limits = {}
    for name, library in joint.LIBRARIES.items():
        picks = {role: [] for role in [*study["controls"], "hindsight"]}
        for i in idx:
            row = decisions[panel.records[i]["id"]][name]
            book = panel.proposals[i]
            for role, m in row.items():
                picks[role].append((m, book["codes"][m]))
            options = [(m, book["codes"][m]) for m in library]
            labels = [[outcomes[i, m, c]["results"][k] for k in CASES] for m, c in options]
            value = trial.utility([[v["credit"] for v in r] for r in labels])
            picks["hindsight"].append(options[int(value.argmax())])
        for role, v in picks.items():
            entries[f"{name}.{role}"] = Entry.read(panel, outcomes, v)
        feasible = np.array(
            [
                [
                    all(
                        outcomes[i, m, panel.proposals[i]["codes"][m]]["results"][k]["admissible"]
                        for k in CASES
                    )
                    for m in library
                ]
                for i in idx
            ],
            bool,
        )
        limits[name] = dict(
            feasible=int(feasible.any(axis=1).sum()),
            by_program=feasible.sum(axis=0).tolist(),
            counts=np.bincount(feasible.sum(axis=1), minlength=len(library) + 1).tolist(),
        )
    for j, role in enumerate((*PHYSICAL, *SWAPS)):
        keys = [
            trial.extra(
                panel.proposals[i], decisions[panel.records[i]["id"]]["suggested"]["league"]
            )[j]
            for i in idx
        ]
        entries[role] = Entry.read(panel, outcomes, keys)
    return entries, limits


def sensitivity(main, fine):
    """Use each common design once even if multiple players submitted it."""
    panel, table = main
    sub, repeat = fine
    if (
        sub.jobs != [job for job in panel.jobs if job[0] in sub.indices]
        or sub.dt != 0.5 * panel.dt
        or panel.stage != "test"
        or sub.stage != "refine"
    ):
        raise ValueError("Different refined panel")
    flips = Counter()
    states = Counter()
    utility = []
    gaps = []
    shared = []
    names = []
    for i, m, c in sub.jobs:
        a = table[i, m, c]["results"]
        b = repeat[i, m, c]["results"]
        rows = np.array([[r[k]["credit"] for k in CASES] for r in (a, b)])
        utility.append(abs(np.diff(trial.utility(rows)).item()))
        for k, g in zip(CASES, abs(rows[0] - rows[1]), strict=True):
            left, right = a[k], b[k]
            gaps.append(g)
            if left["admissible"] and right["admissible"]:
                shared.append(g)
            if left["admissible"] != right["admissible"]:
                flips[k] += 1
                names.append(
                    dict(
                        index=i + 1,
                        program=m,
                        code=c,
                        condition=k,
                        passed=[left["admissible"], right["admissible"]],
                    )
                )
            if left["status"] != right["status"]:
                states[k] += 1

    def describe(x):
        return dict(
            n=len(x), mean=rounded(np.mean(x)) if x else None, max=rounded(max(x)) if x else None
        )

    return dict(
        launches=len(gaps),
        requests=len(sub.indices),
        flips=sum(flips.values()),
        changed=names,
        status_changes=sum(states.values()),
        flip_cases=dict(flips),
        absolute_credit_gap=describe(gaps),
        common_success_gap=describe(shared),
        absolute_score_gap=describe(utility),
    )


def csv_text(data):
    """Keep four launches paired and retain exact policy aliases in the audit."""
    buffer = io.StringIO(newline="")
    wr = csv.writer(buffer, lineterminator="\n")
    names = [*CASES]
    wr.writerow(
        [
            "stage",
            "index",
            "id",
            "load",
            "pitch",
            "support",
            "policy",
            "program",
            "code",
            *[f"{k}_passed" for k in names],
            *[f"{k}_credit" for k in names],
            "score",
        ]
    )
    for panel, entries in data:
        for row, i in enumerate(panel.indices):
            r = panel.records[i]
            b = trial.brief(r)
            for policy, e in entries.items():
                wr.writerow(
                    [
                        panel.stage,
                        i + 1,
                        r["id"],
                        b.load,
                        b.pitch,
                        b.support,
                        policy,
                        *e.choices[row],
                        *e.passed[row].astype(int),
                        *e.credit[row],
                        rounded(trial.utility(e.credit[row])),
                    ]
                )
    return buffer.getvalue()


def assessments(entries, groups, study):
    setup = study["primary"]
    if (
        setup["metric"] != "half_mean_half_minimum_credited_work"
        or setup["unit"] != "installation"
        or setup["strata"] != ["load", "pitch"]
    ):
        raise ValueError("Different analysis plan")
    draws = paired_draws(groups, setup)
    top, base = [setup["library"] + "." + s for s in setup["contrast"]]
    controls = [base, *[name for name in entries if name not in (top, base, "matched.intact")]]
    result = {name: compare(entries[top], entries[name], draws, setup) for name in controls}
    other = entries["matched.league"]
    controls2 = [f"matched.{s}" for s in [*study["controls"], "hindsight"] if s != "league"]
    matched = {name: compare(other, entries[name], draws, setup) for name in controls2}
    by_cell = []
    vals = entries[top].metrics()
    stock = entries[base].metrics()
    for group in sorted(set(groups)):
        take = np.array([v == group for v in groups])
        by_cell.append(
            dict(
                load=group[0],
                pitch=group[1],
                n=int(take.sum()),
                stock=rounded(stock["utility"][take].mean()),
                chosen=rounded(vals["utility"][take].mean()),
                complete=[int(v["complete"][take].sum()) for v in (stock, vals)],
            )
        )
    return dict(
        protocol=setup,
        cells=by_cell,
        primary=result[base]["utility"],
        comparisons=result,
        matched=matched,
    )


def run(verify):
    study, _ = trial.protocol()
    choices = rec.load(lab.LOCK)
    book = {r["id"]: r for r in choices["rows"]}
    main = lab.read("test")
    fine = lab.read("refine")
    table = []
    details = {}
    for panel, values in (main, fine):
        entries, limits = order(panel, values, study, book)
        table.append((panel, entries))
        details[panel.stage] = dict(
            report=digest(lab.report(panel.stage)),
            entries={k: v.profile() for k, v in entries.items()},
            available=limits,
        )
    data = csv_text(table)
    if not verify and not CSV.exists():
        with CSV.open("x", newline="") as f:
            f.write(data)
    if data.encode() != CSV.read_bytes():
        raise ValueError("Changed per-request grades")
    comparison = assessments(table[0][1], strata(main[0]), study)
    report = dict(
        protocol_id=joint.PIN,
        lock=digest(lab.LOCK),
        script=digest(Path(__file__)),
        table=digest(CSV),
        **details,
        **comparison,
        refinement=sensitivity(main, fine),
    )
    rec.ensure(RESULT, report, not verify)
    print(report["primary"], digest(RESULT))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args().verify)
