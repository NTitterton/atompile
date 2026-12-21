"""Compare frozen five-call decisions on an independently graded revision panel."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cycle_results as metrics
import cycle_trials as tables
import numpy as np
import revision_choices as decision
import revision_motions as motion
import revision_transfer as source

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

REPORT = "revision-generalization.json"
MOTIONS = "revision-motion.csv.gz"
GRADES = "revision-grades.csv.gz"
CASES = tables.CASES


def hindsight(req, frozen, outcomes):
    """Expose the best single placement across four trials only inside the evaluation."""
    if (
        set(frozen)
        != {
            "opening",
            *(k + "." + rule for k in req["lists"] for rule in ("original", "linear", "duel")),
        }
        or req["opening"] != frozen["opening"]
    ):
        raise ValueError("Incorrect decision roles")

    def value(c):
        row = outcomes[req["id"], c]
        return round(metrics.mean(row[k]["delivery"] for k in CASES), 10)

    result = dict(frozen)
    for k, entry in req["lists"].items():
        actions = entry["actions"]
        if any(frozen[k + "." + rule] not in actions for rule in ("original", "linear", "duel")):
            raise ValueError("Chosen proposal outside budget")
        result[k + ".hindsight"] = max(actions, key=value)
    return result


def rejoin(data, choices, outcomes):
    if list(choices) != [r["id"] for r in data["requests"]]:
        raise ValueError("Incomplete or reordered decisions")
    return {r["id"]: hindsight(r, choices[r["id"]], outcomes) for r in data["requests"]}


def results(data, selected, outcomes):
    spec = data["settings"]["test"]
    req = data["requests"]
    n = len(req)
    cells = metrics.groups(data)
    rng = np.random.default_rng(spec["seed"])
    draw = np.concatenate(
        [rng.choice(cell, (spec["draws"], len(cell))) for _, cell in sorted(cells.items())], axis=1
    )
    if draw.shape != (spec["draws"], n):
        raise ValueError("Unbalanced transfer test")
    detail = {
        label: [outcomes[r["id"], selected[r["id"]][label]] for r in req]
        for label in selected[req[0]["id"]]
    }
    series = {k: [[row[c] for c in CASES] for row in seq] for k, seq in detail.items()}
    gears = [r["brief"]["mesh"] for r in req]
    fine = [i for i, r in enumerate(req) if r["slot"] == 0]

    def one(label):
        seq = series[label]
        later = [[detail[label][i][tables.FINE]] for i in fine]
        early = [[seq[i][0]] for i in fine]
        return dict(
            overall=metrics.block(seq),
            minimum=metrics.mean(min(t["delivery"] for t in row) for row in seq),
            fine_minus_primary=metrics.contrast(later, early),
            by_mesh={
                m: metrics.block([row for i, row in enumerate(seq) if gears[i] == m])
                for m in sorted(set(gears))
            },
            calls=None if label.endswith(".hindsight") else 1 if label == "opening" else 5,
        )

    def compare(left, right):
        x = series[left]
        y = series[right]
        sol = metrics.by_request(x, y)
        if len(sol) != n or not np.isfinite(sol).all():
            raise ValueError("Incomplete paired observations")
        runs = np.asarray(sol)[draw].mean(axis=1)

        def sliced(indices, conditions):
            def extract(rows):
                return [[rows[i][j] for j in conditions] for i in indices]

            return metrics.contrast(extract(x), extract(y))

        return dict(
            left=left,
            right=right,
            overall=metrics.contrast(x, y),
            percentiles=np.percentile(runs, spec["percentiles"]).tolist(),
            identical=sum(p[left] == p[right] for p in selected.values()),
            by_mesh={
                m: sliced([i for i, v in enumerate(gears) if v == m], range(4))
                for m in sorted(set(gears))
            },
            by_condition={k: sliced(range(n), [j]) for j, k in enumerate(CASES)},
        )

    return dict(
        requests=n,
        summary={k: one(k) for k in series},
        primary=compare(*spec["primary"]),
        secondary=[compare(*pair) for pair in spec["secondary"]],
    )


def grades(data, selected, outcomes):
    for r in data["requests"]:
        key = r["id"]
        for code in sorted(set(r["choices"].values())):
            for case, t in outcomes[key, code].items():
                yield dict(
                    id=key,
                    slot=r["slot"],
                    mesh=r["brief"]["mesh"],
                    code=code,
                    offered=" ".join(k for k, c in r["choices"].items() if c == code),
                    selected=" ".join(k for k, c in selected[key].items() if c == code),
                    condition=case,
                    token=t["token"],
                    status=t["status"],
                    admissible=t["admissible"],
                    accurate=t["accurate"],
                    failed=" ".join(t["failed"]),
                    credit=t["delivery"],
                )


def analyze(folder, weights, root):
    # Require all 3,648 choices before opening any trial records or an older comparison.
    frozen = decision.verify(folder, weights)
    data, _ = source.recover(folder)
    old = None if root else source.panel.read(folder / REPORT)
    plan = source.panel.read(root / "plan.json") if root else old["plan"]
    grids = tables.virtual_grids()
    jobs, links = source.shortlist.schedule(data, grids)
    if plan != motion.identify(data, jobs, plan["compiled"], plan["reused"]) or (
        root and root.name != plan["context"]
    ):
        raise ValueError("Changed physical plan")
    new = motion.verify_counts(plan, len(jobs))
    if root:
        raw = {
            k: motion.rt.record(root, plan["context"], k, b, grids[k.mesh].mesh)
            for k, b in jobs.items()
        }
    else:
        raw = tables.decode_readings(tables.read(folder / MOTIONS, old["files"][MOTIONS]), jobs)
    outcomes = tables.grade(data, grids, links, raw)
    selected = rejoin(data, frozen["choices"], outcomes)
    choices = tables.csv_text(grades(data, selected, outcomes))
    readings = tables.csv_text(tables.encode_readings(raw))
    files = {}
    for name, text in [(MOTIONS, readings), (GRADES, choices)]:
        if root:
            files[name] = tables.save(folder / name, text)
        else:
            files[name] = old["files"][name]
            if tables.read(folder / name, files[name]) != text:
                raise ValueError("Different motion records or grades")
    report = dict(
        plan=plan,
        files=files,
        policy=frozen["policy"],
        predictions=digest(folder / decision.SEAL),
        choices=frozen["sha256"],
        with_hindsight=fingerprint(selected),
        placements=len(links),
        grades=sum(map(len, outcomes.values())),
        measurements=len(raw),
        new=new,
        steps=sum(m["steps"] for m in raw.values()),
        status=dict(Counter(m["status"] for m in raw.values())),
        results=results(data, selected, outcomes),
    )
    if root:
        source.panel.source.write_once(folder / REPORT, report)
    elif old != report:
        raise ValueError("Cannot reproduce the revision comparison")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", nargs="?", type=Path)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--weights", type=Path, default=Path("weights"))
    a = p.parse_args()
    r = analyze(a.reports, a.weights, a.raw)
    main = r["results"]["primary"]
    print(
        r["choices"],
        r["measurements"],
        r["new"],
        main["overall"]["difference"],
        main["percentiles"],
    )
