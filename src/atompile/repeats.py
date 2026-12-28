"""Follow the same starts through the original, half-step and longer motion tests."""

from __future__ import annotations

import json

import numpy as np

from . import comparison as c


def changes(before, after):
    if before.shape != after.shape or before.dtype != bool or after.dtype != bool:
        raise ValueError("Expected paired pass indicators")
    return dict(
        count=int(before.size),
        original=int(before.sum()),
        repeat=int(after.sum()),
        kept=int(np.count_nonzero(before & after)),
        lost=int(np.count_nonzero(before & ~after)),
        gained=int(np.count_nonzero(after & ~before)),
        neither=int(np.count_nonzero(~before & ~after)),
    )


def paired(test, repeat, drives):
    """Match by installation, motor and launch. Keep both directions of each change."""
    n = len(repeat)
    before = test[:n]
    if before.shape != (n, len(drives), len(c.CASES)) or repeat.shape != before.shape:
        raise ValueError("Expected one ordered set of starts per drive")
    return dict(
        starts=changes(before, repeat),
        complete=changes(before.all((1, 2)), repeat.all((1, 2))),
        drives={
            name: dict(
                starts=changes(before[:, d], repeat[:, d]),
                complete=changes(before[:, d].all(1), repeat[:, d].all(1)),
                by_case={
                    k: changes(before[:, d, j], repeat[:, d, j]) for j, k in enumerate(c.CASES)
                },
            )
            for d, name in enumerate(drives)
        },
        changed=[
            dict(
                installation=int(i),
                drive=drives[d],
                case=c.CASES[j],
                original_pass=bool(before[i, d, j]),
            )
            for i, d, j in np.argwhere(before != repeat)
        ],
    )


def intersect(test, refine, endurance):
    """Only the common prefix has all three measurements."""
    n = min(len(refine), len(endurance))
    all_three = test[:n] & refine[:n] & endurance[:n]
    survived = all_three.all((1, 2))
    return dict(
        installations=n,
        starts=int(all_three.size),
        passed=int(all_three.sum()),
        original_complete=int(test[:n].all((1, 2)).sum()),
        complete=int(survived.sum()),
        indices=np.flatnonzero(survived).tolist(),
    )


def measure(db, name, left=None, right=None, *, selector=False):
    a, b, _ = c.plan(name, "test")
    if selector:
        from . import selector_results as sr

        if name != "two-drives":
            raise ValueError("Recorded policy choices require two-drives")
        a, b = "league", "supervised"
        doc = sr.load()
    left, right = left or a, right or b
    dual = name == "two-drives"
    single = "torque" if name in ("motor-league", "fixed-torque") else "speed"
    drives = c.DRIVES if dual else (single,)
    data, builds, sites = c.read(db, name, "test", with_keys=True)
    if selector:
        options = (*sr.MODELS, "fixed")
        if any(
            builds.get(role) != json.loads(code)
            for role, code in doc["deployment"]["machines"].items()
        ):
            raise ValueError("Different hardware between choices and measurements")
    else:
        options = tuple(sorted(data))
    if left == right or any(k not in options for k in (left, right)):
        raise ValueError("Choose two distinct designs or policies from " + ", ".join(options))

    def decisions(view, label):
        if selector:
            # Use only the original group's action. No repeat outcome enters the decision.
            items = []
            for group in range(len(view["new"]) // 4):
                role = sr.assignment(doc, label, group)["roles"][0]
                items.extend(view[role][4 * group : 4 * group + 4])
        else:
            items = view[label]
        values = [[row[d] for d in drives] for row in items] if dual else [[row] for row in items]
        return np.array([[[x[0] for x in starts] for starts in row] for row in values])

    observations = {label: {"test": decisions(data, label)} for label in (left, right)}
    for panel in ("refine", "endurance"):
        repeat, machines, conditions = c.read(db, name, panel, with_keys=True)
        if builds != machines or conditions != sites[: c.COUNTS[panel]]:
            raise ValueError("A repeat changed the machine or the installation sequence")
        for label, panels in observations.items():
            panels[panel] = decisions(repeat, label)
    results = {
        label: dict(
            refine=paired(panels["test"], panels["refine"], drives),
            endurance=paired(panels["test"], panels["endurance"], drives),
            all_three=intersect(**panels),
        )
        for label, panels in observations.items()
    }
    report = dict(edition=name, left=left, right=right, results=results)
    if selector:
        report["choices"] = sr.PIN
    return report


def show(report):
    print(f"{report['edition']}    Repeated measurements on the same machines and installations")
    print("Lost and gained are relative to the matching starts in the original test.")
    for panel, title in (("refine", "Half step"), ("endurance", "Triple duration")):
        print(f"\n{title}")
        print(
            f"{'Machine':17} {'Unit':16} {'Total':>6} {'First':>6} {'Lost':>6} {'Gained':>6} {'Repeat':>6} {'Both':>6}"
        )
        for name, result in report["results"].items():
            row = result[panel]
            for units, totals in [
                *((drive + " starts", d["starts"]) for drive, d in row["drives"].items()),
                ("Installations", row["complete"]),
            ]:
                values = " ".join(
                    f"{totals[k]:6}"
                    for k in ("count", "original", "lost", "gained", "repeat", "kept")
                )
                print(f"{name:17} {units:16} {values}")
    print("\nPassed all starts in each of the three runs")
    for name, result in report["results"].items():
        common = result["all_three"]
        print(
            f"{name:17} {common['complete']}/{common['installations']}    originally complete {common['original_complete']}"
        )
    print("These checks reuse test installations. Use --json to identify changed starts.")
