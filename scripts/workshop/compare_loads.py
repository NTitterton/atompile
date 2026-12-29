"""Compare starts, load settings and timestep sensitivity after scoring Five Loads."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from atompile.fetch import digest
from nanollm.rival import league
from nanollm.workshop import body_archive as archive

scores = archive.scoring
OUT = Path("reports/five-loads-comparison.json")


def summarize(rows):
    if not rows:
        raise ValueError("Missing matched starts")
    counts = Counter()
    changes = []
    for item in rows:
        a, b = item["coarse"], item["fine"]
        if type(a["ok"]) is not bool or type(b["ok"]) is not bool:
            raise ValueError("Expected two decisions")
        if a["ok"] and b["ok"]:
            counts["both"] += 1
            changes.append(abs(a["mean_torque_pN_nm"] - b["mean_torque_pN_nm"]))
        elif a["ok"]:
            counts["coarse_only"] += 1
        elif b["ok"]:
            counts["fine_only"] += 1
        else:
            counts["neither"] += 1
    return dict(
        starts=len(rows),
        **{k: counts[k] for k in ("both", "coarse_only", "fine_only", "neither")},
        median_absolute_change_pN_nm=median(changes) if changes else None,
        max_absolute_change_pN_nm=max(changes, default=None),
    )


def floors(rows, expected):
    if len(rows) != len({(r["tooth"], r["start"]) for r in rows}) or len(rows) != expected:
        raise ValueError("Missing or duplicate start")
    results = {}
    for tag in ("coarse", "fine"):
        valid = [r for r in rows if r[tag]["ok"]]
        if len(valid) != expected:
            results[tag] = None
            continue
        k = min(valid, key=lambda r: (r[tag]["mean_torque_pN_nm"], r["tooth"], r["start"]))
        results[tag] = dict(
            tooth=k["tooth"],
            start=k["start"],
            torque_pN_nm=k[tag]["mean_torque_pN_nm"],
            supply_eV=k[tag]["supply_eV"],
            power_nW=k[tag]["power_nW"],
        )
    results["both"] = (
        None
        if any(v is None for v in results.values())
        else min(v["torque_pN_nm"] for v in results.values())
    )
    return results


def compare(spec, plan, study, cycles, records):
    if scores.report(spec, plan, records) != study["services"]:
        raise ValueError("Changed score or trajectory")
    items = {}
    panels = sorted(spec["panels"], key=spec["panels"].get, reverse=True)
    for r in records:
        panel, body, j, tooth, drive, start = r["key"]
        part = plan["drawings"][body]
        k = body, j, tooth, drive, start
        row = items.setdefault(
            k,
            dict(body=body, load=j, tooth=tooth, drive=drive, start=start, budgets=part["budgets"]),
        )
        tag = ("coarse", "fine")[panels.index(panel)]
        row[tag] = scores.measure(r, spec, part["moment_Da_A2"])
    result = {}
    for limit in spec["mass_percent"]:
        eligible = [k for k, v in plan["drawings"].items() if limit in v["budgets"]]
        services = {}
        for drive in spec["drivers"]:
            whole = [r for r in items.values() if r["drive"] == drive and limit in r["budgets"]]
            grades = study["services"][drive]["comparisons"]
            summary = summarize(whole)
            by_start = {
                s: summarize([r for r in whole if r["start"] == s]) for s in spec["conditions"]
            }
            by_load = []
            for j, load in enumerate(spec["loads_pN_nm"]):
                rows = [r for r in whole if r["load"] == j]
                tested = {}
                for name in eligible:
                    choices = [r for r in rows if r["body"] == name]
                    v = floors(choices, len(spec["conditions"]) * len(spec["tooth_indices"]))
                    (score,) = [s for s in grades if s["body"] == name and s["load_pN_nm"] == load]
                    if (
                        v["both"] != score["guaranteed_pN_nm"]
                        or summarize(choices)["both"] != score["passing_both"]
                    ):
                        raise ValueError("Different torque or count")
                    tested[name] = dict(
                        floors=v,
                        passing=score["passing_both"],
                        stiffness=study["static"][name]["status"],
                        compliance=cycles["judgments"][name]["status"],
                    )
                complete = [k for k, v in tested.items() if v["floors"]["both"] is not None]
                torques = [tested[k]["floors"]["both"] for k in complete]
                by_load.append(
                    dict(
                        load_pN_nm=load,
                        starts=summarize(rows),
                        qualified=complete,
                        stiffness_pass=[k for k in complete if tested[k]["stiffness"] == "met"],
                        compliance_pass=[
                            k for k in complete if tested[k]["compliance"] == "passed"
                        ],
                        range_pN_nm=[min(torques), max(torques)] if torques else None,
                        bodies=tested,
                    )
                )
            services[drive] = dict(starts=summary, by_start=by_start, by_load=by_load)
        result[str(limit)] = services
    return dict(panels=panels, budgets=result)


def analyze():
    plan, study, elastic, rows = archive.observations()
    return dict(
        version="five-loads-comparison-1",
        script=digest(Path(__file__)),
        scorer=digest(Path(scores.__file__)),
        study=digest(archive.RESULTS),
        cycles=digest(archive.CYCLES),
        **compare(archive.runs.settings(), plan, study, elastic, rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--record", action="store_true")
    choice.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = analyze()
    league.ensure(OUT, result, verify=args.verify)
    print(digest(OUT))
    for k, drive in result["budgets"]["90"].items():
        print(k, drive["starts"])


if __name__ == "__main__":
    main()
