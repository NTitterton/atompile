"""Summarize the two-host flywheel follow-up, retaining full measurements and failures."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import flywheel as fw
import flywheel_convergence as fine
import flywheel_refine as extra

from atompile.fetch import atomic_json, digest

STAGES = ("short", "pilot", "paired", "refine", "long", "nominal", "recheck")
ORIGIN = {
    "long": "Mac extended",
    "nominal": "Linux",
    "recheck": "Linux",
    "fine_mac": "Mac 96 pitches",
    "fine_linux": "Linux 96 pitches",
}


def planned(key, observed):
    if key in ("fine_mac", "fine_linux"):
        return list(fine.trials())
    if key in ("short", "pilot"):
        return list(fw.pilot(key == "short"))
    if key == "paired":
        base = list(fw.comparison())
        return base + list(fw.extensions(observed[: len(base)]))
    if key == "nominal":
        return [t for t in fw.comparison() if not t.setup]
    if key == "long":
        return list(extra.long_trials())
    if key not in ("recheck", "refine"):
        raise ValueError("Unknown study")
    return list(extra.trials(key == "recheck"))


def series(folder):
    groups = {}
    engines = {}
    reports = {}
    snapshots = set()
    code = digest(Path(fw.__file__))
    for k in STAGES:
        f = folder / ("fly-" + k + ".json")
        d = json.loads(f.read_bytes())
        snapshots.add(d["snapshot"])
        engine = ORIGIN.get(k, "Mac")
        if (
            k != d["mode"]
            or d["script"] != code
            or engines.setdefault(engine, d["kernel"]) != d["kernel"]
        ):
            raise ValueError("Mixed builds or settings")
        rows = d["rows"]
        for t, r in zip(planned(k, rows), rows, strict=True):
            if r["trial"] != asdict(t) or t.condition != r["condition"]:
                raise ValueError("Unexpected input")
        groups[k] = rows
        reports[k] = dict(
            input_sha256=digest(f),
            host=engine,
            trials=len(rows),
            passes=sum(r["run"]["admissible"] for r in rows),
            steps=sum(r["run"]["steps"] for r in rows),
            status=dict(Counter(r["run"]["status"] for r in rows)),
            checks=d["proofs"],
        )
    if len(snapshots) != 1:
        raise ValueError("Mismatched sources")
    # Three pilot winners were reused in the nominal comparison. The long build
    # independently repeated four trials at a duration accepted by both builds.
    reused = [r for r in groups["pilot"] if r["run"]["admissible"]]
    if len(reused) != 3 or any(r not in groups["paired"] for r in reused):
        raise ValueError("Pilot selection changed")
    if groups["long"][:4] != groups["paired"][-4:]:
        raise ValueError("Extending the step limit changed the 10 fs replay")
    return groups, dict(snapshot=snapshots.pop(), script=code, kernels=engines, stages=reports)


def flat(stage, row):
    t = row["trial"]
    d = t["design"]
    run = row["run"]
    q = run["request"]
    speed = 0.0 if run["cold"] else run["target_driver_rad_ps"]
    driver_ke = 0.5 * run["driver_inertia_ev_ps2"] * speed**2
    follower_ke = 0.5 * run["follower_inertia_ev_ps2"] * (run["ratio"] * speed) ** 2
    return dict(
        stage=stage,
        host=ORIGIN.get(stage, "Mac"),
        case=t["name"],
        wheel=t["wheel"],
        program=d["program"],
        nominal_span_angstrom=d["span"],
        nominal_axial_angstrom=d["axial"],
        stagger_teeth=d["stagger"],
        initial_driver_ke_ev=driver_ke,
        initial_follower_ke_ev=follower_ke,
        tracks=1 if d["stagger"] is None else 2,
        setup=t["setup"],
        condition=row["condition"],
        driver_start=t["start"],
        span_delta=t["dx"],
        axial_delta=t["dz"],
        scale=t["scale"],
        gap_angstrom=row["axial_gap"],
        atoms=row["atoms"],
        passive_sites=row["passive_sites"],
        load_pn_nm=q["loads"][0],
        pitch_ps=q["pitch_ps"],
        support_nn=q["support_nn"],
        failures=" ".join(run["failures"]),
        **{k: v for k, v in run.items() if k not in ("request", "failures")},
    )


def grid(rows):
    cells = {}
    for r in rows:
        t = r["trial"]
        if t["setup"] and t["pitches"] == 32:
            k = (t["name"], t["setup"], round(1000 * t["dt"]), t["wheel"])
            if k in cells:
                raise ValueError("Repeated installation")
            cells[k] = r["run"]
    return cells


def comparisons(groups):
    cells = grid(groups["paired"] + groups["refine"])
    other = grid(groups["recheck"])
    primary = [(name, slot) for name in fw.CASES for slot in range(1, 9)]
    selected = {k for k in primary if cells[*k, 20, "S32"]["admissible"]}
    if selected != set(extra.RECHECK):
        raise ValueError("Different disturbed cases selected on the first host")
    if len(cells) != len(primary) * 6:
        raise ValueError("Missing counterparts")

    def section(names, dt):
        arms = {}
        for wheel in ("S32", "none"):
            x = [cells[*k, dt, wheel] for k in names]
            arms[wheel] = dict(
                n=len(x),
                passed=sum(r["admissible"] for r in x),
                mean_credit=mean(r["credit"] for r in x),
                mean_positive_work_ev=mean(r["positive_work_ev"] for r in x),
                mean_load_work_ev=mean(r["load_work_ev"] for r in x),
                failures=dict(sorted(Counter(f for r in x for f in r["failures"]).items())),
            )
        arms["paired_passes"] = sum(
            all(cells[*k, dt, w]["admissible"] for w in ("S32", "none")) for k in names
        )
        return arms

    stable = {}
    for w in ("S32", "none"):
        stable[w] = [
            list(k) for k in primary if all(cells[*k, dt, w]["admissible"] for dt in (20, 10, 5))
        ]
    retained = [
        [n, s]
        for n, s in stable["S32"]
        if all(other[n, s, dt, "S32"]["admissible"] for dt in (10, 5))
    ]
    return dict(
        first_host={str(dt): section(primary, dt) for dt in (20, 10, 5)},
        preselected={
            str(dt): section([k for k in primary if k[1] in (1, 5, 7)], dt) for dt in (20, 10)
        },
        all_three_steps=stable,
        repeated_on_second_host=retained,
    )


def geometry(folder, exports, report, groups):
    result = {}
    for name in ("A", "B"):
        audit = json.loads((folder / f"check-fly-{name}.json").read_bytes())
        record = exports / f"flywheel-{name}-32-10" / "result.json"
        info = json.loads(record.read_bytes())
        trial = fw.Trial(name, fw.CASES[name], "S32", dt=0.01)
        [original] = [r for r in groups["paired"] if r["trial"] == asdict(trial)]
        if (
            audit["result_sha256"] != digest(record)
            or info["run"] != original["run"]
            or audit["snapshot"] != report["snapshot"]
            or audit["case"] != name
            or any(
                info[k] != audit[k]
                for k in ("snapshot", "case", "samples", "counts", "atoms", "bonds")
            )
        ):
            raise ValueError("Stored poses belong to another experiment")
        result[name] = dict(
            **audit, files=info["files"], initial_checks=len(info["full_contact_samples"])
        )
    return result


def convergence(folder, groups, report):
    results = {}
    for host, prior, repeats in (("mac", "long", 4), ("linux", "recheck", 2)):
        f = folder / f"fly-convergence-{host}.json"
        d = json.loads(f.read_bytes())
        stage = "fine_" + host
        if (
            d["snapshot"] != report["snapshot"]
            or d["script"] != report["script"]
            or d["convergence"] != digest(Path(fine.__file__))
            or d["sensor"] != digest(Path(fine.reactions.__code__.co_filename))
        ):
            raise ValueError("Mismatched source for duration test")
        rows = d["rows"]
        intervals = []
        for i, (r, t) in enumerate(zip(rows, fine.trials(), strict=True)):
            m = r["run"]
            if r["trial"] != asdict(t) or t.condition != r["condition"]:
                raise ValueError("Different convergence settings")
            if i < repeats and {k: v for k, v in r.items() if k != "peaks"} not in groups[prior]:
                raise ValueError("Previous measurements changed when extending the duration limit")
            if (
                sum(v["samples"] for v in r["peaks"]) != m["steps"] + 1
                or max(v["peak_reaction_nn"] for v in r["peaks"]) != m["peak_reaction_nn"]
            ):
                raise ValueError("Missing duration samples or maximum")
            intervals.append(dict(wheel=t.wheel, dt_ps=t.dt, peaks=r["peaks"]))
        results[host] = dict(
            confirmed=repeats,
            series=intervals,
            solver=d["solver"],
            sensor=d["sensor"],
            script=d["convergence"],
        )
        groups[stage] = rows
        report["kernels"][ORIGIN[stage]] = d["kernel"]
        report["stages"][stage] = dict(
            input_sha256=digest(f),
            host=ORIGIN[stage],
            trials=len(rows),
            passes=sum(r["run"]["admissible"] for r in rows),
            steps=sum(r["run"]["steps"] for r in rows),
            status=dict(Counter(r["run"]["status"] for r in rows)),
        )
    return results


def write(folder, exports, out, *, include_fine=True):
    groups, report = series(folder)
    report["disturbed"] = comparisons(groups)
    report["geometry"] = geometry(folder, exports, report, groups)
    if include_fine:
        report["duration"] = convergence(folder, groups, report)
    out.mkdir(parents=True, exist_ok=True)
    trials = out / "flywheel-trials.csv"
    data = [flat(k, r) for k, rows in groups.items() for r in rows]
    fields = list(dict.fromkeys(key for row in data for key in row))
    with trials.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    # Distinguish rows, reruns on other hosts and exact reuse within a build.
    unique = {}
    for stage, rows in groups.items():
        engine = ORIGIN.get(stage, "Mac")
        for r in rows:
            key = (engine, fw.probe.reducer.fingerprint(r["trial"]))
            if unique.setdefault(key, r["run"]) != r["run"]:
                raise ValueError("Contradictory repeats")
    report.update(
        trials_sha256=digest(trials),
        rows=len(data),
        by_build=dict(trajectories=len(unique), steps=sum(v["steps"] for v in unique.values())),
        physical_settings=len({token for _, token in unique}),
        scripts={
            f.name: digest(f)
            for f in (
                Path(__file__),
                Path(extra.__file__),
                Path(fine.__file__),
                Path(__file__).with_name("long_flywheel.py"),
                Path(fw.probe.__file__),
            )
        },
    )
    atomic_json(out / "flywheel.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--examples", type=Path, default=Path("artifacts/examples"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = write(a.folder, a.examples, a.out)
    print(r["rows"], "trials", r["disturbed"]["repeated_on_second_host"])
