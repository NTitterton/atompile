"""Score the locked bearing selection on paired installations using archived launches."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter
from pathlib import Path

import bevel_play as play
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.bevel import service, study

REPORT = Path("reports/bevel-results.json")
SIGN = ("forward", "reverse")
PRIMARY = 0.005
METRICS = (
    "credit",
    "delivery",
    "load_ev",
    "ratio",
    "phase_teeth",
    "r_over_sigma",
    "peak_input_pn_nm",
    "relative_error",
)


def complete(values):
    if isinstance(values, dict):
        if not all(complete(v) for v in values.values()):
            return False
    elif isinstance(values, (tuple, list)):
        return all(complete(v) for v in values)
    elif isinstance(values, float):
        return math.isfinite(values)
    return True


def by_installation(rows, roles, n, dt):
    """Key the signed measurements by the physical build, not by a role it may share."""
    found = {}
    for r in rows:
        q = r["trial"]
        if q["dt"] != dt:
            continue
        key = r["index"], r["case"], int(q["load"] < 0)
        if key in found or not complete(r) or q["load"] == 0:
            raise ValueError("Repeated or nonfinite launch")
        found[key] = r
    builds = set(roles.values())
    if set(found) != {(i, j, k) for i in builds for j in range(n) for k in range(2)}:
        raise ValueError("Need both directions at every installation")
    table = {}
    for build in sorted(builds):
        panel = []
        for j in range(n):
            a, b = (found[build, j, k] for k in range(2))
            if a["design"] != b["design"] or a["trial"] != dict(
                b["trial"], load=-b["trial"]["load"]
            ):
                raise ValueError("Unpaired installation")
            panel.append((a, b))
        table[build] = panel
    return table


def flat(panel):
    return [r for pair in panel for r in pair]


def values(panel):
    credit = np.array([[a["credit"], b["credit"]] for a, b in panel], dtype=np.float64)
    return service.utility(credit[:, 0], credit[:, 1])


def checks(panel):
    return np.array([[not a["violations"], not b["violations"]] for a, b in panel], dtype=bool)


def average(a):
    return float(np.mean(a)) if len(a) else None


def peaks(rows):
    mesh = [q["peak_nn"]["mesh"] for q in rows]
    shaft = [max(q["peak_nn"][k] for k in ("shaft_a", "shaft_b")) for q in rows]
    guide = [max(q["peak_nn"][k] for k in ("guide_a", "guide_b")) for q in rows]
    ratio = [q["peak_input_pn_nm"] / abs(q["trial"]["load"]) for q in rows]
    return dict(
        launches=len(rows),
        worst_mesh_nn=max(mesh, default=None),
        worst_shaft_nn=max(shaft, default=None),
        worst_guide_nn=max(guide, default=None),
        minimum_clearance=min((r["r_over_sigma"] for r in rows), default=None),
        worst_phase_teeth=max((r["phase_teeth"] for r in rows), default=None),
        worst_motor_pn_nm=max((r["peak_input_pn_nm"] for r in rows), default=None),
        median_peak_over_load=float(np.median(ratio)) if ratio else None,
        worst_peak_over_load=max(ratio, default=None),
    )


def describe(panel):
    ok = checks(panel)
    rows = flat(panel)
    good = [r for r in rows if not r["violations"]]
    supply = [r["motor_positive_ev"] + max(0.0, -r["change_ev"]) for r in good]
    return dict(
        cases=len(panel),
        both=int(ok.all(1).sum()),
        passes=len(good),
        paired_service=average(values(panel)),
        lowest_service=float(values(panel).min()),
        credited_delivery=average([r["credit"] for r in rows]),
        mean_on_passes=average([r["delivery"] for r in good]),
        work_ratio_on_passes=sum(r["load_ev"] for r in good) / sum(supply)
        if sum(supply) > 0
        else None,
        direction={
            name: dict(
                passes=int(ok[:, i].sum()),
                mean_credit=average([q[i]["credit"] for q in panel]),
                failures=dict(
                    sorted(Counter(k for q in panel for k in q[i]["violations"]).items())
                ),
            )
            for i, name in enumerate(SIGN)
        },
        all_peaks=peaks(rows),
        passing_peaks=peaks(good),
        max_energy_error=max(r["relative_error"] for r in rows),
    )


def bootstrap(x, cfg):
    """Draw each complete paired installation, keeping both signs and choices together."""
    spec = cfg["testing"]["bootstrap"]
    n = cfg["testing"]["cases"]
    if np.shape(x) != (n,) or not np.isfinite(x).all():
        raise ValueError("Primary resampling requires one finite difference per installation")
    rng = np.random.Generator(np.random.PCG64(spec["seed"]))
    sample = rng.integers(n, size=(spec["repeats"], n))
    means = np.mean(x[sample], axis=1)
    return dict(
        unit="installation",
        **spec,
        bounds=np.percentile(means, spec["interval"], method="linear").tolist(),
    )


def difference(left, right, *, primary=None):
    if len(left) != len(right) or any(
        a["trial"] != b["trial"] or a["case"] != b["case"]
        for a, b in zip(flat(left), flat(right), strict=True)
    ):
        raise ValueError("Different service conditions")
    delta = values(left) - values(right)
    a, b = checks(left), checks(right)
    both = a & b
    x, y = (np.array([[r["delivery"] for r in pair] for pair in panel]) for panel in (left, right))
    common = both.all(1)
    mean = average(delta)
    report = dict(
        cases=len(delta),
        change=mean,
        more=int((delta > 1e-12).sum()),
        less=int((delta < -1e-12).sum()),
        ties=int((abs(delta) <= 1e-12).sum()),
        sign_gains=int((a & ~b).sum()),
        sign_losses=int((b & ~a).sum()),
        pair_gains=int((a.all(1) & ~b.all(1)).sum()),
        pair_losses=int((b.all(1) & ~a.all(1)).sum()),
        common_launches=dict(
            count=int(both.sum()),
            selected=average(x[both]),
            control=average(y[both]),
            change=average((x - y)[both]),
        ),
        common_installations=dict(
            count=int(common.sum()),
            selected=average(x[common]),
            control=average(y[common]),
            change=average((x - y)[common]),
        ),
        per_case=delta.tolist(),
    )
    if primary is not None:
        report["bootstrap"] = bootstrap(delta, primary)
    return report


def replicate(a, b):
    """Summarize resolution sensitivity. A failed restart is still a paired outcome."""
    if len(a) != len(b):
        raise ValueError("Different replication sizes")
    coarse = flat(a)
    fine = flat(b)
    for x, y in zip(coarse, fine, strict=True):
        if (
            x["trial"] != dict(y["trial"], dt=2 * y["trial"]["dt"])
            or x["design"] != y["design"]
            or (x["case"], x["index"]) != (y["case"], y["index"])
        ):
            raise ValueError("Different replicate coordinates")
    eligible = np.array(
        [x["status"] == y["status"] == "completed" for x, y in zip(coarse, fine, strict=True)]
    )

    def gap(k):
        v = np.abs(np.array([x[k] - y[k] for x, y in zip(coarse, fine, strict=True)]))
        return dict(
            all_max=float(max(v)),
            both_complete_max=float(max(v[eligible])) if any(eligible) else None,
        )

    return dict(
        launches=len(coarse),
        changed_pass=int((checks(a) != checks(b)).sum()),
        different_failures=sum(
            x["violations"] != y["violations"] for x, y in zip(coarse, fine, strict=True)
        ),
        completed_both=int(eligible.sum()),
        service_change=average(values(b) - values(a)),
        max_abs_service_change=float(abs(values(b) - values(a)).max()),
        metrics={k: gap(k) for k in METRICS},
    )


def tube_control(candidate, control):
    """With imposed drive velocity the zero-angle tube must leave the output unchanged."""
    for r, s in zip(flat(candidate), flat(control), strict=True):
        if (
            dict(r["design"], input_tube=0.0) != s["design"]
            or r["trial"] != s["trial"]
            or any(
                r[k] != s[k]
                for k in (
                    "case",
                    "status",
                    "steps",
                    "load_ev",
                    "ratio",
                    "phase_teeth",
                    "r_over_sigma",
                )
            )
            or any(r["peak_nn"][k] != s["peak_nn"][k] for k in ("mesh", "guide_b", "shaft_b"))
        ):
            raise ValueError("Resetting only the drive tube altered the moving pair")
    return len(candidate) * 2


def save_lines(stage, build, roles, panel):
    for pair, point in zip(panel, values(panel), strict=True):
        for r in pair:
            q, m = r["trial"], r["design"]
            yield dict(
                stage=stage,
                case=r["case"],
                design=build,
                roles=" ".join(k for k, v in roles.items() if v == build),
                dt_fs=1000 * r["dt_ps"],
                cold=int(q["cold"]),
                pitches=q["pitches"],
                start_teeth=q["start"],
                pitch_ps=q["pitch_ps"],
                load_pn_nm=q["load"],
                drive_a=m["mount"]["drive"],
                output_a=m["mount"]["output"],
                lateral_a=m["mount"]["lateral"],
                initial_phase_teeth=m["phase"],
                input_tube_turns=m["input_tube"],
                output_tube_turns=m["output_tube"],
                status=r["status"],
                elapsed_ps=r["elapsed_ps"],
                passed=int(not r["violations"]),
                failures=" ".join(r["violations"]),
                paired_service=point,
                **{k: r[k] for k in METRICS},
                **{k + "_nn": v for k, v in sorted(r["peak_nn"].items())},
                positive_ev=r["motor_positive_ev"],
                depletion_ev=max(0.0, -r["change_ev"]),
            )


def stage_result(cfg, stage, rows, roles):
    record = {"roles": roles, "panels": {}}
    lookup = {}
    lines = []
    for dt in cfg[stage]["dt_ps"]:
        by_id = by_installation(rows, roles, len(study.conditions(cfg, stage)), dt)
        panels = {k: by_id[i] for k, i in roles.items()}
        if "zero_input" in panels:
            record.setdefault("invariance", {})[f"{1000 * dt:g}"] = tube_control(
                panels["selected"], panels["zero_input"]
            )
        record["panels"][f"{1000 * dt:g}"] = dict(
            designs={str(i): describe(v) for i, v in by_id.items()},
            selected_minus={
                k: difference(
                    panels["selected"],
                    v,
                    primary=cfg
                    if (stage == "testing" and dt == PRIMARY and k == "reference")
                    else None,
                )
                for k, v in panels.items()
                if k != "selected"
            },
        )
        for i, panel in by_id.items():
            lines.extend(save_lines(stage, i, roles, panel))
        lookup[dt] = by_id
    if len(lines) != len(rows):
        raise ValueError("Extra measurement")
    return record, lookup, lines


def result(cfg, stages):
    if tuple(stages) != ("testing", "cold", "duration", "refinement")[: len(stages)] or not stages:
        raise ValueError("Expected testing then transfer stages in schedule order")
    for stage in ("training", "validation"):
        play.run(stage, True)
    selection = play.sim.previous("testing")
    grid = study.designs(cfg)
    obj = dict(
        protocol=study.PIN,
        analysis=digest(Path(__file__)),
        winner=selection["winner"],
        selection=digest(play.sim.REPORTS / "bevel-selection.json"),
        panels={},
        options={},
        resolution={},
    )
    lines = []
    for stage in stages:
        rows, roles, proof = play.records(stage, cfg)
        record, tables, extra = stage_result(cfg, stage, rows, roles)
        for i in roles.values():
            obj["options"][str(i)] = list(grid[i])
        obj["panels"][stage] = dict(**record, source=proof)
        lines.extend(extra)
        if stage == "testing":
            base = tables[PRIMARY]
            obj["resolution"]["10_to_5"] = {
                str(i): replicate(tables[0.010][i], p) for i, p in base.items()
            }
        elif stage == "refinement":
            obj["resolution"]["5_to_2.5"] = {
                str(i): replicate([base[i][j] for j in cfg[stage]["indices"]], panel)
                for i, panel in tables[0.0025].items()
            }
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=lines[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(lines)
    if not complete(obj):
        raise ValueError("Nonfinite result")
    return obj, text.getvalue().encode("utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true", help="Check the published report and row table")
    p.add_argument("--through", choices=study.STAGES[3:], default="refinement")
    args = p.parse_args()
    stages = study.STAGES[3 : 1 + study.STAGES.index(args.through)]
    obj, table = result(study.settings(), stages)
    path = (
        REPORT
        if args.through == "refinement"
        else REPORT.with_stem(REPORT.stem + "-" + args.through)
    )
    csv_path = path.with_suffix(".csv")
    if not args.verify and not csv_path.exists():
        csv_path.write_bytes(table)
    obj["csv_sha256"] = digest(csv_path)
    if not args.verify and not path.exists():
        atomic_json(path, obj)
    current = json.loads(path.read_bytes())
    if not complete(current) or not play.same(obj, current) or csv_path.read_bytes() != table:
        raise ValueError("Changed results")
    main = obj["panels"]["testing"]["panels"]["5"]["selected_minus"]["reference"]
    print(path, digest(path), flush=True)
    print("Selected", obj["winner"], "paired change", main["change"], main["bootstrap"]["bounds"])


if __name__ == "__main__":
    main()
