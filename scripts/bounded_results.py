"""Recompute the paired motor comparison and step-size sensitivity from the archived rows."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import bevel_motor_view as examples
import bevel_results as paired
import bounded_bevel as experiment

from atompile.fetch import atomic_json, digest

OUT = Path("reports/bounded-bevel.json")
STATS = (
    "input_fraction",
    "output_fraction",
    "late_input",
    "late_output",
    "peak_input_pn_nm",
    "fraction_zero",
    "fraction_at_limit",
    "initial_ke_ev",
    "final_ke_ev",
    "change_ev",
    "motor_positive_ev",
    "net_ev",
    "load_ev",
    "delivery",
)
EXTRA = (
    "late_input",
    "late_output",
    "input_fraction",
    "output_fraction",
    "peak_input_speed",
    "peak_output_speed",
    "fraction_zero",
    "fraction_at_limit",
    "initial_ke_ev",
    "final_ke_ev",
    "initial_pe_ev",
    "final_pe_ev",
    "net_ev",
    "change_ev",
    "stride",
)


def organize(cfg, stage, rows):
    spec = cfg[stage]
    names = list(spec.get("settings", spec.get("controllers", cfg["controllers"])))
    codes = {k: k for k in names}
    labeled = [dict(r, index=r["controller"]) for r in rows]
    data = paired.by_installation(labeled, codes, spec["cases"], spec["dt_ps"])
    if len(rows) != sum(2 * len(v) for v in data.values()):
        raise ValueError("Unexpected launch duration or interval")
    for name, panel in data.items():
        for pair, original in zip(panel, data["feedback"], strict=True):
            if any(
                a["design"] != b["design"] or a["trial"] != b["trial"]
                for a, b in zip(pair, original, strict=True)
            ):
                raise ValueError("Different trial or installation across controllers")
            if any(r["controller"] != name for r in pair):
                raise ValueError("Changed controller")
    return data


def profile(panel):
    stats = paired.describe(panel)
    rows = paired.flat(panel)
    for k, subset in (("all", rows), ("passing", [r for r in rows if not r["violations"]])):
        stats[k] = {
            key: paired.average([r[key] for r in subset if r[key] is not None]) for key in STATS
        }
        stats[k]["count"] = len(subset)
        stats[k]["completed"] = sum(r["status"] == "completed" for r in subset)
        stats[k]["mean_depletion_ev"] = paired.average([max(0.0, -r["change_ev"]) for r in subset])
    return stats


def primary(left, right, cfg):
    if not len(left) == len(right) == cfg["test"]["cases"]:
        raise ValueError("Require every test installation")
    paired.difference(left, right)
    ok, baseline = (paired.checks(data).all(axis=1) for data in (left, right))
    delta = ok.astype(int) - baseline.astype(int)
    return dict(
        installations=len(delta),
        metric="fraction_passing_both",
        feedback=int(ok.sum()),
        fixed=int(baseline.sum()),
        gained=int((delta > 0).sum()),
        lost=int((delta < 0).sum()),
        both=int((ok & baseline).sum()),
        neither=int((~ok & ~baseline).sum()),
        change=float(delta.mean()),
        per_case=delta.tolist(),
        bootstrap=paired.bootstrap(delta, {"testing": cfg["test"]}),
    )


def as_rows(stage, panels):
    for k, data in panels.items():
        source = paired.save_lines(stage, k, {k: k}, data)
        for row, r in zip(source, paired.flat(data), strict=True):
            del row["design"], row["roles"]
            yield dict(controller=k, **row, **r["motor"], **{key: r[key] for key in EXTRA})


def evaluate(cfg, rows):
    if not paired.complete(rows):
        raise ValueError("Nonfinite launch record")
    panels = {
        key: organize(cfg, key, [r for r in rows if r["stage"] == key]) for key in experiment.STAGES
    }
    report = dict(
        protocol=experiment.PIN,
        primary=primary(panels["test"]["feedback"], panels["test"]["fixed"], cfg),
        panels={},
        resolution={},
        continuation=experiment.continuation(rows),
    )
    lines = []
    for stage, systems in panels.items():
        report["panels"][stage] = dict(
            controllers={name: profile(panel) for name, panel in systems.items()},
            feedback_minus={
                key: paired.difference(systems["feedback"], panel)
                for key, panel in systems.items()
                if key != "feedback"
            },
        )
        lines.extend(as_rows(stage, systems))
    for name, fine in panels["repeat"].items():
        coarse = panels["test"][name][: len(fine)]
        change = paired.replicate(coarse, fine)
        for k in ("input_fraction", "output_fraction", "late_input", "late_output"):
            change["metrics"][k] = dict(
                both_complete_max=max(
                    (
                        abs(r[k] - s[k])
                        for r, s in zip(paired.flat(coarse), paired.flat(fine), strict=True)
                        if r["status"] == s["status"] == "completed"
                    ),
                    default=None,
                )
            )
        report["resolution"][name] = change
    txt = io.StringIO()
    w = csv.DictWriter(txt, fieldnames=lines[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(lines)
    if len(lines) != len(rows) or not paired.complete(report):
        raise ValueError("Mismatched row count or nonfinite result")
    return report, txt.getvalue().encode()


def result():
    cfg, _ = experiment.settings()
    records = experiment.read()
    rows = records["rows"]
    _, nominal = examples.archive()
    if [r for r in rows if r["stage"] == "examples"] != nominal:
        raise ValueError("Different nominal launches")
    info, table = evaluate(cfg, rows)
    info.update(
        archive=digest(experiment.OUT),
        records=records["results"],
        examples=digest(examples.OUTPUT),
        code={p.name: digest(p) for p in [Path(__file__), Path(paired.__file__)]},
    )
    return info, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    info, table = result()
    ledger = OUT.with_suffix(".csv")
    if not args.verify and not ledger.exists():
        with ledger.open("xb") as f:
            f.write(table)
    if ledger.read_bytes() != table:
        raise ValueError("Different result table")
    info["table"] = digest(ledger)
    if not args.verify and not OUT.exists():
        atomic_json(OUT, info)
    if not paired.play.same(info, experiment.records.read(OUT)):
        raise ValueError("Different motor summaries")
    print(OUT, digest(OUT), flush=True)
    print(info["primary"]["change"], info["primary"]["bootstrap"]["bounds"])
