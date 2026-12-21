"""Inspect paired high-speed stresses and failures from the audited AtomPile tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import confirmation, speed
from atompile.fetch import digest
from nanollm.gears import mount_report
from nanollm.gears.operating import failure

LABELS = {
    "expanded": "Expanded library",
    "anchor": "Earlier tip cut",
    "fixed": "Uniform mutations",
    "standard": "Standard library",
    "prior": "Earlier diagonal cut",
    "survey": "Single-rotor survey",
    "intact": "Uncut at new mount",
    "new_mount": "Earlier teeth at new mount",
    "new_rows": "New teeth at earlier mount",
}
TEMPLATE = Path("src/nanollm/gears/speed_lab.html")


def compact(row, support):
    return [
        failure(row, support),
        row.get("delivery_fraction") if row["accurate"] else None,
        row.get("peak_reaction_nn"),
        row.get("min_r_over_sigma"),
        row.get("peak_phase_teeth"),
        row.get("ratio_fraction"),
        row.get("elapsed_ps"),
    ]


def panel(description, stage, scores, summary):
    plan = description["suites"][stage]
    if plan[0]["stratum"] != -1 or len(plan) - 1 != summary["stresses"]:
        raise ValueError("Unexpected number of stresses")
    groups = description["suites"]["groups"]
    indexed = []
    if set(scores) != set(summary["designs"]):
        raise ValueError("Different design panel")
    for i, condition in enumerate(groups):
        indices = [j for j, c in enumerate(plan) if c["stratum"] == i]
        if len(indices) * len(groups) != len(plan) - 1:
            raise ValueError("Uneven speed groups")
        for label, rows in scores.items():
            if (
                len(rows) != len(plan)
                or sum(rows[j]["admissible"] for j in indices)
                != summary["designs"][label]["groups"][i]["passes"]
            ):
                raise ValueError("Incorrect pass count")
        starts = []
        results = {}
        for j in indices:
            row = plan[j]
            trial = row["trial"]
            if any(trial[k] != v for k, v in condition.items()):
                raise ValueError("Incorrect speed group")
            starts.append(
                [
                    row["index"],
                    trial["start"],
                    trial["cold"],
                    trial["span_delta"],
                    trial["axial_delta"],
                    trial["scale"],
                ]
            )
        for name, rows in scores.items():
            results[name] = [
                compact(rows[j], description["cfg"]["duty"]["support"]) for j in indices
            ]
        indexed.append(dict(**condition, starts=starts, results=results))
    return indexed


def payload(root, report):
    source = root / "manifest.json"
    archive = speed.read(source)
    speed.validate(root, archive)
    data = speed.read(report)
    mount_report.compare_lock(archive["report"], data)
    desc = archive["holdout"]
    if desc["choices"] != data["choices"] or set(LABELS) != set(desc["choices"]):
        raise ValueError("Unexpected comparison programs")
    panels = {}
    for stage, meta in archive["files"][speed.TEST].items():
        file = root / speed.TEST / (stage + ".parquet")
        scores = confirmation.read_cases(file, meta, stage, desc, archive["test_signature"])
        summary = data["all_speeds"] if stage == "confirm" else data["repeats"][stage]
        panels[stage] = panel(desc, stage, scores, summary)
    fast = data["fast"]["contrasts"]["expanded_vs_anchor"]["passed"]
    return dict(
        labels=LABELS,
        programs=data["choices"],
        panels=panels,
        primary=fast,
        limit=desc["plan"]["fast_limit_ps"],
        manifest=digest(source),
        report=digest(report),
    )


def write(data, path):
    template = TEMPLATE.read_text()
    notice = Path("third_party/Diamond_Machine_Parts.LICENSE").read_text()
    if template.count("@@MEASUREMENTS@@") != 1 or template.count("@@LICENSE@@") != 1:
        raise ValueError("Missing required page content")
    from html import escape

    content = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    page = template.replace("@@MEASUREMENTS@@", content.replace("<", r"\u003c"))
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(page.replace("@@LICENSE@@", escape(notice)))
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", nargs="?", type=Path, default=Path("examples/assembly/speed.html"))
    parser.add_argument("--tables", type=Path, default=Path("artifacts/atompile/speed"))
    parser.add_argument("--report", type=Path, default=Path("reports/speed.json"))
    a = parser.parse_args()
    write(payload(a.tables, a.report), a.dest)
