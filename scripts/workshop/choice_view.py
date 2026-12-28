"""Link each committed choice to the eight starts of every competing gear pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile import comparison, guide
from atompile import selector_results as sr
from atompile.snapshot import Snapshot
from nanollm.rival import bench, game, session

TEMPLATE = Path(__file__).with_suffix(".html")
PAGE = Path("examples/assembly/choices.html")
REPORT = Path("reports/drive-selector.json")


def trials(db):
    """Keep all failure labels. A zero identifies a successful start."""
    values = {}
    reasons = [[]]
    fields = ["id", "candidate", "drive", "case", "admissible", "failures"]
    for batch in db.batches("measurements", "test", columns=fields):
        for row in batch.to_pylist():
            key = tuple(row[k] for k in fields[:4])
            issues = row["failures"]
            if key in values or not isinstance(issues, list) or bool(issues) == row["admissible"]:
                raise ValueError("Inconsistent failure labels")
            if issues not in reasons:
                reasons.append(issues)
            values[key] = reasons.index(issues)
    return values, reasons


def cells(db, doc, stage, passed, readings):
    codes = list(map(json.loads, doc["options"]))
    count = sr.SIZES[stage]
    points = [None] * count
    values = [[None] * len(codes) for _ in range(count)]
    ref = game.openings()[0]
    for batch in db.batches("panels", "test"):
        for row in batch.to_pylist():
            if row["stage"] != stage or row["build"] not in codes:
                continue
            i = int(row["id"].rsplit(".", 1)[1])
            j = codes.index(row["build"])
            if values[i][j] is not None:
                raise ValueError("Duplicate machine in a group")
            stress = game.Installation(**row["installation"])
            point = dict(
                installation=bench.brief(ref, stress)["installation"],
                normalized=stress.vector,
            )
            if points[i] is not None and points[i] != point:
                raise ValueError("Unmatched installation")
            points[i] = point
            record = []
            for k, drive in enumerate(comparison.DRIVES):
                flags = [
                    readings[row["id"], row["candidate"], drive, case] for case in comparison.CASES
                ]
                if flags.count(0) != passed[j, i // 4, i % 4, k]:
                    raise ValueError("Different count from the selector panel")
                record.extend(flags)
            values[i][j] = record
    if any(point is None for point in points) or any(None in row for row in values):
        raise ValueError("Missing installation or machine")
    return points, values


def payload(root):
    session.configure()
    doc = sr.load()
    report = json.loads(REPORT.read_bytes())
    if report["choices"] != sr.PIN or report["selection"] != doc["selection"]:
        raise ValueError("These outcomes use a different deployment")
    pin = guide.read()["editions"]["two-drives"]["manifest"]
    db = Snapshot(root, sha256=pin)
    readings, reasons = trials(db)
    arms = (*sr.MODELS, "fixed", "oracle")
    groups = {}
    sites = None
    for stage in sr.SIZES:
        panel = report["panels"][stage]
        passed = sr.observations(db, stage, doc)
        policies = {}
        deltas = {}
        for arm in arms:
            if arm == "league":
                continue
            match = sr.compare(doc, passed, stage, "league", arm)
            if panel["league_minus"][arm] != match["difference"]:
                raise ValueError("Different group comparison")
            for name, row in match["policies"].items():
                for k, v in panel["policies"][name].items():
                    if not np.allclose(row[k], v, atol=1e-12, rtol=0):
                        raise ValueError("Different assignment or score")
                if row["scores"] != panel["selected_scores"][name]:
                    raise ValueError("Different saved choices")
                policies[name] = row
            deltas[arm] = match["difference"]
        points, values = cells(db, doc, stage, passed, readings)
        if sites is None:
            sites = points
        elif sites[: len(points)] != points:
            raise ValueError("Finer or longer tests changed installations")
        groups[stage] = dict(policies=policies, deltas=deltas, values=values)
    return dict(
        choices=sr.PIN,
        manifest=pin,
        machines=list(map(json.loads, doc["options"])),
        roles=match["roles"],
        logits=doc["scores"],
        groups=groups,
        sites=sites,
        issues=reasons,
    )


def render(data):
    page = TEMPLATE.read_text()
    anchor = "__CHOICE_DATA__"
    if page.count(anchor) != 1:
        raise ValueError("Expected a single data element")
    inline = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return page.replace(anchor, inline.replace("<", r"\u003c"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("artifacts/tables/two-drives"))
    p.add_argument("--output", type=Path, default=PAGE)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    view = payload(a.archive)
    page = render(view)
    if a.verify or a.output.exists():
        if a.output.read_text() != page:
            raise ValueError("The selector inspection differs from the source data")
    else:
        a.output.parent.mkdir(exist_ok=True, parents=True)
        with a.output.open("x") as stream:
            stream.write(page)
    print(a.output, len(page.encode()), len(view["machines"]), "machines")


if __name__ == "__main__":
    main()
