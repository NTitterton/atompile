"""Join the five frozen dataset inventories and the audited science and design counts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

HTML = Path(__file__).resolve().parents[1] / "examples/data/breakdown.html"
DATA = '<script id="atompile" type="application/json">'
SPLITS = ("train", "validation", "test")
SIZES = ("verified_bytes", "frames", "aligned", "fit_questions")
PHYSICAL = (
    "atoms",
    "frames",
    "examined",
    "objects",
    "full_objects",
    "verified_bytes",
    "source_bytes",
    "with_energy_ev",
    "with_forces_ev_a",
    "with_charges_e",
    "with_stress_native",
)
STAGES = (
    "trial_train",
    "continuation_train",
    "force_train",
    "force_play",
    "validation",
    "test",
    "fit_questions",
    "fit_rows",
    "fit_geometries",
    "fit_sites",
)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(folder, science, raw, qa):
    items = {}
    with (folder / "science-sources.csv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            source = row["source"]
            if source in items or urlsplit(row["origin"]).scheme != "https":
                raise ValueError("Duplicate or unrecognized origin")
            stats = raw["sources"][source]
            details = {k: stats.get(k, 0) for k in PHYSICAL}
            if any(int(row[k]) != details[k] for k in ("frames", "verified_bytes")):
                raise ValueError("Data audit differs from source table")
            qa_counts = qa["sources"].get(source, {})
            fitted = science["sources"].get(source, {})
            if any(int(row["aligned_" + s]) != qa_counts.get(s, 0) for s in SPLITS) or any(
                int(row[k]) != fitted.get(k, 0) for k in STAGES
            ):
                raise ValueError("Different question counts")
            placement = sum(int(row[k]) for k in STAGES[:4])
            if placement != int(row["fit_questions"]):
                raise ValueError("Unexpected training stage")
            details.update({k: int(row[k]) for k in STAGES})
            details.update(
                {k: row[k] for k in ("family", "role", "origin", "license", "credit", "revision")}
            )
            details["aligned_splits"] = [qa_counts.get(s, 0) for s in SPLITS]
            details["aligned"] = sum(details["aligned_splits"])
            items[source] = details
    expected = {
        **{k: raw["totals"][k] for k in PHYSICAL},
        "aligned": qa["questions"],
        "fit_questions": science["fitting"]["questions"],
    }
    if (
        set(items) != set(raw["sources"])
        or not set(qa["sources"]) <= set(items)
        or not set(science["sources"]) <= set(items)
        or any(sum(r[k] for r in items.values()) != n for k, n in expected.items())
    ):
        raise ValueError("Incomplete source totals")
    return items


def inventory(folder, storage, snapshots):
    file = folder / "tables.csv"
    if sha(file) != storage["csv"]:
        raise ValueError("Wrong dataset CSV")
    tables = {}
    for name, item in storage["datasets"].items():
        pin = snapshots["snapshots"][name]
        if (item["manifest"], item["bytes"], item["files"]) != (
            pin["sha256"],
            pin["bytes"],
            pin["files"],
        ) or item["data_bytes"] + item["other_bytes"] != item["bytes"]:
            raise ValueError("Wrong dataset receipt")
        tables[name] = {
            k: item[k]
            for k in ("manifest", "bytes", "other_bytes", "files", "data_bytes", "data_files")
        }
        tables[name]["configs"] = {}
    with file.open(encoding="utf8", newline="") as stream:
        for v in csv.DictReader(stream):
            name, cfg, split = v["edition"], v["config"], v["split"]
            pages = storage["datasets"][name]["column_page_bytes"][cfg]
            item = tables[name]["configs"].setdefault(
                cfg, dict(section=v["section"], fields=pages, splits={})
            )
            if (
                v["section"] != item["section"]
                or set(v["columns"].split()) != set(pages)
                or split in item["splits"]
            ):
                raise ValueError("Inconsistent field list or split")
            item["splits"][split] = {
                k: int(v[k]) for k in ("rows", "shards", "bytes", "page_bytes")
            }
    for name, t in tables.items():
        total = Counter()
        measure = storage["datasets"][name]
        if len(t["configs"]) != measure["tables"]:
            raise ValueError("Missing configuration")
        for info in t["configs"].values():
            size = Counter()
            for row in info["splits"].values():
                size.update(row)
                size["splits"] += 1
            if (
                size["page_bytes"] != sum(info["fields"].values())
                or size["page_bytes"] > size["bytes"]
            ):
                raise ValueError("Unbalanced field bytes")
            total.update(size)
        if (total["splits"], total["shards"], total["bytes"]) != (
            measure["splits"],
            t["data_files"],
            t["data_bytes"],
        ):
            raise ValueError("Unbalanced dataset size")
    return tables


def placement(coverage):
    out = {}
    for split, group in coverage["placements"].items():
        out[split] = {}
        for task, value in group.items():
            if any(
                sum(x[k] for x in value["by_part"].values()) != n for k, n in value["total"].items()
            ):
                raise ValueError("Inconsistent part counts")
            keep = (
                "requests",
                "legal_choices",
                "checks",
                "robust_choices",
                "nominal_possible",
                "robust_possible",
                "nominal_best_passed_all",
                "one_robust_choice",
            )
            out[split][task] = {
                name: {k: row[k] for k in keep} for name, row in value["by_part"].items()
            }
    return out


def scores(folder, source_rows, pin):
    """Use verified corrected answers, with denominators for each source within a task."""
    card = read(folder / "science-scores.json")
    cells = folder / "science-scores.csv"
    if (
        card["snapshot"] != pin
        or card["csv_sha256"] != sha(cells)
        or card["sources"] != sha(folder / "science-sources.csv")
        or card["placement"] != sha(folder / "placement.json")
        or card["corrections"] != sha(folder / "force-sensitivity.json")
    ):
        raise ValueError("Changed performance reference")
    columns = (
        "test",
        "frequent_correct",
        "pretrained_correct",
        "supervised_correct",
        "self_play_correct",
    )
    by_task = {
        k: dict(
            items={},
            total=[r[c] for c in columns],
            uniform=r["uniform_expected"],
            changed=r["changed"],
            gained=r["gained"],
            lost=r["lost"],
            distinct=len(r["self_play_histogram"]),
        )
        for k, r in card["tasks"].items()
    }
    with cells.open(newline="") as stream:
        for x in csv.DictReader(stream):
            key, src = x["task"], x["source"]
            if (
                src not in source_rows
                or source_rows[src]["family"] != x["family"]
                or src in by_task[key]["items"]
            ):
                raise ValueError("Wrong source or duplicate result")
            counts = [int(x[c]) for c in columns]
            if counts[0] < 1 or any(not 0 <= v <= counts[0] for v in counts):
                raise ValueError("Invalid accuracy count")
            by_task[key]["items"][src] = counts
    for k, block in by_task.items():
        if (
            list(map(sum, zip(*block["items"].values(), strict=True))) != block["total"]
            or block["total"][4] - block["total"][3] != block["gained"] - block["lost"]
            or len(block["items"]) != card["tasks"][k]["sources"]
        ):
            raise ValueError("Incomplete performance counts")
    totals = list(map(sum, zip(*(r["total"] for r in by_task.values()), strict=True)))
    if (
        len(by_task) != 8
        or sum(len(r["items"]) for r in by_task.values()) != card["cells"]
        or totals[0] != card["questions"]
        or totals[-1] != card["headline"]["self_play_correct"]["correct"]
    ):
        raise ValueError("Missing science tasks or checkpoint results")
    return dict(
        tasks=by_task,
        total=totals,
        sources=card["test_sources"],
        corrected=card["corrected"],
        compositions=card["compositions"],
        macro=card["headline"]["self_play_correct"]["equal_task_accuracy"],
    )


def measurements(folder, inputs, stream):
    path = folder / "label-coverage.csv"
    stats = read(folder / "label-coverage.json")
    if stats["snapshot"] != stream["snapshot"] or stats["sha256"] != sha(path):
        raise ValueError("Different frame coverage")
    actual = Counter()
    records = []
    sums = Counter()
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            src, part, code = row["source"], row["split"], row["labels"]
            n, z = int(row["frames"]), int(row["sites"])
            kind = row["chemistry"]
            axes = int(row["periodic_axes"])
            if (
                src not in inputs
                or part not in stream["splits"]
                or axes not in range(4)
                or kind not in ("C", "CH", "other_C", "no_C")
                or n <= 0
                or z < n
                or code != ("".join(k for k in "EFSQ" if k in code) or "-")
            ):
                raise ValueError("Malformed frame group")
            actual[src, part] += n
            sums[src, "frames"] += n
            sums[src, "atoms"] += z
            for k, v in stats["properties"].items():
                if k in code:
                    sums[src, "with_" + v] += n
            records.append(
                [
                    src,
                    part,
                    kind,
                    axes,
                    code,
                    n,
                    z,
                    int(row["min_atoms"]),
                    int(row["max_atoms"]),
                    row["method"],
                    row["software"],
                    row["stress_convention"],
                    int(row["changed"]),
                ]
            )
    for src, source in inputs.items():
        for part, group in stream["splits"].items():
            if group["sources"].get(src, 0) != actual[src, part]:
                raise ValueError("Different frame split counts")
        for field in ("frames", "atoms", *("with_" + v for v in stats["properties"].values())):
            if sums[src, field] != source[field]:
                raise ValueError("Different physical counts")
    if len(records) != stats["cells"]:
        raise ValueError("Missing measurement cells")
    return records


def payload(folder):
    raw = read(folder / "atompile.json")
    science = read(folder / "science-sources.json")
    qa = read(folder / "question-replay.json")
    machines = read(folder / "machine-coverage.json")
    storage = read(folder / "storage.json")
    sets = inventory(folder, storage, read(folder / "snapshots.json"))
    stream = read(folder / "frame-stream.json")
    if (
        sets["atompile"]["manifest"] != qa["snapshot"]
        or stream["snapshot"] != qa["snapshot"]
        or any(sets[k]["manifest"] != v for k, v in machines["snapshots"].items())
    ):
        raise ValueError("Different snapshots")
    inputs = sources(folder, science, raw, qa)
    tasks = {s: qa["splits"][s]["tasks"] for s in SPLITS}
    for split, counts in tasks.items():
        if (
            sum(counts.values())
            != sets["atompile"]["configs"]["tasks_aligned"]["splits"][split]["rows"]
        ):
            raise ValueError("Question counts differ")
    if sum(science["fitting"]["tasks"].values()) != science["fitting"]["questions"]:
        raise ValueError("Incomplete fit history")
    parts = placement(machines)
    assembly = {
        s: {k: r["total"][k] for k in ("requests", "with_pass")}
        for s, r in machines["programs"]["assembly"].items()
    }
    for split, v in parts.items():
        n = (
            sum(r["requests"] for task in v.values() for r in task.values())
            + assembly[split]["requests"]
        )
        if n != sets["machines"]["configs"]["machine_prompts"]["splits"][split]["rows"]:
            raise ValueError("Incorrect machine training population")
    return dict(
        sources=inputs,
        sets=sets,
        distinct=stream["totals"]["distinct"],
        frames=measurements(folder, inputs, stream),
        tasks=tasks,
        fitting=science["fitting"],
        scores=scores(folder, inputs, qa["snapshot"]),
        placement=parts,
        assembly=assembly,
    )


def render(data, template):
    before, first, rest = template.partition(DATA)
    _, last, after = rest.partition("</script>")
    if not first or not last or DATA in after:
        raise ValueError("Missing or duplicate data slot")
    value = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return before + first + value + last + after


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.suffix != ".html":
        p.error("Choose an HTML file")
    data = payload(a.reports)
    html = render(data, HTML.read_text(encoding="utf8"))
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(html, encoding="utf8")
    print(len(data["sources"]), len(data["sets"]), sha(a.out))
