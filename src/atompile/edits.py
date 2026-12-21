"""Paired tooth recommendations from two frozen checkpoints and two test grids.

Rebuild the menus, reselect the programs and regrade each episode without Torch
or CAD files. Retain repeated outcomes when two methods propose the same program.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanollm import edit_exposure as bias
from nanollm import edit_repeat as repeat
from nanollm.gears.tournament import fingerprint
from nanollm.library import physical
from nanollm.synthesis import space

from . import assemblies
from .fetch import atomic_json, digest
from .integrated import same
from .tooth import INT, REAL, TEXT, write

VERSION = "assembly-edits-v1"
COUNTS = {"original": 96, "fresh": 128}
DEFAULT = Path("artifacts/atompile/edits")
LIBRARY = Path("artifacts/atompile/library")
OLD = Path("runs/edit-exposure")
read = physical.read
FIELDS = pa.schema(
    dict(
        **assemblies.KEYS,
        panel=TEXT,
        ordinal=INT,
        policy=TEXT,
        checkpoint=TEXT,
        legal_codes=pa.list_(pa.list_(TEXT)),
        logp=pa.list_(pa.list_(REAL)),
        original=pa.list_(TEXT, 5),
        adjusted=pa.list_(TEXT, 5),
        uniform=pa.list_(TEXT, 5),
    )
)
MOTION = (
    assemblies.MEASUREMENT.append(pa.field("panel", TEXT))
    .append(pa.field("ordinal", INT))
    .append(pa.field("policy", TEXT))
    .append(pa.field("rule", TEXT))
)
SCHEMAS = {"assembly_edit_fields": FIELDS, "assembly_edits": MOTION}


@dataclass(frozen=True)
class Shape:
    """Dimensions needed to reconstruct mounts and count sites, without binding a force kernel."""

    teeth: int
    atoms: range

    @property
    def part(self):
        return self


class Dimensions:
    choices = space.Domain.choices
    build = space.Domain.build

    def __init__(self, assembly):
        cols = ("part", "edit", "teeth", "atomic_numbers")
        parts = pq.ParquetFile(assembly / "assembly_parts-reference.parquet").read(columns=cols)
        self.parts = {p: {} for p in space.KNOWN}
        for row in parts.to_pylist():
            part, code = row["part"], row["edit"]
            n = len(row["atomic_numbers"])
            if code in self.parts[part] or n == 0 or row["teeth"] != int(part[1:]):
                raise ValueError("Unexpected assembly part or site count")
            self.parts[part][code] = Shape(row["teeth"], range(n))
        self.cuts = tuple(sorted(self.parts["S8"]))
        if len(self.cuts) != 44 or tuple(sorted(self.parts["S16"])) != self.cuts:
            raise ValueError("Incomplete part library")

    def driver(self, name, code, start):
        if start:
            raise ValueError("This table describes the initial mount only")
        return self.parts[name][code]


def archived_sha(value):
    """Hash an embedded copy using the encoding of fetch.atomic_json."""
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def controls(parent, *, fresh):
    """Map the six-arm comparison to independent measurements from each earlier study."""
    if fresh:
        ids = {}
        for r in pq.read_table(parent / "library_scores-test.parquet").to_pylist():
            labels = set(r["chosen_by"]) & {"original", "adjusted"}
            ids[r["request_id"], r["candidate"]] = [f"supervised_{k}" for k in labels]
        source = "library_motion"
    else:
        source = "assembly_motion"
    records = {}
    for item in pq.read_table(parent / (source + "-test.parquet")).to_pylist():
        if fresh:
            methods = ids[item["request_id"], item["candidate"]]
        else:
            label = item["method"]
            methods = [label + "_original"] if label in bias.MODELS else []
        for method in methods:
            key = item["request_id"], method, item["challenge"]
            if key in records:
                raise ValueError("Duplicate control")
            records[key] = item
    if len(records) != 8 * COUNTS["fresh" if fresh else "original"]:
        raise ValueError("Missing independent control measurements")
    return records


def check_control(value, records, *, fresh):
    methods = (repeat.SFT, repeat.ADJUSTED) if fresh else (repeat.SFT, repeat.RL)
    if value["method"] not in methods:
        return
    key = value["request_id"], value["method"], value["challenge"]
    other = records.pop(key, None)
    if not other or dict(other, method=value["method"], candidate=value["candidate"]) != value:
        raise ValueError("Independent control disagrees with the measured trajectory")


def field_rows(domain, req, prompt, scores, programs, checkpoints, panel, i):
    menus = [
        [f"{j}{k:02d}" for k in menu] for j, menu in enumerate(domain.choices(req.window.pair))
    ]
    keys = assemblies.keys("test", req)
    if (
        prompt["ordinal"] != i
        or any(prompt[k] != v for k, v in keys.items())
        or prompt["legal_codes"] != menus
    ):
        raise ValueError("Question does not match the assembly prompt")
    for model in bias.MODELS:
        programs_by_rule = {
            rule: space.program_codes(programs[repeat.ARMS.index(model + "_" + rule)])
            for rule in bias.VARIANTS
        }
        yield dict(
            **keys,
            panel=panel,
            ordinal=i,
            policy=model,
            checkpoint=checkpoints[model]["sha256"],
            legal_codes=menus,
            logp=scores[model],
            **programs_by_rule,
        )


def precheck(root, assembly, parent, prompts, domain, fresh):
    original = read(assembly / "manifest.json")
    origin = digest(assembly / "inputs/locked.json")
    report = read(root / "report.json")
    source = root / ("predictions.json" if fresh else "scores.json")
    forecasts = read(source)
    values = forecasts["values"]
    if not fresh:
        cfg = original["settings"]
        parity = forecasts["replay"]
        if (
            report["scores"] != digest(source)
            or report["recipe"] != digest(root / "recipe.json")
            or any(report.get(k) != v for k, v in read(root / "recipe.json").items())
            or report["methods"] != list(repeat.ARMS)
            or forecasts["selection"] != origin
            or forecasts["evaluation"] != archived_sha(original["test_recipe"])
            or forecasts["sha256"] != fingerprint(dict(menus=forecasts["menus"], values=values))
            or forecasts["menus"]
            != {
                pair: [list(m) for m in domain.choices(pair)]
                for pair in cfg["training_pairs"] + cfg["transfer_pairs"]
            }
        ):
            raise ValueError("Original exposure forecasts changed")
    else:
        source_plan = read(parent / "forecast.json")
        cfg = source_plan["config"]
        parity = forecasts["parity"]
        lineage = forecasts["lineage"]
        if (
            report["predictions"] != digest(source)
            or report["plan"] != read(repeat.PLAN)
            or lineage["plan"] != digest(repeat.PLAN)
            or lineage["assembly"] != origin
            or lineage["library"] != archived_sha(source_plan["lock"])
            or lineage["source"] != digest(parent / "forecast.json")
            or lineage["parent_scores"] != source_plan["scores"]
            or archived_sha(parity) != source_plan["parity"]
        ):
            raise ValueError("New exposure forecasts changed")
    reqs = [space.Request.read(v["request"]) for v in values]
    if (
        not parity
        or any(b["relative_error"] != 0 for b in parity)
        or len(reqs) != len(prompts)
        or len({r.window for r in reqs}) != len(reqs)
        or fresh
        and reqs != physical.operating_tests(cfg, original["settings"])
    ):
        raise ValueError("Incomplete replay or operating conditions")
    programs = repeat.targets(domain, reqs, values, fresh=fresh)
    if (fresh and forecasts["targets"] != programs) or (
        not fresh and fingerprint(programs) != report["programs"]
    ):
        raise ValueError("Five-field choices changed")
    return cfg, report, reqs, values, programs, original["decision"]["alternatives"]


def blocks(root, report, choices, *, fresh):
    n = len(choices)
    names = [f"block-{first:04d}.json" for first in range(0, n, 4)]
    if set(names) != set(report["files"]):
        raise ValueError("Unexpected block list")
    for first, name in zip(range(0, n, 4), names, strict=True):
        path = root / name
        block = read(path)
        rows = block["rows"]
        if (
            len(rows) != 4
            or digest(path) != report["files"][name]
            or fingerprint(rows) != block["sha256"]
        ):
            raise ValueError("Incomplete block of assembly outcomes")
        if fresh:
            signature = fingerprint(
                dict(
                    predictions=report["predictions"],
                    indices=list(range(first, first + 4)),
                    programs=choices[first : first + 4],
                )
            )
            if block["inputs"] != signature:
                raise ValueError("Wrong sealed inputs")
        elif block["recipe"] != report["recipe"]:
            raise ValueError("Wrong exposure recipe")
        yield from rows


def check_totals(report, domain, cfg, reqs, rows, motion, *, fresh):
    unique = {(v["request_id"], tuple(v["codes"]), v["challenge"]): v for v in motion}
    if (
        len(unique) != report["physical"]
        or sum(v["steps"] for v in unique.values()) != report["steps"]
    ):
        raise ValueError("Changed number of physical integrations or steps")
    if fresh:
        if not same(repeat.stats(domain, cfg, reqs, rows), report["results"]):
            raise ValueError("Paired estimates disagree with the repeat study")
    else:
        for method in repeat.ARMS:
            arm = [v for v in motion if v["method"] == method]
            seen = report["results"][method]
            delivered = math.fsum(v["delivery_fraction"] for v in arm if v["admissible"])
            if (
                len(arm) != seen["conditions"]
                or sum(v["admissible"] for v in arm) != seen["pass_count"]
                or not math.isclose(
                    delivered, seen["delivery_with_pass_credit"] * len(arm), abs_tol=1e-12
                )
                or not math.isclose(
                    math.fsum(v["episode_utility"] for v in arm) / len(arm),
                    seen["score"],
                    abs_tol=1e-12,
                )
            ):
                raise ValueError("Original aggregate measurements changed")


def panel(root, assembly, library, label):
    fresh = label == "fresh"
    domain = Dimensions(assembly)
    parent = library if fresh else assembly
    kind = "library" if fresh else "assembly"
    prompts = pq.read_table(parent / f"{kind}_prompts-test.parquet").to_pylist()
    if len(prompts) != COUNTS[label]:
        raise ValueError("Wrong number of prompts")
    cfg, report, reqs, values, programs, checkpoints = precheck(
        root, assembly, parent, prompts, domain, fresh
    )
    references = controls(parent, fresh=fresh)
    rows = list(blocks(root, report, programs, fresh=fresh))
    fields = []
    motion = []
    for i, (q, v, p, prompt, row) in enumerate(
        zip(reqs, values, programs, prompts, rows, strict=True)
    ):
        fields.extend(field_rows(domain, q, prompt, v, p, checkpoints, label, i))
        for item in repeat.check_window(cfg, domain, i, q, p, row):
            check_control(item, references, fresh=fresh)
            model, rule = item["method"].rsplit("_", 1)
            motion.append(dict(**item, panel=label, ordinal=i, policy=model, rule=rule))
    if references or len(motion) != 24 * len(reqs) or len(fields) != 2 * len(reqs):
        raise ValueError("Missing controls or methods")
    check_totals(report, domain, cfg, reqs, rows, motion, fresh=fresh)
    return dict(assembly_edit_fields=fields, assembly_edits=motion)


def proofs(label):
    if label == "original":
        files = {"report.json": Path("reports/edit-exposure.json")}
        root = OLD
        names = ["scores.json", "recipe.json"]
    else:
        files = {"report.json": repeat.REPORT}
        root = repeat.ROOT
        names = ["predictions.json"]
    names.extend(f"block-{i:04d}.json" for i in range(0, COUNTS[label], 4))
    files.update({k: root / k for k in names})
    return files


def collect(folder, assembly, library, *, create, original=False):
    panels = ("original",) if original else tuple(COUNTS)
    tables = {k: [] for k in SCHEMAS}
    archive = {}
    for label in panels:
        sub = folder / label
        if create:
            sub.mkdir()
        for name, p in proofs(label).items():
            dest = sub / name
            if create:
                shutil.copyfile(p, dest)
            archive[label + "/" + name] = digest(dest)
        for k, v in panel(sub, assembly, library, label).items():
            tables[k].extend(v)
    files = {}
    for k, data in tables.items():
        path = folder / (k + "-test.parquet")
        if create:
            write(path, data, SCHEMAS[k])
        table = pq.ParquetFile(path)
        if table.schema_arrow != SCHEMAS[k] or table.read().to_pylist() != data:
            raise ValueError("Stored tooth decisions or physical tests disagree with the replay")
        files[path.name] = dict(config=k, rows=len(data), sha256=digest(path))
    return dict(
        version=VERSION,
        assembly=digest(assembly / "manifest.json"),
        library=None if original else digest(library / "manifest.json"),
        proofs=archive,
        files=files,
    )


def validate(folder, assembly, library):
    info = collect(folder, assembly, library, create=False)
    if read(folder / "manifest.json") != info:
        raise ValueError("Different assembly edit sources")
    return info


def build(dest=DEFAULT, assembly=physical.ASSEMBLY, library=LIBRARY, *, original=False):
    if not original and (dest.exists() or dest.is_symlink()):
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        folder = Path(scratch) / "tables"
        folder.mkdir()
        info = collect(folder, assembly, library, create=True, original=original)
        if not original:
            atomic_json(folder / "manifest.json", info)
            folder.rename(dest)
    return info


def add_release(pkg, folder, assembly, library):
    info = validate(folder, assembly, library)
    for name, f in info["files"].items():
        pkg.table(f["config"], "test", folder / name, rows=f["rows"], sha256=f["sha256"])
    for name, sha in info["proofs"].items():
        pkg.add(folder / name, "provenance/edits/" + name, sha256=sha)
    pkg.add(folder / "manifest.json", "provenance/edits/manifest.json")
