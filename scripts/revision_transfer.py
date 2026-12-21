"""Preserve the ordered five-call histories and recheck all short measurements before transfer."""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import cycle_panel as panel
import cycle_results as metrics
import cycle_trials as tables
import numpy as np
import portfolio
import pyarrow as pa
import shortlist

from atompile.atlas import referenced
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from atompile.tasks import Example
from nanollm.gears import bank, screen, transfer
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import MovingBrief

CONFIG = Path("configs/revision-transfer.json")
SEAL = "revision-transfer.json"
SHORT = "revision-screens.csv.gz"
LIB = Path("artifacts/snapshots/v1/atompile")


def settings(folder):
    d = panel.read(CONFIG)
    previous = panel.read(Path("configs/cycle-filter.json"))
    spec = d["test"]
    if (
        d["version"] != "revision-transfer-v1"
        or any(digest(Path("configs", k + ".json")) != v for k, v in d["parent_scripts"].items())
        or d["selector"] != digest(folder / portfolio.SEAL)
        or d["backbone"] != panel.read(folder / "cycle-inputs.json")["sha256"]
        or spec["skip"] != previous["per_cell"] + previous["skip_per_cell"]
        or spec["proposals"] != previous["policies"]
        or spec["actions"] != 5
        or spec["take"] != 8
        or spec["cells"] != 24
    ):
        raise ValueError("Different study or training settings")
    return d


def menus(req, spec):
    if list(req["lists"]) != spec["proposals"]:
        raise ValueError("Missing proposer")
    result = {}
    for name, entry in req["lists"].items():
        codes = entry["actions"]
        if (
            len(codes) != spec["actions"]
            or len(codes) != len(set(codes))
            or not set(codes) <= set(shortlist.MENU)
            or entry["move"] not in codes
            or name != "editor"
            and codes[0] != req["opening"]
        ):
            raise ValueError("Unexpected initial action or proposal budget")
        result.update({name + "." + str(i): c for i, c in enumerate(codes, 1)})
    return result


def requests(cfg, archive):
    source = Snapshot(archive, sha256=cfg["source"])
    spec = cfg["test"]

    def origin(k):
        return panel.read(referenced(source.root, source.files, "provenance/" + k + ".json"))

    def records(table):
        return (row for b in source.batches(table, "test") for row in b.to_pylist())

    items = [Example.read(r) for r in records("revision_requests")]
    positions = list(transfer.select(items, 24))
    if (
        len(positions) != len(items)
        or len(items) != 576
        or origin("revision/locked")["recommended"] != "self_play"
    ):
        raise ValueError("Different model or test population")
    earlier = [
        v["id"] for k in ("revision", "cycle-filter") for v in origin(k + "/plan")["requests"]
    ]
    if (
        len(earlier) != len(set(earlier))
        or len(earlier) != 264
        or set(earlier) != {r.id for slot, r in positions if slot < spec["skip"]}
    ):
        raise ValueError("Do not overlap earlier studies")
    index = collections.defaultdict(dict)
    for r in records("revision_decisions"):
        if r["policy"] in index[r["id"]]:
            raise ValueError("Repeated policy")
        index[r["id"]][r["policy"]] = r
    if any(
        set(options) != {*spec["proposals"], "opening", "screen"} for options in index.values()
    ) or set(index) != {ex.id for ex in items}:
        raise ValueError("Incomplete saved decisions")
    out = []
    for slot, ex in positions:
        pos = slot - spec["skip"]
        if not 0 <= pos < spec["take"]:
            continue
        choices = index[ex.id]
        lists = {}
        for k in spec["proposals"]:
            r = choices[k]
            if r["calls"] != 5:
                raise ValueError("Wrong budget")
            lists[k] = {
                name: r[name] for name in ("actions", "move", "short_utility", "passed", "best")
            }
        item = dict(
            id=ex.id,
            slot=pos,
            brief=json.loads(ex.details),
            opening=choices["opening"]["move"],
            lists=lists,
        )
        out.append(dict(**item, choices=menus(item, spec)))
    return out


def short_rows(tasks, a):
    obs = portfolio.observations(a, bank.GEARS["test"])
    for r in tasks:
        b = MovingBrief(**r["brief"])
        x = screen.measurements(b, r["choices"].values(), obs[b.mesh])
        for code, values in x.items():
            yield dict(id=r["id"], code=code, **{k: round(v, 12) for k, v in values.items()})


def validate(cfg, items, text):
    spec = cfg["test"]
    data = dict(settings=cfg, requests=items)
    metrics.groups(data)
    book = {r["id"]: {} for r in items}
    if len(book) != len(items):
        raise ValueError("Repeated drive brief")
    for row in tables.rows(text):
        key, code = row.pop("id"), row.pop("code")
        if code in book[key] or tuple(row) != screen.COLUMNS:
            raise ValueError("Repeated placement or changed short features")
        values = {k: float(v) for k, v in row.items()}
        if not np.isfinite(screen.vector(values)).all():
            raise ValueError("Non-finite short feature")
        book[key][code] = values
    summary = {mode: collections.Counter() for mode in spec["proposals"]}
    for req in items:
        x = book[req["id"]]
        if (
            menus(req, spec) != req["choices"]
            or list(dict.fromkeys(req["choices"].values())) != list(x)
            or MovingBrief(**req["brief"]).mesh not in bank.GEARS["test"]
        ):
            raise ValueError("Missing observations or reordered proposals")
        for name in spec["proposals"]:
            r = req["lists"][name]
            codes = r["actions"]
            observed = [x[c]["league"] for c in codes]
            passed = [round(36 * x[c]["all_passed"]) for c in codes]
            if (
                passed != r["passed"]
                or not np.allclose(r["best"], np.maximum.accumulate(observed), rtol=0, atol=1e-11)
                or not math.isclose(max(observed), r["short_utility"], rel_tol=0, abs_tol=1.0e-11)
                or not math.isclose(
                    x[r["move"]]["league"], max(observed), rel_tol=0, abs_tol=1.0e-11
                )
            ):
                raise ValueError("Original recommendation does not match the measurements")
            summary[name].update(
                dict(
                    passed=int(max(passed) == 36),
                    same_opening=int(codes[0] == req["opening"]),
                    shared_with_ranking=len(set(codes) & set(req["lists"]["ranking"]["actions"])),
                )
            )
    data.update(
        short={k: dict(v) for k, v in summary.items()},
        placements=sum(map(len, book.values())),
        observations=fingerprint(text),
    )
    return data, book


def freeze(a):
    cfg = settings(a.reports)
    tasks = requests(cfg, a.atompile)
    text = tables.csv_text(short_rows(tasks, a))
    data, _ = validate(cfg, tasks, text)
    tables.save(a.reports / SHORT, text)
    panel.source.write_once(a.reports / SEAL, data)


def recover(folder):
    import gzip

    data = panel.read(folder / SEAL)
    cfg = settings(folder)
    text = gzip.decompress((folder / SHORT).read_bytes()).decode()
    expected, measurements = validate(cfg, data["requests"], text)
    if expected != data:
        raise ValueError("Changed panels or observations")
    return data, measurements


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--atompile", type=Path, default=LIB)
    p.add_argument("--freeze", action="store_true")
    a = p.parse_args()
    pa.set_cpu_count(1)
    if a.freeze:
        freeze(a)
    data, _ = recover(a.reports)
    jobs, links = shortlist.schedule(data, tables.virtual_grids())
    print(fingerprint(data), data["placements"], len(jobs), sum(map(len, links.values())))
    print(data["short"])
