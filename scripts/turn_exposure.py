"""Count previously scheduled test physics, without opening any new Full Turns scores."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import full_menu as menu
import numpy as np

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import MovingBrief

read = menu.panel.read
ROOT = menu.REPORTS
OLD = ("transfer", "revision-cycles")
LEGACY = "turn-previous.csv.gz"
CONFIG = "turn-exposure.json"
NAMES = (*OLD, "placement-panel", "cycle-evaluation", "shortlist", "revision-transfer")
TRIALS = tuple(menu.tables.CASES)
TAGS = ("earlier_results", "including_locked")
PINS = {
    "transfer": "f15cb18b17241fae483334f2058f96ce89b22af0d9bae488fed7eeac68cf6cad",
    "revision-cycles": "2cefec45726db3e954af9e578914a75b25925ac903620b47c1833e2479d351e8",
}


def snapshot(root, reports):
    # The two v1 logs are local. Extract only the move and the brief, never an outcome.
    content = io.StringIO()
    w = csv.writer(content, lineterminator="\n")
    w.writerow(["study", "id", "brief", "code"])
    for k in OLD:
        path = root / k / "recipe.json"
        if digest(path) != PINS[k]:
            raise ValueError("Wrong v1 recipe")
        data = read(path)
        for row in data["requests"]:
            for code in sorted({p["move"] for p in row["selected"].values()}):
                w.writerow(
                    [
                        k,
                        row["id"],
                        json.dumps(row["brief"], sort_keys=True, separators=(",", ":")),
                        code,
                    ]
                )
    raw = content.getvalue().encode()
    file = reports / LEGACY
    if not file.exists():
        with file.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=9, mtime=0))
    if gzip.decompress(file.read_bytes()) != raw:
        raise ValueError("Changed archived moves")


def ledger(reports, data):
    cfg = read(menu.panel.source.TRANSFER)
    grids = menu.tables.virtual_grids()
    book = {k: {} for k in NAMES}
    by_id = {q.id: b for q, b in zip(data.records, data.briefs, strict=True)}

    def add(k, rid, code, brief=None):
        b = by_id[rid] if brief is None else brief
        if rid in by_id and by_id[rid] != b:
            raise ValueError("Changed placement brief")
        trials = dict(menu.panel.setups(grids[b.mesh], b, code, cfg, cfg["refine_per_cell"]))
        if tuple(trials) != TRIALS:
            raise ValueError("Different operating conditions")
        row = tuple(t.token for t in trials.values())
        if book[k].setdefault((rid, code), row) != row:
            raise ValueError("Conflicting physical address")
        return row

    with gzip.open(reports / LEGACY, "rt") as f:
        for r in csv.DictReader(f):
            if r["study"] not in OLD:
                raise ValueError("Unexpected legacy study")
            add(r["study"], r["id"], r["code"], MovingBrief(**json.loads(r["brief"])))
    for k in OLD:
        log = read(reports / (k + ".json"))
        if (
            PINS[k] != log["recipe"]
            or len(book[k]) != log["evaluated_placements"]
            or log["config"]["cases"] != cfg["cases"]
            or log["config"]["dt_ps"] != cfg["dt_ps"]
        ):
            raise ValueError("Earlier test differs")
    log = read(reports / "placement-panel.json")
    for r in log["panel"]:
        for code in set(r["moves"].values()):
            add("placement-panel", r["id"], code)
    if len(book["placement-panel"]) != log["evaluated_placements"]:
        raise ValueError("Missing earlier teacher placements")
    log = read(reports / "cycle-evaluation.json")
    file = menu.tables.DECISIONS
    for r in menu.tables.rows(menu.tables.read(reports / file, log["files"][file])):
        tokens = add("cycle-evaluation", r["id"], r["code"])
        if tokens != tuple(r[c + "_token"] for c in TRIALS):
            raise ValueError("Wrong historical trajectory")
    for k in ("shortlist", "revision-transfer"):
        # These files are decision schedules, independent of the long measurements.
        log = read(reports / (k + ".json"))
        for r in log["requests"]:
            b = MovingBrief(**r["brief"])
            for code in set(r["choices"].values()):
                add(k, r["id"], code, b)
    if len(book["revision-transfer"]) != log["placements"]:
        raise ValueError("Incomplete revision schedule")
    for k, stage in book.items():
        if k in ("revision-cycles", "revision-transfer"):
            if any(rid in by_id for rid, _ in stage):
                raise ValueError("Separate revision studies reused a placement question")
        elif any(data.positions[rid] >= 26 for rid, _ in stage):
            raise ValueError("Overlapping question")
    return book


def profile(links, seen):
    selected = np.asarray(links)
    if selected.ndim != 3 or selected.shape[-1] != 4 or not len(selected):
        raise ValueError("Expected a panel of complete four-case settings")
    overlap = seen[selected]
    n = overlap.sum(-1)
    per = (n == 0).sum(-1)
    distinct = np.unique(selected)
    return dict(
        questions=len(selected),
        placements=int(n.size),
        distinct_motions=len(distinct),
        familiar_motions=int(seen[distinct].sum()),
        distinct_suites=len(np.unique(selected.reshape(-1, 4), axis=0)),
        familiar_cases_per_placement=np.bincount(n.ravel(), minlength=5).tolist(),
        fresh_per_question=dict(sorted((str(k), v) for k, v in Counter(per.tolist()).items())),
        median_fresh=float(np.median(per)),
        all_fresh=int((per == selected.shape[1]).sum()),
        no_fresh=int((per == 0).sum()),
    )


def compare(data, book):
    if data.split != "test" or len(data.tokens) != len(set(data.tokens)):
        raise ValueError("Wrong placement grid")
    stages = {}
    prior = set()
    masks = {}
    current = set(data.tokens)
    active = set()
    for k in NAMES:
        suites = book[k]
        tokens = {t for suite in suites.values() for t in suite}
        if k in ("cycle-evaluation", "shortlist", "revision-transfer"):
            active.update(tokens)
        stages[k] = dict(
            questions=len({i for i, _ in suites}),
            placements=len(suites),
            distinct=len(tokens),
            matching=len(tokens & current),
            additional=len((tokens - prior) & current),
            schedule=fingerprint(sorted(tokens)),
        )
        prior.update(tokens)
        if k in ("cycle-evaluation", "revision-transfer"):
            masks[TAGS[len(masks)]] = np.array([t in prior for t in data.tokens])
    if len(active & current) != 17499:
        raise ValueError("Three imported simulation batches differ")
    reserved = np.array([data.positions[q.id] >= 26 for q in data.records])
    stats = {}
    for name, mask in masks.items():
        table = {}
        for group, keep in (
            ("all", np.ones_like(reserved)),
            ("earlier", ~reserved),
            ("reserved", reserved),
        ):
            idx = data.links[keep]
            table[group] = profile(idx, mask)
        table["seen_sha256"] = hashlib.sha256(mask.tobytes()).hexdigest()
        stats[name] = table
    return dict(
        prior=stages,
        imported=len(active & current),
        unimported=len(current - active),
        overlap=stats,
    ), masks


def audit(machines, reports):
    data = menu.load(machines, "test")
    if data.summary() != read(reports / "full-menu.json")["splits"]["test"]:
        raise ValueError("Wrong Full Turns settings or request partition")
    book = ledger(reports, data)
    info, masks = compare(data, book)
    files = [*(k + ".json" for k in NAMES), LEGACY, "full-menu.json", menu.tables.DECISIONS]
    return (
        dict(
            sources={k: digest(reports / k) for k in files},
            script=digest(Path(__file__)),
            **info,
        ),
        data,
        masks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--extract",
        type=Path,
        help="Directory of private v1 run logs, needed only to rebuild the move table",
    )
    p.add_argument("--machines", type=Path, default=menu.MACHINES)
    p.add_argument("--reports", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=ROOT / CONFIG)
    a = p.parse_args()
    if a.extract:
        snapshot(a.extract, a.reports)
    result, _, _ = audit(a.machines, a.reports)
    menu.panel.source.write_once(a.out, result)
    for key in TAGS:
        print(key, result["overlap"][key]["reserved"]["familiar_cases_per_placement"])
    print(digest(a.out))
