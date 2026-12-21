"""Freeze short measurements and model confidence separately from all long-run outcomes."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import cycle_panel as panel
import cycle_trials as tables
import league_moves as source
import numpy as np
import portfolio
import pyarrow as pa
import shortlist

from atompile.curriculum import examples
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import bank, screen
from nanollm.gears.tournament import fingerprint

CONFIG = panel.BASE / "configs/cycle-league.json"
TRAIN = "league-features.csv.gz"
TRAIN_SEAL = "league-features.json"
TEST = "league-test.json"


def settings(folder):
    spec = panel.read(CONFIG)
    report, cfg, records = source.recover(folder)
    if spec["training"]["moves"] != fingerprint(report) or spec["training"]["teacher"] != digest(
        folder / portfolio.SEAL
    ):
        raise ValueError("Different proposals or starting screen")
    return spec, cfg, records


def rows(requests, obs):
    for key, r in requests.items():
        brief = r["brief"]
        data = screen.measurements(brief, r["moves"], obs[brief.mesh])
        for code, item in data.items():
            yield dict(id=key, code=code, **{k: round(v, 12) for k, v in item.items()})


def table(text, requests):
    data = {key: {} for key in requests}
    for r in tables.rows(text):
        key, c = r["id"], r["code"]
        if (
            tuple(r) != ("id", "code", *screen.COLUMNS)
            or key not in data
            or c in data[key]
            or c not in requests[key]["moves"]
        ):
            raise ValueError("Unexpected or repeated candidate")
        x = {k: float(r[k]) for k in screen.COLUMNS}
        if (
            not np.isfinite(screen.vector(x)).all()
            or any(not 0 <= x[g + "_passed"] <= 1 for g in screen.GROUPS)
            or abs(x["all_passed"] * 36 - round(x["all_passed"] * 36)) > 1e-9
        ):
            raise ValueError("Invalid short observation")
        data[key][c] = x
    if any(list(group) != requests[k]["moves"] for k, group in data.items()):
        raise ValueError("Missing or reordered observation")
    return data


def training_summary(frozen, requests, measurements, ranker):
    counts = Counter()
    selections = {}
    for k, r in requests.items():
        group = measurements[k]
        picked = ranker.choose(r["moves"], group)
        passed = {c for c, v in group.items() if v["all_passed"] == 1}
        counts["available"] += bool(passed)
        counts["passing"] += len(passed)
        for name, c in picked.items():
            counts[name] += c in passed
        selections[k] = picked
    return dict(
        moves=fingerprint(panel.read(frozen / source.SEAL)),
        teacher=digest(frozen / portfolio.SEAL),
        choices=fingerprint(selections),
        short=dict(counts),
        requests=len(requests),
        placements=sum(map(len, measurements.values())),
    )


def train(folder, *, origin=None, dest=None):
    spec, cfg, requests = settings(folder)
    if origin is None:
        dest = folder
        text = gzip.decompress((folder / TRAIN).read_bytes()).decode()
    else:
        machines = Snapshot(origin.machines, sha256=cfg["machines"])
        for ex, (key, r) in zip(examples([source.drive(machines)]), requests.items(), strict=True):
            if (
                ex.id != key
                or ex.split != "train"
                or ex.task != "drive"
                or source.rt.MovingBrief(**json.loads(ex.details)) != r["brief"]
            ):
                raise ValueError("Short inputs no longer match Machines")
        obs = portfolio.observations(origin, bank.GEARS["train"])
        text = tables.csv_text(rows(requests, obs))
    features = table(text, requests)
    ranker = screen.Ranker.from_dict(panel.read(folder / portfolio.SEAL)["weights"])
    info = training_summary(folder, requests, features, ranker)
    info["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    if origin is not None:
        tables.save(dest / TRAIN, text)
        panel.source.write_once(dest / TRAIN_SEAL, info)
    if info != panel.read(dest / TRAIN_SEAL):
        raise ValueError("Different short training features")
    return spec, requests, features, info


def testing(folder, *, origin=None, dest=None):
    spec, _, train_records = settings(folder)
    holdout = shortlist.recover(folder)
    if fingerprint(holdout) != spec["test"]["shortlist"]:
        raise ValueError("Changed test list")
    if origin is not None:
        if digest(origin.v1) != holdout["settings"]["v1"]:
            raise ValueError("Unknown v1 predictions")
        v1 = {r["id"]: r for r in panel.read(origin.v1) if r["task"] == "drive"}
        if len(v1) != 960:
            raise ValueError("Wrong prediction count")
        probs = {}
        for r in holdout["requests"]:
            k = r["id"]
            if v1[k]["moves"] != r["moves"]:
                raise ValueError("Mismatched model proposals")
            probs[k] = v1[k]["probabilities"]
        save = dict(shortlist=fingerprint(holdout), v1=digest(origin.v1), probabilities=probs)
        panel.source.write_once(dest / TEST, save)
    else:
        dest = folder
    meta = panel.read(dest / TEST)
    if (
        meta["shortlist"] != fingerprint(holdout)
        or meta["v1"] != holdout["settings"]["v1"]
        or list(meta["probabilities"]) != [x["id"] for x in holdout["requests"]]
    ):
        raise ValueError("Changed evaluation inputs")
    requests = {}
    for r in holdout["requests"]:
        k = r["id"]
        b = source.rt.MovingBrief(**r["brief"])
        x = np.asarray(meta["probabilities"][k], dtype=float)
        if (
            b.mesh not in bank.GEARS["test"]
            or k in train_records
            or x.shape != (5,)
            or not np.isfinite(x).all()
            or (x <= 0).any()
            or np.diff(x).max() > 1e-6
            or x.sum() > 1.00001
        ):
            raise ValueError("Overlapping request or invalid probabilities")
        requests[k] = dict(brief=b, moves=r["moves"], logp=np.log(x).tolist())
    # Keep only the v1 proposal rows. Other menu positions are controls in a separate study.
    text = gzip.decompress((folder / shortlist.FEATURES).read_bytes()).decode()
    found = {}
    for row in tables.rows(text):
        key, code = row["id"], row["code"]
        if code in requests[key]["moves"]:
            found[key, code] = {k: float(row[k]) for k in screen.COLUMNS}
    features = {k: {c: found[k, c] for c in r["moves"]} for k, r in requests.items()}
    if origin is not None:
        obs = portfolio.observations(origin, bank.GEARS["test"])
        if features != table(tables.csv_text(rows(requests, obs)), requests):
            raise ValueError("Different test measurements")
    return spec, requests, features, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    panel.inputs(p)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--extract", action="store_true")
    a = p.parse_args()
    pa.set_cpu_count(1)
    for func in (train, testing):
        _, records, features, metadata = func(
            a.reports, origin=a if a.extract else None, dest=a.out
        )
        print(func.__name__, len(records), fingerprint(metadata), metadata.get("short"), flush=True)
