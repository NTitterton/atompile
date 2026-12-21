"""Fit a placement ranker from training pairs. Seal choices without reading any long test runs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import math
import shutil
from collections import Counter
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import cycle_labels as labels
import cycle_panel as panel
import cycle_results as results
import cycle_trials as tables
import numpy as np

from atompile.atlas import referenced
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import bank, parts, screen
from nanollm.gears.surface import CLOCKS
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import MovingBrief

CONFIG = panel.BASE / "configs/portfolio.json"
CSV = "portfolio-inputs.csv.gz"
SEAL = "portfolio-choices.json"
TEACHERS = ("robust", "nominal")
HEADER = ("split", "id", "mesh", "code", "by", "primary")


def settings():
    spec = panel.read(CONFIG)
    study = labels.settings()
    training = spec["train"]
    order = ["v1"] + [k for stage, k in panel.policies(study) if stage == "selected" and k != "v1"]
    if (
        digest(labels.CONFIG) != spec["study"]
        or spec["measurements"] != study["physical"]
        or list(screen.GROUPS) != training["groups"]
        or list(screen.METRICS) != training["summaries"]
        or list(screen.COLUMNS[-2:]) != training["other"]
        or spec["test"]["policies"] != order
    ):
        raise ValueError("Ranking experiment does not match the frozen study")
    return spec


def observations(a, gears):
    machines = Snapshot(a.machines, sha256=panel.read(labels.ORIGINAL)["machines"])
    ref = referenced(machines.root, machines.files, panel.rt.REFERENCE)
    if digest(ref) != panel.CAD:
        raise ValueError("Changed gear bodies")
    obs = {}
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / parts.REFERENCE
        dest.parent.mkdir(parents=True)
        shutil.copyfile(ref, dest)
        parts.cad.cache_clear()
        try:
            with chdir(tmp):
                for gear in gears:
                    split = bank.split_for(gear)
                    for k in CLOCKS:
                        referenced(
                            machines.root,
                            machines.files,
                            f"data/gear_moving/{split}/{gear}-k{k}.parquet",
                        )
                    obs[gear] = screen.Motions.read(gear, machines.root / "data/gear_moving")
        finally:
            parts.cad.cache_clear()
    return obs


def features(brief, votes, obs):
    h = screen.measurements(brief, votes.values(), obs[brief.mesh])
    for code, row in h.items():
        names = " ".join(k for k, v in votes.items() if v == code)
        # Keep the same precision for portable CSV and every subsequent fit.
        yield code, names, {key: round(val, 12) for key, val in row.items()}


def training_inputs(a, spec):
    cfg = labels.settings()
    # Check every measured training target and the primary-only physical digest.
    for _ in labels.source_dataset(a, cfg, panel.read(panel.rt.CFG)):
        pass
    records = sorted(
        labels.check.rows(Snapshot(a.package, sha256=a.sha256), "requests"), key=lambda r: r["id"]
    )
    if len(records) != cfg["training"]["eligible"]:
        raise ValueError("Unexpected training set")
    obs = observations(a, spec["train"]["gears"])
    for r in records:
        if r["same_code"]:
            continue
        brief = labels.check.check_request(r)
        votes = {t: r[t + "_target"] for t in TEACHERS}
        for code, name, row in features(brief, votes, obs):
            if round(row["all_passed"] * 36) != r[name + "_short_passes"]:
                raise ValueError("Changed short labels")
            yield dict(
                split="train",
                id=r["id"],
                mesh=brief.mesh,
                code=code,
                by=name,
                primary=r[name + "_primary"],
                **row,
            )


def proposal_inputs(a, spec, data):
    obs = observations(a, bank.GEARS["test"])
    results.groups(data)
    for req in data["requests"]:
        brief = MovingBrief(**req["brief"])
        votes = {k: req["choices"][k] for k in spec["test"]["policies"]}
        for code, names, row in features(brief, votes, obs):
            if (row["all_passed"] == 1) != req["short"][code]:
                raise ValueError("Changed proposal feasibility")
            yield dict(
                split="test",
                id=req["id"],
                mesh=brief.mesh,
                code=code,
                by=names,
                primary=None,
                **row,
            )


def decode(text, spec):
    train, test = {}, {}
    for r in tables.rows(text):
        code, mesh, key = r["code"], r["mesh"], r["id"]
        split = bank.split_for(mesh)
        if (
            tuple(r) != HEADER + screen.COLUMNS
            or r["split"] != split
            or split not in ("train", "test")
            or code not in panel.transfer.GEAR_ACTIONS
            or len(key) != 64
        ):
            raise ValueError("Invalid feature record")
        row = {k: float(r[k]) for k in screen.COLUMNS}
        if (
            not np.isfinite(screen.vector(row)).all()
            or not 0 <= row["all_passed"] <= 1
            or abs(row["all_passed"] * 36 - round(row["all_passed"] * 36)) > 1e-9
        ):
            raise ValueError("Invalid pass frequency or reading")
        group = (test if split == "test" else train).setdefault(
            key, dict(mesh=mesh, features={}, votes={}, target={})
        )
        if mesh != group["mesh"] or code in group["features"]:
            raise ValueError("Changed mesh or repeated design")
        group["features"][code] = row
        if split == "train":
            delivery = float(r["primary"])
            if not 0 <= delivery <= 1.011:
                raise ValueError("Bad target")
            group["target"][code] = delivery
        elif r["primary"]:
            raise ValueError("Test outcomes forbidden")
        names = r["by"].split()
        if not names:
            raise ValueError("Missing model name")
        for k in names:
            if k in group["votes"]:
                raise ValueError("Duplicate proposal")
            group["votes"][k] = code
    study = labels.settings()["test"]
    if (
        set(train) & set(test)
        or len(train) != spec["train"]["pairs"]
        or len(test) != study["take"] * study["cells"]
        or sorted({q["mesh"] for q in train.values()}) != spec["train"]["gears"]
        or any(set(q["votes"]) != set(TEACHERS) or len(q["features"]) != 2 for q in train.values())
        or any(set(q["votes"]) != set(spec["test"]["policies"]) for q in test.values())
    ):
        raise ValueError("Incomplete training or proposal set")
    return train, test


def estimate(train, spec):
    x, y, mesh = [], [], []
    for key in sorted(train):
        req = train[key]
        r, n = (req["votes"][t] for t in TEACHERS)
        x.append(screen.vector(req["features"][r]) - screen.vector(req["features"][n]))
        y.append(req["target"][r] - req["target"][n])
        mesh.append(req["mesh"])
    return screen.train(x, y, mesh, spec["train"]["strengths"])


def picks(ranker, test, spec):
    return {
        key: ranker.choose([q["votes"][t] for t in spec["test"]["policies"]], q["features"])
        for key, q in test.items()
    }


def summarize(test, choices):
    counts = Counter(len(r["features"]) for r in test.values())
    k = sum(n * m for n, m in counts.items())
    names = list(next(iter(choices.values())))
    return dict(
        requests=len(test),
        sizes={str(n): v for n, v in sorted(counts.items())},
        placements=k,
        short_checks=k * 36,
        short_robust_in_pool=sum(
            any(v["all_passed"] == 1 for v in q["features"].values()) for q in test.values()
        ),
        short_passes={
            name: sum(q["features"][choices[i][name]]["all_passed"] == 1 for i, q in test.items())
            for name in names
        },
        common_with_learned={
            name: sum(t["learned"] == t[name] for t in choices.values()) for name in names
        },
    )


def verify_inputs(test, data):
    if list(test) != [q["id"] for q in data["requests"]]:
        raise ValueError("Different test requests")
    for q in data["requests"]:
        group = test[q["id"]]
        if (
            group["mesh"] != q["brief"]["mesh"]
            or any(q["choices"][k] != c for k, c in group["votes"].items())
            or any((r["all_passed"] == 1) != q["short"][c] for c, r in group["features"].items())
        ):
            raise ValueError("Changed actions or feasibility")


def seal(a):
    spec = settings()
    train = list(training_inputs(a, spec))
    data, *_ = panel.prepare(a)
    text = tables.csv_text([*train, *proposal_inputs(a, spec, data)])
    training, test = decode(text, spec)
    verify_inputs(test, data)
    ranker, tuning = estimate(training, spec)
    choices = picks(ranker, test, spec)
    info = dict(
        spec=digest(CONFIG),
        cycles=a.sha256,
        forecasts=fingerprint(data),
        csv_sha256=hashlib.sha256(text.encode("utf8")).hexdigest(),
        tuning=tuning,
        weights=ranker.as_dict(),
        summary=summarize(test, choices),
        choice_sha256=fingerprint(choices),
        choices=choices,
    )
    tables.save(a.out / CSV, text)
    labels.write_once(a.out / SEAL, info)
    return info


def close(x, y):
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return (
            isinstance(y, list)
            and len(x) == len(y)
            and all(close(a, b) for a, b in zip(x, y, strict=True))
        )
    if isinstance(x, float):
        return isinstance(y, (int, float)) and math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-9)
    return x == y


def recover(folder):
    spec = settings()
    info = panel.read(folder / SEAL)
    raw = gzip.decompress((folder / CSV).read_bytes())
    if hashlib.sha256(raw).hexdigest() != info["csv_sha256"] or digest(CONFIG) != info["spec"]:
        raise ValueError("Changed short inputs or settings")
    training, test = decode(raw.decode("utf8"), spec)
    ranker, tuning = estimate(training, spec)
    saved = screen.Ranker.from_dict(info["weights"])
    choices = picks(ranker, test, spec)
    if (
        not close(tuning, info["tuning"])
        or not close(ranker.as_dict(), info["weights"])
        or picks(saved, test, spec) != choices
        or choices != info["choices"]
        or fingerprint(choices) != info["choice_sha256"]
        or summarize(test, choices) != info["summary"]
    ):
        raise ValueError("Failed to reproduce placement selections")
    return info, test


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    panel.inputs(p)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--package", type=Path, default=Path("artifacts/experiments/robust-cycles"))
    p.add_argument("--sha256")
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if not args.replay:
        if not args.sha256:
            p.error("Expected the training cycles manifest digest")
        seal(args)
    info, test = recover(args.out)
    print(info["choice_sha256"], info["summary"])
