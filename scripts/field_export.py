"""Export portable contact-aware policies, checking all predicted probabilities and choices."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import field_fit as fit
import field_records as records
import numpy as np

from atompile.fetch import digest
from nanollm.gears import disjoint as dj
from nanollm.gears import field_picker as pick
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint

TOLERANCE = 2e-5
panel = records.panel


def combine(arm, nets, fields):
    if tuple(nets) != pick.SEEDS or len({id(n) for n in nets.values()}) != len(nets):
        raise ValueError("Expected three separate networks in seed order")
    weights = [m.state_dict() for m in nets.values()]
    keys = pick.shapes(arm)
    if any(w.keys() != keys.keys() for w in weights):
        raise ValueError("Wrong network weights")
    return pick.FieldPicker(
        arm, {k: np.stack([w[k].numpy() for w in weights]) for k in keys}, fields
    )


def check(rows, reference, key, p, q, mask=None):
    if [r["id"] for r in reference] != [r["id"] for r in rows]:
        raise ValueError("Different input order")
    if mask is None:
        mask = np.ones(p.shape, dtype=bool)
    expected = [r[key] for r in reference]
    for x in (p, q):
        if [ta.CODES[i] for i in dj.select(x, mask)] != expected:
            raise ValueError(f"Different {key} choices")
    return dict(
        requests=len(rows),
        selections=fingerprint({r["id"]: r[key] for r in reference}),
    )


def compare(selector, nets, inputs, saved, key):
    predictions = {}
    errors = []
    for role, (rows, batch) in inputs.items():
        hidden = batch.hidden.numpy() if batch.hidden is not None else None
        native = np.mean(
            [m.forecast(batch).exp().numpy().astype(np.float64) for m in nets.values()], axis=0
        )
        portable = selector.predict([r["prompt"] for r in rows], hidden=hidden)
        delta = float(np.max(np.abs(native - portable)))
        if not np.isfinite(delta) or delta > TOLERANCE:
            raise ValueError(f"Different {key} probabilities")
        errors.append(delta)
        predictions[role] = dict(
            **check(rows, saved[role], key, native, portable),
            probabilities=int(portable.size),
        )
        if role == "test":
            idx = np.flatnonzero([r["cohort"] == "reserved" for r in rows])
            seven = dj.questions()
            predictions["disjoint"] = check(
                [rows[i] for i in idx],
                saved["disjoint"],
                key,
                native[idx],
                portable[idx],
                dj.mask(seven),
            )
    return predictions, max(errors)


def run(a):
    cfg = fit.settings()
    if tuple(cfg["variants"]) != pick.VARIANTS or tuple(cfg["seeds"]) != pick.SEEDS:
        raise ValueError("New policy or seed")
    fields = fit.source.check(fit.source.DEST, a.reports / fit.source.REPORT.name)
    trained = fit.verify(a)
    saved = records.read(a.reports, a.stage)
    summary = dict(
        stage=a.stage,
        seeds=list(pick.SEEDS),
        training=digest(fit.receipt(a)),
        predictions=digest(a.reports / f"field-{a.stage}.json"),
        table=digest(fit.source.DEST),
        software={
            Path(p).name: digest(Path(p))
            for p in (
                __file__,
                records.__file__,
                pick.__file__,
                pick.base.__file__,
                pick.cf.__file__,
            )
        },
        tolerance=TOLERANCE,
        policies={},
    )
    folder = a.dest / a.stage
    if not a.verify:
        folder.mkdir(parents=True, exist_ok=True)
    for arm in pick.VARIANTS:
        inputs = {role: fit.inputs(a, role, arm, fields) for role in ("validation", "test")}
        for step in cfg["steps"]:
            key = f"{arm}.{step}"
            nets = {seed: fit.restore(a, trained[f"{key}.{seed}"], cfg) for seed in pick.SEEDS}
            raw = combine(arm, nets, fields).serialize()
            sha = hashlib.sha256(raw).hexdigest()
            path = folder / f"turn-{a.stage}-{arm}-{step}.safetensors"
            if not a.verify and not path.exists():
                with path.open("xb") as stream:
                    stream.write(raw)
            loaded = pick.FieldPicker.open(path, variant=arm, fields=fields, sha256=sha)
            results, error = compare(loaded, nets, inputs, saved, key)
            print(key, len(raw), error, sha, flush=True)
            summary["policies"][key] = dict(
                file=path.name, sha256=sha, bytes=len(raw), checks=results
            )
    path = a.reports / f"field-{a.stage}-export.json"
    if a.verify:
        if panel.read(path) != summary:
            raise ValueError("Different export")
    else:
        panel.source.write_once(path, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    fit.options(parser)
    parser.add_argument("--dest", type=Path, default=Path("runs/field-export"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any(
        args.dest.resolve().is_relative_to(p.resolve())
        for p in (args.out, args.cache, args.reports)
    ):
        parser.error("Keep the exported weights separate")
    fit.base.fit.prepare()
    run(args)
