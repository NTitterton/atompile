"""Use the contact architecture with estimated motion features and direct full-turn rewards."""

from __future__ import annotations

import argparse
from pathlib import Path

import fast_inputs as inputs
import fast_tables as tables
import field_fit as field
import torch

from atompile.fetch import digest
from nanollm.gears import fast_picker
from nanollm.gears.tournament import fingerprint

base = field.base
panel = field.panel
ROOT = Path("runs/fast-turn-policies")
RECORD = "fast-fits.json"


def settings():
    spec = tables.settings()
    prototype = field.settings()
    if spec["variants"] != fast_picker.VARIANTS or tuple(prototype["seeds"]) != fast_picker.SEEDS:
        raise ValueError("Unexpected training variant or seed")
    return dict(
        prototype, variants={k: prototype["variants"][v] for k, v in spec["variants"].items()}
    )


def check_menu(reports):
    doc = panel.read(reports / inputs.NAME)
    if (
        doc["configuration"] != tables.PIN
        or doc["table"] != digest(tables.DEST)
        or doc["estimates"] != digest(tables.RECEIPT)
        or doc["states"] != digest(reports / "full-states.json")
        or doc["script"] != digest(Path(inputs.__file__))
        or doc["motions"] != 147072
        or doc["grades"] != 3283200
    ):
        raise ValueError("Wrong approximate measurement schedule")
    for role in base.ta.ROLES:
        x = doc["roles"][role]
        data = doc["interpolated"][role]
        if x["order"] != fingerprint(list(data)) or x["choices"] != fingerprint(
            list(data.values())
        ):
            raise ValueError("Different analytical choices")
    return doc


def plan(a, version=None):
    if a.stage != "full":
        raise ValueError("Requires full-cycle rewards")
    previous = field.plan(a, version)
    check_menu(a.reports)
    return dict(
        **previous,
        fast=tables.PIN,
        estimates=digest(tables.RECEIPT),
        positions=digest(a.reports / inputs.NAME),
        auxiliary={
            Path(f).name: digest(Path(f))
            for f in (
                __file__,
                field.__file__,
                tables.__file__,
                inputs.__file__,
                tables.fe.__file__,
            )
        },
    )


def verify(a):
    cfg = settings()
    doc = panel.read(a.reports / RECORD)
    expected = plan(a, doc["plan"]["torch"])
    tag = fingerprint(expected)
    if panel.read(a.out / tag / "plan.json") != expected:
        raise ValueError("Wrong fast model lineage")
    result = {}
    for job in base.tasks(cfg, tag):
        row = doc["fits"][job["name"]]
        verify_row(a, row, job, cfg, base.start(job, result))
        result[job["name"]] = row
    if base.summary(expected, result) != doc:
        raise ValueError("Unmatched training summaries")
    return result


def verify_row(a, row, job, cfg, parent):
    base.validate(cfg, row, job, parent)
    field.restore(a, row, cfg)


def learn(a):
    cfg = settings()
    meta = plan(a)
    tag = fingerprint(meta)
    print(tag, flush=True)
    folder = a.out / tag
    panel.source.write_once(folder / "plan.json", meta)
    states, rewards = base.fit.get(a, "full")
    fields = tables.read()
    records = {}
    batches = {}
    previous = None
    for job in base.tasks(cfg, tag):
        name, arm, step, seed = (job[k] for k in ("name", "variant", "step", "seed"))
        parent = base.start(job, records)
        log = folder / (name + ".json")
        if not log.exists():
            if arm != previous:
                batches.clear()
                for role, data in states.items():
                    mode = fast_picker.VARIANTS[arm]
                    batches[role] = field.inputs(a, role, mode, fields, data.hidden)[1]
                previous = arm
            net = (
                field.model.Network(cfg, arm, seed)
                if parent is None
                else field.restore(a, parent, cfg)
            )
            role = "train" if step == "sft" else "play"
            curve = list(base.model.train(net, batches[role], rewards[role], cfg, seed, step))
            row = dict(
                **job,
                curve=curve,
                initial=parent["sha256"] if parent else None,
                parameters=sum(t.numel() for t in net.parameters()),
            )
            base.validate(cfg, row, job, parent)
            path = folder / (name + ".safetensors")
            base.encode.save(net.state_dict(), path)
            row["sha256"] = digest(path)
            recovered = field.restore(a, row, cfg).state_dict()
            if any(not torch.equal(recovered[k], v) for k, v in net.state_dict().items()):
                raise ValueError("Different recovered parameters")
            panel.source.write_once(log, row)
        row = panel.read(log)
        verify_row(a, row, job, cfg, parent)
        records[name] = row
        print(name, row["curve"][-1]["train_delivery"], row["sha256"], flush=True)
    doc = base.summary(meta, records)
    panel.source.write_once(a.reports / RECORD, doc)
    print(len(verify(a)), doc["updates"], "updates", doc["duels"], "duels")


def options(p):
    base.fit.options(p)
    p.set_defaults(out=ROOT, stage="full")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(v.resolve()) for v in (a.cache, a.reports)):
        p.error("Keep learned weights separate from inputs and reports")
    base.fit.prepare()
    if a.verify:
        print(len(verify(a)), "fits verified")
    else:
        learn(a)
