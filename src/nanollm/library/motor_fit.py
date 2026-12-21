"""Instruction-matched adaptation of the library policy to a different drive model."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import boundaries
from nanollm.synthesis import final, space, teachers
from nanollm.synthesis import policy as fields

from . import fit, forecast, motor_rank, motor_score, physical, policy, powered

read = physical.read


def tables(archive):
    cfg = read(powered.PLAN)
    prior = read(physical.PREVIOUS)
    sizes = motor_score.dimensions()
    keys = dict(
        plan=digest(powered.PLAN),
        scorer=digest(Path(motor_score.__file__)),
        ranking=digest(Path(motor_rank.__file__)),
        analysis=digest(Path(motor_score.accounting.__file__)),
        training=digest(Path(__file__)),
    )
    values = {}
    validation = []
    for role in powered.TRAIN:
        panel = powered.Panel.open(powered.ROOT, role, archive, create=False)
        rewards = {}
        for block in panel.blocks():
            motor_score.checked(block, cfg, sizes)
            for q, scores in motor_score.targets(block, role, prior):
                if q in rewards:
                    raise ValueError("Repeated motor request")
                rewards[q] = scores
            if role == "validation":
                validation.append(motor_score.validation(block))
        values[role] = rewards
        keys[role] = digest(panel.folder / "frozen.json")
        keys[role + "_targets"] = fingerprint([[r.record(), v] for r, v in rewards.items()])
        print(role, len(rewards), "checked motor targets", keys[role + "_targets"], flush=True)
    if len(values["supervision"]) != 6912 or len(values["play"]) != 768 or len(validation) != 72:
        raise ValueError("Missing matched training examples")
    return keys, values, validation


def training(plan, device="cpu"):
    domain = space.Domain()
    cfg = read(physical.PLAN)
    prior = read(physical.PREVIOUS)
    parent, origin, rows, datasets = fit.lineage(plan, physical.BASE, prior, domain)
    archive = powered.reference()
    keys, values, blocks = tables(archive)
    groups = {
        role: policy.LibraryBatch(ds, rows[role], domain, device, archive, values[role])
        for role, ds in zip(fit.ROLES, datasets, strict=True)
    }
    for role in powered.TRAIN:
        if set(groups[role].request) != set(values[role]):
            raise ValueError("Changed upstream prompt set")
    study = fit.Training(
        powered.ROOT,
        cfg,
        parent,
        origin,
        keys,
        archive,
        datasets,
        groups,
        policy.Validation(groups["validation"], blocks),
    )
    return study, motor_rank.fixed(values["supervision"])


def original(study, domain):
    # The earlier study committed prompts, decisions and prefix replay separately.
    source = physical.ROOT
    previous = replace(study, root=source)
    path, records = forecast.observations(previous, domain, 0)
    lock = read(source / "locked.json")
    old = read(source / "test/actions.json")
    controls = read(source / "test/fields.json")
    proof = read(source / "test/forecast.json")
    if (
        lock["origin"] != digest(study.origin)
        or lock["archive"] != fingerprint(study.archive)
        or old != forecast.choose(previous, lock, domain, records, controls)
        or proof != forecast.contract(previous, lock, proof["adapter"], old, proof["prefixes"])
    ):
        raise ValueError("Changed speed-controlled policy forecasts")
    return path, records, old, proof


@torch.no_grad()
def predict(plan, study, constant, lock):
    folder = study.root
    if any((folder / role / "protocol.json").exists() for role in powered.TEST):
        raise ValueError("Cannot predict after the powered test opened")
    domain = space.Domain()
    path, records, old, proof = original(study, domain)
    datasets = plan.open([(path, "test")])
    if not datasets or datasets[0].signature != proof["prefixes"]:
        raise ValueError("Changed upstream test prefixes")
    group = fields.Batch(datasets[0], records, domain, "cuda")
    decoder = plan.decoder(plan.load(), [study.datasets[0]])
    checks = boundaries.parity(decoder, datasets, all_batches=True)
    if (
        not checks
        or checks != read(physical.ROOT / "test-parity.json")
        or any(x["relative_error"] for x in checks)
    ):
        raise ValueError("Changed decoder inputs")
    values = [{} for _ in group.request]
    paths = {m: final.checkpoint(folder, lock["alternatives"][m]) for m in motor_rank.MODELS}
    for role, weights in paths.items():
        decoder.restore(load_file(weights))
        logp = group.snapshot(decoder, 1.0).cpu()
        for item, scores, q in zip(values, logp, group.request, strict=True):
            menus = domain.choices(q.window.pair)
            item[role] = [v[list(menu)].tolist() for v, menu in zip(scores, menus, strict=True)]
    decisions = motor_rank.decisions(
        domain, group.request, study.archive, values, old, constant, lock["recommended"]
    )
    decoder.restore(load_file(paths[lock["recommended"]]))
    files = forecast.export(decoder, study, lock, powered.MODEL, domain)
    teachers.persist(
        folder / "predictions.json",
        dict(
            choice=lock,
            plan=digest(powered.PLAN),
            parent=digest(physical.ROOT / "test/forecast.json"),
            constant=constant,
            fields=values,
            decisions=decisions,
            sha256=fingerprint(decisions),
            parity=checks,
            adapter=files,
        ),
    )


def check(study, constant, lock):
    domain = space.Domain()
    _, records, prior, proof = original(study, domain)
    sealed = read(study.root / "predictions.json")
    decisions = motor_rank.decisions(
        domain,
        [r.request for r in records],
        study.archive,
        sealed["fields"],
        prior,
        constant,
        lock["recommended"],
    )
    adapter = powered.MODEL
    if (
        not powered.certificates(study.root, "test")
        or sealed["choice"] != lock
        or sealed["constant"] != constant
        or sealed["decisions"] != decisions
        or sealed["parity"] != read(physical.ROOT / "test-parity.json")
        or any(c["relative_error"] for c in sealed["parity"])
        or digest(physical.ROOT / "test-parity.json") != proof["parity"]
        or read(adapter / "library.json")["choice"] != lock
        or read(adapter / "assembly.json")["choice"] != lock
        or sealed["adapter"] != {k: digest(adapter / k) for k in proof["adapter"]}
    ):
        raise ValueError("Changed powered action forecasts or adapter")
    print("Sealed", len(decisions), "paired choices and", len(sealed["parity"]), "prefix batches")
