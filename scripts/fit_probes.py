"""Fit five-probe designers on Full Turns. Stop and resume between individual fits."""

from __future__ import annotations

import argparse
import copy
import platform
from pathlib import Path

import numpy as np
import probe_inputs as io
import torch
from safetensors.numpy import load, save

from atompile.fetch import digest
from nanollm.gears import probe_game as pg
from nanollm.gears import probe_picker as cpu
from nanollm.gears import turn_arrays as ta
from nanollm.posttrain import probe_policy as policy
from nanollm.posttrain import turn_policy


def identity(cfg, data):
    binding = {}
    for role, (x, y) in data.items():
        x.training(y, role)
        binding[role] = dict(
            **io.proof(x),
            delivery=ta.array_key(y.delivery),
            passed=ta.array_key(y.passed),
        )
    writers = [Path(__file__), *(Path(m.__file__) for m in (policy, turn_policy, pg, ta, io, cpu))]
    return dict(
        protocol=io.fingerprint(cfg),
        inputs=binding,
        code={p.name: digest(p) for p in writers},
        torch=str(torch.__version__),
        numpy=np.__version__,
        arch=platform.machine(),
    )


def individual(folder, context, cfg, data, mode, seed, stage, parent, verify):
    name = f"{mode}.{stage}.{seed}"
    path = folder / (name + ".json")
    weights = folder / (name + ".safetensors")
    model = policy.Designer(mode, seed) if parent is None else copy.deepcopy(parent[0])
    x, y = data["train" if stage == "supervised" else "play"]
    key = dict(
        context=context,
        name=name,
        mode=mode,
        stage=stage,
        seed=seed,
        parent=None if parent is None else parent[1]["sha256"],
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    if not path.exists():
        if verify:
            raise ValueError(f"Missing fit {name}")
        history = list(policy.train(model, x, y, cfg, stage, seed))
        raw = save({k: v.detach().numpy() for k, v in model.state_dict().items()})
        pin = io.store(weights, raw)
        row = dict(**key, sha256=pin, epochs=history)
        io.save(path, dict(fit=row, checksum=io.fingerprint(row)))
    saved = io.read(path)
    row = saved["fit"]
    if (
        path.is_symlink()
        or weights.is_symlink()
        or saved["checksum"] != io.fingerprint(row)
        or row["sha256"] != digest(weights)
        or any(row[k] != v for k, v in key.items())
        or len(row["epochs"]) != cfg["fit"]["epochs"]
    ):
        raise ValueError(f"Different fit {name}")
    for i, log in enumerate(row["epochs"], 1):
        count = len(x) * (1 if stage == "supervised" else cfg["fit"]["group"])
        if (
            log["epoch"] != i
            or log["updates"] * cfg["fit"]["batch"] != len(x)
            or log["searches"] != count
            or log["probes"] != count * pg.CALLS
            or log["duels"] != (count if stage == "league" else 0)
            or not 0 <= log["current"] <= log["duels"]
            or not np.isfinite(list(log.values())).all()
        ):
            raise ValueError("Incomplete fit history")
    model.load_state_dict({k: torch.from_numpy(a) for k, a in load(weights.read_bytes()).items()})
    print(name, row["sha256"], flush=True)
    return model, row


def run(out, cfg, data, *, verify=False):
    if set(data) != {"train", "play"}:
        raise ValueError("Only supervised and play episodes allowed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = identity(cfg, data)
    context = io.fingerprint(spec)
    folder = out / "fits" / context
    if verify and not (folder / "spec.json").exists():
        raise ValueError("Unknown fit context")
    io.save(folder / "spec.json", spec)
    records = []
    bundles = {}
    for mode in pg.MODES:
        fits = {stage: [] for stage in pg.STAGES}
        for seed in pg.SEEDS:
            sft = None
            for stage in pg.STAGES:
                model, record = individual(
                    folder, context, cfg, data, mode, seed, stage, sft, verify
                )
                if stage == "supervised":
                    sft = model, record
                records.append(record)
                fits[stage].append(model.state_dict())
        for stage, states in fits.items():
            fields = {k: np.stack([s[k].detach().numpy() for s in states]) for k in states[0]}
            blob = cpu.Searcher(mode, fields).serialize()
            name = io.weight(mode, stage)
            path = out / "weights" / name
            if verify and not path.exists():
                raise ValueError("Missing ensemble")
            pin = io.store(path, blob)
            cpu.Searcher.open(path, mode=mode, sha256=pin)
            bundles[name] = pin
    totals = {
        k: sum(epoch[k] for r in records for epoch in r["epochs"])
        for k in ("updates", "searches", "probes", "duels", "current")
    }
    report = dict(protocol=io.PIN, spec=spec, fits=records, weights=bundles, total=totals)
    path = out / "reports/probe-fits.json"
    if verify and not path.exists():
        raise ValueError("Missing fit report")
    io.save(path, report)
    print(context, totals, digest(path))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    io.options(p)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Check logs, individual fits and bundles without fitting",
    )
    args = p.parse_args()
    source = io.reader(args)
    run(
        args.out,
        source.cfg,
        {role: source.fitting(role) for role in ("train", "play")},
        verify=args.verify,
    )
