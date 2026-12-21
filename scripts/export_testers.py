"""Release both learned opponents and compare all candidate probabilities to Torch."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import coordinate_export as simple
import numpy as np
import stress_fit as fit
import torch

from atompile.fetch import atomic_json, digest
from nanollm.gears import stress_policy as portable
from nanollm.gears import turn_arrays as ta


def combine(arm, n, nets):
    if tuple(nets) != portable.SEEDS or len({id(m) for m in nets.values()}) != len(portable.SEEDS):
        raise ValueError("Need three distinct loaded challengers in seed order")
    tensors = [net.state_dict() for net in nets.values()]
    dims = portable.shapes(arm, n)
    if any(t.keys() != dims.keys() for t in tensors):
        raise ValueError("Wrong learned tester")
    return portable.StressPolicy(
        arm, n, {k: np.stack([t[k].numpy() for t in tensors]) for k in dims}
    )


@torch.no_grad()
def check(model, nets, x):
    """Use ungraded inputs. Do not access any evaluation outcomes."""
    if x.hidden is not None:
        raise ValueError("Testers never get GPT-OSS states")
    errors = []
    for j in range(0, len(x), 64):
        index = torch.arange(j, min(j + 64, len(x)))
        moves = torch.arange(ta.N)[None, :].expand(len(index), ta.N)
        ref = np.mean([net(x, index, moves).exp().double().numpy() for net in nets.values()], 0)
        ref /= ref.sum(-1, keepdims=True)
        requests = x.context[index].numpy().repeat(ta.N, axis=0)
        proposed = x.moves[index].flatten(0, 1).numpy()
        p = model.probabilities(requests, proposed).reshape(ref.shape)
        if not np.allclose(p, ref, rtol=0, atol=simple.TOLERANCE):
            raise ValueError("Changed test probability")
        errors.append(float(np.max(np.abs(p - ref))))
    return max(errors)


def export(a):
    cfg, arch = fit.settings(a)
    fits = fit.run(a, True)
    n = cfg["stages"][a.stage]
    # All challenge policies see physical features alone, whichever designer trained them.
    roles = simple.inputs(a)
    spec = arch["variants"]["geometry"]
    batches = {
        r: fit.initial.model.Batch.read(rows, None, spec) for r, (rows, _, _) in roles.items()
    }
    if not a.verify:
        a.portable.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in cfg["designers"]:
        for arm in portable.ARMS:
            entries = {s: fits[f"{mode}.{arm}.{s}"] for s in cfg["seeds"]}
            nets = {s: fit.restore(a, cfg, arch, r)[1] for s, r in entries.items()}
            raw = combine(arm, n, nets).serialize()
            sha = hashlib.sha256(raw).hexdigest()
            file = a.portable / f"tester-{a.stage}-{mode}-{arm}.safetensors"
            if not a.verify and not file.exists():
                with file.open("xb") as f:
                    f.write(raw)
            model = portable.StressPolicy.open(file, arm=arm, n=n, sha256=sha)
            for role, batch in batches.items():
                error = check(model, nets, batch)
                print(mode, arm, role, error, flush=True)
            results[f"{mode}.{arm}"] = dict(
                file=file.name,
                sha256=sha,
                bytes=len(raw),
                sources=[r["tester"] for r in entries.values()],
            )
    report = dict(
        stage=a.stage,
        protocol=fit.PIN,
        training=digest(fit.report(a)),
        script=digest(Path(__file__)),
        reader=digest(Path(portable.__file__)),
        seeds=cfg["seeds"],
        tolerance=simple.TOLERANCE,
        conditions=n,
        placements={role: len(x) * ta.N for role, x in batches.items()},
        probabilities=len(results) * sum(len(x) for x in batches.values()) * ta.N * n,
        policies=results,
    )
    path = a.reports / f"testers-{a.stage}.json"
    if not a.verify:
        atomic_json(path, report)
    if fit.panel.read(path) != report:
        raise ValueError("Tester receipt changed")
    print(report["probabilities"], "probabilities checked", digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    fit.options(p)
    p.add_argument("--portable", type=Path, default=Path("weights"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if any(
        a.portable.resolve().is_relative_to(p.resolve())
        for p in (a.cache, a.reports, a.out, a.runs)
    ):
        p.error("Use a separate output for the opponent policies")
    fit.labels.prepare()
    export(a)
