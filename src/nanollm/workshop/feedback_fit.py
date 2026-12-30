"""Fit a new set of Pair Trial players with an explicit hardest-load cue."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest

from . import feedback_queries as q
from . import pair_trial_fit as f

r, b, fit = f.r, f.b, f.fit
REPORT = Path("reports/load-feedback-fit.json")


def source():
    return {**f.source(), **b.a.modules(q, q.grid, q.grid.api, f), __name__: digest(Path(__file__))}


def inputs(path, pin, markers, ck):
    """Regenerate the original labels and prior. Only replace the encoded prompt."""
    if pin != q.grid.settings()["prior"]["training"]:
        raise ValueError("Expected original training cases")
    original = f.inputs(path, pin, q.ORIGINAL, ck)
    codec, batch, context = q.checked(ck, markers)
    reference = original.plan["prefix_plan"]
    if (
        context["feedback"] != original.plan["feedback"]
        or not context["informed"]
        or context["actions"] != reference["actions"]
        or any(
            context[k] != reference[k]
            for k in ("microbatch", "final_batch", "revision", "tokenizer")
        )
        or len(batch.ids) != len(original.targets)
        or not torch.equal(
            torch.diff(batch.lengths, dim=1), torch.diff(original.batch.lengths, dim=1)
        )
        or not (batch.lengths[:, 0] > original.batch.lengths[:, 0]).all()
    ):
        raise ValueError("Unexpected change to measurements or action positions")
    plan = dict(
        original.plan,
        protocol=q.grid.PIN,
        markers=markers,
        prefix_plan=context,
        original=q.grid.settings()["prior"]["fit"],
        source=source(),
    )
    return replace(original, codec=codec, batch=batch, plan=plan)


def train(folder, prepared, saved, ck, *, guard, reserve):
    """Use the Pair Trial optimizer unchanged, with a 400-position causal input."""
    plan = prepared.plan
    if folder.is_symlink() or saved.is_symlink() or folder.resolve() == saved.resolve():
        raise ValueError("Use separate real directories")
    with r.league.lock(folder, verify=False), r.league.lock(saved, verify=True):
        dest = folder / "fit.json"
        if dest.exists() or any(p.is_symlink() for p in folder.iterdir()):
            raise ValueError("Complete or linked training run")
        r.cache.budget(folder, reserve, 245_000_000)
        r.league.ensure(folder / "plan.json", plan, verify=False)
        hidden, note = q.read(saved, plan["prefix_plan"])
        gains = f.g.gains(prepared.measured, prepared.incumbent)
        with r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = r.blocks.Weights(r.backbone.checkpoint("gpt-oss", ck))
            games = f.Games(
                fit.States(hidden.cuda(), prepared.batch.lengths.cuda()),
                torch.as_tensor(prepared.targets, device="cuda"),
                torch.as_tensor(gains, device="cuda"),
                torch.as_tensor(prepared.prior, device="cuda"),
            )
            start = time.monotonic()
            torch.manual_seed(r.SEEDS[0])
            base = f.Player(net, prepared.codec)
            neutral, _ = fit.score(net, base, games.states, check)
            path = folder / "base.safetensors"
            r.save({"base": neutral}, path)
            runs = {}
            for seed in r.SEEDS:
                check(force=True)
                runs[str(seed)] = f.one_seed(
                    folder,
                    net,
                    prepared.codec,
                    games,
                    seed,
                    check,
                    base,
                    neutral,
                    plan,
                    note["sha256"],
                )
            final = dict(
                **plan,
                prefix=note,
                base=digest(path),
                seeds=runs,
                parameters=fit.PARAMETERS,
                resources=r.blocks.stats(),
                seconds=time.monotonic() - start,
            )
        atomic_json(dest, final)
