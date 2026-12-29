"""Supervised and adversarial players for equal-mass carbon exchanges.

Share the Shims losses and the Rebuild final-block execution and trace formats.
No player from another study supplies weights, labels or continuation data.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from atompile import sectors as game
from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import rebuild_fit as common
from . import sector_answers as data
from . import sector_prefix as enc
from . import shim_audit as audit
from . import shim_fit as fit

seeds = common.seeds


@dataclass
class Training:
    obs: list
    labels: np.ndarray

    def __post_init__(self):
        n = data.inputs.settings()["pools"]["train"]
        if (
            len(self.obs) != n
            or self.labels.shape != (n, 6, 8)
            or self.labels.dtype != np.uint8
            or not np.isin(self.labels, [0, 1]).all()
        ):
            raise ValueError("Expected one training observation and six by eight labels per parent")
        for row in self.obs:
            game.validate(row)

    @property
    def pin(self):
        return fingerprint([self.obs, self.labels.tolist()])


def training():
    rows = data.menus("train")
    records = data.load("train", rows)
    values = [data.validate(r, s) for r, s in zip(rows, records, strict=True)]
    labels = np.stack([game.outcomes(x) for x in values])
    return Training([game.observe(r) for r in rows], labels)


def observations():
    return [game.observe(row) for row in data.menus("test")]


def source():
    return {
        **enc.source(),
        **fit.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in (data, audit, league)},
        __name__: digest(Path(__file__)),
    }


def binding():
    if enc.MENUS != data.MENUS or data.inputs.settings()["primary_ppm"] != game.TARGET:
        raise ValueError("Different sector inputs")
    return dict(menus=data.MENUS, protocol=data.CONFIG, training=digest(data.TRAIN))


def fit_plan(rows, plan):
    return dict(**binding(), source=source(), games=rows.pin, prefix_plan=plan)


def train(root, rows, ck, *, guard=False, reserve=10, precomputed=None):
    folder = root / "models"
    codec, tokens, plan = enc.prepare(rows.obs, ck, "train")
    record = fit_plan(rows, plan)
    with league.lock(folder, verify=False):
        output = folder / "fit.json"
        if output.exists():
            raise FileExistsError("Training complete. Verify the original run.")
        cache.budget(folder, reserve, 39_000_000)
        league.ensure(folder / "plan.json", record, verify=False)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            if precomputed is None:
                states, info = common.features(net, tokens, plan, check)
            else:
                x, info = enc.read(precomputed, plan)
                states = fit.States(x.cuda(), tokens.lengths.cuda())
                del x
            started = time.monotonic()
            torch.manual_seed(seeds()[0])
            base = fit.Player(net, codec)
            original, _ = fit.score(net, base, states, check)
            path = folder / "base.safetensors"
            save({"base": original}, path)
            fitted = {}
            for seed in seeds():
                check(force=True)
                fitted[str(seed)] = fit.fitting_seed(
                    folder,
                    net,
                    codec,
                    states,
                    rows.labels,
                    seed,
                    check,
                    base,
                    training=record["training"],
                    activations=info["sha256"],
                )
            note = dict(
                **record,
                prefix=info,
                base=digest(path),
                seeds=fitted,
                parameters=fit.PARAMETERS,
                resources=blocks.stats(),
                seconds=time.monotonic() - started,
            )
        atomic_json(output, note)


def audit_fit(folder, rows, ck):
    _, tokens, plan = enc.prepare(rows.obs, ck, "train")
    bits = rows.labels
    run = fit.read(folder / "fit.json")
    expected = fit_plan(rows, plan)
    base = folder / "base.safetensors"
    if (
        any(run[k] != v for k, v in expected.items())
        or run["prefix"]["plan"] != plan
        or set(run["seeds"]) != set(map(str, seeds()))
        or run["base"] != digest(base)
        or run["parameters"] != fit.PARAMETERS
    ):
        raise ValueError("Different training run")
    raw = fit.fit.reader(base)
    if set(raw) != {"base"}:
        raise ValueError("Unknown original scores")
    original = audit.values(raw["base"], (len(bits), 14))
    checks = {}
    summary = {"base": audit.describe(bits, original[:, :6])}
    saved = set()
    for seed in seeds():
        sub = folder / str(seed)
        item = run["seeds"][str(seed)]
        audit.validate_files(
            sub, item, seed, training=run["training"], activations=run["prefix"]["sha256"]
        )
        logits = fit.fit.reader(sub / "scores.safetensors")
        if set(logits) != set(fit.POLICIES):
            raise ValueError("Missing policies")
        scores = {
            k: audit.values(v, (len(bits), 8 if k == "tester" else 6)) for k, v in logits.items()
        }
        checks[str(seed)] = audit.check_trace(
            bits,
            seed,
            item["history"],
            fit.fit.reader(sub / "trace.safetensors"),
            scores["supervised"],
            tokens.lengths.numpy(),
        )
        for role, z in scores.items():
            saved.add(item["files"][role + ".safetensors"])
            if role == "tester":
                prob = np.exp(audit.logp(audit.tester(z, original)))
                result = dict(
                    frequency=np.bincount(prob.argmax(1), minlength=8).tolist(),
                    mean_peak=float(prob.max(1).mean()),
                )
            else:
                result = audit.describe(bits, z)
            summary[fit.name(seed, role)] = result
    if len(saved) != len(seeds()) * len(fit.POLICIES):
        raise ValueError("Expected distinct adapter weights")
    scores = audit.units(bits)
    rules = game.Rules(rows.obs, bits)
    controls = rules.controls(rows.obs)
    return dict(
        **binding(),
        run=run,
        checks=checks,
        training_metrics=summary,
        rows=len(bits),
        informative=int((scores.max(1) != scores.min(1)).sum()),
        oracle=float(scores.max(1).mean() / 16),
        perfect=int((scores.max(1) == 16).sum()),
        uniform=float(scores.mean() / 16),
        ridge=rules.weights.tolist(),
        controls={k: float(scores[np.arange(len(v)), v].mean() / 16) for k, v in controls.items()},
    )


def request(obs):
    return dict(**binding(), source=source(), fit=digest(data.FIT), observations=fingerprint(obs))


def predict(root, obs, ck, *, guard=False, reserve=10):
    models = root / "models"
    run = fit.read(models / "fit.json")
    if (
        run != fit.read(data.FIT)["run"]
        or run["source"] != source()
        or any(run[k] != v for k, v in binding().items())
    ):
        raise ValueError("Different fitted models")
    frozen = request(obs)
    folder = root / "predict"
    with league.lock(folder, verify=False):
        cache.budget(root, reserve, 5_000_000)
        league.ensure(folder / "plan.json", frozen, verify=False)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            for mode in game.MODES:
                meta = folder / (mode + ".json")
                if meta.exists():
                    continue
                codec, tokens, plan = enc.prepare(obs, ck, mode)
                states, prefix = common.features(net, tokens, plan, check)
                start = time.monotonic()
                z = common.one_at_a_time(net, codec, states, check, common.factors(models, run))
                audit.decisions(z, len(obs))
                file = folder / (mode + ".safetensors")
                save(z, file)
                atomic_json(
                    meta,
                    dict(
                        **frozen,
                        prefix=prefix,
                        scores=digest(file),
                        resources=blocks.stats(),
                        seconds=time.monotonic() - start,
                    ),
                )
                del z, states


def proposals(folder, rows, obs, ck):
    """The hash of this report is mandatory for measuring evaluation stiffnesses."""
    frozen = request(obs)
    registered = fit.read(data.FIT)
    rules = game.Rules(rows.obs, rows.labels)
    if (
        registered["run"]["games"] != rows.pin
        or registered["run"]["source"] != source()
        or not np.allclose(registered["ridge"], rules.weights, rtol=0, atol=1e-10)
    ):
        raise ValueError("Unexpected training data or control")
    out = {**frozen, "controls": rules.controls(obs)}
    for mode in game.MODES:
        _, tokens, plan = enc.prepare(obs, ck, mode)
        meta = fit.read(folder / (mode + ".json"))
        f = folder / (mode + ".safetensors")
        if (
            any(meta[k] != v for k, v in frozen.items())
            or meta["scores"] != digest(f)
            or meta["prefix"]["plan"] != plan
        ):
            raise ValueError("Unmatched prediction table")
        scores, choices = audit.decisions(fit.fit.reader(f), len(tokens.ids))
        out[mode] = dict(logits=scores, choices=choices, run=meta)
    return out
