"""Replay every simultaneous update through the shared interaction table on the CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.rival import league

from . import bridge_fit as run
from . import support_audit as shared

p = run.p
read = run.fit.fit.reader
array = shared.array
METRIC_TOL = 1.0e-9
GRAD_TOL = 2.0e-9


def scores(path, key):
    t = read(path)
    if set(t) != {key}:
        raise ValueError("Unexpected scores")
    return array(t[key], (p.CONTEXTS, p.WIDTH))


def check_epoch(bank, order, z, base, cfg, phase, anchors, mean, grad):
    expected, cost = p.replay(bank, order, z, base, cfg, phase, anchors=anchors)
    if (
        mean.shape != expected.shape
        or grad.shape != cost.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(grad).all()
    ):
        raise ValueError("Different step dimensions or nonfinite values")
    a = float(np.abs(expected - mean).max())
    g = float(np.abs(cost - grad).max())
    if not a <= METRIC_TOL or not g <= GRAD_TOL or np.any(grad[p.ACTIVE :]):
        raise ValueError(f"Different metrics or gradient: {a} {g}")
    return a, g


def review(bank, base, cfg, seed, phase, history, raw, items, anchors):
    size = p.CONTEXTS, p.WIDTH
    count = cfg["supervised_epochs" if phase == "supervised" else "game_epochs"]
    if (
        len(items) != count
        or set(raw) != {"scores"}
        or set(history) != {"gradients", "metrics", "norms"}
        or (anchors is None) != (phase == "supervised")
    ):
        raise ValueError("Different phases or trace fields")
    logits = array(raw["scores"], (count, *size))
    gradients = array(history["gradients"], (count, *size))
    metrics = array(history["metrics"], (count, len(p.LOSS)), np.float64)
    norms = array(history["norms"], (count, 2))
    if (
        np.any(norms < 0)
        or not np.all(norms.any(0))
        or not np.array_equal(logits[0], base if anchors is None else anchors)
    ):
        raise ValueError("Missing updates or unequal starting point")
    errors = []
    for e, summary in enumerate(items):
        order = p.order(bank, seed, e, phase)
        if run.stats(e, order, metrics[e], norms[e]) != summary:
            raise ValueError("Changed update order or summary")
        errors.append(
            check_epoch(bank, order, logits[e], base, cfg, phase, anchors, metrics[e], gradients[e])
        )
    return dict(
        updates=count,
        groups=count * (len(bank) // 4),
        examples=count * (len(bank) // 4) * 4,
        value_error=max(x[0] for x in errors),
        gradient_error=max(x[1] for x in errors),
    )


def audit(root, readouts, plan, doc, inputs, bank, codec):
    trace = run.fit.read(root / "fit.json")
    parts = trace["parts"]
    if (
        run.fit.read(root / "plan.json") != plan
        or {k: v["plan"] for k, v in parts.items()} != doc["groups"]
        or set(trace["seeds"]) != {str(s) for s in p.SEEDS}
    ):
        raise ValueError("Changed training receipt")
    for i, _, entry in run.enc.chunks(codec, plan["tokenizer"], inputs):
        if entry != doc["groups"][str(i)]:
            raise ValueError("Different interaction prompts")
    base_path = root / "base.safetensors"
    job = run.prior.binding(digest(root / "plan.json"), parts, digest(base_path))
    if trace["job"] != job:
        raise ValueError("Changed training activations")
    base = scores(base_path, "base")
    keys = set()
    phases = {}
    for seed in p.SEEDS:
        saved = trace["seeds"][str(seed)]
        if set(saved) != set(p.STAGES):
            raise ValueError("Unexpected stages")
        results = {}
        frozen = None
        for phase in p.STAGES:
            home = run.folder(root, seed, phase)
            path = run.folder(readouts, seed, phase).with_suffix(".safetensors")
            r = saved[phase]
            if home.is_symlink() or r != run.complete(home, path, job, seed, phase):
                raise ValueError("Different phase receipt")
            shared.adapters(home)
            keys.update(r["adapters"].values())
            final = scores(home / "result.safetensors", "pair")
            note = review(
                bank,
                base,
                plan["optimizer"],
                seed,
                phase,
                read(home / "history.safetensors"),
                read(path),
                r["history"],
                frozen,
            )
            if phase == "supervised":
                frozen = final
            note["result"] = p.pack(final, "<f4")
            results[phase] = note
            print(seed, phase, note, flush=True)
        phases[str(seed)] = results
    if len(keys) != 18:
        raise ValueError("Expected eighteen distinct adapters")
    flat = [v for row in phases.values() for v in row.values()]
    return dict(
        version="bridge-fit-1",
        plan=plan,
        run=trace,
        audit=digest(Path(__file__)),
        checks=phases,
        base=p.pack(base, "<f4"),
        adapters=len(keys),
        updates=sum(v["updates"] for v in flat),
        groups=sum(v["groups"] for v in flat),
        examples=sum(v["examples"] for v in flat),
        error=max(v["value_error"] for v in flat),
        gradient_error=max(v["gradient_error"] for v in flat),
    )


def checked(root, readouts, study, tokens, ck):
    args = run.manifest(study, tokens, ck)
    with league.lock(root, verify=True), league.lock(readouts, verify=True):
        if (
            root.is_symlink()
            or readouts.is_symlink()
            or any(f.is_symlink() for parent in (root, readouts) for f in parent.iterdir())
        ):
            raise ValueError("Unexpected training link")
        return audit(root, readouts, *args)
