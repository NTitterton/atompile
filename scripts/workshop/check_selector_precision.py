"""Probe the role of the four selected experts in the final layer in a recorded GPT-OSS decision.

Use the published prompts and trained factors only. No simulator output or
score from any held-out installation enters this numerical diagnostic.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone, text
from nanollm.workshop import blocks, cache, stream
from nanollm.workshop import drive_fit as fit
from nanollm.workshop import drive_metrics as metrics
from nanollm.workshop import drive_package as package
from nanollm.workshop import drive_selection as data

OUTPUT = Path("reports/drive-selector-precision.json")


def trace(model, hidden, lengths, *, net=None):
    """Read the same final prompt positions under each evaluation path."""
    layer = model.layer
    n = len(lengths)
    indices = torch.arange(n, device=lengths.device)
    pos = lengths - 1 if net is not None else torch.zeros_like(lengths)
    out = {}

    def last(t):
        return t.reshape(n, -1, t.shape[-1])[indices, pos].contiguous()

    def attention(module, inputs, output):
        out["residual"] = last(inputs[0])
        out["normalized"] = last(output)

    def router(module, inputs, output):
        logits, weights, ids = output
        out.update(gate=last(logits), weights=last(weights), experts=last(ids))

    with (
        layer.post_attention_layernorm.register_forward_hook(attention),
        layer.mlp.router.register_forward_hook(router),
    ):
        if net is None:
            out["value"] = model(hidden, lengths)
        else:
            full = stream.block(net, layer, hidden)
            out["value"] = model.score(last(full))
    return out


def apply_set(model, state, ids):
    """Reuse the compact residual, normalized state and gate logits at supplied expert IDs."""
    scores = state["gate"].gather(1, ids)
    weights = scores.softmax(dim=1, dtype=scores.dtype)
    if torch.equal(ids, state["experts"]) and not torch.equal(weights, state["weights"]):
        raise ValueError("Gate weights failed to replay")
    output = model.layer.mlp.experts(state["normalized"], ids, weights)
    return model.score(state["residual"] + output)


def gap(gate):
    """Top-four versus fifth router logit. A zero permits more than one selection."""
    best = torch.topk(gate, 5, dim=1).values.float()
    return best[:, 3] - best[:, 4]


def probe(model, net, hidden, lengths, check):
    check()
    compact = trace(model, hidden, lengths)
    pieces = []
    for group in cache.microbatches(len(hidden), 2):
        check()
        pieces.append(trace(model, hidden[group], lengths[group], net=net))
    full = {k: torch.cat([row[k] for row in pieces]) for k in pieces[0]}
    a, b = compact["experts"], full["experts"]
    if a.shape != b.shape or a.shape != (len(hidden), 4):
        raise ValueError("Expected four experts per last prompt position")
    changed = (a.sort(1).values != b.sort(1).values).any(1)
    # A same-set control must reconstruct the exact logits before intervening.
    check()
    if not torch.equal(apply_set(model, compact, a), compact["value"]):
        raise ValueError("Expert reconstruction changed the original scores")
    adjusted = compact["value"]
    if changed.any():
        check()
        adjusted = apply_set(model, compact, torch.where(changed[:, None], b, a))
        # Regrouping tokens into experts may change GEMM shapes for other
        # actions too. Record that drift and recheck the original grouping.
        check()
        if not torch.equal(apply_set(model, compact, a), compact["value"]):
            raise ValueError("Restoring the original expert sets failed to restore the scores")
    inputs = (compact["residual"].float() - full["residual"].float()).abs().amax(1)
    return dict(
        primary=compact["value"].tolist(),
        full=full["value"].tolist(),
        forced=adjusted.tolist(),
        primary_experts=a.tolist(),
        full_experts=b.tolist(),
        primary_gap=gap(compact["gate"]).tolist(),
        full_gap=gap(full["gate"]).tolist(),
        max_residual_delta=inputs.tolist(),
    )


def best(v):
    return v.index(max(v))


def summarize(groups, scores, full_scores):
    """Compute both exact replay and intervention checks. Store details only on set changes."""
    distances = []
    same = []
    mismatches = []
    switched = []
    forced_changes = []
    repeated = []
    batch_changes = []
    changed_only = []
    for i, (block, original, reference) in enumerate(zip(groups, scores, full_scores, strict=True)):
        p, f, t = (block[k] for k in ("primary", "full", "forced"))
        if len({len(original), len(reference), *(len(v) for v in block.values())}) != 1:
            raise ValueError("Misaligned option arrays")
        if p != original or f != reference:
            repeated.append(dict(group=i, primary=p, full=f))
        if best(p) != best(f):
            switched.append(i)
        if best(t) != best(f):
            forced_changes.append(i)
        adjusted = p.copy()
        changed_here = False
        for j, (x, y, u) in enumerate(zip(p, f, t, strict=True)):
            a, b = block["primary_experts"][j], block["full_experts"][j]
            if any(
                len(ids) != 4
                or len(set(ids)) != 4
                or any(type(k) is not int or k not in range(128) for k in ids)
                for ids in (a, b)
            ):
                raise ValueError("Invalid expert list")
            ta, tb = block["primary_gap"][j], block["full_gap"][j]
            delta = block["max_residual_delta"][j]
            if min(ta, tb, delta) < 0 or not all(
                math.isfinite(k) for k in (ta, tb, delta, x, y, u)
            ):
                raise ValueError("Invalid normalized prompt or scores")
            distances.append((abs(x - y), abs(u - y), delta))
            if set(a) == set(b):
                if x != u:
                    batch_changes.append(dict(group=i, action=j, primary=x, forced=u))
                same.append(abs(x - y))
            else:
                changed_here = True
                adjusted[j] = u
                mismatches.append(
                    dict(
                        group=i,
                        action=j,
                        primary_experts=a,
                        full_experts=b,
                        primary_gap=ta,
                        full_gap=tb,
                        primary=x,
                        full=y,
                        forced=u,
                        max_residual_delta=delta,
                    )
                )

        if not changed_here and p != t:
            raise ValueError("Different score without a changed expert set in this batch")
        if best(adjusted) != best(f):
            changed_only.append(i)

    def stats(values):
        return (
            dict(count=len(values), mean_abs=math.fsum(values) / len(values), max_abs=max(values))
            if values
            else None
        )

    before, after, delta = zip(*distances, strict=True)
    return dict(
        groups=len(groups),
        values=len(distances),
        different_from_committed=repeated,
        changed_choices=switched,
        remaining_changes=forced_changes,
        remaining_if_unchanged_scores_reused=changed_only,
        batch_changes=batch_changes,
        original_difference=stats(before),
        after_intervention=stats(after),
        same_set=stats(same),
        different_set=stats([abs(v["primary"] - v["full"]) for v in mismatches]),
        max_residual_delta=max(delta),
        route_changes=mismatches,
    )


@torch.no_grad()
def evaluate(checkpoints, root, release, guard):
    commitment = digest(data.SEAL)
    doc, menus = metrics.locked(digest(data.study.SEAL), commitment)
    plan = doc["run"]
    if plan["modules"] != fit.source():
        raise ValueError("Use the deployment code for this replay")
    paths = {}
    for key, sha in plan["adapters"].items():
        paths[key] = (
            root / (key + ".safetensors") if release is None else package.weights(release, key)
        )
        if digest(paths[key]) != sha:
            raise ValueError("Wrong adapter file")
    base = backbone.checkpoint("gpt-oss", checkpoints)
    if digest(base / "tokenizer.json") != plan["tokenizer"]:
        raise ValueError("Wrong tokenizer")
    torch.manual_seed(data.settings()["fit"]["seed"])
    codec = text.Encoding("gpt-oss", checkpoints)
    tokens = fit.tokenize(menus, codec)
    if tokens.counts != plan["tokens"]:
        raise ValueError("Different deployment prompts")
    results = {}
    with blocks.Guard(mib=3840, reserve=6_000_000_000, local=guard) as check:
        net = blocks.Weights(base)
        states = fit.prefill(tokens, net, check)
        torch.cuda.empty_cache()
        model = fit.Selector(net, codec)
        for name in data.POLICIES:
            check(force=True)
            if name != "base":
                model.use(fit.reader(paths[name]))
            trials = [probe(model, net, *states.get(i, "cuda"), check) for i in range(len(menus))]
            q = summarize(trials, doc["scores"][name], doc["full_scores"][name])
            print(
                name,
                "groups different from saved",
                len(q["different_from_committed"]),
                "changed expert sets",
                len(q["route_changes"]),
                "changed choices",
                q["changed_choices"],
                "remaining",
                q["remaining_changes"],
                flush=True,
            )
            results[name] = q
    return dict(
        version="drive-selector-precision-v1",
        choices=commitment,
        source=digest(Path(__file__)),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        policies=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--root", type=Path, help="Read local training factors")
    source.add_argument("--release", type=Path, help="Read PEFT factors from this export")
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument(
        "--verify", action="store_true", help="Run on GPU and require exact reproduction"
    )
    args = p.parse_args()
    if args.verify:
        expected = json.loads(args.out.read_bytes())
    elif args.out.exists() or args.out.is_symlink():
        p.error("Supply a new output path or --verify")
    report = evaluate(
        args.checkpoints,
        args.root,
        args.release or (None if args.root else package.STAGE),
        args.guard_service,
    )
    if args.verify:
        if report != expected:
            raise ValueError("Different precision report on this replay")
    else:
        atomic_json(args.out, report)
    print(args.out, digest(args.out))


if __name__ == "__main__":
    main()
