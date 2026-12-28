"""Isolate numerical sensitivity of the Shims designers in the last GPT-OSS block.

Use the committed prompts, same prefix activations and original weights. No
scores from simulated held-out installations enter this calculation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import blocks, shims
from nanollm.workshop import shim_fit as fit
from nanollm.workshop import shim_package as package
from nanollm.workshop import shim_prefix as prefix

if __package__:
    from . import check_selector_precision as probe
else:
    import check_selector_precision as probe

OUTPUT = Path("reports/shim-precision.json")


def batch(model, net, x, lengths, width, check):
    out = []
    for a, b in zip(x.split(width), lengths.split(width), strict=True):
        check()
        out.append(probe.trace(model, a, b, net=net))
    return {k: torch.cat([r[k] for r in out]) for k in out[0]}


def substitute(model, primary, other):
    """Change only differing sets. Other tokens in the same batch can round differently."""
    a, b = primary["experts"], other["experts"]
    changed = (a.sort(1).values != b.sort(1).values).any(1)
    if changed.any():
        return probe.apply_set(model, primary, torch.where(changed[:, None], b, a))
    return primary["value"]


def result(primary, other, forced):
    """Distinguish changed expert sets, changed choices and effects on other items."""
    a, b = (r["experts"] for r in (primary, other))
    if a.shape != b.shape or a.shape != (len(a), 4):
        raise ValueError("Expected four experts")
    changed = (a.sort(1).values != b.sort(1).values).any(1)
    left, right, intervention = [
        z[:, :6].float() for z in (primary["value"], other["value"], forced)
    ]
    i, j, k = (z.argmax(1) for z in (left, right, intervention))
    gaps = probe.gap(primary["gate"]), probe.gap(other["gate"])
    last = (primary["residual"].float() - other["residual"].float()).abs().amax(1)
    diff = (left - right).abs().amax(1)
    after = (intervention - right).abs().amax(1)
    if not torch.isfinite(torch.stack([last, diff, after, *gaps])).all():
        raise ValueError("Nonfinite routing diagnostic")
    return dict(
        changed=changed.tolist(),
        ties=((gaps[0] == 0) | (gaps[1] == 0)).tolist(),
        left=i.tolist(),
        right=j.tolist(),
        forced=k.tolist(),
        gap_left=gaps[0].tolist(),
        gap_right=gaps[1].tolist(),
        left_experts=a.tolist(),
        right_experts=b.tolist(),
        residual=last.tolist(),
        logit=diff.tolist(),
        after=after.tolist(),
    )


def summary(batches):
    totals = Counter()
    choices = []
    shifts = []
    for batch in batches:
        for values in zip(*batch.values(), strict=True):
            row = dict(zip(batch, values, strict=True))
            n = totals["items"]
            totals["items"] += 1
            changed = row["changed"]
            totals["different_sets"] += int(changed)
            totals["tied_boundary"] += int(changed and row["ties"])
            totals["same_residual"] += int(changed and row["residual"] == 0)
            totals["different_action"] += int(row["left"] != row["right"])
            totals["still_different"] += int(row["forced"] != row["right"])
            totals["other_input_affected"] += int(not changed and row["forced"] != row["left"])
            if row["left"] != row["right"] or row["forced"] != row["right"]:
                choices.append(dict(index=n, **row))
            if changed:
                shifts.append((row["logit"], row["after"]))
    return dict(
        **totals,
        mean_max_logit_change=None
        if not shifts
        else [sum(x) / len(x) for x in zip(*shifts, strict=True)],
        decisions=choices,
    )


def compare(model, net, states, check, doc, name):
    groups = {"all_queries": [], "one_prompt": []}
    size = shims.settings()["fit"]["batch"]
    for i in range(0, len(states), size):
        x, lengths = states.take(slice(i, i + size))
        check()
        primary = probe.trace(model, x, lengths)
        alternate = batch(model, net, x, lengths, prefix.MICRO, check)
        for row, key in ((primary, "scores"), (alternate, "alternate")):
            if row["value"][:, :6].tolist() != doc[key]["logits"][name][i : i + size]:
                raise ValueError("Cannot reproduce the original six logits")
        single = batch(model, None, x, lengths, 1, check)
        for key, other in zip(groups, (alternate, single), strict=True):
            forced = substitute(model, primary, other)
            groups[key].append(result(primary, other, forced))
        if not torch.equal(probe.apply_set(model, primary, primary["experts"]), primary["value"]):
            raise ValueError("Control failed to reproduce original scores")
    return {k: summary(v) for k, v in groups.items()}


@torch.no_grad()
def run(checkpoints, cache, release, guard):
    note = fit.read(shims.SEAL)
    training = fit.read(prefix.POLICY)
    codec, info, hidden, lengths = fit.setup(cache, "test", checkpoints)
    if (
        info["sha256"] != note["run"]["prefix"]["sha256"]
        or info["plan"] != note["run"]["prefix"]["plan"]
        or digest(prefix.POLICY) != note["run"]["fit"]
        or fit.source() != note["run"]["source"]
    ):
        raise ValueError("Unrecognized states or fit")
    weights = package.adapter_hashes(training)
    torch.manual_seed(shims.settings()["fit"]["seeds"][0])
    answers = {}
    with blocks.Guard(mib=16384, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        states = fit.States(hidden.cuda(), lengths.cuda())
        model = fit.Player(net, codec)
        for seed, role, _ in package.options():
            if role == "tester":
                continue
            code = fit.name(seed, role)
            path = (
                package.weights(release, seed, role)
                if release
                else shims.ROOT / "models" / str(seed) / (role + ".safetensors")
            )
            if digest(path) != weights[code]:
                raise ValueError("Different designer weights")
            model.use(fit.fit.reader(path))
            answers[code] = compare(model, net, states, check, note, code)
            print(code, {k: v["different_action"] for k, v in answers[code].items()}, flush=True)
    return dict(
        version="shim-precision-v1",
        script=digest(Path(__file__)),
        probe=digest(Path(probe.__file__)),
        choices=digest(shims.SEAL),
        training=digest(prefix.POLICY),
        activations=info["sha256"],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        designers=answers,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--cache", type=Path, required=True, help="Verified Shims test prefix")
    p.add_argument(
        "--release", type=Path, help="Load the exported Shims players instead of training factors"
    )
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = run(args.checkpoints, args.cache, args.release, args.guard_service)
    league.ensure(args.out, data, verify=args.verify)
    print(args.out, digest(args.out))


if __name__ == "__main__":
    main()
