"""Rerun every recorded decision using the exported adapters and a fresh GPT-OSS prefix."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import blocks, cache
from nanollm.workshop import shim_audit as audit
from nanollm.workshop import shim_fit as fit
from nanollm.workshop import shim_package as package
from nanollm.workshop import shim_prefix as prefix


def hidden_digest(hidden):
    """Use the exact one-tensor cache format without writing an activation file."""
    return hashlib.sha256(save({"hidden": hidden.contiguous()})).hexdigest()


def compare(outputs, reference, n):
    """Reject score changes even if every action is unchanged."""
    result = {}
    for key in ("scores", "alternate"):
        values = {k: v.detach().cpu() for k, v in outputs[key].items()}
        logits, choices = audit.decisions(values, n)
        if logits != reference[key]["logits"]:
            raise ValueError(f"Changed {key} logits")
        if choices != reference[key]["choices"]:
            raise ValueError(f"Changed {key} actions")
        result[key] = dict(
            decisions=sum(len(v) for v in choices.values()),
            logits=sum(t.numel() for t in values.values()),
            policies=len(choices),
        )
    return result


@torch.no_grad()
def run(folder, checkpoints, *, sha256=None, guard=False):
    receipt = package.verify(folder, sha256)
    reference = fit.read(folder / "choices.json")
    stamp = reference["run"]
    codec, tokens, plan = prefix.inputs("test", checkpoints)
    info = stamp["prefix"]
    if (
        stamp["source"] != fit.source()
        or info["plan"] != plan
        or info["torch"] != str(torch.__version__)
        or info["cuda"] != torch.version.cuda
    ):
        raise ValueError("Use the recorded prediction code, inputs, Torch and CUDA versions")

    def weights(seed, role):
        return fit.fit.reader(package.weights(folder, seed, role))

    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        hidden = cache.prefill(net, tokens.ids, check, batch=prefix.MICRO)
        prefix.validate(hidden, len(tokens.ids))
        if hidden_digest(hidden) != info["sha256"]:
            raise ValueError("Different activations before block 36")
        states = fit.States(hidden.cuda(), tokens.lengths.cuda())
        scores, alternate = fit.calculate(net, codec, states, check, weights)
        checks = compare(dict(scores=scores, alternate=alternate), reference, len(states))
    return dict(
        model=receipt["sha256"],
        choices=digest(folder / "choices.json"),
        script=digest(Path(__file__)),
        loader=digest(Path(package.__file__)),
        activations=info["sha256"],
        inputs=plan["tokens"]["inputs"],
        rows=len(states),
        checks=checks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=package.STAGE)
    parser.add_argument(
        "--model-sha256", help="Use an explicit manifest pin instead of the experiment index"
    )
    parser.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    parser.add_argument("--guard-service", action="store_true")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--record", type=Path, metavar="NEW_JSON")
    output.add_argument("--verify", type=Path, metavar="PUBLISHED_JSON")
    args = parser.parse_args()
    if args.record and (args.record.exists() or args.record.is_symlink()):
        parser.error("Use a fresh path for the replay report")
    if args.verify and not args.verify.is_file():
        parser.error("Missing replay report")
    result = run(args.folder, args.checkpoints, sha256=args.model_sha256, guard=args.guard_service)
    if args.record or args.verify:
        league.ensure(args.record or args.verify, result, verify=bool(args.verify))
    print(result["model"], result["checks"])


if __name__ == "__main__":
    main()
