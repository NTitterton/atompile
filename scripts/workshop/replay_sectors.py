"""Rerun every recorded decision using the exported adapters and a fresh GPT-OSS prefix."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import blocks
from nanollm.workshop import sector_fit as p
from nanollm.workshop import sector_package as package
from nanollm.workshop import sector_player as player
from nanollm.workshop import shim_fit as fit


def compare(output, reference, n):
    """Any logit difference invalidates exact replay, even with the same choices."""
    logits, choices = p.audit.decisions(output, n)
    if logits != reference["logits"] or choices != reference["choices"]:
        raise ValueError("Different Sectors scores or actions")
    return dict(
        decisions=sum(len(x) for x in choices.values()),
        logits=sum(v.numel() for v in output.values()),
        policies=len(output),
    )


@torch.no_grad()
def run(folder, checkpoints, *, sha256=None, guard=False):
    stamp = package.verify(folder, sha256)
    doc = fit.read(folder / "choices.json")
    obs = package.observation_list(folder, doc)

    def weights(seed, role):
        return fit.fit.reader(package.io.weights(folder, seed, role))

    checks = {}
    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        for mode in p.game.MODES:
            codec, tokens, requirements = p.enc.prepare(obs, checkpoints, mode)
            info = doc[mode]["run"]["prefix"]
            if (
                info["plan"] != requirements
                or info["torch"] != str(torch.__version__)
                or info["cuda"] != torch.version.cuda
            ):
                raise ValueError("Use the original inputs, precision and environment")
            state, note = p.common.features(net, tokens, requirements, check)
            if note["sha256"] != info["sha256"]:
                raise ValueError("Different frozen activations before block 36")
            outputs = p.common.one_at_a_time(net, codec, state, check, weights)
            checks[mode] = dict(
                **compare(outputs, doc[mode], len(obs)),
                inputs=requirements["tokens"]["inputs"],
                activations=info["sha256"],
            )
            del state, outputs
        # The single-request route uses just the selected designer and its opponent.
        # Start a fresh request, including the prefix, to exercise that path separately.
        example = fit.read(folder / "example.json")
        i = example["index"]
        tokens = p.enc.tokenize([p.game.prompt(obs[i])], codec)
        decision = player.query(net, codec, tokens, "league", p.seeds()[0], weights, check)
        if decision != example["decision"]:
            raise ValueError("Single-observation example differs")
    return dict(
        model=stamp["sha256"],
        choices=digest(folder / "choices.json"),
        script=digest(Path(__file__)),
        loader=digest(Path(package.__file__)),
        inference=digest(Path(player.__file__)),
        rows=len(obs),
        checks=checks,
        example=digest(folder / "example.json"),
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
