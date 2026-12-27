"""Use the streamed GPT-OSS-120B model on a new physical request, with live feedback."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanollm.posttrain import backbone, text
from nanollm.rival import bench, command, session
from nanollm.workshop import assess, cache, head, publication
from nanollm.workshop.transformers_policy import BUNDLES


def design(run, respond, policy, build, stress, *, target=None):
    history = bench.experiment(run, build, stress, [])
    predictions = []
    for index in range(session.LIMIT):
        prompt = history.observation()
        result = respond([prompt], [policy])
        (move,) = assess.verify_greedy(result, [prompt], [policy])
        predictions.append(dict(prompt=prompt, reply=result))
        actual = command.submit(history, str(move), run, target, predictions[-1])
        print("Attempt", index + 1, actual, "best so far", history.choice, flush=True)
    return history, predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--request", type=Path, default=Path("examples/briefs/repair.json"))
    command.target_option(p)
    p.add_argument("--folder", type=Path)
    p.add_argument("--model-sha256", required=True)
    p.add_argument("--policy", choices=command.POLICIES, default="league")
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument("--refine", action="store_true")
    a = p.parse_args()
    if a.out.is_symlink() or a.out.exists():
        p.error("Supply a new output directory")
    build, stress = bench.request(command.read(a.request))
    target = command.target(a.on_repeat)
    package = publication if a.policy == "base" else BUNDLES[a.policy]
    receipt, info, trained = package.check_bundle(a.folder or package.STAGE, a.model_sha256)
    codec = text.Encoding("gpt-oss")
    if head.vocabulary(codec) != info["grammar"]["token_ids"]:
        raise ValueError("Different tokenizer or base model")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cache.budget(a.out.parent, a.reserve_gb, 20_000_000)
    from nanollm.workshop import blocks

    with ThreadPoolExecutor(a.workers) as pool:
        measure = session.simulate(pool)
        with blocks.Guard(mib=3840, reserve=6_000_000_000, local=a.guard_service) as check:
            model = blocks.Weights(backbone.checkpoint("gpt-oss"))
            reply = assess.decoder(model, codec, check, dict(base=None, **trained))
            history, log = design(measure, reply, a.policy, build, stress, target=target)
            print(blocks.stats())
        check = bench.check_winner(history, measure) if a.refine else None
    record = dict(kind="live", model=receipt["sha256"], policy=a.policy, predictions=log)
    result = bench.write(a.out, history, check=check, source=record)
    bench.summary(history, result)


if __name__ == "__main__":
    main()
