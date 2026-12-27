"""Use the streamed GPT-OSS-120B model on a new physical request, with live feedback."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanollm.posttrain import backbone, text
from nanollm.rival import bench, command, session
from nanollm.workshop import assess, cache, credit_publication, head, publication


def design(run, respond, policy, build, stress):
    history = bench.experiment(run, build, stress, [])
    predictions = []
    for index in range(session.LIMIT):
        prompt = history.observation()
        result = respond([prompt], [policy])
        (move,) = assess.verify_greedy(result, [prompt], [policy])
        predictions.append(dict(prompt=prompt, reply=result))
        history.append(str(move), simulate=run)
        print("Attempt", index + 1, str(move), "best so far", history.choice, flush=True)
    return history, predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--request", type=Path, default=Path("examples/briefs/repair.json"))
    p.add_argument("--folder", type=Path)
    p.add_argument("--model-sha256", required=True)
    p.add_argument(
        "--policy", choices=(*assess.names(), *credit_publication.PATHS), default="league"
    )
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument("--refine", action="store_true")
    a = p.parse_args()
    if a.out.is_symlink() or a.out.exists():
        p.error("Supply a new output directory")
    build, stress = bench.request(command.read(a.request))
    package = publication if a.policy in assess.names() else credit_publication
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
            history, log = design(measure, reply, a.policy, build, stress)
            print(blocks.stats())
        check = bench.check_winner(history, measure) if a.refine else None
    record = dict(kind="live", model=receipt["sha256"], policy=a.policy, predictions=log)
    result = bench.write(a.out, history, check=check, source=record)
    bench.summary(history, result)


if __name__ == "__main__":
    main()
