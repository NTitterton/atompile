"""Inspect a request, verify a saved example on CPU or ask the native 120B model once."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import atomic_json
from nanollm.posttrain import backbone, text
from nanollm.rival import bench, command, program
from nanollm.workshop import assess, cache, head
from nanollm.workshop import motor_editor as editor
from nanollm.workshop import motor_publication as package


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--replay", type=Path)
    action.add_argument("--observe", action="store_true")
    action.add_argument(
        "--edit", metavar="DIGITS", help="Evaluate one hand-written 18-digit change"
    )
    action.add_argument("--model-sha256")
    p.add_argument("--request", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--folder", type=Path, default=package.STAGE)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.guard_service and not a.model_sha256:
        p.error("The inference guard is for live model requests only")
    if a.replay:
        if a.output or a.request:
            p.error("Replay reads one decision and does not write any files")
        row = command.read(a.replay)
        print(
            json.dumps(
                package.check_response(row, contacts=True, manual="manual_edit" in row), indent=2
            )
        )
        return
    if a.model_sha256 and not a.output:
        p.error("Supply a new output path for a live decision")
    if a.output:
        if a.output.is_symlink() or a.output.exists():
            p.error("Use a new JSON file")
        a.output.parent.mkdir(parents=True, exist_ok=True)
        cache.budget(a.output.parent, a.reserve_gb, 8_000_000)
    request = command.read(a.request or Path("examples/briefs/repair.json"))
    build, stress = bench.request(request)
    if a.edit is not None:
        move = program.Edit.parse(a.edit)
    if a.model_sha256:
        receipt, info, adapters = package.check_bundle(a.folder, a.model_sha256)
        codec = text.Encoding("gpt-oss")
        if head.vocabulary(codec) != info["grammar"]["token_ids"]:
            raise ValueError("Different tokenizer")
    with ThreadPoolExecutor(a.workers) as pool:
        observed = editor.observe(pool, build, stress)
        if a.observe:
            print(observed["prompt"])
            if a.output:
                atomic_json(a.output, observed)
            return
        if a.edit is not None:
            data, summary = editor.evaluate(pool, build, stress, observed, move)
            if a.output:
                atomic_json(a.output, data)
            print(json.dumps(summary, indent=2))
            return
        from nanollm.workshop import blocks

        with blocks.Guard(mib=3840, reserve=6_000_000_000, local=a.guard_service) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss"))
            respond = assess.decoder(net, codec, check, adapters)
            answer = editor.reply(respond([observed["prompt"]], ["motor"]))
        row, summary = editor.design(pool, build, stress, observed, lambda prompt: answer)
        atomic_json(a.output, dict(model=receipt["sha256"], **row))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
