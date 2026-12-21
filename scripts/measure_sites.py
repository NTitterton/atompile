"""Measure transfer to the complete four-fragment panel after placement selection."""

import argparse
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from nanollm import contact_probe as probe
from nanollm import sites
from nanollm.posttrain.boundaries import padded
from nanollm.posttrain.decoder import capture
from nanollm.posttrain.encode import token_batches
from nanollm.posttrain.inference import Designer, rank


@contextmanager
def base_only(decoder):
    old = [(m, m.scale) for m in decoder.adapters.values()]
    try:
        for m, _ in old:
            m.scale = 0.0
        yield
    finally:
        for m, scale in old:
            m.scale = scale


@torch.no_grad()
def forward(designer, ids, lengths, verify=False):
    """The adapted native run and the original LM share the frozen prefix."""
    model, decoder = designer.model, designer.decoder
    saved = capture(model, decoder.spec.depth, ids, lengths)
    native = saved["reference"]
    head = model.projection(native).float()
    answers = decoder.action(native, head.index_select(-1, decoder.tokens))
    tuned = model.logits(native)
    tuned[:, decoder.tokens] = answers
    with base_only(decoder):
        original = decoder.hidden(saved)
        if verify:
            full = model.hidden(ids)[torch.arange(len(lengths), device=ids.device), lengths - 1]
            torch.testing.assert_close(original, full, rtol=0, atol=0)
        base = model.logits(original)
    return {"pretrained": base.cpu(), "selected": tuned.cpu()}


def evaluate(designer, probes, token_budget):
    codec = designer.codec
    predictions = {"pretrained": {}, "selected": {}}
    menus = {p.query.actions: [codec.single(k) for k in p.query.actions] for p in probes}
    seqs = sorted(
        ((key, codec.prompt(text)) for key, text in probe.schedule(probes)), key=lambda p: len(p[1])
    )
    start = time.monotonic()
    tokens = 0
    for step, group in enumerate(token_batches(seqs, token_budget)):
        pairs, ids, lengths = padded(group, codec.pad, designer.device)
        vectors = forward(designer, ids, lengths, verify=step == 0)
        for key, logits in vectors.items():
            for pair, row in zip(pairs, logits, strict=True):
                labels = probes[pair[0]].query.actions
                predictions[key][pair] = rank(row, menus[labels], labels, len(labels))
        tokens += int(lengths.sum())
        if step % 10 == 0:
            print(
                "Batch",
                step + 1,
                tokens,
                "tokens",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
    rows = [p.describe() for p in probes]
    for name, output in predictions.items():
        if len(output) != len(seqs):
            raise ValueError("Incomplete or repeated predictions")
        for row, item in zip(rows, probe.aggregate(probes, output), strict=True):
            row[name] = item
    return tokens, len(seqs), rows, probe.summarize(rows, predictions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm"))
    p.add_argument("--contacts", type=Path, default=Path("artifacts/atompile/contacts"))
    p.add_argument("--details", type=Path, default=Path("runs/diagnostics/sites.json"))
    p.add_argument("--report", type=Path, default=Path("reports/fragment-transfer.json"))
    p.add_argument("--batch-tokens", type=int, default=8192)
    args = p.parse_args()
    examples = probe.dataset(args.contacts)
    model = Designer.open(args.adapter)
    total, views, data, summary = evaluate(model, examples, args.batch_tokens)
    centers = [r for r in data if r["role"] != "other"]
    atomic_json(args.details, data)
    atomic_json(
        args.report,
        dict(
            version="site-transfer-v1",
            method=probe.METHOD,
            level=probe.LEVEL,
            designer=digest(args.adapter / "designer.json"),
            contacts=digest(args.contacts / "manifest.json"),
            details=digest(args.details),
            code={
                Path(f).name: digest(Path(f)) for f in (__file__, sites.__file__, probe.__file__)
            },
            replay_verified=True,
            tokens=total,
            questions=len(data),
            views=views,
            summary=summary,
            three_sites=centers,
        ),
    )
    for name, scores in summary.items():
        for task, result in scores.items():
            print(
                name,
                task,
                result["total"],
                result["pretrained"]["correct"],
                result["selected"]["correct"],
                result["selected"].get("ensemble_correct"),
            )
