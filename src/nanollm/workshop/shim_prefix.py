"""Role-neutral prompts and a bounded, disposable cache for the two language players."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone, packed, text
from nanollm.posttrain.encode import save

from . import blocks, cache, shims, stream

WORDS = shims.CODES + shims.STARTS
WIDTH = 384
MICRO = 8
DEPTH = 2880
LIMIT = 4_100_000_000
POLICY = Path("reports/shims-fit.json")


def prompt(site):
    c = site.trials()[0]
    lines = [
        "One rigid S8 driver and H16 follower, row masks 0 and 963. Choose simultaneously.",
        "Designer picks a mounting. Tester picks the start most likely to fail.",
        "Designer earns half a point for passing all eight starts and half for passing the selected start. Tester gets the negative.",
        "Run 16 pitches. Keep engagement, clearance at least 0.68 diameters and reaction at most 8 nN. Under torque track speed too.",
        "Test forward, reverse, forward from rest, reverse from rest in order.",
        "0 1 2 3 at prescribed speed. 4 5 6 7 at steady half-load torque.",
        f"Tooth {c['start']}, pitch {c['pitch_ps']:.3f} ps, load {c['load_pn_nm']:.2f} pN nm, contact scale {c['scale']:.5f}.",
        f"Add {c['span_delta']:+.5f} and {c['axial_delta']:+.5f} Å to each listed spacing and axial offset.",
        "Mountings give code, spacing and axial offset in Å, register in teeth.",
    ]
    for letter, b in zip(shims.CODES, shims.choices(site), strict=True):
        lines.append(f"{letter} {b.span:.2f} {b.axial:.2f} {b.clock}")
    lines.append("Answer with one code for your role.")
    return "\n".join(lines)


def source():
    return {
        Path(m.__file__).name: digest(Path(m.__file__))
        for m in [shims, blocks, cache, stream, text, backbone, packed]
    } | {Path(__file__).name: digest(Path(__file__))}


@dataclass(frozen=True)
class Inputs:
    ids: torch.Tensor
    lengths: torch.Tensor
    description: dict


def tokenize(sites, codec):
    if not 1 <= len(sites) <= 1536:
        raise ValueError("Expected a bounded list of installation settings")
    vocab = [codec.single(w) for w in WORDS]
    if len(set(vocab)) != len(WORDS):
        raise ValueError("Ambiguous role codes")
    questions = list(map(prompt, sites))
    seqs = []
    for q in questions:
        seq = codec.prompt(q)
        if (
            not seq
            or len(seq) > WIDTH
            or any(
                codec.encode(codec.render(q) + w) != seq + [i]
                for w, i in zip(WORDS, vocab, strict=True)
            )
        ):
            raise ValueError(f"Invalid Shims prompt or next token boundary at length {len(seq)}")
        seqs.append(seq)
    lengths = list(map(len, seqs))
    ids = torch.tensor([s + [codec.pad] * (WIDTH - len(s)) for s in seqs], dtype=torch.long)
    desc = dict(
        prompts=fingerprint(questions),
        inputs=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        tokens=sum(lengths),
        longest=max(lengths),
        width=WIDTH,
        rows=len(seqs),
        vocabulary=vocab,
        unique=len(set(questions)),
        bytes=len(seqs) * WIDTH * DEPTH * 2,
    )
    if desc["bytes"] > LIMIT or desc["unique"] != len(seqs):
        raise ValueError("Too many states or repeated prompt")
    return Inputs(ids, torch.tensor(lengths, dtype=torch.long), desc)


def inputs(panel, checkpoints):
    if panel not in ("train", "test"):
        raise ValueError("Repeats reuse test decisions")
    codec = text.Encoding("gpt-oss", checkpoints)
    tokenizer = digest(
        backbone.checkpoint("gpt-oss", checkpoints, weights=False) / "tokenizer.json"
    )
    if (
        "sha256:" + tokenizer != backbone.metadata("gpt-oss")["files"]["tokenizer.json"]["checksum"]
        or codec.revision != shims.settings()["revision"]
    ):
        raise ValueError("Unpinned vocabulary")
    data = tokenize(shims.sites()[panel], codec)
    stamp = dict(
        protocol=shims.PIN,
        schedule=shims.schedule(panel),
        tokens=data.description,
        source=source(),
        tokenizer=tokenizer,
        microbatch=MICRO,
    )
    return codec, data, stamp


def validate(states, n):
    if (
        states.dtype != torch.bfloat16
        or states.shape != (n, WIDTH, DEPTH)
        or states.nbytes > LIMIT
        or states.device.type != "cpu"
        or any(not torch.isfinite(x).all() for x in states.split(MICRO))
    ):
        raise ValueError("Invalid frozen prefix states")


def read(root, stamp):
    path = root / "prefix.safetensors"
    info = json.loads((root / "prefix.json").read_bytes())
    if (
        info["plan"] != stamp
        or not path.is_file()
        or path.stat().st_size > LIMIT + 65536
        or info["sha256"] != digest(path)
    ):
        raise ValueError("Mismatched input, code or cache")
    src = load_file(path, device="cpu")
    if set(src) != {"hidden"}:
        raise ValueError("Unexpected cache contents")
    hidden = src["hidden"]
    validate(hidden, stamp["tokens"]["rows"])
    return info, hidden


def prepare(panel, folder, checkpoints, *, guard=False, reserve=10, verify=False):
    """Never touches a score, prediction, other panel cache or trained adapter."""
    codec, tokens, stamp = inputs(panel, checkpoints)
    print("prompts", tokens.description, flush=True)
    if verify:
        return read(folder, stamp)[0]
    folder.mkdir(parents=True, mode=0o700, exist_ok=False)
    cache.budget(folder, reserve, tokens.description["bytes"] + 5_000_000)
    start = time.monotonic()
    with blocks.Guard(mib=16384, reserve=12_000_000_000, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        if net.config.num_hidden_layers != 36 or net.config.hidden_size != DEPTH:
            raise ValueError("Unexpected dimensions")
        hidden = cache.prefill(net, tokens.ids, check, batch=MICRO)
        validate(hidden, len(tokens.ids))
        save({"hidden": hidden}, folder / "prefix.safetensors")
        note = dict(
            plan=stamp,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            sha256=digest(folder / "prefix.safetensors"),
            resources=blocks.stats(),
            seconds=time.monotonic() - start,
        )
        atomic_json(folder / "prefix.json", note)
        return note
