"""Use only the observation to compute GPT-OSS-120B frozen states for Sectors."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from atompile import sectors as game
from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save

from . import blocks, cache, shims
from . import rebuild_fit as common
from . import sector_inputs as inputs
from . import shim_fit as fit
from . import shim_prefix as prefix

MENUS = "1f54b4e4a22b90416dc58cd20aa29c4bdc74d960e889f7f1c5734d1b96bbdc5c"


def source():
    files = (game, common, inputs, backbone)
    return {
        **prefix.source(),
        **{k.__name__: digest(Path(k.__file__)) for k in files},
        __name__: digest(Path(__file__)),
    }


def tokenize(questions, codec):
    """Check that both players' fourteen codes round-trip at each actual boundary."""
    if not 1 <= len(questions) <= 1536 or len(set(questions)) != len(questions):
        raise ValueError("Missing, repeated or excessive sector prompts")
    words = tuple(game.LETTERS + game.SECTORS)
    vocab = [codec.single(w) for w in words]
    if words != tuple(prefix.WORDS) or len(set(vocab)) != 14:
        raise ValueError("Wrong sector vocabulary")
    seqs = []
    for item in questions:
        tokens = codec.prompt(item)
        rendered = codec.render(item)
        if not 0 < len(tokens) <= prefix.WIDTH or any(
            codec.encode(rendered + w) != tokens + [v] for w, v in zip(words, vocab, strict=True)
        ):
            raise ValueError("Different continuation or context overflow")
        seqs.append(tokens)
    lengths = list(map(len, seqs))
    ids = torch.tensor([q + [codec.pad] * (prefix.WIDTH - len(q)) for q in seqs], dtype=torch.long)
    desc = dict(
        prompts=fingerprint(questions),
        inputs=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        tokens=sum(lengths),
        longest=max(lengths),
        width=prefix.WIDTH,
        rows=len(seqs),
        vocabulary=vocab,
        unique=len(set(questions)),
        bytes=len(seqs) * prefix.WIDTH * prefix.DEPTH * 2,
    )
    if desc["bytes"] > prefix.LIMIT:
        raise ValueError("Excessive states")
    return prefix.Inputs(ids, torch.tensor(lengths, dtype=torch.long), desc)


def prepare(obs, ck, mode):
    if (
        mode not in ("train", *game.MODES)
        or len(obs) != inputs.settings()["pools"]["train" if mode == "train" else "test"]
    ):
        raise ValueError("Wrong number or type of sector observations")
    order = "ordered" if mode == "train" else mode
    codec, tokenizer = common.encoder(ck)
    batch = tokenize([game.prompt(o, order) for o in obs], codec)
    plan = dict(
        protocol=inputs.PIN,
        menus=MENUS,
        mode=mode,
        observations=fingerprint(obs),
        tokens=batch.description,
        tokenizer=tokenizer,
        microbatch=1,
        final_batch=shims.settings()["fit"]["batch"] if mode == "train" else 1,
        revision=codec.revision,
    )
    return codec, batch, plan


def read(folder, plan):
    if plan["mode"] != "train":
        raise ValueError("Use training features only")
    meta, x = prefix.read(folder, plan)
    note = meta["run"]
    if (
        meta["source"] != source()
        or note["plan"] != plan
        or note["torch"] != str(torch.__version__)
        or note["cuda"] != torch.version.cuda
        or note["sha256"] != common.raw_digest(x)
    ):
        raise ValueError("Unexpected prefix inputs or numerical stack")
    return x, note


def training():
    """No sector results are inputs to caching."""
    return [game.observe(r) for r in inputs.load_menus(MENUS)["train"]]


def precompute(folder, ck, *, guard=False, reserve=10, verify=False):
    _, batch, plan = prepare(training(), ck, "train")
    if verify:
        return read(folder, plan)[1]
    print("encoding", plan["tokens"], flush=True)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache.budget(folder, reserve, plan["tokens"]["bytes"] + 1_000_000)
    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        hidden, note = common.extract(net, batch, plan, check)
    path = folder / "prefix.safetensors"
    save({"hidden": hidden}, path)
    atomic_json(
        folder / "prefix.json", dict(plan=plan, run=note, source=source(), sha256=digest(path))
    )
    return note
