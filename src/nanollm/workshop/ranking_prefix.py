"""Encode independent edit questions on GPT-OSS through layer 35.

Each physical menu has six rows. The rows are a batch of separate sequences,
in canonical order. Prefix storage is split on whole menus for bounded I/O.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import ranking_menus as k
from . import sector_fit as p
from . import shim_fit as fit

rank = k.rank
game = rank.game
WIDTH = 208
DEPTH = 2880
CHUNK = 498
LIMIT = 4_100_000_000
WORDS = game.LETTERS + game.SECTORS


def source():
    return {
        **p.source(),
        k.__name__: digest(Path(k.__file__)),
        rank.__name__: digest(Path(rank.__file__)),
        __name__: digest(Path(__file__)),
    }


@dataclass(frozen=True)
class Groups:
    ids: torch.Tensor
    lengths: torch.Tensor
    order: np.ndarray
    description: dict

    def __len__(self):
        return len(self.order)

    def chunks(self):
        for i in range(0, len(self), CHUNK):
            yield slice(i, min(i + CHUNK, len(self)))

    def part(self, sl):
        return self.ids[sl].flatten(0, 1)


def tokenize(obs, codec, view):
    if not 1 <= len(obs) <= 996 or view not in rank.VIEWS:
        raise ValueError("Missing or excessive edit menus")
    codes = [codec.single(w) for w in WORDS]
    if len(set(codes)) != 14:
        raise ValueError("Ambiguous vocabulary")
    order = np.array([rank.ordering(x) for x in obs])
    questions = [s for x in obs for s in rank.questions(x, view)]
    seqs = []
    for text in questions:
        seq = codec.prompt(text)
        rendered = codec.render(text)
        if not 0 < len(seq) <= WIDTH or any(
            codec.encode(rendered + w) != seq + [i] for w, i in zip(WORDS, codes, strict=True)
        ):
            raise ValueError("Edit request exceeds width or has an invalid token boundary")
        seqs.append(seq)
    lengths = torch.tensor(list(map(len, seqs)), dtype=torch.long).reshape(-1, 6)
    ids = torch.tensor(
        [x + [codec.pad] * (WIDTH - len(x)) for x in seqs], dtype=torch.long
    ).reshape(-1, 6, WIDTH)
    desc = dict(
        inputs=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        prompts=k.q.fingerprint(questions),
        mapping=k.q.fingerprint(order.tolist()),
        menus=len(obs),
        requests=len(seqs),
        unique=len(set(questions)),
        longest=int(lengths.max()),
        tokens=int(lengths.sum()),
        width=WIDTH,
        vocabulary=codes,
        bytes=ids.numel() * DEPTH * 2,
    )
    return Groups(ids.contiguous(), lengths, order, desc)


def observations(part, pin):
    if k.digest(k.PLAN) != pin or part not in ("train", "test"):
        raise ValueError("Use the assigned partition and frozen menu report")
    if part == "train":
        return p.enc.training()
    return [game.observe(row) for row in k.load(pin)]


def prepare(obs, part, pin, view, checkpoints):
    cfg = k.settings()
    n = cfg["train"] if part == "train" else k.read(k.PLAN)["summary"]["rows"]
    if k.digest(k.PLAN) != pin or part not in ("train", "test") or len(obs) != n:
        raise ValueError("Mismatched edit partition")
    codec, tokenizer = p.common.encoder(checkpoints)
    groups = tokenize(obs, codec, view)
    original = k.read(k.a.FIT)["run"]["prefix"]["plan"]
    if (
        cfg["width"] != WIDTH
        or groups.description["vocabulary"] != original["tokens"]["vocabulary"]
        or tokenizer != original["tokenizer"]
        or codec.revision != original["revision"]
    ):
        raise ValueError("Changed training tokenizer or model")
    plan = dict(
        protocol=k.PIN,
        source=source(),
        menus=pin,
        training=k.a.MENUS,
        part=part,
        view=view,
        observations=k.q.fingerprint(obs),
        tokens=groups.description,
        revision=codec.revision,
        tokenizer=tokenizer,
        microbatch=6,
        chunk=CHUNK,
        final_batch=16 if part == "train" else 1,
    )
    return codec, groups, plan


def validate(hidden, n):
    if (
        not 1 <= n <= CHUNK
        or hidden.device.type != "cpu"
        or hidden.shape != (6 * n, WIDTH, DEPTH)
        or hidden.dtype != torch.bfloat16
        or hidden.nbytes > LIMIT
        or not hidden.is_contiguous()
        or any(not torch.isfinite(piece).all() for piece in hidden.split(6))
    ):
        raise ValueError("Invalid grouped edit states")


def fingerprint(hidden):
    return p.common.raw_digest(hidden)


@torch.no_grad()
def extract(net, groups, sl, check):
    if net.config.num_hidden_layers != 36 or net.config.hidden_size != DEPTH:
        raise ValueError("Unexpected model")
    t = time.monotonic()
    hidden = cache.prefill(net, groups.part(sl), check, batch=6)
    validate(hidden, sl.stop - sl.start)
    note = dict(
        menus=[sl.start, sl.stop],
        activations=fingerprint(hidden),
        seconds=time.monotonic() - t,
        resources=blocks.stats(),
    )
    print("encoded", note["menus"], note["activations"], note["seconds"], flush=True)
    return hidden, note


def expected(plan):
    return dict(plan=plan, torch=str(torch.__version__), cuda=torch.version.cuda)


def filenames(folder, sl):
    file = folder / f"menus-{sl.start:04d}.safetensors"
    return file, file.with_suffix(".json")


def stored(folder, sl, plan):
    file, index = filenames(folder, sl)
    if file.is_symlink() or index.is_symlink() or file.stat().st_size > LIMIT + 65536:
        raise ValueError("Different grouped state file")
    item = k.read(index)
    if (
        item["input"] != expected(plan)
        or item["batch"]["menus"] != [sl.start, sl.stop]
        or digest(file) != item["file"]
    ):
        raise ValueError("Wrong grouped cache")
    data = fit.fit.reader(file)
    if set(data) != {"hidden"}:
        raise ValueError("Hidden states only")
    hidden = data["hidden"]
    validate(hidden, sl.stop - sl.start)
    if fingerprint(hidden) != item["batch"]["activations"]:
        raise ValueError("Different cached activations")
    return hidden, item["batch"]


def prepare_cache(folder, pin, view, checkpoints, *, guard=False, reserve=10, verify=False):
    """Resume only complete chunks whose input and activation hashes still match."""
    obs = observations("train", pin)
    _, groups, plan = prepare(obs, "train", pin, view, checkpoints)
    if folder.is_symlink():
        raise ValueError("Unexpected cache link")
    with league.lock(folder, verify=verify):
        league.ensure(folder / "input.json", expected(plan), verify=verify)
        needed = []
        notes = {}
        for sl in groups.chunks():
            file, index = filenames(folder, sl)
            if index.exists() or verify:
                h, notes[sl.start] = stored(folder, sl, plan)
                del h
            else:
                if file.is_symlink() or index.is_symlink():
                    raise ValueError("Unsafe state location")
                needed.append(sl)
        if needed:
            cache.budget(
                folder, reserve, sum(groups.part(s).numel() * DEPTH * 2 for s in needed) + 2_000_000
            )
            with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
                net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
                for sl in needed:
                    file, index = filenames(folder, sl)
                    h, note = extract(net, groups, sl, check)
                    save({"hidden": h}, file)
                    del h
                    notes[sl.start] = note
                    atomic_json(index, dict(input=expected(plan), batch=note, file=digest(file)))
        info = dict(**expected(plan), chunks=[notes[o] for o in sorted(notes)])
        league.ensure(folder / "complete.json", info, verify=verify)
        return info


def states(folder, groups, plan, check):
    info = k.read(folder / "complete.json")
    if plan["part"] != "train" or len(info["chunks"]) != len(list(groups.chunks())):
        raise ValueError("Expected complete training features")
    x = torch.empty((len(groups), 6, WIDTH, DEPTH), device="cuda", dtype=torch.bfloat16)
    for sl, want in zip(groups.chunks(), info["chunks"], strict=True):
        check(force=True)
        h, note = stored(folder, sl, plan)
        if note != want or info != {**expected(plan), "chunks": info["chunks"]}:
            raise ValueError("Changed training trace")
        x[sl].copy_(h.view(-1, 6, WIDTH, DEPTH))
        del h
    return fit.States(x, groups.lengths.cuda()), info
