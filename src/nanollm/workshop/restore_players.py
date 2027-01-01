"""Ask the frozen chain designers about removals and additions on one parent."""

from __future__ import annotations

import torch

from atompile import restore_players as game
from atompile.fetch import digest

from . import cut_deletions as model
from . import restored_paths as study

r, p, enc = game.r, model.p, model.enc


def prepare(ck):
    cfg = r.config()
    features = study.inputs()[0]
    panel = r.panel(features)
    prior, original = game.history(cfg)
    ref = study.original.read(enc.TOKENS)["train"]
    codec, sha = enc.e.common.encoder(ck)
    head, tail, vocab = enc.encode(codec, panel, full=True)
    ids = torch.cat((head.expand(len(tail), -1), tail), dim=1)
    if (
        ref["tokenizer"] != sha
        or ref["revision"] != codec.revision
        or ref["vocabulary"] != vocab
        or ref["header"] != head[0].tolist()
        or ids.shape != (game.WIDTH, 136)
    ):
        raise ValueError("Different endpoint encoding")
    prompt = dict(revision=codec.revision, tokenizer=sha, ids=ids.tolist())
    game.alignment(features, prompt, prior, original)
    record = dict(protocol=r.PIN, features=r.stamp(features), program=game.source(), prompt=prompt)
    return codec, features, record


def check_weights(ck, folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Missing Bounded Players")
    codec, _, rec = prepare(ck)
    model.source(codec, folder)
    print(rec["features"], r.stamp(rec["prompt"]["ids"]), r.stamp(rec["program"]))


def predict(mode, ck, folder, root, reserve):
    if (
        mode not in model.STAGES
        or root.is_symlink()
        or folder.is_symlink()
        or root.resolve().is_relative_to(folder.resolve())
        or folder.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Expected separate model and prediction folders")
    codec, features, record = prepare(ck)
    loader = model.source(codec, folder)
    dest = root / (mode + ".json")
    reverse = mode == "repeat"
    with p.league.lock(root, verify=False):
        if any(path.is_symlink() for path in root.iterdir()) or set(root.iterdir()) != (
            {root / "first.json"} if reverse else set()
        ):
            raise ValueError("Unexpected prediction record")
        p.cache.budget(root, reserve, game.LIMIT)
        with p.blocks.Guard(mib=p.fit.CAP_MIB, reserve=p.fit.RESERVE, local=False) as check:
            net = p.blocks.Weights(p.backbone.checkpoint("gpt-oss", ck))
            raw = model.forward(net, codec, record["prompt"]["ids"], loader, check, reverse)
        game.recover(r.config(), features, record["prompt"], raw)
        body = r.encode(dict(**record, raw=raw))
        if len(body) > game.LIMIT or reverse and body != (root / "first.json").read_bytes():
            raise ValueError("Changed prefix, input or logits on repeat")
        with dest.open("xb") as f:
            f.write(body)
    print(mode, raw["hidden"], digest(dest))


def record(ck, root, pin, verify, reserve):
    if root.is_symlink() or r.PICKS.is_symlink() or r.PICKS.exists() != verify:
        raise ValueError("Use fresh choices for record and existing choices for verify")
    _, _, template = prepare(ck)
    with p.league.lock(root, verify=True):
        first = None
        for mode in model.STAGES:
            path = root / (mode + ".json")
            if path.is_symlink() or not path.is_file() or path.stat().st_size > game.LIMIT:
                raise ValueError("Missing or oversized run")
            item = r.read(path, digest(path), game.LIMIT)
            expected = dict(**template, raw=item["raw"])
            if (
                path.read_bytes() != r.encode(expected)
                or first is not None
                and r.encode(first) != r.encode(expected)
            ):
                raise ValueError("Different model passes")
            first = item
    doc = game.decide(pin, first)
    packed = r.encode(doc)
    if len(packed) > game.LIMIT:
        raise ValueError("Oversized choices")
    if not verify:
        p.cache.budget(r.PICKS.parent, reserve, game.LIMIT)
        with r.PICKS.open("xb") as f:
            f.write(packed)
    if r.PICKS.read_bytes() != packed:
        raise ValueError("Changed nominations")
    print(digest(r.PICKS), len(doc["jobs"]), doc["players"]["league"]["first"])
