"""Score just the marker batches needed by a new eight-path menu."""

from __future__ import annotations

import numpy as np
import torch

from atompile import bridge_release as layout

from . import bridge_choices as players

api, p = layout.api, layout.p
run, enc = players.run, players.enc


def packets(codec, all_prompts, ids):
    if len(all_prompts) != p.CONTEXTS:
        raise ValueError("Expected all interaction prompts plus padding")
    groups = api.batches(ids)
    count = enc.PER // p.BATCH
    for i in range(0, len(groups), count):
        part = groups[i : i + count]
        offsets = np.concatenate([np.arange(s.start, s.stop) for s in part])
        rows = [all_prompts[v] for v in offsets]
        yield offsets, enc.batch(codec, rows, exhaustive=True)


@torch.no_grad()
def forward(net, player, keys, files, check, tokens):
    hidden = run.cache.prefill(net, tokens.ids, check, batch=enc.MICRO)
    enc.prefix.validate(hidden, len(tokens.ids))
    states = run.fit.States(hidden.cuda(), tokens.lengths.cuda())
    found = {}
    for key in keys:
        check(force=True)
        if key == "base":
            players.shared.zero(player)
        else:
            _, path, h = files[key]
            run.prior.restore(path, h, player)
        found[key] = run.final(player, states, check).contiguous().numpy()
    return found


def predict(menu, policy, seed, folder, ck, *, sha256=None, guard=False):
    """Never substitute stored values for a GPU answer. Compare after prediction."""
    from . import bridge_package as pkg

    keys = api.required(policy, seed)
    stamp = pkg.verify(folder, sha256)
    training = layout.read(folder / "bridge-fit.json")
    plan = training["plan"]
    files = layout.paths(folder, training)
    codec, tok = enc.common.encoder(ck)
    if tok != plan["tokenizer"] or codec.revision != plan["revision"]:
        raise ValueError("Different model or tokenizer")
    note = layout.note(folder)
    if menu is None:
        menu = api.example(note)
    _, _, ids = api.contexts(note, menu)
    words = enc.padded(enc.prompts(note))
    got = {name: [] for name in keys}
    offsets = []
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        for ix, tokens in packets(codec, words, ids):
            z = forward(net, player, keys, files, check, tokens)
            offsets.extend(ix.tolist())
            for k in keys:
                got[k].append(z[k])
    gather = np.searchsorted(offsets, ids)
    if not np.array_equal(np.asarray(offsets)[gather], ids):
        raise ValueError("Missing prediction requests")
    output = {k: np.concatenate(v) for k, v in got.items()}
    chosen = api.choose(note, menu, policy, seed, {k: v[gather] for k, v in output.items()})
    ref = layout.c.unpack(layout.measured(folder))
    for k, values in output.items():
        if values.tobytes() != ref[k][offsets].tobytes():
            raise ValueError("Fresh interaction readouts differ on this GPU stack")
    return dict(model=stamp["sha256"], contexts=len(offsets), players=list(keys), **chosen)
