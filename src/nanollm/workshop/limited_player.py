"""Rate an unseen inventory with a fresh, independent 136-token prompt for each code."""

from __future__ import annotations

import torch

from atompile import limited_lookup as db
from nanollm.posttrain import backbone

from . import single_players as p

q, task, r, enc = db.q, db.task, p.r, p.enc


@torch.no_grad()
def direct(net, codec, row, player, load, check):
    keys = db.names(player)
    if not keys:
        return db.query(row, player, {}, {})
    panel = task.catalog([row])
    first, tails, _ = enc.encode(codec, panel, full=True)
    ids = torch.cat([first.expand(len(tails), -1), tails], dim=1)
    hidden = p.cache.prefill(net, ids, check, batch=p.MICRO)
    torch.manual_seed(r.SEEDS[0])
    model = r.model.Player(net, codec)
    # Read both base outputs before installing the first LoRA adapter.
    values = {}
    for name in ("base", "sectors", *db.ROLES):
        if name not in keys:
            continue
        if name in db.ROLES:
            load(model, *db.ROLES[name])
        role = "tester" if q.READS[name] == 8 else "design"
        values[name] = p.native(model, hidden, check, role).numpy()
    return db.select(row, player, panel.labels, values)


def predict(row, player, folder, ck, *, sha256=None, guard=False):
    from . import limited_package as pkg

    if not db.names(player):
        return db.query(row, player, {}, {})
    task.catalog([row])
    stamp = pkg.verify(folder, sha256)
    codec, _ = enc.e.common.encoder(ck)
    meta = p.fit.read(folder / "architecture.json")
    if stamp["experiment"] != db.integrity.BOUNDED_PLAYERS or codec.revision != meta["revision"]:
        raise ValueError("Different base checkpoint")
    load = pkg.loader(folder)
    with p.blocks.Guard(mib=p.fit.CAP_MIB, reserve=p.fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        return direct(net, codec, row, player, load, check)
