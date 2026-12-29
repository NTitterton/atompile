"""Fit two versions of the same game, scoring every loss in physical cut order."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest

from . import combination_queries as query
from . import pattern_audit as audit

r, b = audit.run, query.data
enc, fit, a = r.enc, r.fit, r.a
OUTPUT = {key: Path(f"reports/combination-fit-{key}.json") for key in b.q.ORDERS}


def source():
    return {**r.source(), **b.a.modules(query, audit), __name__: digest(Path(__file__))}


def unpack(z, inverse):
    """Gather the ordered answer logits by physical digit before any loss or argmax."""
    n = len(z)
    if (
        z.shape != (n, 72)
        or z.dtype != torch.float32
        or inverse.shape != (n, 16, 4)
        or inverse.dtype != torch.long
    ):
        raise ValueError("Incompatible logits or cut permutation")
    physical = z[:, :64].reshape(n, 16, 4).gather(-1, inverse)
    return torch.cat((physical.flatten(1), z[:, 64:]), 1)


@dataclass
class States(fit.States):
    inverse: torch.Tensor

    def take(self, idx):
        x, positions = super().take(idx)
        return x, (positions, self.inverse[idx])


class Player(r.Player):
    def forward(self, hidden, context):
        positions, inverse = context
        return unpack(super().forward(hidden, positions), inverse)


def inputs(root, order, seal, pin, ck):
    codec, batch, prefix, columns = query.checked(order, seal, pin, ck)
    spec = b.settings()["lineage"]
    actions, tiles = r.t.rewards(root, spec["targets"])
    if len(batch.ids) != 1024 or actions.shape != (1024, 16) or tiles.shape != (1024, 8, 16, 256):
        raise ValueError("Incomplete training")
    plan = dict(
        protocol=r.t.a.PIN,
        ledger=r.t.sweeps.LEDGER,
        study=b.PIN,
        feedback=pin,
        markers=seal,
        order=order,
        training=spec["training"],
        teacher=spec["targets"],
        actions=b.a.stamp(actions.tolist()),
        tiles=hashlib.sha256(memoryview(tiles.astype("<i8", copy=False))).hexdigest(),
        source=source(),
        prefix_plan=prefix,
    )
    # A different text view may never change the teacher or the numerical game.
    original = b.sweep.verify_file(
        r.FIT, "6320dba707f2a0999de44dea04d5fca35ba72d8880fa9b7c2f5ed481d888b0ce"
    )
    for key in ("protocol", "ledger", "training", "teacher", "actions", "tiles"):
        if plan[key] != original["run"][key]:
            raise ValueError("Different training cases or costs")
    return (codec, batch, plan, actions, tiles), columns


def confirm(folder, record, seed, plan, activations):
    r.confirm(folder, record, seed, plan["training"], activations)
    if record["experiment"] != b.a.stamp(plan):
        raise ValueError("Unexpected encoding, feedback or model inputs")


def one_seed(folder, net, codec, games, seed, check, base, plan, activations):
    """Fork identical supervision and preserve all readouts in physical digit order."""
    path = folder / str(seed)
    if path.is_symlink():
        raise ValueError("Unexpected seed directory")
    path.mkdir(mode=0o700, exist_ok=True)
    if any(file.is_symlink() for file in path.iterdir()):
        raise ValueError("Unexpected link")
    receipt = path / "receipt.json"
    if receipt.exists():
        prior = fit.read(receipt)
        confirm(path, prior, seed, plan, activations)
        return prior
    torch.manual_seed(seed)
    maker, critic = Player(net, codec), Player(net, codec)
    histories, trace, ratings = {}, {}, {}
    anchor = None
    for role in a.ARMS:
        testing = role == "tester"
        if not testing:
            if role != "supervised":
                r.reload_weights(maker, path / "supervised.safetensors")
            duel = role == "league"
            histories[role], record = r.optimize(
                maker,
                games,
                seed,
                role,
                check,
                anchor=anchor,
                opponent=critic if duel else None,
                base=base if duel else None,
            )
            trace.update(record)
        agent = critic if testing else maker
        target = path / (role + ".safetensors")
        r.save(agent.weights(), target)
        r.reload_weights(agent, target)
        z, _ = fit.score(net, agent, games.states, check)
        ratings[role] = (z[:, 64:] if testing else z[:, :64]).contiguous().cpu()
        if role == "supervised":
            anchor = z[:, :64].reshape(-1, 16, 4).detach()
    r.save(trace, path / "trace.safetensors")
    r.save(ratings, path / "scores.safetensors")
    files = {
        key + ".safetensors": digest(path / (key + ".safetensors"))
        for key in (*a.ARMS, "scores", "trace")
    }
    info = dict(
        seed=seed,
        training=plan["training"],
        activations=activations,
        experiment=b.a.stamp(plan),
        source=fit.source(),
        pattern=r.source(),
        history=histories,
        files=files,
    )
    atomic_json(receipt, info)
    confirm(path, info, seed, plan, activations)
    return info


def train(folder, prepared, saved, ck, *, guard, reserve):
    data, columns = prepared
    codec, batch, plan, actions, tiles = data
    if folder.is_symlink() or saved.is_symlink() or folder.resolve() == saved.resolve():
        raise ValueError("Use separate real folders")
    with r.league.lock(folder, verify=False), r.league.lock(saved, verify=True):
        dest = folder / "fit.json"
        if dest.exists() or any(k.is_symlink() for k in folder.iterdir()):
            raise ValueError("Completed or linked directory")
        r.cache.budget(folder, reserve, 50_000_000)
        r.league.ensure(folder / "plan.json", plan, verify=False)
        hidden, note = enc.read(saved, plan["prefix_plan"])
        with r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = r.blocks.Weights(r.backbone.checkpoint("gpt-oss", ck))
            games = r.Games(
                States(
                    hidden.cuda(), batch.lengths.cuda(), torch.as_tensor(columns, device="cuda")
                ),
                torch.as_tensor(actions, device="cuda"),
                torch.as_tensor(tiles, device="cuda"),
                r.game.exclusions(r.t.excluded(), "cuda"),
            )
            start = time.monotonic()
            torch.manual_seed(r.SEEDS[0])
            base = Player(net, codec)
            first, _ = fit.score(net, base, games.states, check)
            file = folder / "base.safetensors"
            r.save({"base": first}, file)
            runs = {}
            for seed in r.SEEDS:
                check(force=True)
                runs[str(seed)] = one_seed(
                    folder, net, codec, games, seed, check, base, plan, note["sha256"]
                )
            final = dict(
                **plan,
                prefix=note,
                base=digest(file),
                seeds=runs,
                parameters=fit.PARAMETERS,
                resources=r.blocks.stats(),
                seconds=time.monotonic() - start,
            )
        atomic_json(dest, final)


def report(folder, prepared):
    data, columns = prepared
    plan = data[2]
    if b.a.stamp(columns.tolist()) != plan["prefix_plan"]["columns"]:
        raise ValueError("Changed physical cut permutation")
    info = audit.report(folder, data)
    stamp = b.a.stamp(plan)
    if any(row["experiment"] != stamp for row in info["run"]["seeds"].values()):
        raise ValueError("Different training provenance")
    return dict(
        info,
        version="combination-fit-1",
        study=b.PIN,
        order=plan["order"],
        markers=plan["markers"],
        feedback=plan["feedback"],
    )
