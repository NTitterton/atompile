"""Resolve the designer's letter and the tester's digit for one installation."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from atompile import shim_game
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone, text

from . import blocks, cache, drive_replay, shims
from . import shim_audit as audit
from . import shim_fit as fit
from . import shim_prefix as prefix

DESIGNERS = ("base", *fit.POLICIES[:3])


def describe(site, seed, role, logits):
    if seed not in shims.settings()["fit"]["seeds"] or role not in DESIGNERS:
        raise ValueError("Unknown seed or designer")
    base = np.asarray(logits["base"], dtype=np.float32)
    t = np.asarray(logits["tester"], dtype=np.float32)
    z = base[:6] if role == "base" else np.asarray(logits["designer"], dtype=np.float32)
    if (
        base.shape != (14,)
        or t.shape != (8,)
        or z.shape != (6,)
        or not np.isfinite(base).all()
        or not np.isfinite(z).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("Unexpected score vectors")
    q = audit.tester(t[None], base[None])[0]
    i, j = int(z.argmax()), int(q.argmax())
    return dict(
        designer=role,
        seed=seed,
        mounting=shims.CODES[i],
        designer_logits=z.tolist(),
        tester=str(j),
        tester_logits=q.tolist(),
        base_digits=base[6:].tolist(),
        raw_digits=t.tolist(),
        expected_drive=shims.rows.DRIVES[j // 4],
        expected_case=shim_game.CASES[j % 4],
        request=drive_replay.brief(shims.choices(site)[i], site),
    )


def decision(site, seed, role, scores, alternate):
    first = describe(site, seed, role, scores)
    second = describe(site, seed, role, alternate)
    return dict(prompt=prefix.prompt(site), normalized=site.vector, primary=first, alternate=second)


def recorded(i, seed, role, *, choices=None):
    shims.locked(choices or digest(shims.SEAL))
    doc = fit.read(shims.SEAL)
    if (
        type(i) is not int
        or not 0 <= i < len(shims.sites()["test"])
        or doc["run"]["fit"] != digest(prefix.POLICY)
    ):
        raise ValueError("Unknown Shims installation or model")
    key = "base" if role == "base" else fit.name(seed, role)
    opponent = fit.name(seed, "tester")

    def scores(tag):
        raw = doc[tag]["logits"]
        return dict(base=raw["base"][i], designer=raw[key][i], tester=raw[opponent][i])

    output = decision(shims.sites()["test"][i], seed, role, scores("scores"), scores("alternate"))
    for k, tag in (("primary", "scores"), ("alternate", "alternate")):
        actions = doc[tag]["choices"]
        if (
            shims.CODES.index(output[k]["mounting"]) != actions[key][i]
            or int(output[k]["tester"]) != actions[opponent][i]
        ):
            raise ValueError("Different action from the published choice")
    return output


@torch.no_grad()
def predict(site, seed, role, folder, checkpoints, *, sha256=None, guard=False):
    """Read one input once. Each role uses independent weights on the same frozen prefix."""
    from . import shim_package as package

    if role not in DESIGNERS or seed not in shims.settings()["fit"]["seeds"]:
        raise ValueError("Unknown Shims policy")
    note = package.verify(folder, sha256)
    path = backbone.checkpoint("gpt-oss", checkpoints)
    if (
        digest(path / "tokenizer.json")
        != fit.read(folder / "training.json")["run"]["prefix"]["plan"]["tokenizer"]
    ):
        raise ValueError("Use the pinned vocabulary")
    codec = text.Encoding("gpt-oss", checkpoints)
    entry = prefix.tokenize([site], codec)
    primary, alternate = {}, {}
    with blocks.Guard(mib=16384, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(path)
        z = cache.prefill(net, entry.ids, check, batch=1)
        state = fit.States(z.cuda(), entry.lengths.cuda())
        torch.manual_seed(seed)
        active = fit.Player(net, codec)
        for key, policy in (("base", "base"), ("designer", role), ("tester", "tester")):
            if policy != "base":
                active.use(fit.fit.reader(package.weights(folder, seed, policy)))
            a, b = fit.score(net, active, state, check, alternate=True)
            where = {"base": slice(None), "designer": slice(None, 6), "tester": slice(6, None)}[key]
            primary[key] = a[0, where].tolist()
            alternate[key] = b[0, where].tolist()
    return decision(site, seed, role, primary, alternate), note["sha256"]


def save(dest, record, source):
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "selection"
        atomic_json(root / "choice.json", dict(source=source, **record))
        atomic_json(root / "request.json", record["primary"]["request"])
        root.rename(dest)
