"""Frozen Sectors designers on new Regrow menus, one request at a time.

Recompute the full set of restricted scores once per distinct prompt. Keep
the raw predictions so an independent simulation can replay without CUDA.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch

from atompile import integrity
from atompile import regrow_paths as tape
from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.rival import league

from . import blocks, cache, role_io
from . import sector_fit as p
from . import sector_player as player
from . import shim_fit as fit

r, m = tape.r, tape.m
FOLDER = Path("artifacts/experiments/sector-players")
REPLAY = Path("reports/regrow-replay.json")


def source():
    return {
        k.__name__: digest(Path(k.__file__))
        for k in (p, player, role_io, fit, tape, league, blocks, cache)
    } | {__name__: digest(Path(__file__))}


def language(folder, checkpoints):
    """Check the package, using only training information for prediction."""
    stamp = integrity.verify(folder, sha256=tape.MODEL)
    training = r.read(folder / "training.json")
    if (
        stamp.get("experiment") != integrity.SECTOR_PLAYERS
        or training != r.read(r.a.FIT)
        or training["run"]["source"] != p.source()
        or p.seeds() != m.policies.SEEDS
    ):
        raise ValueError("Different Sectors training")
    plan = training["run"]["prefix"]["plan"]
    codec, tokenizer = p.common.encoder(checkpoints)
    if tokenizer != plan["tokenizer"] or codec.revision != plan["revision"]:
        raise ValueError("Unrecognized tokenizer")
    return codec, dict(
        tokenizer=tokenizer,
        revision=codec.revision,
        vocabulary=plan["tokens"]["vocabulary"],
        microbatch=1,
        final_batch=1,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        model=tape.MODEL,
        source=source(),
    )


def tokenize(obs, codec, language):
    batch = p.enc.tokenize([m.game.prompt(x) for x in obs], codec)
    if batch.description["vocabulary"] != language["vocabulary"]:
        raise ValueError("Changed assistant vocabulary")
    return batch


def scores(obs, batch, outputs):
    """Cross-check the portable decisions against the frozen model interface."""
    logits, chosen = p.audit.decisions(outputs, len(obs))
    if len(batch.lengths) != len(obs):
        raise ValueError("Missing prompt lengths")
    rows = []
    for i, x in enumerate(obs):
        z = {k: v[i] for k, v in logits.items()}
        rec = dict(question=m.question(x), tokens=int(batch.lengths[i]), logits=z)
        for name, d in m.choices(x, rec).items():
            if name == "base":
                role, seed = name, None
            else:
                run, role = name.split("-")
                seed = int(run)
            other = player.describe(role, seed, z)
            if d["letters"] != m.LETTERS[chosen[name][i]] or d["letters"] != other["physical"]:
                raise ValueError("Different designer action")
            if role == "league" and (
                d["tester"] != chosen[f"{seed}-tester"][i]
                or d["tester"] != other["tester"]["sector"]
            ):
                raise ValueError("Different tester action")
        rows.append(rec)
    return rows


class Inference:
    def __init__(self, net, codec, language, check, folder):
        self.net = net
        self.codec = codec
        self.language = language
        self.check = check
        self.folder = folder

    def weights(self, seed, role):
        return fit.fit.reader(role_io.weights(self.folder, seed, role))

    @torch.no_grad()
    def query(self, obs, batch):
        plan = dict(mode="regrow", microbatch=1)
        hidden, note = p.common.extract(self.net, batch, plan, self.check)
        inputs = fit.States(hidden.cuda(), batch.lengths.cuda())
        z = p.common.one_at_a_time(self.net, self.codec, inputs, self.check, self.weights)
        rows = scores(obs, batch, z)
        if self.language["torch"] != note["torch"] or self.language["cuda"] != note["cuda"]:
            raise ValueError("Numerical environment changed")
        return rows, hidden


@contextmanager
def inference(folder, checkpoints, guard):
    codec, info = language(folder, checkpoints)
    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        yield Inference(net, codec, info, check, folder)


def metadata(batch, turn, rows, activations):
    return dict(
        turn=turn,
        questions=[row["question"] for row in rows],
        inputs=batch.description,
        activations=activations,
        outputs=r.q.fingerprint(rows),
    )


class Requests:
    """Checkpoint the inference for one turn before measuring its candidates."""

    def __init__(self, root, network, reserve):
        self.root = root
        self.network = network
        self.reserve = reserve
        self.chain = r.q.fingerprint(dict(**tape.sim.source(), language=network.language))
        self.batches = []

    def __call__(self, turn, obs):
        if (
            type(turn) is not int
            or not 1 <= turn <= m.BUDGET
            or self.batches
            and self.batches[-1]["turn"] >= turn
        ):
            raise ValueError("Wrong round order")
        model = self.network
        batch = tokenize(obs, model.codec, model.language)
        path = self.root / f"batch-{turn:02d}.json.gz"
        if path.is_symlink():
            raise ValueError("Unexpected prediction link")
        if path.exists():
            if path.stat().st_size > 1_000_000:
                raise ValueError("Excessive cache entry")
            stored = league.restore(path)
            rows = stored["rows"]
            meta = metadata(batch, turn, rows, stored["metadata"]["activations"])
            if stored["previous"] != self.chain or stored["metadata"] != meta:
                raise ValueError("Different prefix of play")
        else:
            rows, hidden = model.query(obs, batch)
            meta = metadata(batch, turn, rows, p.common.raw_digest(hidden))
            del hidden
            cache.budget(self.root, self.reserve, 1_000_000)
            league.store(path, dict(previous=self.chain, metadata=meta, rows=rows))
        for x, z, n in zip(obs, rows, batch.lengths, strict=True):
            m.choices(x, z)
            if z["tokens"] != int(n):
                raise ValueError("Different token count")
        self.chain = r.q.fingerprint([self.chain, meta])
        self.batches.append(meta)
        return rows

    def description(self):
        return dict(language=self.network.language, batches=self.batches, chain=self.chain)


def inspect(history, obs, decoder, codec, language, hidden=None):
    """Recover all prompt hashes, token counts and the exact sequence of batches."""
    if language != decoder["language"]:
        raise ValueError("Different frozen players")
    chain = r.q.fingerprint(dict(**tape.sim.source(), language=language))
    first = 0
    for group, meta in zip(history["batches"], decoder["batches"], strict=True):
        stop = first + len(group["questions"])
        part = obs[first:stop]
        batch = tokenize(part, codec, language)
        rows = [history["queries"][k] for k in group["questions"]]
        for x, row, n in zip(part, rows, batch.lengths, strict=True):
            if m.question(x) != row["question"] or row["tokens"] != int(n):
                raise ValueError("Wrong query or token budget")
        h = meta["activations"] if hidden is None else p.common.raw_digest(hidden[first:stop])
        expected = metadata(batch, group["turn"], rows, h)
        if expected != meta:
            raise ValueError("Changed activations, inputs or outputs")
        chain = r.q.fingerprint([chain, expected])
        first = stop
    if first != len(obs) or decoder != dict(
        language=language, batches=decoder["batches"], chain=chain
    ):
        raise ValueError("Incomplete inference trace")
    return chain


def repeat(network, history, receipt, obs):
    """Concatenate the questions across turns. Run all layers again at batch one."""
    batch = tokenize(obs, network.codec, network.language)
    rows, h = network.query(obs, batch)
    for x, row in zip(obs, rows, strict=True):
        if r.c.encode(row) != r.c.encode(history["queries"][m.question(x)]):
            raise ValueError("GPU replay changed a logit")
    chain = inspect(history, obs, receipt["decoder"], network.codec, network.language, h)
    return dict(
        version="regrow-replay-1",
        model=tape.MODEL,
        history=receipt["history"],
        source=source(),
        chain=chain,
        inputs=batch.description,
        activations=p.common.raw_digest(h),
        logits=sum(len(v) for row in rows for v in row["logits"].values()),
        restricted_choices=sum(len(row["logits"]) for row in rows),
    )
