"""Exact-payoff policy gradients between two adapters on GPT-OSS-120B.

Only the input to the last decoder block is reused. The players' trainable
parameters, optimizers and teacher targets are disjoint.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache, shims
from . import drive_fit as fit
from . import shim_prefix as prefix

POLICIES = ("supervised", "direct", "league", "tester")
PARAMETERS = 331776
CAP_MIB = 32768
RESERVE = 12_000_000_000


def source():
    return {
        **fit.source(),
        prefix.__name__: digest(Path(prefix.__file__)),
        __name__: digest(Path(__file__)),
    }


def name(seed, policy):
    if policy not in POLICIES or seed not in shims.settings()["fit"]["seeds"]:
        raise ValueError("Expected one of the precommitted models")
    return f"{seed}-{policy}"


def measurements(root):
    receipt, labels = shims.run(root, "train")
    league.ensure(shims.TRAIN, receipt, verify=True)
    return labels


def verdicts(labels):
    cells = np.asarray([[b["passed"] for b in row] for row in labels])
    if (
        cells.ndim != 3
        or cells.shape[1:] != (6, 8)
        or len(cells) < 1
        or cells.dtype.kind not in "iu"
        or not np.isin(cells, [0, 1]).all()
    ):
        raise ValueError("Expected eight binary measurements for each of six actions")
    return cells.astype(np.uint8)


def batches(bits, seed, epoch, supervised):
    cfg = shims.settings()["fit"]
    if supervised:
        counts = bits.sum(axis=2)
        indices = np.flatnonzero(counts.max(1) != counts.min(1))
    else:
        indices = np.arange(len(bits))
    if not len(indices):
        raise ValueError("Empty optimization epoch")
    order = np.random.default_rng([seed, int(supervised), epoch]).permutation(indices)
    return [order[i : i + cfg["batch"]] for i in range(0, len(order), cfg["batch"])]


def payoffs(bits):
    if bits.ndim != 3 or bits.shape[1:] != (6, 8) or not ((bits == 0) | (bits == 1)).all():
        raise ValueError("Expected binary physical outcomes")
    b = bits.float()
    return 0.5 * (b + b.amin(dim=-1, keepdim=True))


def teacher(matrix):
    score = matrix.mean(-1)
    best = (score == score.amax(-1, keepdim=True)).float()
    return best / best.sum(-1, keepdim=True)


def objectives(logits, matrix, anchor, attack):
    """Per-installation losses. Each opponent is held fixed for the other gradient."""
    if (
        matrix.shape != (len(logits), 6, 8)
        or anchor.shape != logits.shape
        or logits.shape != (len(logits), 6)
        or attack.shape != (len(logits), 8)
    ):
        raise ValueError("Wrong action matrix")
    lp = F.log_softmax(logits, dim=1)
    lq = F.log_softmax(attack, dim=1)
    p, q = lp.exp(), lq.exp()
    kl = (p * (lp - F.log_softmax(anchor.detach(), dim=1))).sum(-1)
    pressure = (q * (lq + np.log(8.0))).sum(-1)
    design = (p[:, :, None] * matrix * q.detach()[:, None, :]).sum((1, 2))
    stress = (p.detach()[:, :, None] * matrix * q[:, None, :]).sum((1, 2))
    cfg = shims.settings()["fit"]
    return {
        "loss": -design + cfg["designer_kl"] * kl,
        "tester_loss": stress + cfg["tester_kl"] * pressure,
        "reward": design.detach(),
        "kl": kl.detach(),
        "tester_kl": pressure.detach(),
    }


class Player(fit.Selector):
    """Fourteen immutable vocabulary rows. The turn's grammar selects six or eight."""

    def __init__(self, net, codec):
        if shims.settings()["adapter"] != fit.data.settings()["adapter"]:
            raise ValueError("Different projection dimensions")
        super().__init__(net, codec)
        ids = torch.tensor([codec.single(w) for w in prefix.WORDS])
        self.readout = net.tensor("lm_head.weight", rows=ids).float()
        if sum(p.numel() for p in self.trained()) != PARAMETERS:
            raise ValueError("Unexpected adapter size")

    def score(self, state):
        return F.linear(self.norm(state).float(), self.readout)


@dataclass
class States:
    x: torch.Tensor
    lengths: torch.Tensor

    def __len__(self):
        return len(self.x)

    def take(self, idx):
        return self.x[idx], self.lengths[idx]


@torch.no_grad()
def score(net, model, states, check, *, alternate=False):
    batch = shims.settings()["fit"]["batch"]
    pieces = []
    full = []
    for i in range(0, len(states), batch):
        check()
        hidden, lengths = states.take(slice(i, i + batch))
        pieces.append(model(hidden, lengths))
        if alternate:
            for a, b in zip(hidden.split(prefix.MICRO), lengths.split(prefix.MICRO), strict=True):
                result = fit.stream.block(net, model.layer, a)
                full.append(model.score(result[torch.arange(len(a), device=a.device), b - 1]))
    z = torch.cat(pieces)
    other = torch.cat(full) if full else None
    if not z.isfinite().all() or (other is not None and not other.isfinite().all()):
        raise ValueError("Nonfinite action values")
    return z, other


def optimizer(model, rate):
    cfg = shims.settings()["fit"]
    return torch.optim.AdamW(
        model.trained(),
        lr=cfg[rate + "_lr"],
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
        weight_decay=cfg["weight_decay"],
    )


def optimize(designer, states, bits, seed, phase, check, *, anchor=None, opponent=None, base=None):
    supervised = phase == "supervised"
    adversarial = phase == "league"
    if (
        phase not in POLICIES[:3]
        or (anchor is None) != supervised
        or (opponent is not None) != adversarial
        or (base is not None) != adversarial
        or len(states) != len(bits)
        or (not supervised and anchor.shape != (len(states), 6))
    ):
        raise ValueError("Wrong game, anchor or tester")
    cfg = shims.settings()["fit"]
    epochs = cfg["supervised_epochs" if supervised else "game_epochs"]
    device = states.x.device
    matrix = payoffs(torch.as_tensor(bits, device=device))
    targets = teacher(matrix)
    actors = [designer] + ([opponent] if adversarial else [])
    opts = [optimizer(designer, "supervised" if supervised else "game")]
    if adversarial:
        opts.append(optimizer(opponent, "tester"))
    history, trace = [], {}
    for epoch in range(epochs):
        plan = batches(bits, seed, epoch, supervised)
        saved, stats, gradients = [], [], []
        for idx in plan:
            check()
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            indices = torch.as_tensor(idx, device=device)
            args = states.take(indices)
            z = designer(*args)[:, :6]
            rows = [z.detach()]
            if supervised:
                values = {"loss": -(targets[indices] * F.log_softmax(z, dim=1)).sum(-1)}
            else:
                if adversarial:
                    with torch.no_grad():
                        baseline = base(*args)[:, 6:]
                    q = opponent(*args)[:, 6:] - baseline
                    if not epoch and not saved and torch.count_nonzero(q):
                        raise ValueError("First tester must be uniform")
                    rows.extend((q.detach(), baseline))
                else:
                    q = z.new_zeros((len(z), 8))
                values = objectives(z, matrix[indices], anchor[indices], q)
            # Both losses are computed before changing either parameter set.
            loss = values["loss"].mean()
            if adversarial:
                loss = loss + values["tester_loss"].mean()
            loss.backward()
            norms = [
                torch.nn.utils.clip_grad_norm_(
                    model.trained(), cfg["clip"], error_if_nonfinite=True
                )
                for model in actors
            ]
            for opt in opts:
                opt.step()
            stats.append(torch.stack(list(values.values()), dim=1).detach())
            saved.append(torch.cat(rows, dim=1))
            gradients.append(torch.stack(norms).detach())
        record = torch.cat(saved)
        if not record.isfinite().all():
            raise ValueError("Nonfinite training trace")
        trace[f"epoch{epoch}"] = record.cpu()
        means = torch.cat(stats).double().mean(0).tolist()
        item = dict(
            epoch=epoch + 1,
            updates=len(plan),
            examples=len(record),
            tokens=int(states.lengths[torch.as_tensor(np.concatenate(plan), device=device)].sum()),
            norms=torch.stack(gradients).double().mean(0).tolist(),
            **dict(zip(values, means, strict=True)),
        )
        if not adversarial:
            for key in ("tester_loss", "tester_kl"):
                item.pop(key, None)
        history.append(item)
        print(seed, phase, item, flush=True)
    return history, trace


def read(path):
    return json.loads(path.read_bytes())


def fitting_seed(root, net, codec, states, bits, seed, check, base, *, training, activations):
    folder = root / str(seed)
    last = folder / "receipt.json"
    if last.exists():
        record = read(last)
        if (
            record["seed"] != seed
            or record["source"] != source()
            or record["training"] != training
            or record["activations"] != activations
        ):
            raise ValueError("Changed seed cache")
        if set(record["files"]) != {
            k + ".safetensors" for k in (*POLICIES, "scores", "trace")
        } or any(digest(folder / k) != v for k, v in record["files"].items()):
            raise ValueError("Saved seed changed")
        return record
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    design = Player(net, codec)
    opponent = Player(net, codec)
    history, trace, logits, adapters = {}, {}, {}, {}
    anchor = None
    for phase in POLICIES[:3]:
        if phase != "supervised":
            design.use(fit.reader(folder / "supervised.safetensors"))
        duel = phase == "league"
        results, stored = optimize(
            design,
            states,
            bits,
            seed,
            phase,
            check,
            anchor=anchor,
            opponent=opponent if duel else None,
            base=base if duel else None,
        )
        history[phase] = results
        trace.update({phase + "." + k: v for k, v in stored.items()})
        path = folder / (phase + ".safetensors")
        save(design.weights(), path)
        adapters[phase] = digest(path)
        design.use(fit.reader(path))
        before, _ = score(net, design, states, check)
        logits[phase] = before[:, :6].contiguous().cpu()
        if phase == "supervised":
            anchor = before[:, :6].detach()
    path = folder / "tester.safetensors"
    save(opponent.weights(), path)
    adapters["tester"] = digest(path)
    opponent.use(fit.reader(path))
    raw, _ = score(net, opponent, states, check)
    logits["tester"] = raw[:, 6:].contiguous().cpu()
    save(trace, folder / "trace.safetensors")
    save(logits, folder / "scores.safetensors")
    files = {k + ".safetensors": v for k, v in adapters.items()}
    for k in ("scores.safetensors", "trace.safetensors"):
        files[k] = digest(folder / k)
    result = dict(
        seed=seed,
        training=training,
        activations=activations,
        source=source(),
        history=history,
        files=files,
    )
    atomic_json(last, result)
    return result


def setup(cache_dir, panel, ck):
    codec, tokens, stamp = prefix.inputs(panel, ck)
    info, hidden = prefix.read(cache_dir, stamp)
    if info["torch"] != str(torch.__version__) or info["cuda"] != torch.version.cuda:
        raise ValueError("Use the same numerical stack for cache and final block")
    return codec, info, hidden, tokens.lengths


def train(root, cache_dir, ck, *, guard=False, reserve=10):
    folder = root / "models"
    cfg = shims.settings()["fit"]
    labels = measurements(root)
    bits = verdicts(labels)
    codec, info, hidden, lengths = setup(cache_dir, "train", ck)
    start = time.monotonic()
    with league.lock(folder, verify=False):
        if (folder / "fit.json").exists():
            raise FileExistsError("Completed fit already exists")
        cache.budget(root, reserve, 34_000_000)
        receipts = {}
        with blocks.Guard(mib=CAP_MIB, reserve=RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            states = States(hidden.cuda(), lengths.cuda())
            torch.manual_seed(cfg["seeds"][0])
            base = Player(net, codec)
            ref, _ = score(net, base, states, check)
            save({"base": ref}, folder / "base.safetensors")
            for seed in cfg["seeds"]:
                check(force=True)
                receipts[str(seed)] = fitting_seed(
                    folder,
                    net,
                    codec,
                    states,
                    bits,
                    seed,
                    check,
                    base,
                    training=digest(shims.TRAIN),
                    activations=info["sha256"],
                )
            meta = dict(
                protocol=shims.PIN,
                training=digest(shims.TRAIN),
                source=source(),
                prefix=info,
                base=digest(folder / "base.safetensors"),
                seeds=receipts,
                parameters=PARAMETERS,
                resources=blocks.stats(),
                seconds=time.monotonic() - start,
            )
        atomic_json(folder / "fit.json", meta)
        return meta


@torch.no_grad()
def calculate(net, codec, states, check, weights, *, alternate=True):
    """No training or test measurements enter prediction."""
    torch.manual_seed(shims.settings()["fit"]["seeds"][0])
    model = Player(net, codec)
    base, full_base = score(net, model, states, check, alternate=alternate)
    scores = {"base": base}
    other = {"base": full_base} if alternate else {}
    for seed in shims.settings()["fit"]["seeds"]:
        for role in POLICIES:
            check(force=True)
            code = name(seed, role)
            model.use(weights(seed, role))
            z, ref = score(net, model, states, check, alternate=alternate)
            # Keep the raw eight scores. Subtract base after serialization.
            region = slice(6, None) if role == "tester" else slice(None, 6)
            scores[code] = z[:, region].contiguous()
            if alternate:
                other[code] = ref[:, region].contiguous()
            print("scored", code, len(states), flush=True)
    return scores, other


def predict(root, cache_dir, ck, *, guard=False, reserve=10):
    folder = root / "models"
    target = root / "predict"
    training = read(prefix.POLICY)
    fit_note = read(folder / "fit.json")
    if (
        fit_note != training["run"]
        or fit_note["protocol"] != shims.PIN
        or fit_note["source"] != source()
        or digest(shims.TRAIN) != fit_note["training"]
    ):
        raise ValueError("Uncommitted training run")

    def weights(seed, role):
        path = folder / str(seed) / (role + ".safetensors")
        if digest(path) != fit_note["seeds"][str(seed)]["files"][path.name]:
            raise ValueError("Weights differ from training")
        return fit.reader(path)

    codec, info, hidden, lengths = setup(cache_dir, "test", ck)
    start = time.monotonic()
    with league.lock(target, verify=False):
        if (target / "predict.json").exists():
            raise FileExistsError("Completed prediction already exists")
        cache.budget(root, reserve, 4_000_000)
        with blocks.Guard(mib=CAP_MIB, reserve=RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            states = States(hidden.cuda(), lengths.cuda())
            scores, other = calculate(net, codec, states, check, weights)
            save(scores, target / "scores.safetensors")
            save(other, target / "alternate.safetensors")
            meta = dict(
                protocol=shims.PIN,
                fit=digest(prefix.POLICY),
                source=source(),
                prefix=info,
                scores=digest(target / "scores.safetensors"),
                alternate=digest(target / "alternate.safetensors"),
                resources=blocks.stats(),
                seconds=time.monotonic() - start,
            )
        atomic_json(target / "predict.json", meta)
    return meta
