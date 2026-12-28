"""Score complete machines by adapting the final GPT-OSS attention projections."""

from __future__ import annotations

import hashlib
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone, decoder, packed, text
from nanollm.posttrain.encode import save

from . import blocks, cache, head, stream
from . import drive_selection as data

MAX_RETAINED_BYTES = 4_100_000_000
MAX_WIDTH = 576
CHUNK = 144


class Selector(nn.Module):
    """Native layer and two immutable vocabulary rows. No feature or scoring branch."""

    def __init__(self, net, codec):
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRMSNorm

        super().__init__()
        spec = data.settings()["adapter"]
        cfg = net.config
        if cfg.num_hidden_layers != spec["layer"] + 1 or cfg.hidden_size != 2880:
            raise ValueError("Expected the GPT-OSS-120B final block")
        self.layer = net.layer(spec["layer"])
        self.norm = GptOssRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm.weight = nn.Parameter(
            net.tensor("model.norm.weight").bfloat16(), requires_grad=False
        )
        self.rotary = net.rotary
        ids = torch.tensor([codec.single(w) for w in data.WORDS])
        self.register_buffer("readout", net.tensor("lm_head.weight", rows=ids).float())
        self.requires_grad_(False)
        self.parts = {}
        attention = self.layer.self_attn
        for name in spec["targets"]:
            proj = name + "_proj"
            module = decoder.AdaptedLinear(getattr(attention, proj), spec["rank"], spec["alpha"])
            setattr(attention, proj, module)
            path = decoder.projection_path("gpt-oss", spec["layer"], name)
            self.parts[path] = module
        self.eval()
        if sum(p.numel() for p in self.trained()) != sum(
            p.numel() for p in self.factors().values()
        ):
            raise ValueError("Unexpected trainable parameters")

    def trained(self):
        return [p for p in self.parameters() if p.requires_grad]

    def factors(self):
        return {
            f"base_model.model.{name}.lora_{letter}.weight": getattr(part, letter)
            for name, part in self.parts.items()
            for letter in ("A", "B")
        }

    def weights(self):
        return {k: v.detach().cpu().clone() for k, v in self.factors().items()}

    @torch.no_grad()
    def use(self, weights):
        factors = self.factors()
        if factors.keys() != weights.keys():
            raise ValueError("Different adapter projections")
        for k, v in factors.items():
            new = weights[k]
            if new.shape != v.shape or new.dtype != v.dtype or not torch.isfinite(new).all():
                raise ValueError("Damaged selector weight")
            v.copy_(new)

    def score(self, state):
        logits = F.linear(self.norm(state).float(), self.readout)
        return logits[..., 0] - logits[..., 1]

    def forward(self, hidden, lengths):
        positions = (lengths - 1)[:, None]
        out = head.suffix(self.layer, self.rotary, hidden, positions)
        return self.score(out[:, 0])

    @torch.no_grad()
    def compare_full(self, net, hidden, lengths):
        """Compare last-query computation against a full, masked final block."""
        self.eval()
        scores = self(hidden, lengths)
        full = stream.block(net, self.layer, hidden)
        reference = self.score(full[torch.arange(len(hidden), device=hidden.device), lengths - 1])
        err = blocks.residual(scores, reference)
        return dict(suffix=scores.tolist(), full=reference.tolist(), error=err)


@dataclass
class Inputs:
    ids: torch.Tensor
    lengths: torch.Tensor
    groups: list
    counts: dict


def tokenize(menus, codec):
    """Keep complete menus together and cap the retained input to the last layer."""
    if not menus:
        raise ValueError("No selector menus")
    tokens = [codec.single(w) for w in data.WORDS]
    if len(set(tokens)) != len(tokens):
        raise ValueError("Ambiguous next-token readout")
    groups = []
    lengths = []
    sequences = []
    for menu in menus:
        start = len(sequences)
        for question in menu.questions:
            seq = codec.prompt(question)
            if (
                not seq
                or len(seq) > MAX_WIDTH
                or any(
                    codec.encode(codec.render(question) + w) != seq + [i]
                    for w, i in zip(data.WORDS, tokens, strict=True)
                )
            ):
                raise ValueError("Unexpected query length or token boundary")
            sequences.append(seq)
            lengths.append(len(seq))
        groups.append(slice(start, len(sequences)))
    width = math.ceil(max(lengths) / 16) * 16
    ids = torch.tensor([s + [codec.pad] * (width - len(s)) for s in sequences], dtype=torch.long)
    retained = 0
    for first, end in chunks(groups):
        indices = slice(groups[first].start, groups[end - 1].stop)
        batch_width = math.ceil(max(lengths[indices]) / 16) * 16
        retained += (indices.stop - indices.start) * batch_width * 2880 * 2
    if retained > MAX_RETAINED_BYTES:
        raise MemoryError("Selector input exceeds the in-memory study budget")
    counts = dict(
        menus=len(menus),
        options=len(sequences),
        tokens=sum(lengths),
        width=width,
        longest=max(lengths),
        reading=tokens,
        retained=retained,
        input_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
    )
    return Inputs(ids, torch.tensor(lengths), groups, counts)


@dataclass
class States:
    chunks: list
    lengths: list[torch.Tensor]
    groups: list
    count: int

    def get(self, i, device):
        chunk, sl = self.groups[i]
        rows = self.chunks[chunk][sl]
        lengths = self.lengths[i]
        return rows.to(device), lengths.to(device)


def chunks(groups):
    """Adjacent, nonoverlapping menus. No slicing across an action set."""
    start = 0
    for i, g in enumerate(groups):
        if g.stop - groups[start].start > CHUNK:
            yield start, i
            start = i
    yield start, len(groups)


@torch.no_grad()
def prefill(inputs, net, check):
    if blocks.available() < inputs.counts["retained"] + check.reserve + check.cap + 450_000_000:
        raise MemoryError("Not enough memory for streamed layers, retained states and reserve")
    groups, stores, lengths = [], [], []
    for start, end in chunks(inputs.groups):
        offset = inputs.groups[start].start
        sl = slice(offset, inputs.groups[end - 1].stop)
        # Trim right padding per chunk. No prefix can see a padded key.
        width = math.ceil(int(inputs.lengths[sl].max()) / 16) * 16
        z = cache.prefill(net, inputs.ids[sl, :width].contiguous(), check, batch=2)
        if z.dtype != torch.bfloat16 or any(
            not torch.isfinite(chunk).all() for chunk in z.split(4)
        ):
            raise ValueError("Nonfinite selector cache")
        for g in inputs.groups[start:end]:
            groups.append((len(stores), slice(g.start - offset, g.stop - offset)))
            lengths.append(inputs.lengths[g])
        stores.append(z)
        print("prefix", sl.stop, "of", len(inputs.ids), "available", blocks.available(), flush=True)
    retained = sum(z.nbytes for z in stores)
    if retained != inputs.counts["retained"]:
        raise ValueError("Unexpected number of retained states")
    return States(stores, lengths, groups, retained)


def matrices(menus, device):
    return [torch.tensor(m.units, dtype=torch.float32, device=device) / 16 for m in menus]


def target(table):
    grade = table.mean(dim=1)
    tied = grade == grade.max()
    return tied.float() / tied.sum()


def play(scores, table, tester, anchor, *, penalty, rate):
    """Compute both updates from the pre-step policies. Each player sees one scalar payoff."""
    if (
        scores.ndim != 1
        or scores.shape != anchor.shape
        or tester.ndim != 1
        or table.shape != (len(scores), len(tester))
    ):
        raise ValueError("Unmatched designer, tester or outcome panel")
    logp = F.log_softmax(scores, dim=0)
    p = logp.exp()
    q = F.softmax(tester.detach(), dim=0)
    expected = p @ table @ q
    change = (p * (logp - F.log_softmax(anchor.detach(), dim=0))).sum()
    loss = -expected + penalty * change
    updated = tester.detach() - rate * (p.detach() @ table)
    return loss, updated, expected, change


def batches(menus, epoch, *, supervised):
    cfg = data.settings()["fit"]
    selected = [i for i, m in enumerate(menus) if not supervised or len(set(map(sum, m.units))) > 1]
    order = (
        np.random.default_rng([cfg["seed"], int(supervised), epoch]).permutation(selected).tolist()
    )
    return [order[i : i + cfg["batch"]] for i in range(0, len(order), cfg["batch"])]


def fit(model, states, menus, phase, check, *, anchor=None):
    cfg = data.settings()["fit"]
    supervised = phase == "supervised"
    if phase not in data.POLICIES[1:] or supervised != (anchor is None):
        raise ValueError("Expected supervised fitting or a fork from supervision")
    device = model.trained()[0].device
    if any(m.units is None for m in menus):
        raise ValueError("Missing measured training games")
    tables = matrices(menus, device)
    testers = [torch.zeros(t.shape[1], device=device) for t in tables]
    rate = cfg["tester_rate"] if phase == "league" else 0.0
    epochs = cfg["supervised_epochs" if supervised else "game_epochs"]
    optimizer = torch.optim.AdamW(
        model.trained(),
        lr=cfg["supervised_lr" if supervised else "game_lr"],
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
        weight_decay=cfg["weight_decay"],
    )
    history, trace = [], []
    for epoch in range(epochs):
        plan = batches(menus, epoch, supervised=supervised)
        if not plan:
            raise ValueError("No informative training menus")
        errors, grads, changes, payoffs = [], [], [], []
        cells = 0
        tokens = 0
        trajectory = []
        for batch in plan:
            check()
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                check()
                table = tables[i]
                x, lengths = states.get(i, device)
                logits = model(x, lengths)
                if not torch.isfinite(logits).all():
                    raise ValueError("Nonfinite policy logits")
                trajectory.append([i, logits.detach().tolist()])
                if supervised:
                    loss = -(target(table) * F.log_softmax(logits, dim=0)).sum()
                else:
                    loss, testers[i], pay, change = play(
                        logits, table, testers[i], anchor[i], penalty=cfg["kl"], rate=rate
                    )
                    payoffs.append(float(pay.detach()))
                    changes.append(float(change.detach()))
                    cells += table.numel()
                (loss / len(batch)).backward()
                errors.append(float(loss.detach()))
                tokens += int(lengths.sum())
                del logits, loss, x, lengths
            norm = torch.nn.utils.clip_grad_norm_(
                model.trained(), cfg["clip"], error_if_nonfinite=True
            )
            grads.append(float(norm))
            optimizer.step()
        item = dict(
            epoch=epoch + 1,
            updates=len(plan),
            menus=len(errors),
            tokens=tokens,
            loss=math.fsum(errors) / len(errors),
            mean_norm=math.fsum(grads) / len(grads),
            cells=cells,
        )
        if not supervised:
            item.update(
                reward=math.fsum(payoffs) / len(errors), kl=math.fsum(changes) / len(errors)
            )
        print(phase, item, flush=True)
        history.append(item)
        trace.append(trajectory)
    return history, trace


@torch.no_grad()
def scores(model, states, check):
    out = []
    device = model.trained()[0].device
    for i in range(len(states.groups)):
        check()
        z = model(*states.get(i, device))
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite evaluation")
        out.append(z.clone())
    return out


@torch.no_grad()
def full_scores(net, model, states, check):
    """Sensitivity to the shape of the final block calculation at inference.

    This evaluates all query positions and keeps only the final result. It
    shares the earlier blocks. Neither pass can see any deployment labels.
    """
    result = []
    for i in range(len(states.groups)):
        x, lengths = states.get(i, "cuda")
        readings = []
        for group in cache.microbatches(len(x), 2):
            check()
            z = stream.block(net, model.layer, x[group])
            final = z[torch.arange(len(z), device=z.device), lengths[group] - 1]
            values = model.score(final)
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite full query check")
            readings.extend(values.tolist())
        result.append(readings)
    return result


def source():
    modules = [data, blocks, head, stream, cache, decoder, packed, text, data.choices]
    return {
        **{m.__name__: digest(Path(m.__file__)) for m in modules},
        __name__: digest(Path(__file__)),
    }


def reader(path):
    return load_file(path, device="cpu")


def run(root, phase, checkpoints, *, guard=True, reserve=10):
    start = time.monotonic()
    cfg = data.settings()
    menus, menu_sha = data.restore(root, phase)
    torch.manual_seed(cfg["fit"]["seed"])
    codec = text.Encoding("gpt-oss", checkpoints)
    tokens = tokenize(menus, codec)
    print("inputs", tokens.counts, flush=True)
    report = root / (phase + ".json")
    if report.exists():
        raise FileExistsError("Finished run already exists. Use verification or a fresh directory")
    if (
        not math.isfinite(reserve)
        or reserve < 1
        or shutil.disk_usage(root).free < reserve * 10**9 + 40_000_000
    ):
        raise OSError("Insufficient reserved disk")
    plan = dict(
        protocol=data.PIN,
        menus=menu_sha,
        tokens=tokens.counts,
        phase=phase,
        modules=source(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        tokenizer=digest(
            backbone.checkpoint("gpt-oss", checkpoints, weights=False) / "tokenizer.json"
        ),
    )
    if phase == "predict":
        prior = verify_run(root, "fit")
        plan["fit"] = digest(root / "fit.json")
        if prior["protocol"] != data.PIN or prior["tokenizer"] != plan["tokenizer"]:
            raise ValueError("Different fit")
    if (
        "sha256:" + plan["tokenizer"]
        != backbone.metadata("gpt-oss")["files"]["tokenizer.json"]["checksum"]
    ):
        raise ValueError("Expected the pinned GPT-OSS tokenizer")
    trace = {}
    records = {}
    full = {}
    reference = {}
    matrices_sha = {}
    histories = {}
    with blocks.Guard(mib=3840, reserve=6_000_000_000, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        states = prefill(tokens, net, check)
        torch.cuda.empty_cache()
        model = Selector(net, codec)
        plan["parameters"] = sum(p.numel() for p in model.trained())
        plan["retained"] = states.count
        base = model.weights()
        anchor = None
        for policy in data.POLICIES:
            check(force=True)
            path = root / (policy + ".safetensors")
            if policy != "base":
                if phase == "fit":
                    model.use(
                        base if policy == "supervised" else reader(root / "supervised.safetensors")
                    )
                    histories[policy], trace[policy] = fit(
                        model,
                        states,
                        menus,
                        policy,
                        check,
                        anchor=None if policy == "supervised" else anchor,
                    )
                    save(model.weights(), path)
                matrices_sha[policy] = digest(path)
                if phase == "predict" and matrices_sha[policy] != prior["adapters"][policy]:
                    raise ValueError("Different trained adapter")
                model.use(reader(path))
            # No label enters this scoring pass. Use one independent logit difference per machine.
            logits = scores(model, states, check)
            if policy == "supervised":
                anchor = logits
            records[policy] = [v.tolist() for v in logits]
            x, lengths = states.get(0, "cuda")
            reference[policy] = model.compare_full(net, x[:2], lengths[:2])
            del x, lengths
            if phase == "predict":
                full[policy] = full_scores(net, model, states, check)
            print(phase, policy, "reference", reference[policy]["error"], flush=True)
        plan.update(
            adapters=matrices_sha,
            history=histories,
            reference=reference,
            resources=blocks.stats(),
            wall_seconds=time.monotonic() - start,
        )
    if phase == "fit":
        atomic_json(root / "training-trace.json", trace)
        plan["trace"] = digest(root / "training-trace.json")
    else:
        atomic_json(root / "predict-full.json", full)
        plan["full"] = digest(root / "predict-full.json")
    atomic_json(root / (phase + "-scores.json"), records)
    plan["scores"] = digest(root / (phase + "-scores.json"))
    atomic_json(report, plan)
    return plan


def verify_run(root, phase):
    import json

    doc = json.loads((root / (phase + ".json")).read_bytes())
    _, src = data.restore(root, phase)
    if (
        doc["protocol"] != data.PIN
        or doc["phase"] != phase
        or doc["menus"] != src
        or doc["modules"] != source()
        or doc["scores"] != digest(root / (phase + "-scores.json"))
        or (phase == "fit" and doc["trace"] != digest(root / "training-trace.json"))
        or (
            phase == "predict"
            and (
                doc["fit"] != digest(root / "fit.json")
                or doc["full"] != digest(root / "predict-full.json")
            )
        )
        or set(doc["adapters"]) != set(data.POLICIES[1:])
        or any(digest(root / (k + ".safetensors")) != v for k, v in doc["adapters"].items())
    ):
        raise ValueError("Changed selector weights, reports or inputs")
    return doc
