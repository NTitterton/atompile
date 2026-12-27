"""Decode six causal actions with a 36-layer checkpoint even when only one block fits."""

from __future__ import annotations

import gc
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from nanollm.rival import program

from . import cache, head, stream, study


@dataclass
class Tape:
    """The exact frozen states and action distributions encountered while sampling."""

    hidden: torch.Tensor
    lengths: torch.Tensor
    choices: torch.Tensor
    probabilities: torch.Tensor

    @property
    def codes(self):
        return [str(program.Edit(*values)) for values in self.choices.tolist()]

    def validate(self):
        n = len(self.lengths)
        if (
            self.hidden.ndim != 3
            or len(self.hidden) != n
            or self.lengths.shape != (n,)
            or self.lengths.min() < 1
            or self.lengths.max() + head.N_FIELDS - 1 > self.hidden.shape[1]
            or self.choices.shape != (n, head.N_FIELDS)
            or self.choices.dtype != torch.long
            or self.probabilities.shape != (n, head.N_FIELDS, head.WORDS)
        ):
            raise ValueError("Unexpected trajectory layout")
        p = self.probabilities
        if (
            not torch.isfinite(p).all()
            or (p < 0).any()
            or p[:, ~head.field_mask(p.device)].any()
            or not torch.allclose(p.sum(2), torch.ones_like(p[:, :, 0]), rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Invalid behavior distribution")
        for code in self.codes:
            program.Edit.parse(code)
        if (p.gather(-1, self.choices.unsqueeze(-1)) <= 0).any():
            raise ValueError("Impossible action in trajectory")
        return self


def context(codec, prompts):
    tokens = [codec.prompt(p) for p in prompts]
    lengths = torch.tensor(list(map(len, tokens)), dtype=torch.long)
    if not len(tokens) or lengths.min() < 1:
        raise ValueError("Empty prompts")
    width = (int(lengths.max()) + head.N_FIELDS - 1 + 15) // 16 * 16
    if width > study.settings()["examples"]["length_limit"]:
        raise ValueError("Repair prompt too long")
    inputs = torch.tensor([row + [codec.pad] * (width - len(row)) for row in tokens])
    return inputs, lengths


def draw(p, *, seed, step, field):
    """Sampling uses fresh, independent uniforms for every slot and proposal."""
    if seed is None:
        return p.argmax(1)
    if p.ndim != 2 or p.device.type != "cpu" or not torch.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid categorical table")
    cumulative = np.cumsum(p.double().numpy(), axis=1)
    if not np.allclose(cumulative[:, -1], 1, rtol=1e-6, atol=1e-7):
        raise ValueError("Incomplete categorical distribution")
    rng = np.random.default_rng([seed, 5, step, field])
    u = rng.random(len(p)) * cumulative[:, -1]
    return torch.from_numpy((u[:, None] >= cumulative).sum(1))


class History:
    """Keep prompt KV only once per parent. Keep generated tokens per proposal."""

    def __init__(self):
        self.prefix = {}
        self.added = {}

    def keep(self, layer, chunk, kv):
        if (layer, chunk) in self.prefix or kv is None or len(kv) != 2:
            raise ValueError("Unexpected key/value update")
        self.prefix[layer, chunk] = tuple(x.detach().cpu().contiguous() for x in kv)

    def extend(self, layer, chunk, x, positions, draws, field):
        """Build a prefix+suffix cache for one layer and one batch of proposals."""
        if field not in range(1, head.N_FIELDS) or len(x) != len(positions) * draws:
            raise ValueError("Wrong continuation index")
        key = (layer, chunk)
        if len(self.added.get(key, ())) != field - 1:
            raise ValueError("Skipped or repeated input field")
        prefix = self.prefix[key]
        if len(prefix[0]) != len(positions):
            raise ValueError("Changed microbatch")
        states = tuple(q.to(x.device).repeat_interleave(draws, dim=0) for q in prefix)
        for offset, entry in enumerate(self.added.get(key, ())):
            for dest, src in zip(states, entry, strict=True):
                idx = positions.to(x.device).repeat_interleave(draws) + offset
                dest.scatter_(2, idx[:, None, None, None].expand_as(src), src.to(x.device))
        where = positions.to(x.device).repeat_interleave(draws)[:, None] + field - 1
        return stream.Extend(layer, states, where)

    def finish(self, chunk, extension):
        if not extension.used:
            raise ValueError("Unused continuation")
        saved = []
        for state in extension.states:
            idx = extension.pos[:, None, :, None].expand(-1, state.shape[1], -1, state.shape[3])
            saved.append(state.gather(2, idx).cpu())
        self.added.setdefault((extension.which, chunk), []).append(tuple(saved))


@torch.no_grad()
def next_hidden(net, history, token_ids, field, lengths, draws, batch, check):
    value = cache.embed(net, token_ids[:, None])
    n = len(lengths)
    for i in range(net.config.num_hidden_layers - 1):
        check(force=True)
        layer = net.layer(i)
        for j, s in enumerate(cache.microbatches(n, batch)):
            check()
            piece = slice(s.start * draws, s.stop * draws)
            hidden = value[piece].cuda()
            extension = history.extend(i, j, hidden, lengths[s], draws, field)
            result = stream.block(
                net,
                layer,
                hidden,
                cache=extension,
                pos=extension.pos,
                total=extension.states[0].shape[2],
            )
            if not torch.isfinite(result).all():
                raise ValueError("Nonfinite token extension")
            history.finish(j, extension)
            value[piece].copy_(result)
            del result, extension, hidden
        del layer
    return value[:, 0]


def scores(editor, x, lengths, field, temperature):
    if not 0 < temperature <= 10:
        raise ValueError("Invalid sampling temperature")
    logits = editor.single(x, lengths + field, field)
    return F.log_softmax(logits / temperature, -1)


def device_batch(x, counts, selection, editor):
    device = editor.tokens.device
    return x[selection].to(device), counts[selection].to(device)


def parts(names, draws):
    for tag in dict.fromkeys(names):
        at = [j for j, n in enumerate(names) if n == tag]
        yield tag, [j * draws + k for j in at for k in range(draws)]


@torch.no_grad()
def policy_field(editor, factors, names, draws, x, lengths, field, temperature, check):
    """The policy can differ by prompt, but all policies share an unchanged prefix."""
    p = torch.empty((len(x), head.WORDS), dtype=torch.float32)
    batch = study.settings()["supervise"]["microbatch"]
    if len(names) * draws != len(x):
        raise ValueError("Expected one policy per prompt")
    for tag, ids in parts(names, draws):
        if factors[tag] is not None:
            editor.restore(factors[tag])
        else:
            # Each LoRA residual is identically zero if its B matrix is zero.
            for mod in (*editor.adapters.values(), editor.action):
                mod.B.zero_()
        for s in range(0, len(ids), batch):
            check()
            ix = ids[s : s + batch]
            inputs, counts = device_batch(x, lengths, ix, editor)
            p[ix] = scores(editor, inputs, counts, field, temperature).exp().cpu()
    return p


@torch.no_grad()
def generate(
    net,
    codec,
    check,
    prompts,
    names,
    factors,
    *,
    draws=1,
    seed=None,
    step=0,
    temperature=1.0,
    log=False,
):
    """Make repeated decisions without retaining the full model between token positions.

    The frozen prefix is independent of the LoRA factors. Execute it once per
    question. Then execute it once per subsequent token, sharing KV across
    proposals that have the same parent. This also captures the real states
    needed to replay each policy gradient, without a teacher-forced substitute.
    """
    if (
        not 1 <= len(prompts) <= 24
        or not 1 <= draws <= 4
        or len(names) != len(prompts)
        or not set(names) <= set(factors)
    ):
        raise ValueError("Unexpected prompt batch or policy")
    spec = study.settings()
    batch = spec["cache"]["batch"]
    inputs, lengths = context(codec, prompts)
    history = History()
    prefix = cache.prefill(net, inputs, check, batch=batch, save_kv=history.keep)
    x = prefix.repeat_interleave(draws, dim=0)
    del prefix
    counts = lengths.repeat_interleave(draws)
    words = torch.tensor(head.vocabulary(codec))
    distributions = []
    actions = []
    for field in range(head.N_FIELDS):
        check(force=True)
        if field:
            ids = words[actions[-1]]
            result = next_hidden(net, history, ids, field, lengths, draws, batch, check)
            x[torch.arange(len(x)), counts + field - 1] = result
        check(force=True)
        editor = head.build(net, codec, head.Tuning(**spec["tuning"]))
        probabilities = policy_field(
            editor, factors, names, draws, x, counts, field, temperature, check
        )
        chosen = draw(probabilities, seed=seed, step=step, field=field)
        distributions.append(probabilities)
        actions.append(chosen)
        del editor
        gc.collect()
        if log:
            print(
                "Decoded",
                len(inputs) * draws,
                "programs through",
                program.FIELDS[field],
                flush=True,
            )
    return Tape(x, counts, torch.stack(actions, 1), torch.stack(distributions, 1)).validate()
