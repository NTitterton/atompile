"""Run sixteen independent continuations of one shared question at every layer."""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import torch

from atompile import separate_cuts as policy
from atompile.fetch import digest
from nanollm.posttrain import backbone

from . import blocks, cache, head
from . import brake_fit as run
from . import shuffled_cuts as original

p, d = policy.p, policy.d
prefix, common = original.prefix, original.common
enc = original.enc
take = head.take


@lru_cache(maxsize=16)
def schedule(device, dtype, window, final):
    """Treat each 11-token continuation as the only one after this prefix."""
    if not dtype.is_floating_point or (
        window is not None and (type(window) is not int or window < 1)
    ):
        raise ValueError("Need a floating mask and a positive sliding window")
    plan = policy.layout()
    pos, group, last = (
        torch.tensor(plan[k], device=device, dtype=torch.long)
        for k in ("positions", "branches", "targets")
    )
    physical = torch.arange(p.WIDTH, device=device)
    query = last if final else physical
    gap = pos[query, None] - pos[None, :]
    active = (group[query, None] >= 0) & (
        (group[None, :] == 0) | (group[query, None] == group[None, :])
    )
    allowed = active & (gap >= 0)
    if window is not None:
        allowed = allowed & (gap < window)
    # Every pad can only read itself. In particular no valid token can read any padding.
    allowed = allowed | (query[:, None] == physical[None, :])
    mask = torch.zeros_like(gap, dtype=dtype).masked_fill_(~allowed, torch.finfo(dtype).min)
    return pos[None], mask[None, None], last[None]


def block(net, layer, x):
    if x.ndim != 3 or x.shape[1:] != (p.WIDTH, net.config.hidden_size):
        raise ValueError("Expect a packed drawing")
    positions, bias, _ = schedule(x.device, x.dtype, layer.self_attn.sliding_window, False)
    return layer(
        x,
        attention_mask=bias,
        position_embeddings=net.rotary(x, positions),
        position_ids=positions,
        cache=None,
        use_cache=False,
    )


@torch.no_grad()
def prefill(net, ids, check, *, batch):
    """Keep only one frozen decoder layer on the GPU, just as in cache.prefill."""
    if batch != p.MICRO or ids.ndim != 2 or ids.shape[1] != p.WIDTH or len(ids) % batch:
        raise ValueError("Wrong prefix shape")
    check(force=True)
    x = cache.embed(net, ids)
    if x.shape != (*ids.shape, net.config.hidden_size) or not torch.isfinite(x[:1]).all():
        raise ValueError("Different input embeddings")
    groups = cache.microbatches(len(x), batch)
    for index in range(net.config.num_hidden_layers - 1):
        check(force=True)
        layer = net.layer(index)
        for group in groups:
            check()
            hidden = x[group].cuda()
            result = block(net, layer, hidden)
            if not torch.isfinite(result).all():
                raise ValueError(f"Nonfinite hidden state in block {index}")
            x[group].copy_(result)
            del hidden, result
        del layer
    return x


@torch.no_grad()
def extract(net, tokens, plan, check):
    t = time.monotonic()
    if net.config.num_hidden_layers != 36 or net.config.hidden_size != prefix.DEPTH:
        raise ValueError("Unexpected GPT-OSS architecture")
    hidden = prefill(net, tokens.ids, check, batch=plan["microbatch"])
    prefix.validate(hidden, len(tokens.ids))
    note = dict(
        plan=plan,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sha256=common.raw_digest(hidden),
        seconds=time.monotonic() - t,
        resources=blocks.stats(),
    )
    print("prefix", plan["mode"], note["sha256"], note["seconds"], flush=True)
    return hidden, note


def suffix(layer, rotary, x, pos):
    """Read only the last query of each branch with its own logical positions."""
    from transformers.models.gpt_oss.modeling_gpt_oss import (
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    b, length, _ = x.shape
    if (
        pos.ndim != 2
        or pos.shape[0] != b
        or pos.dtype != torch.long
        or length != p.WIDTH
        or pos.shape[1] != p.COLS
        or pos.device != x.device
    ):
        raise ValueError("Invalid target positions")
    a = layer.self_attn
    if a.sliding_window is not None or a.training:
        raise ValueError("Expected the final full-attention layer in evaluation mode")
    logical, mask, targets = schedule(x.device, x.dtype, None, True)
    if not torch.equal(pos, targets.expand(b, -1)):
        raise ValueError("Expected the final token of every marker")
    source = layer.input_layernorm(x)
    q = a.q_proj(take(source, pos)).view(b, pos.shape[1], -1, a.head_dim).transpose(1, 2)
    k = a.k_proj(source).view(b, length, -1, a.head_dim).transpose(1, 2)
    v = a.v_proj(source).view(b, length, -1, a.head_dim).transpose(1, 2)
    cos, sin = rotary(x, logical)
    q, _ = apply_rotary_pos_emb(q, q, cos[0][pos], sin[0][pos])
    k, _ = apply_rotary_pos_emb(k, k, cos, sin)
    mixed, _ = eager_attention_forward(a, q, k, v, mask, scaling=a.scaling)
    z = take(x, pos) + a.o_proj(mixed.reshape(b, pos.shape[1], -1).contiguous())
    return z + layer.mlp(layer.post_attention_layernorm(z))[0]


class Player(run.Player):
    def forward(self, hidden, positions):
        z = suffix(self.layer, self.rotary, hidden, positions)
        return self.score(z)[:, :, 6:8].reshape(len(hidden), 2 * p.COLS).contiguous()


def source():
    return {
        **run.source(),
        **{mod.__name__: digest(Path(mod.__file__)) for mod in (policy, original, policy.original)},
        __name__: digest(Path(__file__)),
        "inspector": digest(Path("scripts/workshop/separate_cuts.py")),
    }


def isolate(codec, encoding, rows, maps, ids, digits):
    """Check that each marker alone is a valid continuation at logical position 200."""
    if ids.shape != (len(rows), p.WIDTH) or len(digits) != 2:
        raise ValueError("Wrong marker group")
    for row, pair, seq in zip(rows, maps, ids.tolist(), strict=True):
        title, markers = policy.render(row, encoding, pair)
        prefix_text = codec.render(title)
        if codec.encode(prefix_text) != seq[: p.BASE] or len(markers) != p.COLS:
            raise ValueError("Changed question prefix")
        for i, fragment in enumerate(markers):
            a = p.BASE + i * p.STRIDE
            branch = seq[: p.BASE] + seq[a : a + p.STRIDE]
            text = prefix_text + fragment
            if codec.encode(text) != branch or any(
                codec.encode(text + str(k)) != branch + [t] for k, t in enumerate(digits)
            ):
                raise ValueError("Changed marker as first continuation")


def chunks(codec, tokenizer, rows, split, view, *, reverse=False, exhaustive=False):
    pairs = policy.orders(split, view)
    previous = "shuffled" if view == "reversed" else view
    encoding = p.settings()["encoding"]
    for j, packed, source in original.chunks(
        codec, tokenizer, rows, split, previous, reverse=reverse
    ):
        span = p.sections(split)[j]
        maps = pairs[span]
        records = rows[span]
        digits = packed.description["vocabulary"][6:8]
        if view == "reversed":
            # Independently re-encode this presentation and check the exact 11-token blocks.
            rows_encoded = [
                original.encode(codec, q, encoding, pair, digits, exhaustive)
                for q, pair in zip(records, maps, strict=True)
            ]
            texts, codes = zip(*rows_encoded, strict=True)
            ids = torch.tensor(codes, dtype=torch.long)
            if not torch.equal(ids, reverse_markers(packed.ids)) or len(set(texts)) != len(records):
                raise ValueError("Different intact marker reversal")
            desc = {
                **packed.description,
                "prompts": d.stamp(texts),
                "inputs": enc.mark(ids.numpy()),
            }
            packed = prefix.Inputs(ids, packed.lengths, desc)
            source = {
                **source,
                "tokens": desc,
                "view": view,
                "maps": d.stamp(maps),
                "index": 2 * policy.VIEWS.index(view) + j,
            }
        if exhaustive:
            isolate(codec, encoding, records, maps, packed.ids, digits)
        yield j, packed, source


def reverse_markers(ids):
    """Move the intact continuations together. Leave the prefix and pads in place."""
    if ids.ndim != 2 or ids.shape[1] != p.WIDTH:
        raise ValueError("Expected one packed sequence per row")
    out = ids.clone()
    groups = ids[:, p.BASE : p.USED].reshape(len(ids), p.COLS, p.STRIDE)
    out[:, p.BASE : p.USED] = groups.flip(1).reshape(len(ids), -1)
    return out


def training():
    links = policy.original.settings()["sources"]
    _, drafts, bank = policy.task.locked(links[str(p.TASKS)])
    return drafts["train"], bank


def encode_all(ck, reverse=False, exhaustive=False):
    cfg = policy.settings()["sources"]
    rows = policy.original.fresh(cfg[str(policy.PLAN)])
    practice, bank = training()
    old = d.read(policy.original.TOKENS, cfg[str(policy.original.TOKENS)])
    codec, tokenizer = common.encoder(ck)
    if codec.revision != p.REVISION or tokenizer != old["tokenizer"]:
        raise ValueError("Unexpected codec or model revision")
    selections = [("train", "shuffled", practice)] + [("test", v, rows) for v in policy.VIEWS]
    groups = {"train": {}, "test": {}}
    for split, view, choices in reversed(selections) if reverse else selections:
        for _, z, a in chunks(
            codec, tokenizer, choices, split, view, reverse=reverse, exhaustive=exhaustive
        ):
            i = str(a["index"])
            if (
                i in groups[split]
                or view != "reversed"
                and a != old["groups"][split][i]
                or not torch.equal(
                    z.lengths, torch.tensor(policy.layout()["targets"])[None].expand(len(z.ids), -1)
                )
            ):
                raise ValueError("Different existing group or misplaced query")
            groups[split][i] = a
    inputs = [a["tokens"] for panel in groups.values() for a in panel.values()]
    total = sum(a["rows"] for a in inputs)
    if (
        total != 3840
        or len({a["inputs"] for a in inputs}) != len(inputs)
        or len(inputs) != 13
        or d.stamp(policy.task.pack(policy.table(bank))) != old["payoffs"]
    ):
        raise ValueError("Expected exactly 13 groups and the original payoffs")
    return dict(
        version="separate-tokens-1",
        protocol=policy.PIN,
        layout=policy.layout(),
        plan=cfg[str(policy.PLAN)],
        source=source(),
        original=cfg[str(policy.original.TOKENS)],
        groups=groups,
        tokenizer=tokenizer,
        training=old["training"],
        payoffs=old["payoffs"],
        rows=total,
        tokens=p.USED * total,
        markers=p.COLS * total,
    )


def individual(seq, pad):
    """One complete copy of the question for each marker, followed by ordinary padding."""
    if seq.shape != (p.WIDTH,) or seq.dtype != torch.long:
        raise ValueError("Wrong packed input")
    rows = torch.full((p.COLS, p.WIDTH), pad, dtype=torch.long)
    rows[:, : p.BASE] = seq[: p.BASE]
    rows[:, p.BASE : p.BASE + p.STRIDE] = seq[p.BASE : p.USED].view(p.COLS, p.STRIDE)
    return rows


@torch.no_grad()
def probe(ck, pin, guard):
    """Eight practice drawings, their whole-marker reversals, and one explicit 16-way expansion."""
    token = policy.token_report(pin)
    if token["source"] != source():
        raise ValueError("Different encoder")
    codec, tokenizer = common.encoder(ck)
    rows, _ = training()
    i, z, a = next(chunks(codec, tokenizer, rows, "train", "shuffled"))
    if i or a != token["groups"]["train"]["0"]:
        raise ValueError("Expected the original first training section")
    isolate(
        codec,
        p.settings()["encoding"],
        rows[:8],
        policy.orders("train", "shuffled")[:8],
        z.ids[:8],
        z.description["vocabulary"][6:8],
    )
    joint = torch.cat((z.ids[:8], reverse_markers(z.ids[:8])))
    alone = individual(joint[0], codec.pad)
    with blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        if (net.config.num_hidden_layers, net.config.hidden_size) != (36, prefix.DEPTH):
            raise ValueError("Wrong model")
        mixed = prefill(net, joint, check, batch=p.MICRO)
        standard = cache.prefill(net, alone, check, batch=p.MICRO)
        for x in (mixed, standard):
            prefix.validate(x, 16)
        check(force=True)
        torch.manual_seed(p.SEEDS[0])
        player = Player(net, codec)
        state = player(mixed.cuda(), z.lengths[:16].cuda()).reshape(16, 16, 2)
        positions = torch.full((16, 1), p.BASE + p.STRIDE - 1, dtype=torch.long, device="cuda")
        solo = head.suffix(player.layer, player.rotary, standard.cuda(), positions)
        direct = player.score(solo)[:, 0, 6:8]
        check(force=True)
        raw = dict(packed=state.cpu().tolist(), alone=direct.cpu().tolist())
    doc = dict(
        version="separate-probe-1",
        protocol=policy.PIN,
        revision=p.REVISION,
        tokens=pin,
        source=source(),
        training_indices=list(range(8)),
        drawing_group=a["tokens"]["inputs"],
        prefixes=dict(packed=common.raw_digest(mixed), alone=common.raw_digest(standard)),
        raw=raw,
        comparison=policy.compare(raw),
    )
    policy.validate_probe(doc, token, pin)
    return doc
