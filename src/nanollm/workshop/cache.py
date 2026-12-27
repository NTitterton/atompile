"""Pack complete teacher-forced prompts up to the input of the final native block."""

from __future__ import annotations

import json
import math
import platform
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from atompile.fetch import atomic_json, digest
from nanollm.gears import tournament
from nanollm.posttrain import backbone, text
from nanollm.rival import game, league, program

from . import examples, head, stream, study


def budget(root, reserve, nbytes):
    if (
        not math.isfinite(reserve)
        or reserve < 1
        or shutil.disk_usage(root).free < reserve * 1e9 + nbytes
    ):
        raise ValueError("Disk reserve would be violated")


def source():
    files = Path(__file__).parent
    info = study.identity([examples, head, stream, backbone, text, game, program, league])
    info["modules"].update(
        {
            p.name: digest(p)
            for p in [
                Path(__file__),
                files / "blocks.py",
                Path(backbone.__file__).parent / "packed.py",
            ]
        }
    )
    info["tokenizer"] = digest(backbone.checkpoint("gpt-oss", weights=False) / "tokenizer.json")
    return info


def tokenize(rows, codec):
    limit = study.settings()["examples"]["length_limit"]
    sequences, targets = zip(
        *(head.prompt(codec, row["input"], row["output"]) for row in rows), strict=True
    )
    lengths = list(map(len, sequences))
    width = math.ceil(max(lengths) / 16) * 16
    if width > limit or min(lengths) < head.N_FIELDS:
        raise ValueError("Unexpected context length")
    inputs = [seq + [codec.pad] * (width - len(seq)) for seq in sequences]
    return dict(
        input_ids=torch.tensor(inputs), lengths=torch.tensor(lengths), labels=torch.tensor(targets)
    )


def microbatches(n, size):
    if not 1 <= size <= 8 or not n:
        raise ValueError("Invalid microbatch")
    return [slice(a, min(a + size, n)) for a in range(0, n, size)]


@torch.no_grad()
def embed(net, ids):
    if ids.device.type != "cpu" or ids.dtype != torch.long or ids.ndim != 2:
        raise ValueError("Expected a CPU token table")
    unique, inverse = torch.unique(ids, return_inverse=True)
    return net.embed(unique).cpu()[inverse]


@torch.no_grad()
def prefill(net, ids, check, *, batch, save_kv=None):
    """One layer at a time. Only the current microbatch and block live on CUDA."""
    check(force=True)
    x = embed(net, ids)
    if x.shape != (*ids.shape, net.config.hidden_size) or not torch.isfinite(x[:1]).all():
        raise ValueError("Unexpected input embedding")
    groups = microbatches(len(x), batch)
    for index in range(net.config.num_hidden_layers - 1):
        check(force=True)
        block = net.layer(index)
        check()
        for i, group in enumerate(groups):
            check()
            hidden = x[group].cuda()
            kv = None if save_kv is None else stream.Prefix(index)
            result = stream.block(net, block, hidden, cache=kv)
            if not torch.isfinite(result).all():
                raise ValueError(f"Nonfinite block {index}")
            if save_kv is not None:
                save_kv(index, i, kv.data)
            x[group].copy_(result)
            del hidden, result, kv
        del block
    return x


def file_for(root, seed, arm, part):
    if (seed, arm) not in examples.units() or type(part) is not int or part < 0:
        raise ValueError("Invalid cache location")
    return root / f"{seed}-{arm}" / f"part-{part:02}"


def metadata(rows, info, part):
    return dict(
        group=info,
        part=part,
        ids=[v["id"] for v in rows],
        examples=tournament.fingerprint(rows),
        source=source(),
    )


def verify_part(path, identity, inputs):
    receipt = json.loads((path / "receipt.json").read_bytes())
    file = path / "states.safetensors"
    n, width = inputs["input_ids"].shape
    if (
        receipt["origin"] != identity
        or receipt["sha256"] != digest(file)
        or receipt["tokens"] != int(inputs["lengths"].sum())
        or receipt["rows"] != n
        or receipt["width"] != width
    ):
        raise ValueError("Changed activation cache")
    with safe_open(file, framework="pt", device="cpu") as f:
        if set(f.keys()) != {"hidden", *inputs}:
            raise ValueError("Unexpected cached tensors")
        if any(
            not torch.equal(f.get_tensor(k), v) or f.get_tensor(k).dtype != v.dtype
            for k, v in inputs.items()
        ):
            raise ValueError("Changed labels or tokenization")
        x = f.get_tensor("hidden")
        if x.shape != (n, width, 2880) or x.dtype != torch.bfloat16:
            raise ValueError("Wrong frozen prefix shape")
        for part in x.split(8):
            if not torch.isfinite(part).all():
                raise ValueError("Invalid cached states")
    return receipt


def compute_part(path, identity, inputs, net, check, reserve):
    n, width = inputs["input_ids"].shape
    size = n * width * 2880 * 2
    path.parent.mkdir(parents=True, exist_ok=True)
    budget(path.parent, reserve, size + 32_000_000)
    hidden = prefill(net, inputs["input_ids"], check, batch=study.settings()["cache"]["batch"])
    check(force=True)
    budget(path.parent, reserve, size + 32_000_000)
    with TemporaryDirectory(dir=path.parent) as tmp:
        folder = Path(tmp)
        file = folder / "states.safetensors"
        save_file(dict(**inputs, hidden=hidden), file)
        receipt = dict(
            origin=identity,
            sha256=digest(file),
            rows=n,
            width=width,
            tokens=int(inputs["lengths"].sum()),
            system=platform.system(),
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
        )
        atomic_json(folder / "receipt.json", receipt)
        folder.rename(path)


def unit(root, training, codec, seed, arm, *, net=None, check=None, reserve=10, limit=None):
    """Inputs are whole, replayed trajectory groups. A shortened run is a rehearsal."""
    meta, rows = examples.examples(training, seed, arm, limit=limit)
    cfg = study.settings()["cache"]
    result = []
    for index, offset in enumerate(range(0, len(rows), cfg["pack"])):
        chunk = rows[offset : offset + cfg["pack"]]
        origin = metadata(chunk, meta, index)
        inputs = tokenize(chunk, codec)
        path = file_for(root, seed, arm, index)
        if not path.exists():
            if net is None or check is None:
                raise ValueError("Activation cache is incomplete")
            compute_part(path, origin, inputs, net, check, reserve)
        verified = verify_part(path, origin, inputs)
        result.append(verified)
        print(seed, arm, index, "checked", verified["tokens"], verified["sha256"], flush=True)
    return result
