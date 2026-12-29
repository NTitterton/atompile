"""Exchange rank-16 designer and tester weights without their training cache.

These helpers operate only on the common frozen backbone, adapter layout and
restricted vocabulary. The study specifies its questions, policy names, score
interpretation and required evidence.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone, text

from . import cache, peft_check
from . import drive_package as peft_io
from . import rebuild_fit as players
from . import shim_fit as fit
from . import shim_package as sh

weights = sh.weights


@torch.no_grad()
def scores(net, codec, tokens, name, policy, seed, weights, check):
    """Use the same order of operations and unit batch as the evaluation."""
    if len(tokens.ids) != 1:
        raise ValueError("Expected one request")
    hidden = cache.prefill(net, tokens.ids, check, batch=1)
    players.prefix.validate(hidden, 1)
    inputs = hidden.cuda(), tokens.lengths.cuda()
    torch.manual_seed(players.seeds()[0])
    model = fit.Player(net, codec)

    def read(role):
        check(force=True)
        if role != "base":
            model.use(weights(seed, role))
        y = model(*inputs)[0]
        section = (
            slice(None)
            if role == "base"
            else slice(6, None)
            if role == "tester"
            else slice(None, 6)
        )
        return y[section].tolist()

    logits = {}
    if policy == "league":
        logits["base"] = read("base")
        logits[fit.name(seed, "tester")] = read("tester")
    logits[name] = read(policy)
    return logits


def extras(modes):
    yield "base", Path("models/base.safetensors")
    for mode in modes:
        yield mode, Path("predict") / (mode + ".safetensors")
    for s in players.seeds():
        for name in ("scores", "trace"):
            yield f"{s}-{name}", Path("models") / str(s) / (name + ".safetensors")


def check_scores(folder, training, choices, modes):
    hashes = sh.adapter_hashes(training)
    if len(set(hashes.values())) != 12:
        raise ValueError("Expected twelve distinct player adapters")
    for s, role, sub in sh.options():
        peft_io.read(folder / sub, hashes[fit.name(s, role)])
    for name, path in extras(modes):
        if name == "base":
            expected = training["run"]["base"]
        elif name in modes:
            expected = choices[name]["run"]["scores"]
        else:
            expected = training["run"]["seeds"][path.parts[1]]["files"][path.name]
        if digest(folder / "logits" / (name + ".safetensors")) != expected:
            raise ValueError("Changed policy scores or optimizer trace")


def store(root, dest, sources, modes):
    dest.mkdir()
    for name, source in sources.items():
        shutil.copyfile(source, dest / name)
    (dest / "logits").mkdir()
    for name, path in extras(modes):
        shutil.copyfile(root / path, dest / "logits" / (name + ".safetensors"))
    for s, role, _ in sh.options():
        where = weights(dest, s, role)
        where.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / "models" / str(s) / (role + ".safetensors"), where)
        atomic_json(where.parent / "adapter_config.json", peft_io.config())


def finish(dest, study):
    files = {
        k: dict(sha256=digest(dest / k), bytes=(dest / k).stat().st_size)
        for k in sorted(integrity.head_files(study))
    }
    record = dest / "manifest.json"
    atomic_json(record, dict(experiment=study, files=files))
    return record


def unpack(folder, root, training, choices, modes):
    for key, path in extras(modes):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / "logits" / (key + ".safetensors"), root / path)
    for s, k, _ in sh.options():
        shutil.copyfile(weights(folder, s, k), root / "models" / str(s) / (k + ".safetensors"))
    atomic_json(root / "models/fit.json", training["run"])
    for mode in modes:
        atomic_json(root / "predict" / (mode + ".json"), choices[mode]["run"])


def operators(folder, ck, skeleton):
    import peft
    import transformers

    info = fit.read(folder / "architecture.json")
    cfg = dict(local_files_only=True, trust_remote_code=False)
    base = backbone.checkpoint("gpt-oss", ck, weights=False)
    config = transformers.AutoConfig.from_pretrained(base, **cfg)
    tokenizer = transformers.AutoTokenizer.from_pretrained(base, **cfg)
    example = fit.read(folder / "example.json")
    msg = info["template"].format(prompt=example["prompt"])
    tokens = tokenizer.encode(msg, add_special_tokens=False)
    codec = text.Encoding("gpt-oss", ck)
    if (
        info["pad_right"] != codec.pad
        or tokens != codec.prompt(example["prompt"])
        or any(
            tokenizer.encode(msg + w, add_special_tokens=False) != tokens + [v]
            for w, v in zip(info["words"], info["tokens"], strict=True)
        )
    ):
        raise ValueError("Inconsistent native prompt")
    records = sh.adapter_hashes(fit.read(folder / "training.json"))
    checks = {}
    for s, k, sub in sh.options():
        name = fit.name(s, k)
        path = folder / sub
        raw = peft_io.read(path, records[name])
        model = peft_io.load_peft(skeleton(config), path, raw)
        del model
        checks[name] = peft_io.operators(path, raw)
    return dict(
        peft=peft.__version__,
        transformers=transformers.__version__,
        tokenizer=digest(base / "tokenizer.json"),
        prompt=fingerprint(tokens),
        operators=checks,
        shared=digest(Path(__file__)),
        targets=digest(Path(peft_check.__file__)),
        loader=digest(Path(peft_io.__file__)),
    )
