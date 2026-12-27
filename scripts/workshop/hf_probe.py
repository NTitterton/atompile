"""Load repair PEFT files into the native GPT-OSS module tree without loading base weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import peft
import torch
import transformers
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone, text
from nanollm.rival import league
from nanollm.workshop import adapter, credit_publication, publication, reset_publication
from nanollm.workshop import transformers_policy as hf


def skeleton(config):
    # Only the five target weights need a physical device for PEFT's loader.
    # Each matrix shares one scalar. The rest of the model has no storage.
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    with torch.device("meta"):
        model = transformers.GptOssForCausalLM(config)
    for name, n, m in adapter.input_output():
        layer = model.get_submodule(name)
        if layer.weight.shape != (m, n):
            raise ValueError("Base model target has a different shape")
        layer.weight = torch.nn.Parameter(torch.zeros(()).expand(m, n), requires_grad=False)
    return model


def compare(model, folder):
    source = load_file(folder / "adapter_model.safetensors")
    loaded = peft.get_peft_model_state_dict(model, save_embedding_layers=False)
    if set(source) != set(loaded) or len(loaded) != 10:
        raise ValueError("Wrong set of adapter factors")
    for name, tensor in loaded.items():
        if (
            tensor.is_meta
            or tensor.dtype != source[name].dtype
            or not torch.equal(tensor, source[name])
        ):
            raise ValueError(f"PEFT changed {name}")
    return {name: list(v.shape) for name, v in sorted(loaded.items())}


def probe(root, sha, checkpoints, *, package=publication):
    base = backbone.checkpoint("gpt-oss", checkpoints, weights=False)
    config = transformers.AutoConfig.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    tok = transformers.AutoTokenizer.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    codec = text.Encoding("gpt-oss", checkpoints)
    receipt, info, _ = package.check_bundle(root, sha)
    example = publication.load(root / "example.json")
    tokenized = {}
    for name, row in example.items():
        group = []
        for reply in row["replies"]:
            prompt = reply["prompt"]
            ids = hf.prefix(tok, info["grammar"], prompt)
            if ids != codec.prompt(prompt) or len(ids) != reply["prediction"]["tokens"]:
                raise ValueError("Transformers rendered the simulator prompt differently")
            group.append(dict(tokens=len(ids), sha256=fingerprint(ids)))
        tokenized[name] = group
    checks = {}
    for name, sub in info["paths"].items():
        model = skeleton(config)
        agent = hf.RepairPolicy(model, tok, root, sha256=sha, policy=name)
        checks[name] = compare(agent.model, root / sub)
        del agent, model
    return dict(
        audit="Transformers module layout and tokenizer only. No base weights or inference.",
        model=receipt,
        config=digest(base / "config.json"),
        tokenizer=digest(base / "tokenizer.json"),
        peft=peft.__version__,
        transformers=transformers.__version__,
        prompts=tokenized,
        factors=checks,
        reader=digest(Path(hf.__file__)),
        script=digest(Path(__file__)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    bundle = p.add_mutually_exclusive_group()
    bundle.add_argument("--credit", action="store_true")
    bundle.add_argument("--reset", action="store_true")
    p.add_argument("--folder", type=Path)
    p.add_argument("--model-sha256", required=True)
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--report", type=Path)
    p.add_argument("--verify", action="store_true")
    opt = p.parse_args()
    package = credit_publication if opt.credit else publication
    if opt.reset:
        package = reset_publication
    opt.report = opt.report or Path("reports") / (package.NAME + "-transformers.json")
    result = probe(opt.folder or package.STAGE, opt.model_sha256, opt.checkpoints, package=package)
    league.ensure(opt.report, result, verify=opt.verify)
    print(digest(opt.report), result["prompts"])


if __name__ == "__main__":
    main()
