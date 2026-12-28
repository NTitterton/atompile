"""Pack three GPT-OSS policies and recover their objectives from the public data."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone, text

from . import adapter, peft_check
from . import drive_fit as fit
from . import drive_metrics as metrics
from . import drive_player as player
from . import drive_selection as data
from . import two_drives as study

NAME = "drive-selector"
STAGE = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/drive-selector-export.json")
AUDIT = Path("reports/drive-selector-audit.json")
CARD = Path("cards/drive-selector.md")
DATASET = Path("reports/two-drives-dataset.json")
PATHS = {"supervised": "supervised", "direct": "direct", "league": "."}
RAW = ("training-trace.json", "fit-scores.json")
PARAMETERS = 331776


def sources():
    return {
        "README.md": CARD,
        "settings.json": data.CONFIG,
        "hardware.json": study.SEAL,
        "training.json": data.TRAIN,
        "choices.json": data.SEAL,
        "results.json": data.REPORT,
    }


def weights(root, policy):
    if policy not in PATHS:
        raise ValueError("No weights for that policy")
    return root / PATHS[policy] / "adapter_model.safetensors"


def architecture(training, manifest):
    cfg = data.settings()
    return dict(
        model=cfg["backbone"],
        revision=cfg["revision"],
        dataset=manifest,
        adapter=cfg["adapter"],
        trainable=PARAMETERS,
        paths=PATHS,
        template=text.Encoding.render(SimpleNamespace(name="gpt-oss"), "{prompt}"),
        readout=dict(
            words=list(data.WORDS),
            tokens=training["run"]["tokens"]["reading"],
            score="Last prompt position. Project the normalized hidden state on Yes minus No in float32. Choose the first maximum in action order.",
            order="Ascending SHA-256 of each compact JSON machine in the displayed field order.",
        ),
    )


def config():
    cfg = data.settings()
    spec = cfg["adapter"]
    paths = [n for n, _, _ in adapter.input_output() if n != "lm_head"]
    return dict(
        base_model_name_or_path=cfg["backbone"],
        revision=cfg["revision"],
        peft_type="LORA",
        task_type="CAUSAL_LM",
        r=spec["rank"],
        lora_alpha=spec["alpha"],
        lora_dropout=float(spec["dropout"]),
        bias="none",
        inference_mode=True,
        fan_in_fan_out=False,
        target_modules="(?:" + "|".join(map(re.escape, paths)) + ")",
    )


def shapes():
    width = data.settings()["adapter"]["rank"]
    out = {}
    for name, n, m in adapter.input_output():
        if name != "lm_head":
            stem = f"base_model.model.{name}.lora_"
            out[stem + "A.weight"] = (width, n)
            out[stem + "B.weight"] = (m, width)
    return out


def read(folder, sha):
    path = folder / "adapter_model.safetensors"
    if digest(path) != sha or metrics.read(folder / "adapter_config.json") != config():
        raise ValueError("Changed PEFT weights or targets")
    raw = fit.reader(path)
    expected = shapes()
    if raw.keys() != expected.keys() or any(
        x.dtype != torch.float32
        or x.shape != expected[k]
        or not torch.isfinite(x).all()
        or not torch.count_nonzero(x)
        for k, x in raw.items()
    ):
        raise ValueError("Invalid selector factors")
    return raw


def verify(folder, sha256=None):
    """Check the complete local folder against an external manifest pin or research index."""
    if sha256 is None:
        receipt = integrity.verify(folder, index=Path("reports/experiments.json"))
    else:
        receipt = integrity.verify(folder, sha256=sha256)
    if receipt.get("experiment") != integrity.DRIVE_SELECTOR:
        raise ValueError("Expected the drive selector PEFT export")
    if any(digest(folder / k) != digest(v) for k, v in sources().items()):
        raise ValueError("Use the checkout containing these public results")
    train = metrics.read(data.TRAIN)
    answers = metrics.read(data.SEAL)
    results = metrics.read(data.REPORT)
    dataset = metrics.read(DATASET)
    if (
        answers["selection"] != digest(study.SEAL)
        or answers["training"] != digest(data.TRAIN)
        or answers["protocol"] != data.PIN
        or answers["run"]["adapters"] != train["run"]["adapters"]
        or set(answers["run"]["adapters"]) != set(PATHS)
        or len(set(train["run"]["adapters"].values())) != len(PATHS)
        or any(
            run["parameters"] != PARAMETERS or run["protocol"] != data.PIN
            for run in (train["run"], answers["run"])
        )
        or results["protocol"] != data.PIN
        or results["selection"] != answers["selection"]
        or dataset["selection"] != answers["selection"]
        or results["choices"] != digest(data.SEAL)
        or digest(folder / RAW[0]) != train["run"]["trace"]
        or digest(folder / RAW[1]) != train["run"]["scores"]
        or metrics.read(folder / "architecture.json") != architecture(train, dataset["sha256"])
        or metrics.read(folder / "example.json") != player.recorded(0, "league")
    ):
        raise ValueError("Different deployment, study or training record")
    for name, path in PATHS.items():
        read(folder / path, train["run"]["adapters"][name])
    return receipt


def build(root, dest, selection, answers, manifest):
    info = metrics.read(DATASET)
    if info["selection"] != selection or info["sha256"] != manifest:
        raise ValueError("Changed two-drive data")
    train = metrics.read(data.TRAIN)
    compare_lock(train, metrics.fit_report(root))
    ledger = metrics.commit(root, selection)
    compare_lock(metrics.read(data.SEAL), ledger)
    example = player.recorded(0, "league", selection=selection, choices_sha=answers)
    dest.mkdir()
    for name, src in sources().items():
        shutil.copyfile(src, dest / name)
    for name in RAW:
        shutil.copyfile(root / name, dest / name)
    for k in PATHS:
        path = weights(dest, k)
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(root / (k + ".safetensors"), path)
        atomic_json(path.parent / "adapter_config.json", config())
    atomic_json(dest / "architecture.json", architecture(train, manifest))
    atomic_json(dest / "example.json", example)
    files = {
        k: dict(bytes=(dest / k).stat().st_size, sha256=digest(dest / k))
        for k in sorted(integrity.head_files(integrity.DRIVE_SELECTOR))
    }
    record = dest / "manifest.json"
    atomic_json(record, dict(experiment=integrity.DRIVE_SELECTOR, files=files))
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={k: digest(p) for k, p in sources().items()},
        adapters=ledger["run"]["adapters"],
        package=digest(Path(__file__)),
        reader=digest(Path(player.__file__)),
        analysis=digest(Path(metrics.__file__)),
    )


def recover(folder, root, archive, manifest, codec):
    """Rebuild input files and logs from the export plus three Two Drives tables."""
    training = metrics.read(folder / "training.json")
    answers = metrics.read(folder / "choices.json")
    selection = answers["selection"]
    train = data.from_archive(archive, manifest)
    menus, plan = data.deployment(selection)
    data.materialize(root, train)
    data.materialize(root, menus, deployment=plan)
    for phase, items, report in (("fit", train, training), ("predict", menus, answers)):
        spec = report["run"]
        if spec["tokens"] != fit.tokenize(items, codec).counts:
            raise ValueError("Different model inputs")
        atomic_json(root / (phase + ".json"), spec)
    atomic_json(root / "predict-scores.json", answers["scores"])
    atomic_json(root / "predict-full.json", answers["full_scores"])
    for k in RAW:
        shutil.copyfile(folder / k, root / k)
    for name in PATHS:
        shutil.copyfile(weights(folder, name), root / (name + ".safetensors"))
    compare_lock(training, metrics.fit_report(root))
    compare_lock(answers, metrics.commit(root, selection))
    scores = metrics.evaluate(selection, digest(data.SEAL), source=archive, sha256=manifest)
    compare_lock(metrics.read(folder / "results.json"), scores)
    return dict(
        dataset=manifest,
        menus=len(train),
        questions=sum(len(m.codes) for m in train),
        requests=len(menus),
        predictions=len(menus) * len(data.POLICIES),
        replay=training["checks"],
        panels={k: p["installations"] for k, p in scores["panels"].items()},
    )


@torch.no_grad()
def load_peft(base, folder, raw):
    import peft

    wrapped = peft.PeftModel.from_pretrained(
        base, str(folder.resolve()), local_files_only=True, is_trainable=False
    ).eval()
    loaded = peft.get_peft_model_state_dict(wrapped, save_embedding_layers=False)
    if raw.keys() != loaded.keys() or any(
        v.is_meta or v.dtype != raw[k].dtype or not torch.equal(v, raw[k])
        for k, v in loaded.items()
    ):
        raise ValueError("PEFT changed the stored weight values or names")
    return wrapped


@torch.no_grad()
def operators(folder, raw):
    """Compare the update in isolation at full dimensions, with a zero base operator."""
    wrapped = load_peft(peft_check.Targets(), folder, raw)
    seed = torch.Generator().manual_seed(2731493)
    checks = {}
    cfg = config()
    for name, n, m in adapter.input_output():
        x = torch.randn(6, n, generator=seed)
        y = wrapped.get_base_model().get_submodule(name)(x)
        if y.shape != (6, m) or not torch.isfinite(y).all():
            raise ValueError("Wrong output dimensions or nonfinite value")
        if name == "lm_head":
            if torch.count_nonzero(y):
                raise ValueError("Changed the vocabulary projection")
            continue
        stem = f"base_model.model.{name}.lora_"
        first = F.linear(x, raw[stem + "A.weight"])
        expected = F.linear(first, raw[stem + "B.weight"]) * (cfg["lora_alpha"] / cfg["r"])
        torch.testing.assert_close(y, expected, rtol=1e-5, atol=2e-6)
        checks[name] = dict(
            rows=len(x), inputs=n, outputs=m, max_error=float((y - expected).abs().max())
        )
    return checks


def audit(folder, sha256, archive, checkpoints, skeleton):
    """Reconstruct the choices and separately test PEFT, the module tree and tokenization."""
    import peft
    import transformers

    receipt = verify(folder, sha256)
    info = metrics.read(folder / "architecture.json")
    base = backbone.checkpoint("gpt-oss", checkpoints, weights=False)
    tokenizer = digest(base / "tokenizer.json")
    saved = metrics.read(folder / "training.json")["run"]
    if tokenizer != saved["tokenizer"]:
        raise ValueError("Wrong tokenizer")
    codec = text.Encoding("gpt-oss", checkpoints)
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), archive, info["dataset"], codec)

    options = dict(local_files_only=True, trust_remote_code=False)
    config = transformers.AutoConfig.from_pretrained(base, **options)
    tok = transformers.AutoTokenizer.from_pretrained(base, **options)
    checked = {}
    for name, sub in PATHS.items():
        parent = folder / sub
        raw = read(parent, saved["adapters"][name])
        loaded = load_peft(skeleton(config), parent, raw)
        del loaded
        checked[name] = operators(parent, raw)
    queries = []
    for prompt in metrics.read(folder / "example.json")["prompts"]:
        msg = info["template"].format(prompt=prompt)
        tokens = tok.encode(msg, add_special_tokens=False)
        if tokens != codec.prompt(prompt) or any(
            tok.encode(msg + w, add_special_tokens=False) != tokens + [v]
            for w, v in zip(info["readout"]["words"], info["readout"]["tokens"], strict=True)
        ):
            raise ValueError("Different Transformers prompt or next token")
        queries.append(dict(tokens=len(tokens), sha256=fingerprint(tokens)))
    return dict(
        audit="Reconstruct objectives and panel scores. Load all PEFT factors into the GPT-OSS module tree. Check delta operators only. No base weights or new inference.",
        model=receipt,
        recovery=recovery,
        peft=peft.__version__,
        transformers=transformers.__version__,
        config=digest(base / "config.json"),
        tokenizer=tokenizer,
        prompts=queries,
        operators=checked,
        shapes={k: list(v) for k, v in shapes().items()},
        package=digest(Path(__file__)),
        targets=digest(Path(peft_check.__file__)),
    )
