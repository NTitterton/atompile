"""Distribute every Shims policy as PEFT factors, with verifiable decision traces."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from atompile import integrity
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone, text

from . import drive_package as peft_io
from . import peft_check, shims
from . import shim_archive as archive
from . import shim_audit as audit
from . import shim_fit as fit
from . import shim_match as match
from . import shim_player as player
from . import shim_prefix as prefix

NAME = "shim-players"
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/shim-players-export.json")
AUDIT = Path("reports/shim-players-audit.json")
CARD = Path("cards/shim-players.md")


def sources():
    return {
        "README.md": CARD,
        "settings.json": shims.CONFIG,
        "hardware.json": shims.study.SEAL,
        "measurements.json": shims.TRAIN,
        "training.json": prefix.POLICY,
        "choices.json": shims.SEAL,
        "results.json": shims.REPORT,
    }


def options():
    """The first initialization always provides the root weights, regardless of accuracy."""
    for i, seed in enumerate(shims.settings()["fit"]["seeds"]):
        for role in fit.POLICIES:
            path = ("." if role == "league" else role) if not i else f"{seed}/{role}"
            yield seed, role, path


def weights(root, seed, role):
    for s, k, path in options():
        if s == seed and role == k:
            return root / path / "adapter_model.safetensors"
    raise ValueError("Unknown Shims weights")


def extras():
    yield "base", Path("models/base.safetensors")
    for key in ("scores", "alternate"):
        yield key, Path("predict") / (key + ".safetensors")
    for s in shims.settings()["fit"]["seeds"]:
        for name in ("scores", "trace"):
            yield f"{s}-{name}", Path("models") / str(s) / (name + ".safetensors")


def layout():
    return {fit.name(s, role): p for s, role, p in options()}


def architecture(training, manifest):
    cfg = shims.settings()
    return dict(
        dataset=manifest,
        protocol=shims.PIN,
        base=cfg["backbone"],
        revision=cfg["revision"],
        adapter=cfg["adapter"],
        parameters=fit.PARAMETERS,
        paths=layout(),
        template=text.Encoding.render(SimpleNamespace(name="gpt-oss"), "{prompt}"),
        words=list(prefix.WORDS),
        tokens=training["run"]["prefix"]["plan"]["tokens"]["vocabulary"],
        designer="First six logits, A through F, at the final prompt position.",
        tester="Last eight logits, 0 through 7, minus the unmodified base's eight logits in float32.",
        rule="Take the first maximum within each role. Load one adapter at a time. Never merge the two roles.",
        prompt_module=digest(Path(prefix.__file__)),
    )


def adapter_hashes(training):
    return {
        fit.name(s, k): training["run"]["seeds"][str(s)]["files"][k + ".safetensors"]
        for s, k, _ in options()
    }


def verify(folder, sha256=None):
    receipt = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if receipt.get("experiment") != integrity.SHIM_PLAYERS:
        raise ValueError("Expected the Shims training bundle")
    if any(digest(folder / k) != digest(source) for k, source in sources().items()):
        raise ValueError("Use the same published sources")
    inputs = fit.read(archive.RECEIPT)
    training = fit.read(prefix.POLICY)
    choices = fit.read(shims.SEAL)
    results = fit.read(shims.REPORT)
    manifest = inputs["sha256"]
    if (
        training["training"] != digest(shims.TRAIN)
        or choices["run"]["fit"] != digest(prefix.POLICY)
        or choices["training"] != training["training"]
        or choices["protocol"] != shims.PIN
        or results["choices"] != digest(shims.SEAL)
        or results["choices"] != inputs["choices"]
        or fit.read(folder / "architecture.json") != architecture(training, manifest)
        or training["run"]["source"] != fit.source()
        or training["audit"] != digest(Path(audit.__file__))
        or fit.read(folder / "example.json")
        != player.recorded(0, shims.settings()["fit"]["seeds"][0], "league")
    ):
        raise ValueError("Unmatched roles, archive or training run")
    records = adapter_hashes(training)
    if len(set(records.values())) != 12:
        raise ValueError("Expected twelve distinct adapters")
    for seed, policy, sub in options():
        peft_io.read(folder / sub, records[fit.name(seed, policy)])
    for key, src in extras():
        if key == "base":
            expected = training["run"][key]
        elif src.parts[0] == "predict":
            expected = choices["run"][key]
        else:
            expected = training["run"]["seeds"][src.parts[1]]["files"][src.name]
        if digest(folder / "logits" / (key + ".safetensors")) != expected:
            raise ValueError("Changed raw scores or optimization trace")
    return receipt


def build(root, dest, choices, manifest):
    shims.locked(choices)
    if fit.read(archive.RECEIPT)["sha256"] != manifest:
        raise ValueError("Different Shims manifest")
    training = fit.read(prefix.POLICY)
    if fit.read(root / "models/fit.json") != training["run"]:
        raise ValueError("Different local training")
    dest.mkdir()
    for name, src in sources().items():
        shutil.copyfile(src, dest / name)
    (dest / "logits").mkdir()
    for key, src in extras():
        shutil.copyfile(root / src, dest / "logits" / (key + ".safetensors"))
    for seed, role, _ in options():
        where = weights(dest, seed, role)
        where.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / "models" / str(seed) / (role + ".safetensors"), where)
        atomic_json(where.parent / "adapter_config.json", peft_io.config())
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    example = player.recorded(0, shims.settings()["fit"]["seeds"][0], "league", choices=choices)
    atomic_json(dest / "example.json", example)
    files = {
        k: dict(sha256=digest(dest / k), bytes=(dest / k).stat().st_size)
        for k in sorted(integrity.head_files(integrity.SHIM_PLAYERS))
    }
    record = dest / "manifest.json"
    atomic_json(record, dict(experiment=integrity.SHIM_PLAYERS, files=files))
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={k: digest(f) for k, f in sources().items()},
        adapters=adapter_hashes(training),
        package=digest(Path(__file__)),
        reader=digest(Path(player.__file__)),
        audit=digest(Path(audit.__file__)),
        analysis=digest(Path(match.__file__)),
    )


def recover(folder, root, data, manifest, ck):
    """Rebuild training and deployment accounting from both public games splits."""
    db = Snapshot(data, sha256=manifest)
    training = fit.read(folder / "training.json")
    choices = fit.read(folder / "choices.json")
    results = fit.read(folder / "results.json")
    train = archive.recover_labels(db, "train")["train"]
    tests = archive.recover_labels(db, "test")
    for key, dst in extras():
        (root / dst).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(folder / "logits" / (key + ".safetensors"), root / dst)
    for s, k, _ in options():
        shutil.copyfile(weights(folder, s, k), root / "models" / str(s) / (k + ".safetensors"))
    atomic_json(root / "models/fit.json", training["run"])
    atomic_json(root / "predict/predict.json", choices["run"])
    compare_lock(training, audit.report(root / "models", train, ck))
    compare_lock(choices, audit.commit(root / "predict", train, ck))
    restored = {k: (results["panels"][k]["stamp"], values) for k, values in tests.items()}
    compare_lock(results, match.report(root, digest(shims.SEAL), data=restored))
    return dict(
        dataset=manifest,
        examples=len(train),
        games=training["checks"],
        panels={k: len(v) for k, v in tests.items()},
        predictions=len(tests["test"]) * len(choices["scores"]["choices"]),
        choices=digest(shims.SEAL),
        primary=results["primary"],
    )


def check(folder, sha256, data, ck, skeleton):
    import peft
    import transformers

    receipt = verify(folder, sha256)
    info = fit.read(folder / "architecture.json")
    cfg = dict(local_files_only=True, trust_remote_code=False)
    base = backbone.checkpoint("gpt-oss", ck, weights=False)
    config = transformers.AutoConfig.from_pretrained(base, **cfg)
    tokenizer = transformers.AutoTokenizer.from_pretrained(base, **cfg)
    example = fit.read(folder / "example.json")
    msg = info["template"].format(prompt=example["prompt"])
    tokens = tokenizer.encode(msg, add_special_tokens=False)
    if tokens != text.Encoding("gpt-oss", ck).prompt(example["prompt"]) or any(
        tokenizer.encode(msg + w, add_special_tokens=False) != tokens + [v]
        for w, v in zip(info["words"], info["tokens"], strict=True)
    ):
        raise ValueError("Inconsistent native prompt")
    records = adapter_hashes(fit.read(folder / "training.json"))
    checks = {}
    for s, k, sub in options():
        name = fit.name(s, k)
        path = folder / sub
        raw = peft_io.read(path, records[name])
        model = peft_io.load_peft(skeleton(config), path, raw)
        del model
        checks[name] = peft_io.operators(path, raw)
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), data, info["dataset"], ck)
    return dict(
        model=receipt,
        peft=peft.__version__,
        transformers=transformers.__version__,
        tokenizer=digest(base / "tokenizer.json"),
        prompt=fingerprint(tokens),
        recovery=recovery,
        operators=checks,
        package=digest(Path(__file__)),
        targets=digest(Path(peft_check.__file__)),
        loader=digest(Path(peft_io.__file__)),
    )
