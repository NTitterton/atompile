"""PEFT export, portable proposal checks and CPU recovery for Rebuild players."""

from __future__ import annotations

import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile import integrity, shim_results
from atompile import rebuild_game as game
from atompile import rebuild_results as scoring
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone, text

from . import drive_package as peft_io
from . import peft_check
from . import rebuild as r
from . import rebuild_archive as archive
from . import rebuild_fit as p
from . import rebuild_inputs as inputs
from . import rebuild_player as player
from . import rebuild_report as analysis
from . import shim_fit as fit
from . import shim_package as sh

NAME = "rebuild-players"
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/rebuild-players-export.json")
AUDIT = Path("reports/rebuild-players-audit.json")
CARD = Path("cards/rebuild-players.md")
weights = sh.weights


def sources():
    return {
        "README.md": CARD,
        "settings.json": r.CONFIG,
        "shims.json": r.shims.CONFIG,
        "hardware.json": r.study.SEAL,
        "measurements.json": r.TRAIN,
        "training.json": r.FIT,
        "opening.json": r.OPENING,
        "choices.json": r.CHOICES,
        "screen.json": r.SCREEN,
        "final.json": r.FINAL,
        "results.json": r.REPORT,
    }


def extras():
    yield "base", Path("models/base.safetensors")
    for mode in p.MODES:
        yield mode, Path("predict") / (mode + ".safetensors")
    for s in p.seeds():
        for name in ("scores", "trace"):
            yield f"{s}-{name}", Path("models") / str(s) / (name + ".safetensors")


def architecture(training, manifest):
    data = sh.architecture(training, manifest)
    data.update(
        protocol=r.PIN,
        prompt_module=digest(Path(game.__file__)),
        inference=digest(Path(player.__file__)),
        width=p.prefix.WIDTH,
        pad_right=199999,
        inference_batch=1,
        training_batch=training["run"]["prefix_plan"]["final_batch"],
        fallback="Try the predicted alternative once if any draft start fails. Keep the draft unless the alternative strictly improves the coarse score.",
    )
    return data


def observation_list(folder, choices):
    data = fit.read(folder / "drafts.json")
    obs = []
    for row, x in zip(data, r.sites()["opening"], strict=True):
        if (
            not isinstance(row, dict)
            or set(row) != {"installation", "feedback"}
            or row["installation"] != asdict(x)
        ):
            raise ValueError("Changed installation")
        obs.append((row["installation"], game.binary(row["feedback"], (8,)).tolist()))
    if fingerprint(obs) != choices["observations"]:
        raise ValueError("Different deployment inputs")
    return obs


def example(obs, choices):
    # Use the first eligible draft, irrespective of what happens in screening or grading.
    i = next((i for i, (_, b) in enumerate(obs) if not all(b)), 0)
    return player.recorded(obs, choices, "league", p.seeds()[0], i=i)


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.REBUILD_PLAYERS or any(
        digest(folder / dest) != digest(path) for dest, path in sources().items()
    ):
        raise ValueError("Different Rebuild package or published files")
    record = fit.read(archive.RECEIPT)
    training, choices, results = map(fit.read, (r.FIT, r.CHOICES, r.REPORT))
    obs = observation_list(folder, choices)
    r.authorize("test", digest(r.FINAL))
    if (
        record["protocol"] != r.PIN
        or record["retention"] != digest(r.FINAL)
        or any(training[k] != v for k, v in inputs.binding().items())
        or any(choices[k] != v or results[k] != v for k, v in inputs.proposed().items())
        or training["run"]["source"] != p.source()
        or choices["source"] != p.source()
        or results["retention"] != record["retention"]
        or results["choices"] != digest(r.CHOICES)
        or results["screen"] != digest(r.SCREEN)
        or fit.read(folder / "architecture.json") != architecture(training, record["sha256"])
        or fit.read(folder / "example.json") != example(obs, choices)
    ):
        raise ValueError("Changed training, observation, choice or result")
    hashes = sh.adapter_hashes(training)
    if len(set(hashes.values())) != 12:
        raise ValueError("Expected twelve distinct Rebuild adapters")
    for s, role, sub in sh.options():
        peft_io.read(folder / sub, hashes[fit.name(s, role)])
    for name, path in extras():
        if name == "base":
            expected = training["run"]["base"]
        elif name in p.MODES:
            expected = choices[name]["run"]["scores"]
        else:
            expected = training["run"]["seeds"][path.parts[1]]["files"][path.name]
        if digest(folder / "logits" / (name + ".safetensors")) != expected:
            raise ValueError("Changed policy scores or optimizer trace")
    return stamp


def build(root, dest, seal, manifest, data):
    r.authorize("test", seal)
    if fit.read(archive.RECEIPT)["sha256"] != manifest:
        raise ValueError("Different dataset manifest")
    training = fit.read(r.FIT)
    if fit.read(root / "models/fit.json") != training["run"]:
        raise ValueError("Different Rebuild fit")
    db = Snapshot(data, sha256=manifest)
    observations = inputs.observations(
        row for row in shim_results.rows(db, "games", "test") if row["stage"] == "screen"
    )
    dest.mkdir()
    for name, source in sources().items():
        shutil.copyfile(source, dest / name)
    (dest / "logits").mkdir()
    for name, path in extras():
        shutil.copyfile(root / path, dest / "logits" / (name + ".safetensors"))
    for s, role, _ in sh.options():
        where = weights(dest, s, role)
        where.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / "models" / str(s) / (role + ".safetensors"), where)
        atomic_json(where.parent / "adapter_config.json", peft_io.config())
    atomic_json(dest / "drafts.json", [dict(installation=x, feedback=b) for x, b in observations])
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", example(observations, fit.read(r.CHOICES)))
    files = {
        k: dict(sha256=digest(dest / k), bytes=(dest / k).stat().st_size)
        for k in sorted(integrity.head_files(integrity.REBUILD_PLAYERS))
    }
    record = dest / "manifest.json"
    atomic_json(record, dict(experiment=integrity.REBUILD_PLAYERS, files=files))
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={k: digest(v) for k, v in sources().items()},
        adapters=sh.adapter_hashes(training),
        package=digest(Path(__file__)),
        reader=digest(Path(player.__file__)),
        common=digest(Path(sh.__file__)),
        fit=digest(Path(p.__file__)),
        analysis=digest(Path(analysis.__file__)),
    )


def recover(folder, root, data, manifest, ck):
    """Recreate training, raw proposals and retained outcomes from published files."""
    db = Snapshot(data, sha256=manifest)
    training, choices, final, results = [
        fit.read(folder / name)
        for name in ("training.json", "choices.json", "final.json", "results.json")
    ]
    train = list(game.training(data, sha256=manifest))
    groups, _ = scoring.read(db)
    drafts = observation_list(folder, choices)
    if drafts != inputs.observations(groups["screen"]):
        raise ValueError("Different evaluation observations")
    for key, path in extras():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / "logits" / (key + ".safetensors"), root / path)
    for s, k, _ in sh.options():
        shutil.copyfile(weights(folder, s, k), root / "models" / str(s) / (k + ".safetensors"))
    atomic_json(root / "models/fit.json", training["run"])
    for mode in p.MODES:
        atomic_json(root / "predict" / (mode + ".json"), choices[mode]["run"])
    compare_lock(training, p.audit_fit(root / "models", train, ck))
    if (
        p.proposal(root / "predict", train, drafts, ck) != choices
        or inputs.seal(groups["screen"], choices) != final
    ):
        raise ValueError("Changed logits, proposals or retention")
    players, decisions = analysis.locked_choices(groups["screen"], train, choices, final)
    if list(shim_results.rows(db, "decisions", "test")) != decisions or results["ledger"] != dict(
        training=fingerprint(train), games=fingerprint(groups), decisions=fingerprint(decisions)
    ):
        raise ValueError("Decision tables disagree with the model or reports")
    for k, v in scoring.report(groups, players).items():
        compare_lock(results[k], v)
    return dict(
        dataset=manifest,
        examples=len(train),
        games=training["checks"],
        panels={k: len(v) for k, v in groups.items()},
        predictions=sum(len(q) for mode in p.MODES for q in choices[mode]["choices"].values()),
        decisions=len(decisions),
        choices=digest(r.CHOICES),
        retention=digest(r.FINAL),
        primary=results["primary"],
    )


def check(folder, sha256, data, ck, skeleton):
    import peft
    import transformers

    stamp = verify(folder, sha256)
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
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), data, info["dataset"], ck)
    return dict(
        model=stamp,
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
