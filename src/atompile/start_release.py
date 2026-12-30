"""Index the public GPT-OSS start policies using only the saved receipts and files."""

from __future__ import annotations

from pathlib import Path

from . import integrity
from . import pattern_releases as checks
from .fetch import digest

read = checks.read
SCRIPTS = checks.SCRIPTS
MODULES = checks.MODULES
CORE = ("atompile.launch_repair", "nanollm.workshop.launch_prefix", "nanollm.workshop.launch_fit")
PLAY = (*CORE, "atompile.launch_choices", "nanollm.workshop.launch_players")
NAME = "start-players"


def files(reports):
    return {
        "README.md": Path("cards/start-players.md"),
        "settings.json": Path("configs/launch-repair.json"),
        "hardware.json": reports / "two-drives-selection.json",
        "shims.json": Path("configs/shims.json"),
        "inputs.json": reports / "launch-repair-plan.json",
        "measurements.json": reports / "launch-training.json",
        "training.json": reports / "launch-fit.json",
        "tokens.json": reports / "launch-tokens.json",
        "choices.json": reports / "launch-picks.json",
        "evaluation.json": reports / "launch-transfer.json",
        "results.json": reports / "launch-repair.json",
    }


def implementation():
    return dict(
        package=digest(MODULES / "start_package.py"),
        reader=digest(MODULES / "start_player.py"),
        actions=digest(Path("src/atompile/start_actions.py")),
        reuse=digest(MODULES / "pattern_package.py"),
        shared=digest(MODULES / "role_io.py"),
        fit=digest(MODULES / "launch_fit.py"),
    )


def layout(folder, report, source, proof, code):
    train = read(folder / "training.json")
    note = read(folder / "choices.json")
    info = read(folder / "architecture.json")
    published = read(folder / "tokens.json")["groups"]
    cfg = read(folder / "shims.json")
    rows = read(folder / "questions.json")
    measurements = read(folder / "measurements.json")
    plans = read(folder / "inputs.json")
    packs = train["run"]
    checks.source_check(packs["source"], CORE)
    checks.source_check(note["source"], PLAY)
    if (
        train["rows"] != 512
        or note["questions"] != 144
        or note["picks"]["logits"] != 96768
        or len(note["picks"]["moves"]) != 12
        or len(note["picks"]["conditions"]) != 3
        or note["rules"] != source["settings.json"]
        or note["inputs"] != source["measurements.json"]
        or note["fit"] != source["training.json"]
        or note["tokens"] != source["tokens.json"]
        or note["plan"] != source["inputs.json"]
        or info["dataset"] != report["sha256"]
        or info["parameters"] != 331776
        or info["protocol"] != source["settings.json"]
        or info["controls"] != code["actions"]
        or info["inference"] != code["reader"]
        or info["prompt_module"] != digest(Path("src/atompile/launch_repair.py"))
        or any(
            info[k] != cfg[v]
            for k, v in (("base", "backbone"), ("revision", "revision"), ("adapter", "adapter"))
        )
        or len(info["markers"]) != 17
        or info["markers"][-1] != " T="
        or info["width"] != 384
        or info["prefix_batch"] != 4
        or info["final_batch"] != 16
        or packs["prefix_plan"] != published["train"]
        or info["query_offsets"] != published["train"]["tokens"]["offsets"]
        or info["tokens"] != published["test"]["tokens"]["vocabulary"]
        or [v["draft"] for v in rows] != plans["test"] + plans["example"]
        or any(
            checks.stamp([u["prompt"] for u in rows[span]]) != measurements["prompts"][k]
            for k, span in (("test", slice(0, 128)), ("example", slice(128, None)))
        )
    ):
        raise ValueError("Wrong questions or adapter settings")
    saved = note["runs"]
    if (
        len(saved) != 2
        or saved[0]["scores"] != digest(folder / "logits/scores.safetensors")
        or saved[0]["prefix"]["sha256"] != saved[1]["prefix"]["sha256"]
        or any(v["prefix"]["plan"] != published["test"] for v in saved)
        or any(v["source"] != note["source"] for v in saved)
    ):
        raise ValueError("Different test readouts or activation passes")
    found = checks.weights(folder, train, proof, info["paths"])
    replay = dict(
        choices=source["choices.json"],
        prefix=saved[0]["prefix"]["sha256"],
        inputs=published["test"]["tokens"]["inputs"],
        questions=144,
        predictions=1872,
        logits=96768,
        example=checks.stamp(read(folder / "example.json")),
    )
    recovery = dict(
        dataset=report["sha256"],
        training=512,
        seeds=checks.SEEDS,
        checks=train["checks"],
        choices=source["choices.json"],
        predictions=1872,
        logits=96768,
        scores=source["results.json"],
        primary=read(folder / "results.json")["primary"],
    )
    return found, replay, recovery


def adapter(folder, reports):
    data = read(reports / "start-repairs-dataset.json")
    release = read(reports / (NAME + "-export.json"))
    proof = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    source = checks.pins(files(reports))
    code = implementation()
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    if (
        receipt["experiment"] != integrity.START_PLAYERS
        or receipt != proof["model"]
        or not checks.same(folder, source)
        or release["sources"] != source
        or proof["script"] != digest(SCRIPTS / "export_starts.py")
        or proof["probe"] != digest(SCRIPTS / "hf_probe.py")
        or proof["package"] != code["package"]
        or release["dataset"] != data["sha256"]
        or any(
            data["sources"][path.name] != source[k]
            for k, path in files(reports).items()
            if k != "settings.json" and path.name.startswith("launch-")
        )
        or data["sources"]["rules-launch-repair.json"] != source["settings.json"]
    ):
        raise ValueError("Changed study, sources or release")
    hashes, expected, work = layout(folder, data, source, proof, code)
    if (
        len(set(hashes.values())) != 12
        or release
        != dict(model=receipt, dataset=data["sha256"], sources=source, adapters=hashes, **code)
        or proof["recovery"] != work
        or replay
        != dict(
            **expected,
            model=receipt["sha256"],
            script=digest(SCRIPTS / "replay_starts.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different adapters or activation replay")
    return receipt
