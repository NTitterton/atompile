"""Verify Best Reply weights, prompt lineage, training records and two GPU replays."""

from pathlib import Path

from . import feedback_releases as parent
from . import integrity
from . import reply_actions as actions
from .fetch import digest
from .pattern_releases import MODULES, SCRIPTS, pins, read, scripts

NAME = "reply-designers"
SOURCE = "load-feedback"
EXPORT = "reply-designers-export.json"
AUDIT = "reply-designers-audit.json"
REPLAY = "reply-designers-replay.json"
FIT = "best-reply-fit.json"
CHOICES = "best-reply-choices.json"
RESULT = "best-reply.json"
CONTROLS = {"plain": "pair-designers", "informed": "feedback-designers"}
IMPLEMENTATION = """atompile.reply_release atompile.best_reply atompile.reply_actions atompile.reply_results
atompile.feedback_tables nanollm.workshop.reply_fit nanollm.workshop.reply_audit
nanollm.workshop.reply_players nanollm.workshop.reply_results nanollm.workshop.reply_designer
nanollm.workshop.feedback_designer nanollm.workshop.feedback_package nanollm.workshop.pair_package
nanollm.workshop.combination_package nanollm.workshop.role_io nanollm.workshop.drive_package"""


def files(reports):
    old = parent.model_files(reports)
    common = ("hardware", "placements", "markers", "evaluation", "observations", "pair")
    return {
        **{k + ".json": old[k + ".json"] for k in common},
        "README.md": Path("cards/reply-designers.md"),
        "settings.json": Path("configs/best-reply.json"),
        "training.json": reports / FIT,
        "choices.json": reports / CHOICES,
        "results.json": reports / RESULT,
        "baseline.json": old["choices.json"],
        "comparison.json": old["results.json"],
        "plain-training.json": reports / parent.earlier.FIT,
        "informed-training.json": old["training.json"],
        "inputs.json": old["labels.json"],
        "feedback.json": old["settings.json"],
        "controls.json": reports / "load-incentives-training.json",
        "origins.json": reports / "feedback-designers-export.json",
        "measurements.json": reports / "load-feedback-dataset.json",
    }


def variants():
    for mode in actions.MODES:
        for seed in actions.SEEDS:
            for role in actions.ROLES:
                name = actions.key(mode, seed, role)
                root = (
                    "." if (mode, role, seed) == ("informed", "reply", actions.SEEDS[0]) else name
                )
                yield mode, seed, role, name, root


def hashes(training):
    adapters = {
        key: training["modes"][mode]["run"]["seeds"][str(seed)]["files"][role + ".safetensors"]
        for mode, seed, role, key, _ in variants()
    }
    if len(set(adapters.values())) != 12:
        raise ValueError("Repeated Best Reply adapter")
    return adapters


def extras():
    for mode in actions.MODES:
        for seed in actions.SEEDS:
            for key in ("trace", "scores"):
                yield mode, seed, key, f"logits/{mode}-{seed}-{key}.safetensors"


def parents(reports):
    return {
        mode: read(reports / (name + "-export.json"))["model"]["sha256"]
        for mode, name in CONTROLS.items()
    }


def study(reports):
    return dict(
        package=digest(MODULES / "reply_package.py"),
        reader=digest(MODULES / "reply_designer.py"),
        scripts=scripts(IMPLEMENTATION),
        parents=parents(reports),
    )


def check_lineage(paths, book, choices, score):
    training = read(paths["training.json"])
    cfg = read(paths["settings.json"])
    markers = read(paths["baseline.json"])
    actions.validated(choices["picks"], markers["picks"])
    src = pins(paths)
    if (
        training["protocol"] != src["settings.json"]
        or choices["protocol"] != training["protocol"]
        or choices["models"] != src["training.json"]
        or choices["controls"] != src["baseline.json"]
        or choices["observations"] != src["observations.json"]
        or choices["tokens"] != src["evaluation.json"]
        or choices["training"] != cfg["inputs"]
        or cfg["inputs"] != src["inputs.json"]
        or choices["questions"] != actions.N
        or choices["picks"]["logits"] != 8309760
        or cfg["training_audit"] != src["controls.json"]
        or cfg["plan"] != src["placements.json"]
        or cfg["tokens"]["informed"] != src["markers.json"]
        or score["choices"] != src["choices.json"]
        or score["controls"] != src["baseline.json"]
        or score["tables"] != read(paths["comparison.json"])["tables"]
        or score["earlier"] != src["comparison.json"]
        or score["models"] != src["training.json"]
        or book["choices"] != src["baseline.json"]
    ):
        raise ValueError("Unmatched measurements, policy lineage or supervision")
    for mode in actions.MODES:
        seed_rows = training["modes"][mode]
        old = read(paths[mode + "-training.json"])["run"]
        if cfg["earlier"][mode] != src[mode + "-training.json"] or any(
            seed_rows["run"]["anchors"][str(seed)]
            != old["seeds"][str(seed)]["files"]["supervised.safetensors"]
            or seed_rows["checks"][str(seed)]["updates"] != 768
            or seed_rows["checks"][str(seed)]["examples"] != 12288
            for seed in actions.SEEDS
        ):
            raise ValueError("Changed optimizer budget or supervised parent")
    return training


def adapter(folder, reports):
    paths = files(reports)
    proof = read(reports / AUDIT)
    exported = read(reports / EXPORT)
    replay = read(reports / REPLAY)
    book = read(paths["measurements.json"])
    choices = read(paths["choices.json"])
    result = read(paths["results.json"])
    model = integrity.verify(folder, sha256=exported["model"]["sha256"])
    training = check_lineage(paths, book, choices, result)
    parts = hashes(training)
    items = study(reports)
    config = read(folder / "architecture.json")
    names = {k: v for _, _, _, k, v in variants()}
    if (
        exported
        != dict(model=model, dataset=book["sha256"], adapters=parts, sources=pins(paths), **items)
        or model.get("experiment") != integrity.REPLY_DESIGNERS
        or any(proof[k] != v for k, v in items.items())
        or proof["model"] != model
        or proof["script"] != digest(SCRIPTS / "export_reply.py")
        or proof["probe"] != digest(SCRIPTS / "hf_probe.py")
        or pins({k: folder / k for k in paths}) != pins(paths)
        or config["paths"] != names
        or config["protocol"] != digest(paths["settings.json"])
        or config["dataset"] != book["sha256"]
        or config["controls"] != items["parents"]
        or config["inference"] != items["reader"]
        or result["raw"] != digest(reports / (RESULT + ".gz"))
        or set(proof["operators"]["operators"]) != set(parts)
        or any(
            digest(folder / sub / "adapter_model.safetensors") != parts[k]
            for k, sub in names.items()
        )
        or proof["recovery"]
        != dict(
            dataset=book["sha256"],
            training=1024,
            questions=960,
            predictions=11520,
            logits=8309760,
            choices=digest(paths["choices.json"]),
            scores=digest(paths["results.json"]),
            checks={k: r["checks"] for k, r in training["modes"].items()},
        )
    ):
        raise ValueError("Best Reply package, provenance or training replay changed")
    for mode, s, kind, file in extras():
        if (
            digest(folder / file)
            != training["modes"][mode]["run"]["seeds"][str(s)]["files"][kind + ".safetensors"]
        ):
            raise ValueError("Changed training scores")
    if (
        replay["model"] != model["sha256"]
        or replay["controls"] != items["parents"]
        or replay["questions"] != 960
        or replay["predictions"] != 11520
        or replay["logits"] != 8309760
        or replay["choices"] != digest(paths["choices.json"])
        or replay["script"] != digest(SCRIPTS / "reply_replay.py")
        or replay["example"] != digest(folder / "example.json")
        or set(replay["prompts"]) != set(actions.MODES)
    ):
        raise ValueError("Incomplete GPU replay")
    for mode in actions.MODES:
        pair = choices["runs"][mode]
        prefix = pair[0]["prefix"]
        if (
            len(pair) != 2
            or any(
                r["prompt"] != mode
                or r["scores"] != digest(folder / "logits" / (mode + ".safetensors"))
                or r["prefix"]["sha256"] != prefix["sha256"]
                for r in pair
            )
            or replay["prompts"][mode]
            != dict(
                input_ids=prefix["plan"]["tokens"]["inputs"],
                prefix=prefix["sha256"],
                scores=choices["picks"]["scores"][mode],
            )
        ):
            raise ValueError("Changed test batch or score array")
    return model
