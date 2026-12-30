"""Bind the published Pair Trial games, chosen actions and final-block players.

This release check needs only JSON, hashes and the original repository.
The independent numerical checks live with the archive and model exporter.
"""

from pathlib import Path

from . import integrity
from . import pattern_releases as parent
from .fetch import digest
from .pattern_releases import MODULES, SCRIPTS, SEEDS, pins, read, same, scripts, stamp

DATA = "pair-trial"
PLAYERS = "pair-designers"
ARCHIVE = "tooth-combinations-dataset.json"
TRAIN = "pair-trial-training.json"
FIT = "pair-trial-fit.json"
PICKS = "pair-trial-choices.json"
RESULT = "pair-trial-results.json"
TOKENS = "pair-trial-tokens.json"
LOGITS = (440 + 9 * 432 + 3 * 8) * 480
CODES = """atompile.pair_tables atompile.pair_results atompile.pair_moves atompile.pair_trial
atompile.tooth_combinations atompile.pattern_costs atompile.pattern_strategy
atompile.combination_tables atompile.pattern_tables nanollm.workshop.pair_trial_results
nanollm.workshop.pair_trial_players nanollm.workshop.pair_trial_fit
nanollm.workshop.pair_trial_queries nanollm.workshop.pair_trial_inputs
nanollm.workshop.combination_archive nanollm.workshop.pattern_archive
nanollm.workshop.combination_controls nanollm.rival.package nanollm.gears.turn_live"""
OPERATORS = """nanollm.workshop.combination_package nanollm.workshop.pattern_package
nanollm.workshop.pair_trial_players nanollm.workshop.pair_trial_audit
nanollm.workshop.pair_trial_fit nanollm.workshop.pair_trial_queries
nanollm.workshop.combination_player atompile.pair_tables atompile.pair_moves atompile.pair_trial"""
RAW = (
    "pair-trial-logits.json.gz",
    RESULT + ".gz",
    "combination-observations.json.gz",
    "combination-probes.json.gz",
)


def inventory():
    base = parent.inventory(True)
    counts = {k: base[k] for k in ("rotors", "edits", "layouts", "excluded", "games")}
    return dict(
        **counts,
        trials=dict(train=442368, test=207360),
        checks=base["games"],
        decisions=dict(test=6240),
    )


def files(reports):
    paths = parent.dataset_files(reports, True)
    paths["combination-scores.json"] = paths.pop("results.json")
    paths.update({k: reports / k for k in (ARCHIVE, TRAIN, FIT, PICKS, TOKENS)})
    paths["pair-trial.json"] = Path("configs/pair-trial.json")
    paths["results.json"] = reports / RESULT
    return paths


def model_files(reports):
    paths = {
        k: v for k, v in parent.model_files(reports, True).items() if not k.startswith("ranked/")
    }
    paths["controls.json"] = paths["settings.json"]
    paths.update(
        {
            "settings.json": Path("configs/pair-trial.json"),
            "README.md": Path("cards/pair-designers.md"),
            "labels.json": reports / TRAIN,
            "training.json": reports / FIT,
            "choices.json": reports / PICKS,
            "markers.json": reports / TOKENS,
            "results.json": reports / RESULT,
        }
    )
    return paths


def dataset(folder, reports, record, receipt):
    paths = files(reports)
    src = pins(paths)
    raw = pins({k: reports / k for k in RAW})
    companion = read(paths[ARCHIVE])
    proof = read(reports / "pair-trial-audit.json")
    counts = inventory()
    shared = dict(
        protocol=src["pair-trial.json"],
        counts=counts,
        package=digest(MODULES / "pair_archive.py"),
        choices=src[PICKS],
        training=src[TRAIN],
        scripts=scripts(CODES),
        sources=src,
        raw=raw,
    )
    if (
        not same(folder / "provenance", src)
        or read(folder / "manifest.json")["counts"] != counts
        or record
        != dict(
            **receipt,
            **shared,
            card=digest(Path("cards/pair-trial.md")),
            companion=companion["sha256"],
        )
        or src["combination-scores.json"] != companion["sources"]["results.json"]
        or any(src[k] != v for k, v in companion["sources"].items() if k != "results.json")
        or proof
        != dict(
            dataset=receipt["sha256"],
            **shared,
            logits=LOGITS,
            comparisons=480 * 15,
            verified=counts["trials"],
        )
    ):
        raise ValueError("Different Pair Trial archive, measurements or audit")
    study = read(paths["results.json"])
    settings = read(paths["pair-trial.json"])
    train = read(paths[TRAIN])
    votes = read(paths[PICKS])
    if (
        any(v["protocol"] != shared["protocol"] for v in (study, train, votes))
        or any(v["dataset"] != companion["sha256"] for v in (study, train, settings))
        or settings["study"] != src["tooth-combinations.json"]
        or settings["ledger"] != src["combination-inputs.json"]
        or settings["feedback"] != src["combination-controls.json"]
        or settings["observations"] != src["combination-observations.json"]
        or votes["observations"] != settings["observations"]
        or votes["markers"] != src[TOKENS]
        or study["choices"] != src[PICKS]
        or study["raw"] != raw[RESULT + ".gz"]
        or votes["payload"] != raw[RAW[0]]
        or study["logits"] != votes["payload"]
        or any(v["models"] != src[FIT] or v["training"] != src[TRAIN] for v in (votes, study))
    ):
        raise ValueError("Different model submissions, training or verdict")


def implementation():
    return dict(
        package=digest(MODULES / "pair_package.py"),
        reader=digest(MODULES / "pair_designer.py"),
        common=digest(MODULES / "shim_package.py"),
        shared=digest(MODULES / "role_io.py"),
        scripts=scripts(OPERATORS),
    )


def adapter(folder, reports):
    export = read(reports / "pair-designers-export.json")
    proof = read(reports / "pair-designers-audit.json")
    replay = read(reports / "pair-designers-replay.json")
    src = pins(model_files(reports))
    data = read(reports / "pair-trial-dataset.json")
    receipt = integrity.verify(folder, sha256=export["model"]["sha256"])
    if (
        receipt["experiment"] != integrity.PAIR_DESIGNERS
        or receipt != export["model"]
        or receipt != proof["model"]
        or not same(folder, src)
        or export["sources"] != src
        or export["dataset"] != data["sha256"]
        or data["choices"] != src["choices.json"]
        or data["training"] != src["labels.json"]
        or data["sources"]["results.json"] != src["results.json"]
        or proof["script"] != digest(SCRIPTS / "export_pair_players.py")
        or proof["probe"] != digest(SCRIPTS / "hf_probe.py")
        or any(export[k] != v or proof[k] != v for k, v in implementation().items())
    ):
        raise ValueError("Different players, study, or release code")
    cfg = read(folder / "architecture.json")
    train = read(folder / "training.json")
    votes = read(folder / "choices.json")
    shims = read(folder / "shims.json")
    tokens = read(folder / "markers.json")
    job = train["run"]
    required = [
        "atompile.pair_trial",
        "nanollm.workshop.pair_trial_fit",
        "nanollm.workshop.pair_trial_inputs",
        "nanollm.workshop.pair_trial_queries",
    ]
    parent.source_check(job["source"], required)
    parent.source_check(votes["source"], [*required, "nanollm.workshop.pair_trial_players"])
    if (
        train["rows"] != 1024
        or votes["questions"] != 480
        or votes["models"] != src["training.json"]
        or any(x["protocol"] != src["settings.json"] for x in (train, votes, cfg))
        or any(
            x["training"] != src["labels.json"] or x["markers"] != src["markers.json"]
            for x in (train, votes)
        )
        or train["audit"] != digest(MODULES / "pair_trial_audit.py")
        or votes["observations"] != src["observations.json"]
        or train["feedback"] != src["feedback.json"]
        or votes["picks"]["logits"] != LOGITS
        or len(votes["picks"]["actions"]) != 14
        or len(votes["picks"]["testers"]) != 3
        or job["prefix_plan"] != tokens["train"]
        or job["prefix"]["plan"] != tokens["train"]
        or cfg["dataset"] != data["sha256"]
        or cfg["parameters"] != 331776
        or cfg["prefix_batch"] != 4
        or cfg["final_batch"] != 16
        or cfg["markers"] != [*(f" {i:02d}=" for i in range(16)), " T="]
        or cfg["words"] != list(map(str, [*range(10, 37), *range(8)]))
        or any(
            cfg["tokens"] != x["actions"]
            or cfg["query_offsets"] != x["tokens"]["offsets"]
            or x["ledger"] != src["inputs.json"]
            for x in tokens.values()
        )
        or cfg["base"] != shims["backbone"]
        or cfg["adapter"] != shims["adapter"]
        or cfg["revision"] != shims["revision"]
        or cfg["width"] != 384
        or cfg["prompt_module"] != digest(Path("src/atompile/pair_trial.py"))
        or cfg["inference"] != digest(MODULES / "pair_designer.py")
    ):
        raise ValueError("Changed training, observations, query markers or readout")
    fitted = parent.weights(folder, train, proof["operators"], cfg["paths"])
    if fitted != export["adapters"] or len(set(fitted.values())) != 12:
        raise ValueError("Different player weights")
    first = votes["runs"][0]
    for tag, row in zip(("scores", "alternate"), votes["runs"], strict=True):
        if (
            row["scores"] != first["scores"]
            or digest(folder / "logits" / (tag + ".safetensors")) != row["scores"]
            or row["prefix"]["plan"] != tokens["test"]
            or row["prefix"]["sha256"] != first["prefix"]["sha256"]
            or row["source"] != votes["source"]
        ):
            raise ValueError("Different repetitions")
    counts = dict(choices=src["choices.json"], questions=480, predictions=6240, logits=LOGITS)
    recovered = dict(
        dataset=data["sha256"],
        training=1024,
        checks=train["checks"],
        seeds=SEEDS,
        scores=src["results.json"],
        **counts,
    )
    expected = dict(
        model=receipt["sha256"],
        script=digest(SCRIPTS / "pair_designer_replay.py"),
        input_ids=tokens["test"]["tokens"]["inputs"],
        prefix=first["prefix"]["sha256"],
        example=stamp(read(folder / "example.json")),
        **counts,
    )
    if recovered != proof["recovery"] or expected != replay:
        raise ValueError("Different optimizer recovery or GPU replay")
    return receipt
