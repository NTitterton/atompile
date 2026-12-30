"""Bind the One Tooth public tables and the two players to the shared game.

Verify the index from file hashes and JSON alone. The independent numerical
reconstruction, the operator checks and the GPU runs have separate receipts.
"""

from pathlib import Path

from . import integrity
from . import pattern_releases as parent
from .fetch import digest
from .pattern_releases import MODULES, SCRIPTS, SEEDS, pins, read, same, scripts, stamp

MODES = ("plain", "guided")
PLAYERS = "tooth-repairers"
DATA = "one-tooth"
TRAIN = "one-tooth-training.json"
PICKS = "one-tooth-choices.json"
RESULT = "one-tooth-results.json"
ARCHIVE = "tooth-combinations-dataset.json"
CODES = """
atompile.repair_tables atompile.one_tooth_scores atompile.one_tooth_actions
atompile.combination_tables atompile.pattern_tables atompile.one_tooth
atompile.tooth_combinations atompile.pattern_costs atompile.pattern_choices
atompile.pattern_strategy nanollm.workshop.one_tooth_measure
nanollm.workshop.one_tooth_players nanollm.workshop.one_tooth_fit
nanollm.workshop.one_tooth_inputs nanollm.workshop.combination_archive
nanollm.workshop.pattern_archive nanollm.workshop.combination_controls
nanollm.rival.package nanollm.gears.turn_live"""
OPERATORS = """nanollm.workshop.pattern_package nanollm.workshop.shim_package
nanollm.workshop.tooth_repairer nanollm.workshop.one_tooth_players
nanollm.workshop.one_tooth_fit nanollm.workshop.role_io
nanollm.workshop.combination_package nanollm.workshop.one_tooth_audit"""
SCORES = (
    TRAIN,
    RESULT,
    "one-tooth-logits.json",
    "combination-observations.json",
    "combination-probes.json",
)


def inventory():
    common = parent.inventory(True)
    return dict(
        **{k: common[k] for k in ("rotors", "edits", "layouts", "excluded", "games")},
        repairs=dict(train=50176, test=23520),
        decisions=dict.fromkeys(MODES, 6240),
    )


def files(reports):
    paths = parent.dataset_files(reports, True)
    paths["combination-scores.json"] = paths.pop("results.json")
    paths.update(
        {
            k: reports / k
            for k in [ARCHIVE, TRAIN, PICKS, *(f"one-tooth-fit-{m}.json" for m in MODES)]
        }
    )
    paths["one-tooth.json"] = Path("configs/one-tooth.json")
    paths["results.json"] = reports / RESULT
    return paths


def dataset(folder, reports, record, receipt):
    paths = files(reports)
    source = pins(paths)
    raw = pins({k + ".gz": reports / (k + ".gz") for k in SCORES})
    companion = read(paths[ARCHIVE])
    proof = read(reports / "one-tooth-audit.json")
    counts = inventory()
    shared = dict(
        protocol=source["one-tooth.json"],
        counts=counts,
        package=digest(MODULES / "repair_archive.py"),
        choices=source[PICKS],
        training=source[TRAIN],
        scripts=scripts(CODES),
        sources=source,
        raw=raw,
    )
    if (
        not same(folder / "provenance", source)
        or read(folder / "manifest.json")["counts"] != counts
        or any(record[k] != v for k, v in {**receipt, **shared}.items())
        or record["card"] != digest(Path("cards/one-tooth.md"))
        or record["companion"] != companion["sha256"]
        or source["combination-scores.json"] != companion["sources"]["results.json"]
        or any(source[k] != v for k, v in companion["sources"].items() if k != "results.json")
        or proof
        != dict(
            dataset=receipt["sha256"],
            **shared,
            logits=645120,
            comparisons=11520,
            verified=counts["repairs"],
        )
    ):
        raise ValueError("Different One Tooth archive, companion or audit")
    results = read(paths["results.json"])
    train = read(paths[TRAIN])
    picks = read(paths[PICKS])
    models = {m: source[f"one-tooth-fit-{m}.json"] for m in MODES}
    if (
        results["protocol"] != picks["protocol"]
        or results["protocol"] != shared["protocol"]
        or results["study"] != source["tooth-combinations.json"]
        or results["choices"] != shared["choices"]
        or results["plan"] != source["combination-inputs.json"]
        or results["tables"] != source["combination-equilibria.json"]
        or results["observations"] != source["combination-observations.json"]
        or results["observations"] != picks["observations"]
        or results["related"] != companion["choices"]
        or results["models"] != models
        or picks["models"] != models
        or picks["training"] != shared["training"]
        or train["protocol"] != shared["protocol"]
        or train["feedback"] != source["combination-controls.json"]
        or train["training"] != source["pattern-train.json"]
        or picks["payload"] != raw["one-tooth-logits.json.gz"]
        or results["raw"] != raw[RESULT + ".gz"]
    ):
        raise ValueError("Different model submissions, training labels or verdict")


def model_files(reports):
    paths = parent.model_files(reports, True)
    paths["README.md"] = Path("cards/tooth-repairers.md")
    paths["controls.json"] = paths["settings.json"]
    paths["settings.json"] = Path("configs/one-tooth.json")
    paths["labels.json"] = reports / TRAIN
    paths["results.json"] = reports / RESULT
    for k in ("training.json", "choices.json"):
        del paths["ranked/" + k]
    for name in MODES:
        sub = "plain/" if name == "plain" else ""
        paths[sub + "training.json"] = reports / f"one-tooth-fit-{name}.json"
        paths[sub + "choices.json"] = reports / PICKS
    return paths


def layout(folder, name, proof, src, manifest):
    sub = "plain/" if name == "plain" else ""
    train = read(folder / "training.json")
    votes = read(folder / "choices.json")
    cfg = read(folder / "architecture.json")
    shims = read(Path("configs/shims.json"))
    job = train["run"]
    fit = job["prefix_plan"]
    required = [
        "atompile.one_tooth",
        "nanollm.workshop.pattern_fit",
        "nanollm.workshop.one_tooth_fit",
        "nanollm.workshop.combination_queries",
        "nanollm.workshop.one_tooth_inputs",
    ]
    parent.source_check(job["source"], required)
    parent.source_check(votes["source"], [*required, "nanollm.workshop.one_tooth_players"])
    if (
        train["rows"] != 1024
        or votes["questions"] != 480
        or train["mode"] != name
        or cfg["mode"] != name
        or train["protocol"] != src["settings.json"]
        or votes["protocol"] != train["protocol"]
        or train["audit"] != digest(MODULES / "one_tooth_audit.py")
        or train["training"] != src["labels.json"]
        or votes["training"] != train["training"]
        or votes["observations"] != src["observations.json"]
        or votes["models"][name] != src[sub + "training.json"]
        or votes["picks"]["logits"] != 645120
        or len(votes["picks"]["designs"]) != 23
        or len(votes["picks"]["testers"]) != 6
        or any(item["order"] != "ranked" for item in (votes, train, cfg, fit))
        or train["feedback"] != src["feedback.json"]
        or train["markers"] != src["markers.json"]
        or fit["protocol"] != src["controls.json"]
        or fit["mode"] != "train"
        or fit["ledger"] != src["inputs.json"]
        or job["prefix"]["plan"] != fit
        or cfg["dataset"] != manifest
        or cfg["parameters"] != 331776
        or cfg["base"] != shims["backbone"]
        or cfg["revision"] != shims["revision"]
        or cfg["adapter"] != shims["adapter"]
        or cfg["protocol"] != src["settings.json"]
        or cfg["width"] != 384
        or cfg["tokens"] != fit["tokens"]["vocabulary"]
        or cfg["query_offsets"] != fit["tokens"]["offsets"]
        or len(cfg["markers"]) != 17
        or cfg["markers"][-1] != " T="
        or cfg["prefix_batch"] != 4
        or cfg["final_batch"] != 16
        or cfg["prompt_module"] != digest(Path("src/atompile/tooth_combinations.py"))
        or cfg["decoder"] != digest(Path("src/atompile/one_tooth.py"))
        or cfg["inference"] != digest(MODULES / "tooth_repairer.py")
    ):
        raise ValueError("Different training data, ranked markers or policy")
    weights = parent.weights(folder, train, proof, cfg["paths"])
    prefix = votes["runs"][0]["prefix"]
    plan = prefix["plan"]
    for tag, item in zip(("scores", "alternate"), votes["runs"], strict=True):
        if (
            item["scores"] != digest(folder / "logits" / (tag + ".safetensors"))
            or item["scores"] != votes["runs"][0]["scores"]
            or item["source"] != votes["source"]
            or item["prefix"]["plan"] != plan
            or item["prefix"]["sha256"] != prefix["sha256"]
            or plan["mode"] != "test"
            or plan["feedback"] != votes["observations"]
            or any(
                plan[k] != fit[k]
                for k in (
                    "ledger",
                    "tokenizer",
                    "protocol",
                    "revision",
                    "microbatch",
                    "final_batch",
                    "order",
                )
            )
        ):
            raise ValueError("Different joint predictions")
    record = dict(
        choices=src["choices.json"],
        prefix=prefix["sha256"],
        inputs=plan["tokens"]["inputs"],
        columns=plan["columns"],
        predictions=6240,
        logits=322560,
        example=stamp(read(folder / "example.json")),
    )
    summary = dict(
        training=1024, checks=train["checks"], choices=src["choices.json"], logits=322560
    )
    return weights, record, summary


def adapter(folder, reports):
    release = read(reports / "tooth-repairers-export.json")
    proof = read(reports / "tooth-repairers-audit.json")
    replay = read(reports / "tooth-repairers-replay.json")
    source = pins(model_files(reports))
    data = read(reports / "one-tooth-dataset.json")
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    implementation = digest(MODULES / "repair_package.py")
    if (
        receipt["experiment"] != integrity.TOOTH_REPAIRERS
        or receipt != release["model"]
        or proof["model"] != receipt
        or release["package"] != implementation
        or proof["package"] != implementation
        or not same(folder, source)
        or release["sources"] != source
        or release["dataset"] != data["sha256"]
        or data["choices"] != source["choices.json"]
        or data["training"] != source["labels.json"]
        or data["sources"]["results.json"] != source["results.json"]
        or release["modules"] != scripts(OPERATORS)
        or proof["script"] != digest(SCRIPTS / "export_repairers.py")
        or proof["probe"] != digest(SCRIPTS / "hf_probe.py")
    ):
        raise ValueError("Different One Tooth players, games or generation code")
    used, checks, stats = {}, {}, {}
    for name in MODES:
        root = folder / "plain" if name == "plain" else folder
        weights, checks[name], stats[name] = layout(
            root, name, proof["operators"][name], source, data["sha256"]
        )
        used.update({name + "/" + k: v for k, v in weights.items()})
    if release["adapters"] != used or len(set(used.values())) != 24:
        raise ValueError("Changed one or more of the 24 adapters")
    totals = dict(questions=480, predictions=12480, logits=645120)
    expected = dict(
        package=implementation,
        model=receipt["sha256"],
        script=digest(SCRIPTS / "repairer_replay.py"),
        layouts=checks,
        **totals,
    )
    recovered = dict(
        dataset=data["sha256"], seeds=SEEDS, scores=source["results.json"], layouts=stats, **totals
    )
    if proof["recovery"] != recovered or replay != expected:
        raise ValueError("Different CPU recovery or paired GPU replay")
    return receipt
