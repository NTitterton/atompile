"""Verify the matched data tables, submitted answers and cross-prompt GPU repeat."""

from pathlib import Path

from . import integrity
from . import pair_releases as earlier
from .fetch import digest
from .pattern_releases import MODULES, SCRIPTS, SEEDS, pins, read, same, scripts, stamp

CONTROLS = "9651621fea3d7441da5cac2e91826c1926c96ca1c6e81e6e03f3cae5230ff0ac"
DATA = "load-feedback"
PLAYERS = "feedback-designers"
PRIOR = "pair-trial-dataset.json"
FIT = "load-feedback-fit.json"
GRID = "load-feedback-grid.json"
PLAN = "load-feedback-plan.json"
OBS = "load-feedback-inputs.json"
TEST = "load-feedback-tokens.json"
TOKENS = "load-feedback-training.json"
PICKS = "load-feedback-choices.json"
RESULT = "load-feedback-results.json"
LOGITS = 15866880
CODES = """atompile.feedback_tables atompile.feedback_results atompile.feedback_moves
atompile.load_feedback atompile.pair_trial atompile.pair_moves atompile.pair_tables
atompile.pair_results atompile.combination_tables atompile.pattern_tables
nanollm.workshop.feedback_results nanollm.workshop.feedback_grid nanollm.workshop.feedback_inputs
nanollm.workshop.feedback_players nanollm.workshop.feedback_queries nanollm.workshop.feedback_audit
nanollm.workshop.feedback_fit nanollm.workshop.pair_trial_inputs nanollm.workshop.pair_archive
nanollm.workshop.pattern_archive nanollm.workshop.combination_controls nanollm.rival.package
nanollm.gears.turn_live"""
OPERATORS = """nanollm.workshop.combination_package nanollm.workshop.pattern_package
nanollm.workshop.pair_package nanollm.workshop.feedback_players nanollm.workshop.feedback_audit
nanollm.workshop.feedback_fit nanollm.workshop.feedback_inputs nanollm.workshop.feedback_queries
nanollm.workshop.pair_designer atompile.feedback_tables atompile.pair_tables
nanollm.workshop.feedback_archive atompile.feedback_moves atompile.load_feedback atompile.pair_trial"""
RAW = ("load-feedback-singles.json.gz", RESULT + ".gz", "combination-probes.json.gz")
VIEWS = {"plain": "scores", "informed": "alternate"}


def inventory():
    old = earlier.inventory()
    return {
        **{k: old[k] for k in ("rotors", "edits", "layouts", "excluded")},
        "games": dict(train=1024, test=960),
        "checks": dict(train=1024, test=960),
        "trials": dict(train=442368, test=414720),
        "panels": dict(test=32768),
        "decisions": dict(test=48000),
    }


def files(reports):
    paths = earlier.files(reports)
    paths[earlier.RESULT] = paths.pop("results.json")
    paths.update({k: reports / k for k in (PRIOR, PLAN, GRID, TOKENS, FIT, OBS, TEST, PICKS)})
    paths["load-feedback.json"] = Path("configs/load-feedback.json")
    paths["results.json"] = reports / RESULT
    return paths


def model_files(reports):
    paths = earlier.model_files(reports)
    return {
        **paths,
        "pair.json": paths["settings.json"],
        "settings.json": Path("configs/load-feedback.json"),
        "README.md": Path("cards/feedback-designers.md"),
        "placements.json": reports / PLAN,
        "grid.json": reports / GRID,
        "observations.json": reports / OBS,
        "evaluation.json": reports / TEST,
        "markers.json": reports / TOKENS,
        "baseline.json": reports / "pair-designers-export.json",
        "training.json": reports / FIT,
        "choices.json": reports / PICKS,
        "results.json": reports / RESULT,
    }


def dataset(folder, reports, record, receipt):
    paths = files(reports)
    src = pins(paths)
    raw = pins({k: reports / k for k in RAW})
    original = read(paths[PRIOR])
    proof = read(reports / "load-feedback-audit.json")
    counts = inventory()
    grid = read(paths[GRID])
    shared = dict(
        protocol=src["load-feedback.json"],
        counts=counts,
        package=digest(MODULES / "feedback_archive.py"),
        choices=src[PICKS],
        training=src[earlier.TRAIN],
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
            card=digest(Path("cards/load-feedback.md")),
            companion=original["sha256"],
        )
        or src[earlier.RESULT] != original["sources"]["results.json"]
        or any(src[k] != v for k, v in original["sources"].items() if k != "results.json")
        or proof
        != dict(
            dataset=receipt["sha256"],
            **shared,
            logits=LOGITS,
            comparisons=960 * 42,
            verified=counts["trials"],
            readings=grid["readings"],
        )
    ):
        raise ValueError("Different Load Feedback archive, measurements or audit")
    study = read(paths["results.json"])
    cfg = read(paths["load-feedback.json"])
    obs = read(paths[OBS])
    votes = read(paths[PICKS])
    training = read(paths[FIT])
    if (
        any(v["protocol"] != shared["protocol"] for v in (study, training, votes))
        or any(
            v["original"] != src[earlier.FIT] or v["training"] != src[earlier.TRAIN]
            for v in (study, training, votes)
        )
        or any(v["models"] != src[FIT] or v["observations"] != src[OBS] for v in (votes, study))
        or cfg["prior"]["fit"] != src[earlier.FIT]
        or cfg["prior"]["training"] != src[earlier.TRAIN]
        or cfg["prior"]["rules"] != src["pair-trial.json"]
        or obs["raw"] != raw[RAW[0]]
        or study["raw"] != raw[RAW[1]]
        or grid["plan"] != src[PLAN]
        or len(grid["rows"]) != 128
        or obs["tables"] != src[GRID]
        or study["tables"] != src[GRID]
        or votes["placements"] != src[PLAN]
        or votes["tokens"] != src[TEST]
        or training["markers"] != src[TOKENS]
        or study["choices"] != src[PICKS]
    ):
        raise ValueError("Inconsistent training or load experiment")


def implementation():
    return dict(
        package=digest(MODULES / "feedback_package.py"),
        reader=digest(MODULES / "feedback_designer.py"),
        common=digest(MODULES / "shim_package.py"),
        shared=digest(MODULES / "role_io.py"),
        controls=CONTROLS,
        scripts=scripts(OPERATORS),
    )


def prediction_source(record):
    # The original single-edit pipeline groups its inputs by protocol.
    names = """atompile.tooth_combinations atompile.pattern_costs atompile.whole_pattern
    atompile.tooth_patterns nanollm.workshop.pattern_teacher nanollm.workshop.combination_controls"""
    flat = dict(record)
    if flat.pop("protocol", None) != digest(Path("configs/tooth-combinations.json")) or flat.pop(
        "modules", None
    ) != scripts(names):
        raise ValueError("Changed single-edit workflow")
    earlier.parent.source_check(
        flat, ["nanollm.workshop.feedback_players", "atompile.feedback_moves"]
    )


def adapter(folder, reports):
    export = read(reports / "feedback-designers-export.json")
    proof = read(reports / "feedback-designers-audit.json")
    replay = read(reports / "feedback-designers-replay.json")
    src = pins(model_files(reports))
    data = read(reports / "load-feedback-dataset.json")
    receipt = integrity.verify(folder, sha256=export["model"]["sha256"])
    if (
        receipt["experiment"] != integrity.FEEDBACK_DESIGNERS
        or receipt != export["model"]
        or receipt != proof["model"]
        or not same(folder, src)
        or export["sources"] != src
        or export["dataset"] != data["sha256"]
        or data["choices"] != src["choices.json"]
        or data["training"] != src["labels.json"]
        or data["sources"]["results.json"] != src["results.json"]
        or proof["script"] != digest(SCRIPTS / "export_feedback.py")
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
    test = read(folder / "evaluation.json")
    earlier.parent.source_check(
        job["source"], ["nanollm.workshop.feedback_fit", "nanollm.workshop.feedback_queries"]
    )
    prediction_source(votes["source"])
    if (
        read(folder / "baseline.json")["model"]["sha256"] != CONTROLS
        or train["original"] != digest(reports / earlier.FIT)
        or votes["original"] != train["original"]
        or votes["models"] != src["training.json"]
        or train["markers"] != src["markers.json"]
        or votes["tokens"] != src["evaluation.json"]
        or any(
            v["protocol"] != src["settings.json"] or v["training"] != src["labels.json"]
            for v in (train, votes)
        )
        or train["audit"] != digest(MODULES / "feedback_audit.py")
        or train["objectives"] != digest(MODULES / "pair_trial_audit.py")
        or votes["observations"] != src["observations.json"]
        or train["feedback"] != src["feedback.json"]
        or votes["picks"]["logits"] != LOGITS
        or len(votes["picks"]["actions"]) != 41
        or len(votes["picks"]["testers"]) != 12
        or job["prefix_plan"] != tokens
        or job["prefix"]["plan"] != tokens
        or not tokens["informed"]
        or cfg["dataset"] != data["sha256"]
        or cfg["parameters"] != 331776
        or cfg["prefix_batch"] != 4
        or cfg["final_batch"] != 16
        or cfg["markers"] != [*(f" {i:02d}=" for i in range(16)), " T="]
        or cfg["words"] != list(map(str, [*range(10, 37), *range(8)]))
        or set(test) != set(VIEWS)
        or cfg["views"] != VIEWS
        or cfg["trained"] != "informed"
        or cfg["controls"] != CONTROLS
        or cfg["width"] != 400
        or any(
            cfg["tokens"] != x["actions"]
            or cfg["query_offsets"] != x["tokens"]["offsets"]
            or x["placements"] != src["placements.json"]
            or x["tokens"]["width"] != 400
            for x in [tokens, *test.values()]
        )
        or cfg["base"] != shims["backbone"]
        or cfg["adapter"] != shims["adapter"]
        or cfg["revision"] != shims["revision"]
        or cfg["prompt_module"] != digest(Path("src/atompile/load_feedback.py"))
        or cfg["inference"] != digest(MODULES / "feedback_designer.py")
    ):
        raise ValueError("Different training, observations or marker layout")
    fitted = earlier.parent.weights(folder, train, proof["operators"], cfg["paths"])
    if fitted != export["adapters"] or len(set(fitted.values())) != 12:
        raise ValueError("Different player weights")
    prompts = {}
    for view, tag in VIEWS.items():
        first, second = votes["runs"][view]
        hashes = votes["picks"]["scores"][view]
        if (
            any(
                row["scores"] != first["scores"]
                or row["prompt"] != view
                or row["prefix"]["plan"] != test[view]
                or row["plan"]["source"] != votes["source"]
                or row["prefix"]["sha256"] != first["prefix"]["sha256"]
                for row in (first, second)
            )
            or test[view]["informed"] != (view == "informed")
            or len(hashes) != 25
            or test[view]["feedback"] != src["observations.json"]
            or digest(folder / "logits" / (tag + ".safetensors")) != first["scores"]
        ):
            raise ValueError("Unmatched repeated scores")
        prompts[view] = dict(
            input_ids=test[view]["tokens"]["inputs"],
            prefix=first["prefix"]["sha256"],
            scores=hashes,
        )
    counts = dict(choices=src["choices.json"], questions=960, predictions=48000, logits=LOGITS)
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
        controls=CONTROLS,
        script=digest(SCRIPTS / "feedback_replay.py"),
        prompts=prompts,
        example=stamp(read(folder / "example.json")),
        **counts,
    )
    if recovered != proof["recovery"] or expected != replay:
        raise ValueError("Different training recovery or GPU replay")
    return receipt
