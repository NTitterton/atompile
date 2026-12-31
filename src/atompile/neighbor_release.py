"""Check the Neighbor Players model files against the data manifest and measured replay."""

from __future__ import annotations

from pathlib import Path

from . import integrity
from . import pattern_releases as checks
from .fetch import digest

read = checks.read
SCRIPTS = checks.SCRIPTS
MODULES = checks.MODULES
CORE = (
    "atompile.launch_repair",
    "atompile.tooth_neighbors",
    "atompile.neighbor_panels",
    "nanollm.workshop.launch_prefix",
    "nanollm.workshop.launch_fit",
    "nanollm.workshop.neighbor_fit",
)
PLAY = (
    *CORE,
    "atompile.neighbor_actions",
    "nanollm.workshop.neighbor_players",
    "nanollm.workshop.neighbor_loss",
)
NAME = "neighbor-players"
CASES = ("observed", "swapped")
EACH = 512
READOUTS = EACH * len(CASES)
PLAYERS = 13
WIDTH = 672


def files(reports):
    return {
        "README.md": Path("cards/neighbor-players.md"),
        "settings.json": Path("configs/neighbor-repairs.json"),
        "hardware.json": reports / "two-drives-selection.json",
        "shims.json": Path("configs/shims.json"),
        "inputs.json": reports / "neighbor-drawings.json",
        "training.json": reports / "neighbor-fit.json",
        "measurements.json": reports / "neighbor-initial.json",
        "tokens.json": reports / "launch-tokens.json",
        "previous.json": reports / "launch-training.json",
        "prior.json": reports / "tooth-neighbors.json",
        "choices.json": reports / "neighbor-choices.json",
        "evaluation.json": reports / "neighbor-alternatives.json",
        "results.json": reports / "neighbor-results.json",
    }


def implementation():
    return dict(
        package=digest(MODULES / "neighbor_package.py"),
        reader=digest(MODULES / "neighbor_policy.py"),
        actions=digest(Path("src/atompile/neighbor_policy.py")),
        reuse=digest(MODULES / "start_package.py"),
        shared=digest(MODULES / "role_io.py"),
        fit=digest(MODULES / "neighbor_fit.py"),
    )


def layout(folder, report, source, proof, code):
    train = read(folder / "training.json")
    note = read(folder / "choices.json")
    info = read(folder / "architecture.json")
    tokens = read(folder / "tokens.json")["groups"]["train"]
    cfg = read(folder / "shims.json")
    rows = read(folder / "questions.json")
    initial = read(folder / "measurements.json")
    plan = read(folder / "inputs.json")
    grades = read(folder / "results.json")
    prior = read(folder / "prior.json")
    run = train["run"]
    checks.source_check(run["source"], CORE)
    checks.source_check(note["source"], PLAY)
    if (
        train["rows"] != 512
        or note["questions"] != EACH
        or note["picks"]["logits"] != 1272 * READOUTS
        or note["rules"] != source["settings.json"]
        or note["observed"] != source["measurements.json"]
        or note["fit"] != source["training.json"]
        or note["plan"] != source["inputs.json"]
        or grades["picks"] != source["choices.json"]
        or grades["measurements"] != source["evaluation.json"]
        or train["training"] != source["previous.json"]
        or train["tokens"] != source["tokens.json"]
        or train["development"] != source["prior.json"]
        or note["development"] != source["prior.json"]
        or info["coefficient_scale"] != prior["coefficient_scale"]
        or prior["coefficient_scale"] != 100_000_000
        or len(prior["weights"]["neighbors"]) != 336
        or info["estimator"] != digest(Path("src/atompile/tooth_neighbors.py"))
        or info["dataset"] != report["sha256"]
        or info["parameters"] != 331776
        or info["protocol"] != source["settings.json"]
        or info["controls"] != code["actions"]
        or info["inference"] != code["reader"]
        or info["prompt_module"] != digest(Path("src/atompile/launch_repair.py"))
        or any(
            info[k] != cfg[v]
            for k, v in (("base", "backbone"), ("adapter", "adapter"), ("revision", "revision"))
        )
        or len(info["markers"]) != 17
        or info["markers"][-1] != " T="
        or (info["width"], info["prefix_batch"], info["final_batch"]) != (384, 4, 16)
        or run["prefix_plan"] != tokens
        or info["query_offsets"] != tokens["tokens"]["offsets"]
        or info["tokens"] != tokens["tokens"]["vocabulary"]
        or [v["draft"] for v in rows] != plan["drafts"]
        or len(rows) != EACH
        or set(note["runs"]) != set(CASES)
        or note["prompts"]["observed"] != [q["prompt"] for q in rows]
    ):
        raise ValueError("Changed training materials or test prompts")
    cases = {}
    for mode in CASES:
        pair = note["runs"][mode]
        path = folder / "logits" / (mode + ".safetensors")
        if (
            len(pair) != 2
            or pair[0]["scores"] != digest(path)
            or pair[0]["prefix"]["sha256"] != pair[1]["prefix"]["sha256"]
            or pair[0]["prefix"]["plan"] != pair[1]["prefix"]["plan"]
            or checks.stamp(note["prompts"][mode]) != initial["prompts"][mode]
            or any(
                row["mode"] != mode
                or row["source"] != note["source"]
                or row["prefix"]["plan"]["mode"] != mode
                for row in pair
            )
        ):
            raise ValueError("Different hidden states, prompts or prediction files")
        prefix = pair[0]["prefix"]
        cases[mode] = dict(
            prefix=prefix["sha256"], inputs=prefix["plan"]["tokens"]["inputs"], questions=EACH
        )
    found = checks.weights(folder, train, proof, info["paths"])
    replay = dict(
        choices=source["choices.json"],
        cases=cases,
        predictions=READOUTS * PLAYERS,
        logits=READOUTS * WIDTH,
        example=checks.stamp(read(folder / "example.json")),
    )
    methods = grades["cases"]["observed"]["methods"]
    recovery = dict(
        dataset=report["sha256"],
        training=512,
        seeds=checks.SEEDS,
        checks=train["checks"],
        choices=source["choices.json"],
        predictions=25 * READOUTS,
        logits=1272 * READOUTS,
        scores=source["results.json"],
        primary={k: methods[k]["gain"] for k in ("table", "neighbors", "corrected-league", "best")},
    )
    return found, replay, recovery


def dataset_sources(reports, source):
    """Use report identities. The model card is checked against the model alone."""
    names = (
        "inputs",
        "training",
        "measurements",
        "previous",
        "prior",
        "choices",
        "evaluation",
        "results",
    )
    paths = files(reports)
    expected = {paths[name + ".json"].name: source[name + ".json"] for name in names}
    expected["rules-neighbor-repairs.json"] = source["settings.json"]
    return expected


def adapter(folder, reports):
    data = read(reports / "neighbor-repairs-dataset.json")
    release = read(reports / (NAME + "-export.json"))
    proof = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    source = checks.pins(files(reports))
    code = implementation()
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    if (
        receipt["experiment"] != integrity.NEIGHBOR_PLAYERS
        or receipt != proof["model"]
        or not checks.same(folder, source)
        or release["sources"] != source
        or proof["script"] != digest(SCRIPTS / "export_neighbor_players.py")
        or proof["probe"] != digest(SCRIPTS / "hf_probe.py")
        or proof["package"] != code["package"]
        or release["dataset"] != data["sha256"]
        or any(data["sources"].get(k) != pin for k, pin in dataset_sources(reports, source).items())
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
            script=digest(SCRIPTS / "replay_neighbor_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different adapters or activation replay")
    return receipt
