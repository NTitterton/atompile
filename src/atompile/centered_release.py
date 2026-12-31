"""Check the Centered Players model files against the data manifest and measured replay."""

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
    "nanollm.workshop.centered_fit",
)
PLAY = (
    *CORE,
    "atompile.neighbor_actions",
    "nanollm.workshop.neighbor_players",
    "nanollm.workshop.neighbor_loss",
    "nanollm.workshop.centered_loss",
    "nanollm.workshop.repair_order",
    "atompile.repair_order",
    "atompile.repair_series",
)
NAME = "centered-players"
CASES = ("first", "second", "third")
LENGTHS = (128, 132, 131)
READOUTS = sum(LENGTHS)
PLAYERS = 13
WIDTH = 672
BALLOTS = ("choices.json", "choices-2.json", "choices-3.json")
PANELS = ("measurements.json", "after-1.json", "after-2.json", "evaluation.json")


def files(reports):
    return {
        "README.md": Path("cards/centered-players.md"),
        "settings.json": Path("configs/three-repairs.json"),
        "hardware.json": reports / "two-drives-selection.json",
        "shims.json": Path("configs/shims.json"),
        "inputs.json": reports / "three-repairs-plan.json",
        "training.json": reports / "centered-fit.json",
        "tokens.json": reports / "launch-tokens.json",
        "reference.json": reports / "neighbor-fit.json",
        "previous.json": reports / "launch-training.json",
        "prior.json": reports / "tooth-neighbors.json",
        "results.json": reports / "three-repairs.json",
        **{key: reports / f"three-repairs-starts-{i}.json" for i, key in enumerate(PANELS)},
        **{key: reports / f"three-repairs-choices-{i}.json" for i, key in enumerate(BALLOTS, 1)},
    }


def implementation():
    return dict(
        package=digest(MODULES / "centered_package.py"),
        reader=digest(MODULES / "centered_designer.py"),
        actions=digest(Path("src/atompile/centered_designer.py")),
        reuse=digest(MODULES / "start_package.py"),
        shared=digest(MODULES / "role_io.py"),
        fit=digest(MODULES / "centered_fit.py"),
    )


def gains(grades):
    methods = grades["rounds"][-1]["policies"]
    return {k: v["starts"] - grades["initial"] for k, v in methods.items()}


def match(folder, source):
    grades = read(folder / "results.json")
    train = read(folder / "training.json")
    rows = read(folder / "questions.json")
    if (
        grades["study"] != source["settings.json"]
        or grades["plan"] != source["inputs.json"]
        or grades["choices"] != [source[k] for k in BALLOTS]
        or grades["observations"] != [source[k] for k in PANELS]
        or train["previous_fit"] != source["reference.json"]
        or train["study"] != grades["study"]
        or grades["fit"] != source["training.json"]
        or train["rows"] != 512
        or train["training"] != source["previous.json"]
        or train["tokens"] != source["tokens.json"]
        or train["development"] != source["prior.json"]
        or grades["attempts"] != 3456
        or grades["unique"] != 1534
        or set(rows) != set(CASES)
    ):
        raise ValueError("Different repeated experiment or training files")
    cases = {}
    seen = set()
    for i, key in enumerate(PANELS):
        obs = read(folder / key)
        expected = source[BALLOTS[i - 1]] if i else source["inputs.json"]
        if (
            obs["turn"] != i
            or obs["from_submission"] != expected
            or obs["study"] != grades["study"]
            or obs["plan"] != grades["plan"]
        ):
            raise ValueError("Wrong installation history")
        if not i:
            continue
        case = CASES[i - 1]
        note = read(folder / BALLOTS[i - 1])
        pair = note["runs"]
        n = LENGTHS[i - 1]
        indices = note["words"]
        source_prompt = [q["prompt"] for q in rows[case]]
        if (
            note["study"] != grades["study"]
            or note["plan"] != grades["plan"]
            or note["observed"] != source[PANELS[i - 1]]
            or note["fit"] != grades["fit"]
            or note["previous_fit"] != source["reference.json"]
            or note["attempt"] != i
            or note["actual"] != n
            or len(indices) != n
            or indices != sorted(set(indices))
            or set(indices) & seen
            or [row["draft"] for row in rows[case]] != indices
            or note["prompts"] != checks.stamp(source_prompt)
            or note["stats"]["logits"] != 864 * n
            or len(pair) != 2
            or pair[0]["scores"] != digest(folder / "logits" / (case + ".safetensors"))
            or pair[0]["prefix"]["sha256"] != pair[1]["prefix"]["sha256"]
            or pair[0]["prefix"]["plan"] != pair[1]["prefix"]["plan"]
            or pair[0]["source"] != pair[1]["source"]
            or any(
                run["raw"] != note["payload"]
                or run["observed"] != note["observed"]
                or run["words"] != indices
                or run["prompts"] != note["prompts"]
                for run in pair
            )
        ):
            raise ValueError("Different inputs or repeated predictions")
        seen.update(indices)
        checks.source_check(pair[0]["source"], PLAY)
        prefix = pair[0]["prefix"]
        tokens = prefix["plan"]["tokens"]
        if (
            tokens["unique"] != n
            or tokens["rows"] != ((n + 15) // 16) * 16
            or prefix["plan"]["words"] != checks.stamp(indices)
            or prefix["plan"]["observed"] != note["observed"]
        ):
            raise ValueError("Different final group or prompt record")
        cases[case] = dict(prefix=prefix["sha256"], inputs=tokens["inputs"], questions=n)
    return cases


def layout(folder, report, source, proof, code):
    train = read(folder / "training.json")
    cfg = read(folder / "shims.json")
    prior = read(folder / "prior.json")
    info = read(folder / "architecture.json")
    grades = read(folder / "results.json")
    run = train["run"]
    tokens = read(folder / "tokens.json")["groups"]["train"]
    checks.source_check(run["source"], CORE)
    cases = match(folder, source)
    if (
        info["coefficient_scale"] != prior["coefficient_scale"]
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
    ):
        raise ValueError("Different model or tokenizer settings")
    found = checks.weights(folder, train, proof, info["paths"])
    replay = dict(
        choices=grades["choices"],
        cases=cases,
        predictions=READOUTS * PLAYERS,
        logits=READOUTS * WIDTH,
        example=checks.stamp(read(folder / "example.json")),
    )
    recovery = dict(
        dataset=report["sha256"],
        training=512,
        seeds=checks.SEEDS,
        checks=train["checks"],
        choices=grades["choices"],
        predictions=16 * READOUTS,
        logits=864 * READOUTS,
        scores=source["results.json"],
        primary=gains(grades),
    )
    return found, replay, recovery


def adapter(folder, reports):
    data = read(reports / "repair-paths-dataset.json")
    release = read(reports / (NAME + "-export.json"))
    proof = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    source = checks.pins(files(reports))
    code = implementation()
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    if (
        receipt["experiment"] != integrity.CENTERED_PLAYERS
        or receipt != proof["model"]
        or not checks.same(folder, source)
        or release["sources"] != source
        or proof["script"] != digest(SCRIPTS / "export_centered_players.py")
        or proof["probe"] != digest(SCRIPTS / "hf_probe.py")
        or proof["package"] != code["package"]
        or release["dataset"] != data["sha256"]
        or any(
            data["sources"][path.name] != source[k]
            for k, path in files(reports).items()
            if k != "settings.json"
            and (
                path.name.startswith("three-repairs")
                or k in ("prior.json", "previous.json", "training.json", "reference.json")
            )
        )
        or data["sources"]["rules-three-repairs.json"] != source["settings.json"]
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
            script=digest(SCRIPTS / "replay_centered_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different adapters or activation replay")
    return receipt
