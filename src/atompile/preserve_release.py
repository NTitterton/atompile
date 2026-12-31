"""Check the Preserve Players model files against the data manifest and measured replay."""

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
    "nanollm.workshop.protected_fit",
    "atompile.protected_starts",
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
    "atompile.protected_choices",
    "nanollm.workshop.protected_players",
)

NAME = "preserve-players"
CASES = ("observed", "shifted", "explicit", "fixed")
CHUNKS = 4
N = 2048
WIDTH = N // CHUNKS
LOGITS = N * (3 * 864 + 264)
LIVE = N * (3 * 672 + 264)
BALLOTS = ("choices.json", "choices.json", "explicit-choices.json", "fixed-choices.json")
ANSWER_FILES = {
    "inputs.json": "protected-drawings.json",
    "measurements.json": "protected-initial.json",
    "evaluation.json": "protected-alternatives.json",
    "choices.json": "protected-choices.json",
    "results.json": "protected-starts.json",
    "reference.json": "centered-fit.json",
    "previous.json": "launch-training.json",
    "prior.json": "tooth-neighbors.json",
    "training.json": "protected-fit.json",
    "learning.json": "protected-training.json",
    "fixed-training.json": "one-challenge-fit.json",
    "fixed-choices.json": "one-challenge-choices.json",
    "fixed-results.json": "one-challenge.json",
    "explicit-choices.json": "keep-every-pass.json",
    "explicit-results.json": "keep-every-pass-result.json",
}
RULES = {
    "settings.json": "protected-starts",
    "fixed-settings.json": "one-challenge",
    "explicit-settings.json": "keep-every-pass",
}


def files(reports):
    return {
        "README.md": Path("cards/preserve-players.md"),
        "hardware.json": reports / "two-drives-selection.json",
        "shims.json": Path("configs/shims.json"),
        "tokens.json": reports / "launch-tokens.json",
        **{k: Path("configs") / (v + ".json") for k, v in RULES.items()},
        **{k: reports / v for k, v in ANSWER_FILES.items()},
    }


def implementation():
    return dict(
        package=digest(MODULES / "preserve_package.py"),
        reader=digest(MODULES / "preserve_designer.py"),
        actions=digest(Path("src/atompile/preserve_designer.py")),
        reuse=digest(MODULES / "start_package.py"),
        shared=digest(MODULES / "role_io.py"),
        fit=digest(MODULES / "protected_fit.py"),
        continuation=digest(MODULES / "one_challenge.py"),
    )


def key(case, j):
    if case not in CASES or type(j) is not int or j not in range(CHUNKS):
        raise ValueError("Unknown Preserve input or group")
    arm = "shifted" if case == "shifted" else "observed"
    return f"{arm}-{j}"


def cases(folder, notes):
    from . import preserve_designer as ui

    bank = read(folder / "questions.json")
    report = read(folder / "measurements.json")
    trials = read(folder / "inputs.json")
    if (
        len(bank) != N
        or [x["draft"] for x in bank] != trials["drafts"]
        or any(q["case"] != "observed" for q in bank)
        or sum(ui.observed(q)["initial"] for q in bank) != report["initial"]
    ):
        raise ValueError("Wrong starting observation")
    record = {}
    for case, note in notes.items():
        messages = [
            ui.question(
                q["draft"],
                bank[(i + int(case == "shifted")) % N]["passed"],
                case if case != "fixed" else "observed",
            )["prompt"]
            for i, q in enumerate(bank)
        ]
        expected = (
            note["prompts"]
            if case == "explicit"
            else report["prompts"]["swapped" if case == "shifted" else "observed"]
        )
        if checks.stamp(messages) != expected or len(note["runs"]) != 2:
            raise ValueError("Different prompt set or number of passes")
        for j in range(CHUNKS):
            group = f"{case}-{j}"
            run, repeat = (row[key(case, j)] for row in note["runs"])
            prefix = run["prefix"]
            plan = prefix["plan"]
            tokens = plan["tokens"]
            if (
                run["scores"] != digest(folder / "logits" / (group + ".safetensors"))
                or run["raw"] != repeat["raw"]
                or run["group"] != repeat["group"]
                or run["group"] != key(case, j)
                or any(prefix[k] != repeat["prefix"][k] for k in ("sha256", "plan"))
                or plan["prompts"] != checks.stamp(messages[WIDTH * j : WIDTH * (j + 1)])
                or plan["study"] != ui.p.PIN
                or tokens["unique"] != WIDTH
                or tokens["rows"] != WIDTH
                or plan["part"]["group"] != run["group"]
            ):
                raise ValueError("Changed scores, execution group or prompt tokens")
            if case == "fixed":
                other = notes["observed"]["runs"][0][key(case, j)]["prefix"]
                if other["sha256"] != prefix["sha256"] or other["plan"] != plan:
                    raise ValueError("Fixed challenge received different states")
            record[group] = dict(prefix=prefix["sha256"], inputs=tokens["inputs"], questions=WIDTH)
    return record


def match(folder, source):
    from . import preserve_designer as ui

    training = read(folder / "training.json")
    fixed = read(folder / "fixed-training.json")
    result = read(folder / "results.json")
    notes = {case: read(folder / name) for case, name in zip(CASES, BALLOTS, strict=True)}
    explicit = read(folder / "explicit-results.json")
    control = read(folder / "fixed-results.json")
    if (
        source["settings.json"] != ui.p.PIN
        or source["explicit-settings.json"] != ui.games.wording.PIN
        or source["fixed-settings.json"] != ui.games.one.PIN
        or result["study"] != ui.p.PIN
        or result["training"] != source["learning.json"]
        or result["plan"] != source["inputs.json"]
        or result["observed"] != source["measurements.json"]
        or result["fit"] != source["training.json"]
        or result["picks"] != source["choices.json"]
        or result["alternatives_report"] != source["evaluation.json"]
        or training["rows"] != 512
        or training["previous_fit"] != source["reference.json"]
        or training["development"] != source["learning.json"]
        or training["tokens"] != source["tokens.json"]
        or training["study"] != ui.p.PIN
        or fixed["original"] != source["training.json"]
        or fixed["study"] != ui.games.one.PIN
        or notes["fixed"]["fit"] != source["fixed-training.json"]
        or notes["fixed"]["primary"] != source["choices.json"]
        or control["primary"] != source["results.json"]
        or control["fixed"] != source["fixed-choices.json"]
        or explicit["original"] != source["choices.json"]
        or explicit["grade"] != source["results.json"]
        or explicit["explicit"] != source["explicit-choices.json"]
        or notes["explicit"]["prior"] != notes["observed"]["priors"]["observed"]
        or notes["explicit"]["rules"] != ui.games.wording.PIN
        or notes["observed"]["reference"] != source["reference.json"]
        or any(
            note["observed"] != result["observed"] or note["plan"] != result["plan"]
            for note in notes.values()
        )
    ):
        raise ValueError("Different protected experiment or training files")
    checks.source_check(training["run"]["source"], CORE)
    checks.source_check(notes["observed"]["encoder"], PLAY)
    checks.source_check(
        fixed["recipe"]["source"], ("nanollm.workshop.one_challenge", "atompile.one_challenge")
    )
    return cases(folder, notes)


def assignments(source):
    return [source[k] for k in ("choices.json", "fixed-choices.json", "explicit-choices.json")]


def fixed_paths():
    return {f"{s}-fixed": f"fixed/{s}" for s in checks.SEEDS}


def extra_weights(folder, fixed, proof, paths):
    if paths != fixed_paths() or set(proof["fixed_operators"]) != set(paths):
        raise ValueError("Different fixed-opponent players")
    found = {}
    for seed in checks.SEEDS:
        item = fixed["run"]["seeds"][str(seed)]
        name = f"{seed}-fixed"
        folder_name = paths[name]
        ops = proof["fixed_operators"][name]
        if (
            not item["control_equal"]
            or item["weights"] != digest(folder / folder_name / "adapter_model.safetensors")
            or item["trace"] != digest(folder / "logits" / f"{seed}-fixed.safetensors")
            or len(ops) != 4
            or any(v["rows"] != 6 for v in ops.values())
            or fixed["checks"][str(seed)]["steps"] != 192
        ):
            raise ValueError("Incorrect fixed-opponent weights or operators")
        found[name] = item["weights"]
    return found


def layout(folder, report, source, proof, code):
    train = read(folder / "training.json")
    cfg = read(folder / "shims.json")
    prior = read(folder / "prior.json")
    info = read(folder / "architecture.json")
    grades = read(folder / "results.json")
    run = train["run"]
    tokens = read(folder / "tokens.json")["groups"]["train"]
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

    constant = read(folder / "fixed-training.json")
    found.update(extra_weights(folder, constant, proof, info["fixed_paths"]))
    replay = dict(
        choices=assignments(source),
        cases=cases,
        predictions=N * (3 * 13 + 4),
        logits=LIVE,
        example=checks.stamp(read(folder / "example.json")),
    )
    recovery = dict(
        dataset=report["sha256"],
        training=512,
        seeds=checks.SEEDS,
        checks=train["checks"],
        fixed=constant["checks"],
        choices=assignments(source),
        predictions=N * (3 * 16 + 4),
        logits=LOGITS,
        scores=source["results.json"],
        wins={k: v["wins"] for k, v in grades["methods"]["observed"].items()},
    )
    return found, replay, recovery


def adapter(folder, reports):
    data = read(reports / "preserve-repairs-dataset.json")
    release = read(reports / (NAME + "-export.json"))
    proof = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    source = checks.pins(files(reports))
    code = implementation()
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    if (
        receipt["experiment"] != integrity.PRESERVE_PLAYERS
        or receipt != proof["model"]
        or not checks.same(folder, source)
        or release["sources"] != source
        or proof["script"] != digest(SCRIPTS / "export_preserve_players.py")
        or proof["probe"] != digest(SCRIPTS / "hf_probe.py")
        or proof["package"] != code["package"]
        or release["dataset"] != data["sha256"]
        or any(data["sources"][v] != source[k] for k, v in ANSWER_FILES.items())
        or any(data["sources"]["rules-" + v + ".json"] != source[k] for k, v in RULES.items())
    ):
        raise ValueError("Changed study, sources or release")
    hashes, expected, work = layout(folder, data, source, proof, code)
    if (
        len(set(hashes.values())) != 15
        or release
        != dict(model=receipt, dataset=data["sha256"], sources=source, adapters=hashes, **code)
        or proof["recovery"] != work
        or replay
        != dict(
            **expected,
            model=receipt["sha256"],
            script=digest(SCRIPTS / "replay_preserve_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different adapters or activation replay")
    return receipt
