"""Verify the Whole Pattern and Tooth Combinations release records on a CPU.

These checks bind published tables to the same predeclared protocols, input
files, adapter tensors and replay digests. Recomputing the numerical evidence
is a separate step, run by each archive's audit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import integrity
from .fetch import digest

BODIES = "small-rim-plan tooth-patterns pattern-inputs pattern-pilot pattern-train pattern-teacher"
ORIGINAL = "pattern-fit pattern-choices pattern-test pattern-checks"
ADDITIONAL = """
combination-inputs combination-controls combination-tokens
combination-fit-physical combination-fit-ranked combination-equilibria
combination-observations combination-choices-physical combination-choices-ranked
"""
BASE = """atompile.pattern_tables atompile.gear_rims nanollm.workshop.rim_drawings
atompile.pattern_costs atompile.whole_pattern atompile.pattern_choices
nanollm.rival.package nanollm.gears.turn_live"""
WHOLE = """atompile.pattern_grids atompile.pattern_results atompile.pattern_strategy
nanollm.workshop.pattern_teacher atompile.pattern_teacher nanollm.workshop.pattern_sweeps
nanollm.workshop.pattern_inputs nanollm.workshop.pattern_report nanollm.workshop.pattern_recheck"""
COMBINED = """
atompile.combination_tables nanollm.workshop.pattern_archive nanollm.workshop.combination_controls
nanollm.workshop.combination_forces nanollm.workshop.combination_report atompile.combination_results
atompile.combination_actions atompile.tooth_combinations atompile.tooth_patterns
"""
MODULES = Path("src/nanollm/workshop")
SCRIPTS = Path("scripts/workshop")
SEEDS = [2731503, 2731504, 2731505]
ROLES = ("league", "tester", "direct", "supervised")


def read(path):
    return json.loads(path.read_bytes())


def stamp(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def pins(paths):
    return {k: digest(v) for k, v in paths.items()}


def scripts(text):
    return pins({k: Path("src") / Path(*k.split(".")).with_suffix(".py") for k in text.split()})


def inventory(combined):
    base = dict(
        rotors=dict(geometry=3),
        edits=dict(geometry=224),
        layouts=dict(size=40, mixed=21),
        excluded=dict(geometry=17619),
        games=dict(train=1024, test=480),
        panels=dict(train=16384, test=16384 if combined else 8192),
        targets=dict(train=1024),
    )
    if combined:
        return dict(**base, decisions=dict(physical=6240, ranked=6240), outcomes=dict(test=13440))
    return dict(**base, decisions=dict(test=6240), outcomes=dict(test=9120), checks=dict(test=32))


def dataset_files(reports, combined):
    names = BODIES.split() + (ADDITIONAL if combined else ORIGINAL).split()
    paths = {name + ".json": reports / (name + ".json") for name in names}
    for path in (
        Path("sources/catalog.json"),
        Path("sources/objects.csv"),
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
    ):
        paths[path.name] = path
    paths["whole-pattern.json"] = Path("configs/whole-pattern.json")
    if combined:
        paths["tooth-combinations.json"] = Path("configs/tooth-combinations.json")
    paths["results.json"] = reports / (
        "tooth-combinations.json" if combined else "whole-pattern.json"
    )
    return paths


def same(folder, expected):
    return all(digest(folder / name) == pin for name, pin in expected.items())


def dataset(folder, reports, record, receipt, *, combined):
    study = "tooth-combinations" if combined else "whole-pattern"
    kind = "combination" if combined else "pattern"
    files = dataset_files(reports, combined)
    source = pins(files)
    src = scripts(BASE + " " + (COMBINED if combined else WHOLE))
    raw = (
        "combination-probes combination-observations combination-logits-physical combination-logits-ranked combination-scores"
        if combined
        else "pattern-logits pattern-checks pattern-grades"
    ).split()
    extra = pins({name + ".json.gz": reports / (name + ".json.gz") for name in raw})
    counts = inventory(combined)
    training = read(files["pattern-train.json"])
    teacher = read(files["pattern-teacher.json"])
    verdict = read(files["results.json"])
    proof = read(reports / (study + "-audit.json"))
    protocol = source[study + ".json"]
    common = dict(
        dataset=receipt["sha256"],
        protocol=protocol,
        counts=counts,
        scripts=src,
        sources=source,
        raw=extra,
        package=digest(MODULES / (kind + "_archive.py")),
    )
    info = {k: v for k, v in common.items() if k != "dataset"}
    ledger = source["pattern-inputs.json"]
    labels = source["pattern-teacher.json"]
    if (
        not same(folder / "provenance", source)
        or read(folder / "manifest.json")["counts"] != counts
        or record["card"] != digest(Path("cards") / (study + ".md"))
        or any(record[k] != v for k, v in receipt.items())
        or any(record[k] != v for k, v in info.items())
        or any(proof[k] != v for k, v in common.items())
        or teacher["spec"] != source["whole-pattern.json"]
        or teacher["ledger"] != ledger
        or training["ledger"] != ledger
        or teacher["training"] != source["pattern-train.json"]
        or training["readings"] != 38016416
        or proof["logits"] != 322560 * (1 + combined)
    ):
        raise ValueError("Different pattern training data, sources or package")
    if combined:
        actions = {k: source["combination-choices-" + k + ".json"] for k in ("physical", "ranked")}
        models = {k: source["combination-fit-" + k + ".json"] for k in actions}
        tables = read(files["combination-equilibria.json"])
        obs = read(files["combination-observations.json"])
        if (
            actions != record["choices"]
            or actions != proof["choices"]
            or actions != verdict["submitted"]
            or verdict["protocol"] != protocol
            or verdict["plan"] != source["combination-inputs.json"]
            or verdict["training"] != source["combination-controls.json"]
            or verdict["models"] != models
            or obs["frozen"] != models
            or verdict["observations"] != source["combination-observations.json"]
            or verdict["tables"] != source["combination-equilibria.json"]
            or obs["tables"] != verdict["tables"]
            or len(tables["rows"]) != 64
            or len(obs["controls"]) != 480
            or verdict["results"] != extra["combination-scores.json.gz"]
            or verdict["rows"] != 480
            or proof["verified"]["training"] != training["readings"]
            or proof["verified"]["probes"] != 49 * (1024 + 480)
            or proof["verified"]["optimal"] != 480
            or proof["verified"]["test"] <= 0
            or proof["comparisons"] != 13440
        ):
            raise ValueError("Different feedback, actions or paired measurements")
    else:
        actions = source["pattern-choices.json"]
        test = read(files["pattern-test.json"])
        direct = read(files["pattern-checks.json"])
        fit = read(files["pattern-fit.json"])
        if (
            any(
                x["choices"] != actions or x["ledger"] != ledger or x["teacher"] != labels
                for x in (record, proof, verdict)
            )
            or verdict["spec"] != protocol
            or verdict["test"] != source["pattern-test.json"]
            or verdict["fit"] != source["pattern-fit.json"]
            or verdict["check"] != source["pattern-checks.json"]
            or verdict["training"] != source["pattern-train.json"]
            or verdict["results"] != extra["pattern-grades.json.gz"]
            or test["seal"] != actions
            or direct["raw"] != extra["pattern-checks.json.gz"]
            or proof["comparisons"] != direct["checks"]["total"]
            or proof["designs"] < 1
            or proof["tiles"] != fit["run"]["tiles"]
            or proof["checked"] != source["results.json"]
            or proof["verified"] != dict(train=training["readings"], test=test["readings"])
        ):
            raise ValueError("Different pattern actions, checks or hindsight costs")


def model_files(reports, combined):
    study, kind = (
        ("tooth-combinations", "combination") if combined else ("whole-pattern", "pattern")
    )
    files = {
        "README.md": Path("cards") / (kind + "-players.md"),
        "settings.json": Path("configs") / (study + ".json"),
        "hardware.json": reports / "two-drives-selection.json",
        "shims.json": Path("configs/shims.json"),
        "measurements.json": reports / "pattern-train.json",
        "inputs.json": reports / (kind + "-inputs.json"),
        "teacher.json": reports / "pattern-teacher.json",
        "results.json": reports / (study + ".json"),
    }
    if combined:
        files.update(
            {
                "game.json": Path("configs/whole-pattern.json"),
                "feedback.json": reports / "combination-controls.json",
                "markers.json": reports / "combination-tokens.json",
                "evaluation.json": reports / "combination-equilibria.json",
                "observations.json": reports / "combination-observations.json",
            }
        )
        for key, sub in (("physical", ""), ("ranked", "ranked/")):
            files[sub + "training.json"] = reports / ("combination-fit-" + key + ".json")
            files[sub + "choices.json"] = reports / ("combination-choices-" + key + ".json")
    else:
        files.update(
            {
                "training.json": reports / "pattern-fit.json",
                "choices.json": reports / "pattern-choices.json",
                "evaluation.json": reports / "pattern-test.json",
            }
        )
    return files


def weights(folder, training, proof, paths):
    run = training["run"]
    scores = folder / "logits"
    ops = proof["operators"]
    expected = {
        f"{s}-{r}": (("." if r == "league" else r) if i == 0 else f"{s}/{r}")
        for i, s in enumerate(SEEDS)
        for r in ROLES
    }
    if (
        paths != expected
        or ops.keys() != expected.keys()
        or any(
            len(checks) != 4 or any(v["rows"] != 6 for v in checks.values())
            for checks in ops.values()
        )
        or proof["tokenizer"] != run["prefix_plan"]["tokenizer"]
        or proof["loader"] != digest(MODULES / "drive_package.py")
        or proof["targets"] != digest(MODULES / "peft_check.py")
        or proof["shared"] != digest(MODULES / "role_io.py")
        or run["base"] != digest(scores / "base.safetensors")
        or set(run["seeds"]) != set(map(str, SEEDS))
    ):
        raise ValueError("Different training base or adapter paths")
    found = {}
    for s in SEEDS:
        files = run["seeds"][str(s)]["files"]
        for k in ("trace", "scores"):
            if digest(scores / f"{s}-{k}.safetensors") != files[k + ".safetensors"]:
                raise ValueError("Different training readouts")
        for role in ROLES:
            name = f"{s}-{role}"
            pin = digest(folder / paths[name] / "adapter_model.safetensors")
            if pin != files[role + ".safetensors"]:
                raise ValueError("Different player weights")
            found[name] = pin
    return found


def source_check(record, required):
    local = {
        "backbone.py",
        "text.py",
        "packed.py",
        "shims.py",
        "blocks.py",
        "cache.py",
        "stream.py",
        "shim_prefix.py",
    }
    if not set(required) <= record.keys() or not local <= record.keys():
        raise ValueError("Missing deployment or training code")
    for name, value in record.items():
        if name in local:
            root = (
                Path("src/nanollm/posttrain")
                if name in ("backbone.py", "text.py", "packed.py")
                else MODULES
            )
            target = root / name
        elif name.startswith(("nanollm.", "atompile.")) and all(
            k.isidentifier() for k in name.split(".")
        ):
            target = Path("src") / Path(*name.split(".")).with_suffix(".py")
        else:
            raise ValueError("Invalid module name")
        if digest(target) != value:
            raise ValueError("Changed training or prediction source")


def layout(folder, key, proof, cfg, manifest, combined):
    train = read(folder / "training.json")
    choices = read(folder / "choices.json")
    info = read(folder / "architecture.json")
    rank = key == "ranked"
    job = train["run"]
    fit = job["prefix_plan"]
    kind = "combination" if combined else "pattern"
    required = [
        "atompile.whole_pattern",
        "nanollm.workshop.pattern_fit",
        "nanollm.workshop.pattern_prefix",
    ]
    if combined:
        required += ["nanollm.workshop.combination_fit", "nanollm.workshop.combination_queries"]
    source_check(job["source"], required)
    source_check(choices["source"], [*required, "nanollm.workshop." + kind + "_players"])
    expected = read(Path("configs/shims.json"))
    if (
        train["rows"] != 1024
        or choices["questions"] != 480
        or choices["picks"]["logits"] != 322560
        or len(choices["picks"]["designs"]) != 10
        or len(choices["picks"]["testers"]) != 3
        or info["dataset"] != manifest
        or info["parameters"] != 331776
        or info["base"] != expected["backbone"]
        or info["revision"] != expected["revision"]
        or info["adapter"] != expected["adapter"]
        or info["protocol"] != cfg["settings.json"]
        or info["width"] != 384
        or info["tokens"] != fit["tokens"]["vocabulary"]
        or info["query_offsets"] != fit["tokens"]["offsets"]
        or len(info["markers"]) != 17
        or info["markers"][-1] != " T="
        or info["prefix_batch"] != 4
        or info["final_batch"] != 16
        or info["prompt_module"]
        != digest(
            Path("src/atompile") / ("tooth_combinations.py" if combined else "whole_pattern.py")
        )
        or info["inference"] != digest(MODULES / (kind + "_player.py"))
        or job["prefix"]["plan"] != fit
        or train["training"] != cfg["measurements.json"]
        or train["teacher"] != cfg["teacher.json"]
        or fit["mode"] != "train"
        or fit["protocol"] != info["protocol"]
        or fit["ledger"] != cfg["inputs.json"]
        or train["audit"] != digest(MODULES / "pattern_audit.py")
    ):
        raise ValueError("Changed 16-tooth encoding or learning problem")
    hashes = weights(folder, train, proof, info["paths"])
    runs = choices["runs"] if combined else [choices["run"]]
    prefix = runs[0]["prefix"]
    plan = prefix["plan"]
    name = "ranked/" if rank else ""
    if combined:
        if (
            len(runs) != 2
            or choices["order"] != key
            or train["order"] != key
            or info["order"] != key
            or info["training_columns"] != "physical"
            or info["deployment_columns"] != key
            or choices["models"][key] != cfg[name + "training.json"]
            or choices["observations"] != cfg["observations.json"]
            or plan["feedback"] != cfg["observations.json"]
            or train["feedback"] != cfg["feedback.json"]
            or train["markers"] != cfg["markers.json"]
            or fit["order"] != key
            or plan["order"] != key
        ):
            raise ValueError("Different probe history or answer order")
    elif choices["fit"] != cfg["training.json"]:
        raise ValueError("Different fitted checkpoint")
    deployment = ("scores", "alternate") if combined else ("scores",)
    for mode, run in zip(deployment, runs, strict=True):
        if (
            run["scores"] != digest(folder / "logits" / (mode + ".safetensors"))
            or run["source"] != choices["source"]
            or run["prefix"]["plan"] != plan
            or run["prefix"]["sha256"] != prefix["sha256"]
            or plan["mode"] != "test"
            or plan["final_batch"] != 16
            or plan["microbatch"] != 4
            or any(plan[k] != fit[k] for k in ("ledger", "tokenizer", "protocol", "revision"))
        ):
            raise ValueError("Changed deployment inputs or raw scores")
    check = dict(
        choices=cfg[name + "choices.json"],
        prefix=prefix["sha256"],
        inputs=plan["tokens"]["inputs"],
        predictions=6240,
        logits=322560,
        example=stamp(read(folder / "example.json")),
    )
    summary = dict(training=1024, checks=train["checks"], choices=cfg[name + "choices.json"])
    if combined:
        check.update(columns=plan["columns"])
        summary.update(logits=322560)
    return hashes, check, summary


def adapter(folder, reports, *, combined):
    kind = "combination" if combined else "pattern"
    study = "tooth-combinations" if combined else "whole-pattern"
    model = kind + "-players"
    release = read(reports / (model + "-export.json"))
    proof = read(reports / (model + "-audit.json"))
    replay = read(reports / (model + "-replay.json"))
    paths = model_files(reports, combined)
    source = pins(paths)
    data = read(reports / (study + "-dataset.json"))
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    implementation = digest(MODULES / (kind + "_package.py"))
    if (
        receipt["experiment"]
        != (integrity.COMBINATION_PLAYERS if combined else integrity.PATTERN_PLAYERS)
        or receipt != release["model"]
        or proof["model"] != receipt
        or release["package"] != implementation
        or proof["package"] != implementation
        or not same(folder, source)
        or release["sources"] != source
        or release["dataset"] != data["sha256"]
        or data["sources"]["results.json"] != source["results.json"]
        or proof["script"] != digest(SCRIPTS / ("export_" + kind + "s.py"))
        or proof["probe"] != digest(SCRIPTS / "hf_probe.py")
    ):
        raise ValueError("Different player release or source")
    used = {}
    traces, stats = {}, {}
    for name in ("physical", "ranked") if combined else ("original",):
        root = folder / "ranked" if name == "ranked" else folder
        ops = proof["operators"][name] if combined else proof
        found, traces[name], stats[name] = layout(root, name, ops, source, data["sha256"], combined)
        used.update({name + "/" + k if combined else k: v for k, v in found.items()})
    if release["adapters"] != used or len(set(used.values())) != len(used):
        raise ValueError("Changed one or more adapters")
    expected = dict(
        package=implementation,
        model=receipt["sha256"],
        questions=480,
        script=digest(SCRIPTS / (kind + "_replay.py")),
    )
    summary = dict(
        dataset=data["sha256"],
        seeds=SEEDS,
        scores=source["results.json"],
        predictions=6240 * (combined + 1),
    )
    if combined:
        modules = scripts("""nanollm.workshop.pattern_package nanollm.workshop.shim_package
            nanollm.workshop.combination_player nanollm.workshop.combination_players
            nanollm.workshop.combination_fit nanollm.workshop.role_io""")
        if release["modules"] != modules:
            raise ValueError("Different combination operators")
        expected.update(layouts=traces, predictions=12480, logits=645120)
        summary.update(layouts=stats, logits=645120)
    else:
        if any(
            release[k] != digest(MODULES / (name + ".py"))
            for k, name in {
                "reader": "pattern_player",
                "common": "shim_package",
                "shared": "role_io",
                "fit": "pattern_fit",
            }.items()
        ):
            raise ValueError("Different pattern operators")
        expected.update(traces["original"])
        summary.update(**stats["original"], logits=322560)
    if proof["recovery"] != summary or replay != expected:
        raise ValueError("Different archive recovery or GPU replay")
    return receipt
