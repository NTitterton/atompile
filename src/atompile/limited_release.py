"""Pin the limited corrections and every exported GPT-OSS projection."""

from __future__ import annotations

from pathlib import Path

from . import bounded_choices as q
from . import integrity
from . import pattern_releases as common
from .fetch import digest
from .limited_lookup import CODES, DEFAULT, ROLES, N

M, S = common.MODULES, common.SCRIPTS
read = common.read
NAME = "bounded-players"
MODEL = integrity.BOUNDED_PLAYERS
HOME = DEFAULT
ROOT = Path("reports")


def sources(reports=ROOT):
    return {
        "README.md": Path("cards/bounded-players.md"),
        "settings.json": Path("configs/bounded-chains-3.json"),
        "exchange.json": Path("configs/open-exchange.json"),
        "shims.json": Path("configs/shims.json"),
        **{
            k + ".json": reports / (v + ".json")
            for k, v in {
                "hardware": "two-drives-selection",
                "inputs": "exchange-parents",
                "measurements": "exchange-train",
                "training": "bounded-fit",
                "parent": "single-fit",
                "queries": "single-tokens",
                "choices": "bounded-choices",
                "evaluation": "new-loads",
                "dictionary": "bounded-inputs",
                "menus": "new-wheels",
                "comparison": "chain-players-export",
                "results": "bounded-chains",
            }.items()
        },
    }


def layout():
    return {
        k: "." if k == HOME else f"{branch}/{arm}-{seed}"
        for k, (branch, arm, seed) in ROLES.items()
    }


def hashes(training):
    data = training["run"]
    values = {
        k: data["seeds"][branch][str(seed)]["files"][arm + ".safetensors"]
        for k, (branch, arm, seed) in ROLES.items()
    }
    if len(set(values.values())) != 12:
        raise ValueError("Missing or repeated chain adapter")
    return values


def artifacts():
    """Path in the training or prediction folder paired with the public file."""
    yield "base.safetensors", "logits/base.safetensors"
    for seed in q.b.SEEDS:
        label = f"bounded-{seed}"
        for part in ("scores", "trace"):
            yield f"{label}/{part}.safetensors", f"logits/{label}-{part}.safetensors"
    for name, path in layout().items():
        branch, arm, seed = ROLES[name]
        yield f"{branch}-{seed}/{arm}.safetensors", str(Path(path) / "adapter_model.safetensors")


def assets(training, choices):
    expected = hashes(training)
    run = training["run"]
    result = {"logits/base.safetensors": run["base"]}
    for name, path in layout().items():
        branch, arm, seed = ROLES[name]
        table = run["seeds"][branch][str(seed)]["files"]
        result[str(Path(path) / "adapter_model.safetensors")] = expected[name]
        for part in ("scores", "trace"):
            result[f"logits/{branch}-{seed}-{part}.safetensors"] = table[part + ".safetensors"]
    for k in q.WAYS:
        result[f"logits/{k}.safetensors"] = choices["runs"]["first"]["files"][k]
    return result


def dimensions():
    n, labels = N, CODES
    return dict(
        questions=n,
        codes=labels,
        predictions=n * len(q.WAYS) * (len(q.DESIGNERS) + len(q.TESTERS)),
        logits=labels * sum(q.READS.values()) * len(q.WAYS),
    )


def provenance(info, archive, train, choices, results, pins):
    plan = train["run"]["prefix_plan"]
    rows = dimensions()
    if (
        pins["settings.json"] != q.b.RULES
        or pins["exchange.json"] != q.api.SPEC
        or train["run"]["original"] != pins["parent.json"]
        or info["comparison"] != pins["comparison.json"]
        or info["default"] != HOME
        or info["correction"] != {"scale": q.b.SCALE, "amplitude": q.b.AMP}
        or info["dataset"] != archive["sha256"]
        or info["protocol"] != q.b.RULES
        or info["revision"] != plan["revision"]
        or info["paths"] != layout()
        or info["parameters"] != 331776
        or info["header"] != 127
        or info["marker"] != 6
        or info["tail"] != 9
        or info["words"] != list("ABCDEF01234567")
        or info["tokens"] != [plan["vocabulary"][k] for k in info["words"]]
        or train["run"]["prefix"]["plan"] != plan
        or train["training"] != pins["measurements.json"]
        or train["inventory"] != pins["inputs.json"]
        or train["tokens"] != pins["queries.json"]
        or train["protocol"] != q.b.RULES
        or train["audit"] != digest(M / "bounded_fit.py")
        or train["rows"] != 996
        or choices["fit"] != pins["training.json"]
        or choices["protocol"] != q.b.RULES
        or choices["dictionary"] != pins["dictionary.json"]
        or choices["previous"] != pins["parent.json"]
        or choices["plan"] != pins["menus.json"]
        or results["picks"] != pins["choices.json"]
        or results["protocol"] != q.b.RULES
        or results["loads"] != pins["evaluation.json"]
        or results["plan"] != pins["menus.json"]
        or results["script"] != digest(S / "grade_bounded.py")
        or results["engine"] != digest(Path("src/atompile/bounded_results.py"))
        or choices["distinct"] != rows["codes"]
        or choices["readouts"] != rows["logits"]
        or len(set(choices["ids"])) != rows["questions"]
    ):
        raise ValueError("Different chain data, checkpoint, roles or evaluation")
    for way in q.WAYS:
        saved = choices["answers"][way]
        if (
            set(saved["designers"]) != set(q.DESIGNERS)
            or set(saved["testers"]) != set(q.TESTERS)
            or any(
                len(row) != rows["questions"]
                for kind in ("designers", "testers")
                for row in saved[kind].values()
            )
        ):
            raise ValueError("Missing a submitted chain proposal")


def recovery(training, pins, manifest):
    return dict(
        dataset=manifest,
        training=training["rows"],
        seeds=list(q.b.SEEDS),
        checks=training["checks"],
        choices=pins["choices.json"],
        scores=pins["results.json"],
        **dimensions(),
    )


def adapter(folder, reports):
    release, proof, replay = (
        read(reports / (NAME + "-" + k + ".json")) for k in ("export", "audit", "replay")
    )
    archive = read(reports / "open-exchange-dataset.json")
    status = integrity.verify(folder, sha256=release["model"]["sha256"])
    paths = sources(reports)
    pins = common.pins(paths)
    training, choices, results = [
        read(paths[k + ".json"]) for k in ("training", "choices", "results")
    ]
    cfg = read(folder / "architecture.json")
    provenance(cfg, archive, training, choices, results, pins)
    package = digest(M / "limited_package.py")
    if (
        status["experiment"] != MODEL
        or status != release["model"]
        or status != proof["model"]
        or proof["package"] != package
        or release["package"] != package
        or release["dataset"] != archive["sha256"]
        or not common.same(folder, pins)
        or release["adapters"] != hashes(training)
        or release["sources"] != pins
        or release["reader"] != digest(Path("src/atompile/limited_lookup.py"))
        or release["live"] != digest(M / "limited_player.py")
        or release["code"] != digest(Path(__file__))
        or proof["script"] != digest(S / "export_bounded.py")
        or proof["probe"] != digest(S / "hf_probe.py")
        or proof["tokenizer"] != training["run"]["prefix_plan"]["tokenizer"]
        or proof["targets"] != digest(M / "peft_check.py")
        or proof["loader"] != digest(M / "drive_package.py")
        or proof["recovery"] != recovery(training, pins, archive["sha256"])
        or not common.same(folder, assets(training, choices))
        or set(proof["operators"]) != set(layout())
        or any(
            len(checks) != 4 or any(t["rows"] != 6 for t in checks.values())
            for checks in proof["operators"].values()
        )
        or q.api.fingerprint(read(folder / "codes.json")) != choices["labels"]
    ):
        raise ValueError("Changed chain model, public readouts or replay")
    first = choices["runs"]["first"]
    expected = dict(
        model=status["sha256"],
        comparison=read(paths["comparison.json"])["model"]["sha256"],
        choices=pins["choices.json"],
        package=package,
        script=digest(S / "replay_bounded.py"),
        shared=first["prefix"]["sha256"],
        unshared=first["native_sha256"],
        example=q.api.fingerprint(read(folder / "example.json")),
        **dimensions(),
    )
    if replay != expected:
        raise ValueError("Different chain GPU replay")
    return status
