"""Pin the two independent chain designers and every exported GPT-OSS projection."""

from __future__ import annotations

from pathlib import Path

from . import integrity
from . import pattern_releases as common
from . import single_choices as q
from .fetch import digest

M, S = common.MODULES, common.SCRIPTS
read = common.read
NAME = "chain-players"
MODEL = integrity.CHAIN_PLAYERS
HOME = "guided-league-2731503"
ROOT = Path("reports")


def sources(reports=ROOT):
    return {
        "README.md": Path("cards/chain-players.md"),
        "settings.json": Path("configs/single-chains.json"),
        "exchange.json": Path("configs/open-exchange.json"),
        "shims.json": Path("configs/shims.json"),
        **{
            k + ".json": reports / (v + ".json")
            for k, v in {
                "hardware": "two-drives-selection",
                "inputs": "exchange-parents",
                "measurements": "exchange-train",
                "training": "single-fit",
                "queries": "single-tokens",
                "choices": "single-choices",
                "evaluation": "exchange-test",
                "reference": "exchange-choices",
                "orders": "two-orders-choices",
                "baseline": "open-exchange",
                "results": "single-chains",
            }.items()
        },
    }


def layout():
    return {
        k: "." if k == HOME else f"{branch}/{arm}-{seed}"
        for k, (branch, arm, seed) in q.ROLES.items()
    }


def hashes(training):
    data = training["run"]
    values = {
        k: data["seeds"][branch][str(seed)]["files"][arm + ".safetensors"]
        for k, (branch, arm, seed) in q.ROLES.items()
    }
    if len(set(values.values())) != 24:
        raise ValueError("Missing or repeated chain adapter")
    return values


def artifacts():
    """Path in the training or prediction folder paired with the public file."""
    yield "base.safetensors", "logits/base.safetensors"
    for branch in q.task.BRANCHES:
        for seed in q.t.SEEDS:
            label = f"{branch}-{seed}"
            for part in ("scores", "trace"):
                yield f"{label}/{part}.safetensors", f"logits/{label}-{part}.safetensors"
    for name, path in layout().items():
        branch, arm, seed = q.ROLES[name]
        yield f"{branch}-{seed}/{arm}.safetensors", str(Path(path) / "adapter_model.safetensors")


def assets(training, choices):
    expected = hashes(training)
    run = training["run"]
    result = {"logits/base.safetensors": run["base"]}
    for name, path in layout().items():
        branch, arm, seed = q.ROLES[name]
        table = run["seeds"][branch][str(seed)]["files"]
        result[str(Path(path) / "adapter_model.safetensors")] = expected[name]
        for part in ("scores", "trace"):
            result[f"logits/{branch}-{seed}-{part}.safetensors"] = table[part + ".safetensors"]
    for k in q.WAYS:
        result[f"logits/{k}.safetensors"] = choices["runs"]["first"]["files"][k]
    return result


def dimensions():
    n, _, labels, _ = q.task.SHAPE["test"]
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
        pins["settings.json"] != q.task.RULES
        or pins["exchange.json"] != q.api.SPEC
        or archive["choices"] != pins["reference.json"]
        or archive["sources"]["results.json"] != pins["baseline.json"]
        or info["dataset"] != archive["sha256"]
        or info["protocol"] != q.task.RULES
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
        or train["protocol"] != q.task.RULES
        or train["audit"] != digest(M / "single_audit.py")
        or train["rows"] != 996
        or choices["fit"] != pins["training.json"]
        or choices["protocol"] != q.task.RULES
        or choices["tokens"] != pins["queries.json"]
        or choices["inventory"] != pins["inputs.json"]
        or results["choices"] != pins["choices.json"]
        or results["protocol"] != q.task.RULES
        or results["exchange"] != pins["baseline.json"]
        or results["combined"] != pins["orders.json"]
        or results["program"] != digest(S / "grade_single.py")
        or results["comparison"] != digest(Path("src/atompile/single_results.py"))
        or results["drawings"] != rows["questions"]
        or results["trades"] != q.task.SHAPE["test"][3]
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
        seeds=list(q.t.SEEDS),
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
    package = digest(M / "chain_package.py")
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
        or release["reader"] != digest(Path("src/atompile/chain_lookup.py"))
        or release["live"] != digest(M / "chain_player.py")
        or release["code"] != digest(Path(__file__))
        or proof["script"] != digest(S / "export_chains.py")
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
        choices=pins["choices.json"],
        package=package,
        script=digest(S / "replay_chains.py"),
        shared=first["prefix"]["sha256"],
        unshared=first["native_sha256"],
        example=q.api.fingerprint(read(folder / "example.json")),
        **dimensions(),
    )
    if replay != expected:
        raise ValueError("Different chain GPU replay")
    return status
