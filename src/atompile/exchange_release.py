"""Bind Open Exchange snapshots to the same candidate list, raw scores and games."""

from __future__ import annotations

from pathlib import Path

from . import integrity
from . import pattern_releases as checks
from .fetch import digest

M, S = checks.MODULES, checks.SCRIPTS
read = checks.read
SOURCES = """atompile.exchange_tables atompile.exchange_choices atompile.exchange_prompt
atompile.exchange_strategy atompile.exchange_results atompile.exchange_panels atompile.open_exchange
nanollm.workshop.exchange_players nanollm.workshop.chain_pairs nanollm.workshop.exchange_jobs
nanollm.workshop.exchange_forces nanollm.workshop.sector_archive nanollm.workshop.body_archive
atompile.sector_tables nanollm.gears.turn_live nanollm.rival.package"""
GEOMETRY = {
    "open_exchange.py": Path("src/atompile/open_exchange.py"),
    "carve.py": Path("src/nanollm/gears/carve.py"),
    **{
        x + ".py": M / (x + ".py")
        for x in (
            "body_cuts",
            "body_limit",
            "body_response",
            "patches",
            "chain_pairs",
            "sector_inputs",
        )
    },
}
SIZES = dict(train=996, test=440)
COUNTS = dict(
    rotors=dict(geometry=3),
    games=SIZES,
    measurements=SIZES,
    coefficients=dict(train=1),
    decisions=dict(test=440),
)


def public_files(reports):
    paths = [
        Path("configs") / (key + ".json")
        for key in ("open-exchange", "sectors", "material-swaps", "shims")
    ]
    paths.extend(
        reports / (key + ".json")
        for key in (
            "sector-menus",
            "ranking-menus",
            "exchange-parents",
            "exchange-train",
            "exchange-test",
            "exchange-tokens",
            "exchange-fit",
            "exchange-choices",
        )
    )
    paths.extend(
        [
            Path("sources/catalog.json"),
            Path("sources/objects.csv"),
            Path("third_party/Diamond_Machine_Parts.LICENSE"),
        ]
    )
    return {p.name: p for p in paths} | {"results.json": reports / "open-exchange.json"}


def model_files(reports):
    return {
        "README.md": Path("cards/exchange-players.md"),
        "settings.json": Path("configs/open-exchange.json"),
        "hardware.json": reports / "two-drives-selection.json",
        "shims.json": Path("configs/shims.json"),
        **{
            key + ".json": reports / ("exchange-" + name + ".json")
            for key, name in {
                "measurements": "train",
                "inputs": "parents",
                "queries": "tokens",
                "training": "fit",
                "choices": "choices",
                "evaluation": "test",
            }.items()
        },
        "results.json": reports / "open-exchange.json",
    }


def sources(items, required):
    geometry = checks.pins(GEOMETRY)
    if any(items.get(k) != v for k, v in geometry.items()):
        raise ValueError("Different carbon substrate or geometry code")
    checks.source_check({k: v for k, v in items.items() if k not in geometry}, required)


def summary(inventory, train, test, orders, submission, verdict):
    for part, loads in (("train", train), ("test", test)):
        counts = inventory["summary"][part]
        n = SIZES[part] - len(counts["skipped"])
        if (
            counts["parents"] != SIZES[part]
            or n <= 0
            or counts["moves"]["total"] != loads["summary"]["moves"]
            or counts["results"]["legal"] != counts["moves"]["total"]
            or loads["stage"] != part
            or loads["summary"]["parents"] != n
            or len(loads["rows"]) != n
            or len({q["id"] for q in loads["rows"]}) != n
            or len(set(counts["skipped"])) != len(counts["skipped"])
            or set(counts["skipped"]).intersection(q["id"] for q in loads["rows"])
            or any(q["moves"] <= 0 for q in loads["rows"])
            or sum(q["moves"] for q in loads["rows"]) != counts["moves"]["total"]
            or loads["summary"]["response_entries"] != 16 * counts["moves"]["total"]
            or not 0 <= loads["max_relative_error"] <= 2e-8
        ):
            raise ValueError("Different eligibility or force inventory")
        for view in ("train",) if part == "train" else ("original", "reverse"):
            plan = orders[view]
            tokens = plan["tokens"]
            if (
                plan["mode"] != view
                or tokens["rows"] != n
                or tokens["trades"] != counts["moves"]["total"]
                or tokens["endpoints"] != counts["legs"]["total"]
                or tokens["queries"] != 192
                or tokens["width"] != 1280
                or plan["microbatch"] != 1
                or plan["final_batch"] != (4 if part == "train" else 1)
            ):
                raise ValueError("Changed player inputs")
    n = test["summary"]["parents"]
    logits = 2 * (10 * inventory["summary"]["test"]["legs"]["total"] + 32 * n)
    if (
        verdict["available"] != n
        or verdict["total"] != 440
        or verdict["trades"] != test["summary"]["moves"]
        or verdict["unresolved"] != test["summary"]["unresolved"]
        or verdict["skipped"] != inventory["summary"]["test"]["skipped"]
        or verdict["primary"]
        != verdict["results"]["original"]["original"]["paired"]["league-supervised"]
        or submission["diagnostics"]["scores"] != logits
        or submission["diagnostics"]["submitted"] != 26 * n
        or submission["ids"] != [q["id"] for q in test["rows"]]
    ):
        raise ValueError("Different player counts or comparison")
    return logits


def dataset(folder, reports, record, receipt):
    paths = public_files(reports)
    refs = checks.pins(paths)
    raw = checks.pins(
        {
            n + ".json.gz": reports / (n + ".json.gz")
            for n in (
                "sector-menus",
                "ranking-menus",
                "exchange-parents",
                "exchange-logits",
                "exchange-grades",
            )
        }
    )
    ident = refs["open-exchange.json"]
    inv = refs["exchange-parents.json"]
    key = refs["exchange-choices.json"]
    proof = read(reports / "open-exchange-audit.json")
    detail = dict(
        protocol=ident,
        choices=key,
        counts=COUNTS,
        package=digest(M / "exchange_archive.py"),
        scripts=checks.scripts(SOURCES),
        sources=refs,
        raw=raw,
    )
    if (
        not checks.same(folder / "provenance", refs)
        or read(folder / "manifest.json")["counts"] != COUNTS
        or any(record[k] != v for k, v in receipt.items())
        or record["card"] != digest(Path("cards/open-exchange.md"))
        or proof["dataset"] != receipt["sha256"]
        or any(record[k] != v or proof[k] != v for k, v in detail.items())
    ):
        raise ValueError("Different source, protocol or archive bytes")
    inputs, train, test, queries, fit, choices = (
        read(paths["exchange-" + k + ".json"])
        for k in ("parents", "train", "test", "tokens", "fit", "choices")
    )
    verdict = read(paths["results.json"])
    if (
        any(r["protocol"] != ident for r in (inputs, train, test, fit, choices, verdict))
        or any(r["inventory"] != inv for r in (train, test, fit, choices, verdict))
        or train["choices"] is not None
        or test["choices"] != key
        or verdict["choices"] != key
        or verdict["observations"] != refs["exchange-test.json"]
        or choices["fit"] != refs["exchange-fit.json"]
        or choices["logits"] != raw["exchange-logits.json.gz"]
        or any(
            r["training"] != refs["exchange-train.json"]
            or r["tokens"] != refs["exchange-tokens.json"]
            for r in (fit, choices)
        )
        or fit["rows"] != train["summary"]["parents"]
        or verdict["scoring"] != digest(Path("src/atompile/exchange_results.py"))
        or verdict["program"] != digest(S / "grade_exchange.py")
    ):
        raise ValueError("Different split, game lock or grader")
    logits = summary(inputs, train, test, queries["orders"], choices, verdict)
    fields = (
        "available",
        "total",
        "skipped",
        "groups",
        "trades",
        "unresolved",
        "primary",
        "same",
        "results",
    )
    if (
        proof["logits"] != logits
        or proof["values"] != sum(r["summary"]["response_entries"] for r in (train, test))
        or proof["result"] != checks.stamp({k: verdict[k] for k in fields})
        or proof["rebuilt"] < sum(SIZES.values())
    ):
        raise ValueError("Different measurements or regraded examples")


def adapter(folder, reports):
    release, proof, replay = (
        read(reports / ("exchange-players-" + kind + ".json"))
        for kind in ("export", "audit", "replay")
    )
    data = read(reports / "open-exchange-dataset.json")
    paths = model_files(reports)
    pins = checks.pins(paths)
    status = integrity.verify(folder, sha256=release["model"]["sha256"])
    implementation = digest(M / "exchange_package.py")
    if (
        release["model"] != status
        or status["experiment"] != integrity.EXCHANGE_PLAYERS
        or proof["model"] != status
        or release["package"] != implementation
        or proof["package"] != implementation
        or release["dataset"] != data["sha256"]
        or data["choices"] != pins["choices.json"]
        or data["sources"]["results.json"] != pins["results.json"]
        or not checks.same(folder, pins)
        or release["sources"] != pins
        or proof["script"] != digest(S / "export_exchange.py")
        or proof["probe"] != digest(S / "hf_probe.py")
        or any(
            release[k] != digest(M / (name + ".py"))
            for k, name in {
                "reader": "exchange_player",
                "fit": "exchange_fit",
                "common": "shim_package",
                "shared": "role_io",
            }.items()
        )
    ):
        raise ValueError("Exchange adapter source mismatch")
    arch = read(folder / "architecture.json")
    train = read(paths["training.json"])
    ledger = read(paths["inputs.json"])
    settings = read(paths["shims.json"])
    orders = read(paths["queries.json"])["orders"]
    choices = read(paths["choices.json"])
    required = [
        "nanollm.workshop.exchange_fit",
        "nanollm.workshop.exchange_prefix",
        "atompile.exchange_strategy",
    ]
    sources(train["run"]["source"], required)
    sources(
        choices["source"],
        [*required, "nanollm.workshop.exchange_players", "atompile.exchange_choices"],
    )
    plan = orders["train"]
    if (
        arch["dataset"] != data["sha256"]
        or arch["base"] != settings["backbone"]
        or arch["revision"] != settings["revision"]
        or arch["protocol"] != pins["settings.json"]
        or arch["adapter"] != settings["adapter"]
        or arch["parameters"] != 331776
        or train["run"]["prefix_plan"] != plan
        or train["run"]["prefix"]["plan"] != plan
        or plan["inventory"] != pins["inputs.json"]
        or choices["fit"] != pins["training.json"]
        or train["audit"] != digest(M / "exchange_audit.py")
        or arch["inference"] != release["reader"]
        or arch["prompt_module"] != digest(Path("src/atompile/exchange_prompt.py"))
        or arch["width"] != 1280
        or arch["queries"] != 192
        or arch["words"] != list("ABCDEF01234567")
        or arch["tokens"] != [plan["tokens"]["vocabulary"][k] for k in arch["words"]]
        or arch["prefix_batch"] != 1
        or arch["final_batch"] != 1
    ):
        raise ValueError("Unexpected exchange readout")
    found = checks.weights(folder, train, proof, arch["paths"])
    if release["adapters"] != found or len(set(found.values())) != 12:
        raise ValueError("Different exchange adapters")
    observed = {}
    for view in ("original", "reverse"):
        first, again = (choices["runs"][phase][view] for phase in ("record", "repeat"))
        a, b = first["prefix"], again["prefix"]
        if (
            any(a[k] != b[k] for k in ("plan", "sha256", "torch", "cuda"))
            or a["plan"] != orders[view]
            or first["sha256"] != digest(folder / "logits" / (view + ".safetensors"))
        ):
            raise ValueError("Different repeat or saved readout")
        observed[view] = dict(
            prefix=a["sha256"],
            inputs=a["plan"]["tokens"]["inputs"],
            positions=a["plan"]["tokens"]["positions"],
        )
    n = len(choices["ids"])
    logits = summary(
        ledger,
        read(paths["measurements.json"]),
        read(paths["evaluation.json"]),
        orders,
        choices,
        read(paths["results.json"]),
    )
    expected = dict(
        model=status["sha256"],
        choices=pins["choices.json"],
        orders=observed,
        questions=2 * n,
        predictions=26 * n,
        logits=logits,
        example=checks.stamp(read(folder / "example.json")),
        package=implementation,
        script=digest(S / "replay_exchange.py"),
    )
    recovered = dict(
        dataset=data["sha256"],
        training=train["rows"],
        seeds=checks.SEEDS,
        checks=train["checks"],
        choices=pins["choices.json"],
        predictions=26 * n,
        logits=logits,
        scores=pins["results.json"],
    )
    if proof["recovery"] != recovered or replay != expected:
        raise ValueError("Different exchange replay or trace")
    return status
