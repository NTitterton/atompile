"""Attach the steady-motor adapter to its paired study without replacing either policy."""

from __future__ import annotations

import math

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

from . import physical, powered

read = physical.read


def validate_seal(run, report):
    """Tie a training decision to the forecasts made before any motor test."""
    file = run / "predictions.json"
    seal = read(file)
    if (
        report["version"] != "powered-program-v1"
        or report["plan"] != read(powered.PLAN)
        or seal["plan"] != digest(powered.PLAN)
        or seal["plan"] != report["choice"]["tables"]["plan"]
        or seal["choice"] != report["choice"]
        or seal["adapter"] != report["adapter"]
        or seal["sha256"] != fingerprint(seal["decisions"])
        or len(seal["decisions"]) != 128
        or report["forecasts"] != digest(file)
        or any(
            report["physical"][role]["receipt"] != digest(run / role / "frozen.json")
            for role in (*powered.TRAIN, *powered.TEST)
        )
    ):
        raise ValueError("Wrong motor plan, sealed predictions or test inputs")


def populations(report):
    return (
        ("familiar", 96, report["results"]["familiar"]["overall"]),
        ("reversed", 32, report["results"]["by_mesh"]["S16-S8"]["overall"]),
    )


def check(path, report, sample):
    from . import design, publication

    info = design.metadata(path, model=True)
    choice = info["choice"]
    if (
        report["version"] != "powered-program-v1"
        or report["choice"] != choice
        or "plan" not in choice["tables"]
        or report["adapter"]
        != dict(info["files"], **{"library.json": digest(path / "library.json")})
        or report["training"]["rl"]["duels"] != choice["contests"]["duels"]
        or publication.programs(info, sample) != read(path / "programs.json")
        or report["results"]["primary"]
        != report["results"]["familiar"]["paired"]["powered_vs_prescribed"]["credit"]
    ):
        raise ValueError("Different steady-motor selection, weights, library or results")
    for _, size, arms in populations(report):
        if set(arms) != {
            "powered",
            "prescribed",
            "supervised",
            "self_play",
            "center",
            "fixed",
            "restricted",
            "uniform",
            "oracle",
        } or any(
            r["windows"] != size or r["conditions"] != 4 * size or not 0 <= r["credit"] <= 1
            for r in arms.values()
        ):
            raise ValueError("Missing controls or mismatched powered duty")
    primary = report["results"]["primary"]
    familiar = report["results"]["familiar"]["overall"]
    if not math.isclose(
        primary["difference"],
        familiar["powered"]["credit"] - familiar["prescribed"]["credit"],
        abs_tol=1e-12,
    ):
        raise ValueError("Unmatched motor contrast")


def content(report):
    delta = report["results"]["primary"]
    lo, hi = delta["interval"]
    lines = [
        "| Mesh order | Policy | Work credit | Passes | All four |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, n, arms in populations(report):
        for key, rec in arms.items():
            lines.append(
                f"| {name} | {key.replace('_', ' ')} | {rec['credit']:.4f} | {rec['passes']:g}/{4 * n} | {rec['panels']:g}/{n} |"
            )
    return (
        "nanoLLM · Gears under constant torque",
        "Choose one of 16 five-field gear designs for a steady input torque and a translating output "
        "shaft on a 100 N/m spring. Project the [library](library.json) into the mounting window. "
        "Sum the five field log probabilities for each complete program, then take the largest sum. "
        "Only complete programs from this menu were trained and scored.",
        "nanollm compose examples/briefs/assembly.json my-motor --adapter artifacts/snapshots/v1/nanollm-motor",
        "The powered and prescribed-speed policies start from the same assembly checkpoint and see "
        "identical prompts and 16 choices. This adapter uses new motor-driven targets. Supervision "
        "ranks the 16 options on 6,912 requests. Self-play uses an independent set of 768 requests "
        "and previously measured outcomes for warm starts and cold reversals. Selection uses four "
        "stress conditions on 72 validation requests. Nominal input prompts still include the same "
        "prescribed-speed reference. Both shafts have inertia and the load is viscous.",
        "We measured 96 requests on familiar mesh orders and 32 with the driver and output "
        "exchanged. Each program faced nominal mounting, misalignment, overload and a cold reversal. "
        "Work credit divides delivered work by ideal work, caps the result at one and gives zero "
        "to failures. It differs from energy efficiency. Powered and prescribed are the two "
        "frozen policies tested on this same motor. Uniform averages all 16 options. Oracle selects "
        "after measuring them. "
        f"On familiar orders the powered policy's credit minus prescribed was {delta['difference']:+.4f} "
        f"with a paired 95% interval of [{lo:+.4f}, {hi:+.4f}].",
        lines,
    )


def receipt(folder, parent, data, dataset, exposure):
    """Verify that the two policies had the same menus, origin and input token caches."""
    from atompile.powered import COUNTS, PROOFS

    motor = data / "provenance/powered"
    library = data / "provenance/library"
    inventory = read(motor / "manifest.json")
    model = read(folder / "audit.json")
    report = read(folder / "test.json")
    choice = model["choice"]
    forecasts = read(motor / "predictions.json")
    before = read(library / "forecast.json")
    first, second = (read(folder / "training" / phase / "recipe.json") for phase in ("sft", "rl"))
    if (
        model["task"] != "motor"
        or any(model[k] != parent[k] for k in ("base", "revision", "tokenizer_sha256"))
        or first["base"] != parent["choice"]
        or first["origin"] != parent["selected_sha256"]
        or choice["origin"] != parent["selected_sha256"]
        or any(first[k] != second[k] for k in ("settings", "tables", "archive", "inputs", "base"))
        or first["settings"] != before["config"]
        or choice["archive"] != first["archive"]
        or choice["archive"] != before["lock"]["archive"]
        or choice["tables"] != first["tables"]
        or choice != report["choice"]
        or choice != forecasts["choice"]
        or forecasts["plan"] != choice["tables"]["plan"]
        or forecasts["parent"] != digest(library / "forecast.json")
        or report["forecasts"] != digest(motor / "predictions.json")
        or inventory["parent"] != digest(library / "manifest.json")
        or inventory["parent"] != report["library"]
        or digest(motor / "library.json") != digest(folder / "library.json")
        or digest(motor / "report.json") != digest(folder / "test.json")
        or {k: digest(motor / k) for k in PROOFS} != inventory["proofs"]
        or any(
            report["physical"][role]["receipt"] != digest(motor / role / "frozen.json")
            for role in (*powered.TRAIN, *powered.TEST)
        )
        or any(
            choice["tables"][role] != report["physical"][role]["receipt"] for role in powered.TRAIN
        )
        or inventory["counts"] != COUNTS
        or any(dataset["counts"][k] != v for k, v in COUNTS.items())
        or model["training"]["rl"]["duels"] != COUNTS["powered_games"]["play"]
    ):
        raise ValueError("Mismatched powered model, forecasts, training inputs or physical results")
    roles = {}
    for role in (*powered.TRAIN, "test"):
        split = "train" if role == "supervision" else role
        if role == "test":
            key = "provenance/library/test.parquet"
            caches = [before["prefixes"]]
        else:
            key = f"provenance/assembly-inputs/{role}.parquet"
            caches = first["inputs"][role]
        table = dict(sha256=dataset["files"][key]["sha256"], rows=COUNTS["powered_prompts"][split])
        roles[split] = exposure(caches, [table])
    return model, roles
