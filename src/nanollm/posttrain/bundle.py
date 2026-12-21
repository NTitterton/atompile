"""Verify that the individual adapter releases came from this exact AtomPile."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from atompile.fetch import digest
from nanollm.replay import Recorded

from .publication import WEIGHTS, load, verify

SPLITS = ("train", "validation", "play", "test")


def exposure(inputs, tables, *, projection=False):
    """Match each cache receipt to one file with the same SHA-256 and row count."""
    seen = []
    for info in inputs:
        sha = info["input"] if projection else info["recipe"]["input_sha256"]
        seen.append((sha, info["rows"]))
    wanted = [(v["sha256"], v["rows"]) for v in tables]
    if (
        not seen
        or Counter(seen) != Counter(wanted)
        or len({k for k, _ in seen}) != len(seen)
        or any(i["rows"] < 1 or i["tokens"] < i["rows"] for i in inputs)
    ):
        raise ValueError("Cache inputs differ from the dataset")
    return dict(
        examples=sum(i["rows"] for i in inputs),
        prompt_tokens=sum(i["tokens"] for i in inputs),
        files=len(seen),
    )


def sources(files, split, *, projection=False):
    keys = [f"data/design/{split}/{name}.parquet" for name in ("gear", "bearing")]
    if not projection:
        keys.append(f"data/design/{split}/drive.parquet")
    if split != "play":
        if split != "test":
            keys.append(f"data/trial_science/{split}/{split}.parquet")
        if not projection:
            keys.append(f"data/continuation_science/{split}/{split}.parquet")
    return [files[key] for key in keys]


def trial(folder, choice, files):
    path = folder / "trial/comparison.json"
    summary = load(path)
    if summary["winner"] != choice["model"] or digest(path) != choice["comparison"]:
        raise ValueError("Wrong model comparison")
    models = {}
    for name, result in summary["models"].items():
        src = folder / "trial" / f"{name}.json"
        data = load(src)
        if (
            digest(src) != result["result_sha256"]
            or data["recipe"]["model"] != name
            or data["mean"] != result["mean"]
        ):
            raise ValueError("Wrong supervised projection")
        stats = {
            split: exposure(
                data["recipe"][split], sources(files, split, projection=True), projection=True
            )
            for split in ("train", "validation")
        }
        if sum(s["prompt_tokens"] for s in stats.values()) != result["prompt_tokens"]:
            raise ValueError("Projection input token counts disagree")
        models[name] = dict(validation=result["mean"], exposure=stats)
    rl = load(folder / "trial/projection-rl.json")
    if (
        rl["recipe"]["origin_sha256"] != summary["models"][choice["model"]]["result_sha256"]
        or {r["seed"]: r["sha256"] for r in rl["seeds"]}.get(choice["projection_seed"])
        != choice["projection_rl"]
    ):
        raise ValueError("Wrong projection league")
    play = exposure(
        rl["recipe"]["self_play"], sources(files, "play", projection=True), projection=True
    )
    return dict(
        winner=summary["winner"],
        models=models,
        play=play,
        duels=sum(s["duels"] for s in rl["seeds"]),
        cloud_usd=summary["cloud_usd"],
    )


def placement(folder, files):
    model = load(folder / "audit.json")
    report = load(folder / "test.json")
    first, second = [load(folder / "training" / p / "recipe.json") for p in ("sft", "rl")]
    if (
        model["task"] != "placement"
        or report["selection"] != model["choice"]
        or any(first[s] != second[s] for s in ("train", "validation", "play", "comparison"))
        or first["comparison"] != model["choice"]["comparison"]
        or first["origin"] != model["choice"]["projection_sft"]
    ):
        raise ValueError("Different placement model or continuation data")
    roles = {
        split: exposure(
            first[split] if split != "test" else report["test_files"], sources(files, split)
        )
        for split in SPLITS
    }
    if (
        roles["test"]["examples"] != report["count"]
        or roles["play"]["examples"]
        * second["settings"]["rl"]["group"]
        * model["training"]["rl"]["epochs"]
        != model["training"]["rl"]["duels"]
    ):
        raise ValueError("Incomplete placement run")
    return model, roles, trial(folder, model["choice"], files)


def assembly(folder, parent, data, dataset):
    model = load(folder / "audit.json")
    report = load(folder / "test.json")
    study = load(data / "provenance/assembly.json")
    first, second = [load(folder / "training" / p / "recipe.json") for p in ("sft", "rl")]
    files = dataset["files"]
    decision = model["choice"]
    evaluation = study["test_recipe"]
    if (
        model["task"] != "assembly"
        or any(model[k] != parent[k] for k in ("base", "revision", "tokenizer_sha256"))
        or not study["complete"]
        or study["decision"] != decision
        or report["choice"] != decision
        or evaluation["choice"] != decision
        or first != study["fitting"]
        or any(first[k] != second[k] for k in ("inputs", "base", "questions", "settings"))
        or first["base"] != parent["choice"]
        or first["origin"] != decision["origin"]
        or first["origin"] != parent["selected_sha256"]
        or report["adapter"] != evaluation["adapter"]
        or digest(folder / "training/locked.json")
        != files["provenance/assembly-inputs/locked.json"]["sha256"]
    ):
        raise ValueError("Assembly release uses a different starting point or test")
    roles = {}
    for role in ("supervision", "play", "validation", "test"):
        partition = "train" if role == "supervision" else role
        base = "provenance/assembly-inputs/" + role
        proof = study["questions"][role]
        count = dataset["counts"]["assembly_prompts"][partition]
        caches = first["inputs"][role] if role != "test" else evaluation["caches"]
        receipt = first["questions"][role] if role != "test" else evaluation["requests"]
        if (
            receipt != files[base + ".json"]["sha256"]
            or proof != load(data / (base + ".json"))
            or proof["sha256"] != files[base + ".parquet"]["sha256"]
            or proof["count"] != count
        ):
            raise ValueError("Archived assembly requests differ")
        roles[partition] = exposure(caches, [dict(sha256=proof["sha256"], rows=count)])
    cfg = study["settings"]
    matches = roles["play"]["examples"] * cfg["rl"]["rivals"] * cfg["rl"]["epochs"]
    if (
        matches != model["training"]["rl"]["duels"]
        or matches * 2 * (1 + cfg["play"]["stresses"])
        != dataset["counts"]["assembly_motion"]["play"]
        or roles["test"]["examples"] != report["requests"]
    ):
        raise ValueError("Incomplete assembly run")
    return model, roles


def library(folder, parent, data, dataset):
    """Tie whole-program tuning to the assembly winner and its exact input prompts."""
    from atompile.library import PROVENANCE

    base = data / "provenance/library"
    meta = load(base / "manifest.json")
    model = load(folder / "audit.json")
    report = load(folder / "test.json")
    decision = model["choice"]
    first, second = [load(folder / "training" / phase / "recipe.json") for phase in ("sft", "rl")]
    sealed = load(base / "forecast.json")
    if (
        model["task"] != "library"
        or any(model[k] != parent[k] for k in ("base", "revision", "tokenizer_sha256"))
        or first["base"] != parent["choice"]
        or first["origin"] != parent["selected_sha256"]
        or decision["origin"] != parent["selected_sha256"]
        or any(first[k] != second[k] for k in ("settings", "tables", "archive", "inputs", "base"))
        or first["tables"] != decision["tables"]
        or first["archive"] != decision["archive"]
        or meta["choice"] != decision
        or sealed["lock"] != decision
        or report["choice"] != decision
        or digest(folder / "library.json") != digest(base / "library.json")
        or digest(folder / "test.json") != digest(base / "report.json")
        or digest(data / "provenance/assembly.json") != meta["source"]
        or digest(base / "protocol.json") != report["protocol"]
        or {name: digest(base / name) for name in PROVENANCE} != meta["provenance"]
    ):
        raise ValueError("Different whole-program model, experiment or assembly origin")
    roles = {}
    for role in ("supervision", "play", "validation", "test"):
        split = "train" if role == "supervision" else role
        name = (
            "provenance/library/test.parquet"
            if role == "test"
            else "provenance/assembly-inputs/" + role + ".parquet"
        )
        caches = [sealed["prefixes"]] if role == "test" else first["inputs"][role]
        table = dict(
            sha256=dataset["files"][name]["sha256"],
            rows=dataset["counts"]["library_prompts"][split],
        )
        roles[split] = exposure(caches, [table])
    games = (
        roles["play"]["examples"]
        * first["settings"]["rl"]["rivals"]
        * first["settings"]["rl"]["epochs"]
    )
    if (
        games != model["training"]["rl"]["duels"]
        or games != dataset["counts"]["library_games"]["play"]
        or dataset["counts"]["library_motion"]["test"] != report["test"]["physical"]
        or any(dataset["counts"][k] != v for k, v in meta["counts"].items())
    ):
        raise ValueError("Incomplete program motions or matches")
    return model, roles


def force(folder, parent, data, dataset):
    model = load(folder / "audit.json")
    report = load(folder / "test.json")
    first, second = [load(folder / "training" / p / "recipe.json") for p in ("sft", "rl")]
    files = dataset["files"]
    selected = model["choice"]
    if (
        model["task"] != "force"
        or selected.get("format") != "local-force-v1"
        or report["selection"] != selected
        or any(model[k] != parent[k] for k in ("base", "revision", "tokenizer_sha256"))
        or first["origin"] != parent["selected_sha256"]
        or selected["source"] != first["origin"]
        or first["parent"] != selected["parent"]
        or first["parent"] != digest(data.parent / "nanollm/training/locked.json")
        or any(first[k] != second[k] for k in ("settings", "inputs", "fit", "parent", "native"))
        or first["fit"] != files["provenance/direction/fit.json"]["sha256"]
        or report["test"] != files["provenance/direction/test.json"]["sha256"]
        or first["native"] != load(data / "provenance/steps/questions.json")
    ):
        raise ValueError("Different force parent or inputs")
    roles = {
        role: exposure(first["inputs"][role], [files[f"data/force_local/{role}/{role}.parquet"]])
        for role in ("train", "validation", "play")
    }
    for k, tables in report["inputs"].items():
        native = k in {"contacts_local", "contacts_file"}
        key = f"data/{k}/diagnostic/{k}.parquet" if native else f"data/force_{k}/test/test.parquet"
        name = k if native else ("test" if k == "local" else "test_cartesian")
        roles[name] = exposure(tables, [files[key]])
        if {r["summary"]["rows"] for r in report["results"][k].values()} != {
            roles[name]["examples"]
        }:
            raise ValueError("Incomplete force evaluation")
    if (
        set(roles)
        != {
            "train",
            "validation",
            "play",
            "test",
            "test_cartesian",
            "contacts_local",
            "contacts_file",
        }
        or roles["play"]["examples"]
        * second["settings"]["rl"]["group"]
        * model["training"]["rl"]["epochs"]
        != model["training"]["rl"]["duels"]
    ):
        raise ValueError("Incomplete force study")
    return model, roles


def revisions(folder, parent, data, dataset):
    model = load(folder / "audit.json")
    report = load(folder / "test.json")
    first, second = [load(folder / "training" / p / "recipe.json") for p in ("sft", "rl")]
    files = dataset["files"]
    selected = model["choice"]
    prefix = "provenance/revision/"
    short = load(data / prefix / "short.json")
    if (
        model["task"] != "revision"
        or selected.get("format") != "drive-revision-v1"
        or report["selection"] != selected
        or any(model[k] != parent[k] for k in ("base", "revision", "tokenizer_sha256"))
        or first["origin"] != parent["selected_sha256"]
        or selected["source"] != first["origin"]
        or first["parent"] != selected["parent"]
        or first["parent"] != digest(data.parent / "nanollm/training/locked.json")
        or any(first[k] != second[k] for k in ("settings", "fit", "parent", "checkpoint"))
        or first["inputs"] != {k: v for k, v in second["inputs"].items() if k != "play"}
        or first["fit"] != files[prefix + "fit.json"]["sha256"]
        or second["league"] != files[prefix + "play.json"]["sha256"]
        or selected != load(data / prefix / "locked.json")
        or report["inputs"]["questions"] != files[prefix + "test.json"]["sha256"]
        or short != dict(**report, config=first["settings"], source=digest(folder / "test.json"))
    ):
        raise ValueError("Different revision parent, test or training data")
    roles = {}
    for role in ("train", "play", "validation"):
        tables = [v for k, v in files.items() if k.startswith(f"data/drive_revisions/{role}/")]
        roles[role] = exposure(second["inputs"][role], tables)
    n = report["summary"]["requests"]
    if (
        roles["play"]["examples"]
        * second["settings"]["rl"]["group"]
        * model["training"]["rl"]["epochs"]
        != model["training"]["rl"]["duels"]
        or dataset["counts"]["revision_requests"]["test"] != n
        or dataset["counts"]["revision_decisions"]["test"] != n * len(report["summary"]["policies"])
        or dataset["counts"]["drive_revisions"]["test"] != 4 * n
        or dataset["counts"]["revision_cycles"]["test"]
        != load(data / prefix / "long.json")["simulations"]
    ):
        raise ValueError("Incomplete feedback policies or cycle tests")
    return model, roles


def check_recordings(source, adapters):
    hashes = {}
    for p in sorted(source.glob("*.json")):
        row = load(p)["observations"]
        key = "assembly" if row["task"] == "assembly" else "placement"
        folder = adapters[key]
        doc = folder / ("assembly.json" if key == "assembly" else "designer.json")
        policy = Recorded.open(p, row["task"], row["request"])
        if (
            row["adapter_sha256"] != digest(doc)
            or row["weights_sha256"] != digest(folder / WEIGHTS)
            or policy.data["checkpoint"] != load(doc)["choice"]["recommended"]
        ):
            raise ValueError("Example predictions use different weights")
        hashes[p.name] = digest(p)
    if not hashes:
        raise ValueError("No recordings")
    return hashes


def optimization(root, models):
    """Count each fitting run once, including epochs after the validation winner."""
    phases = ("sft", "rl")
    fields = ("tokens", "updates", "duels")
    totals = {p: Counter() for p in phases}
    for role, model in models.items():
        receipt = model["training"]
        if role == "commission":
            folder = root / "nanollm-commission/training"
            plan = load(folder / "commission.json")
            history = load(folder / "fit.json")["history"]
            jobs = [(p, f"{p}-{i + 1}") for p in phases for i in range(plan[p]["epochs"])]
            if [h["name"] for h in history] != ["parent", *(s for _, s in jobs)]:
                raise ValueError("Incomplete commissioning history")
            records = [(p, row["training"]) for (p, _), row in zip(jobs, history[1:], strict=True)]
            if any(sum(r[k] for _, r in records) != receipt[k] for k in fields):
                raise ValueError("Changed commissioning totals")
        else:
            records = [(p, receipt[p]) for p in phases]
        for phase, entry in records:
            if (
                any(type(entry[k]) is not int for k in fields)
                or not entry["tokens"] >= entry["updates"] > 0
                or entry["duels"] < 0
                or (phase == "rl") != (entry["duels"] > 0)
            ):
                raise ValueError(f"Invalid optimization counts for {role} {phase}")
            totals[phase].update({k: entry[k] for k in fields})
    return dict(
        scope="Attention adapters. Repeated tokens in training batches count each time. Projection trials, prefix caching and evaluation are separate.",
        adapters=len(models),
        **{p: dict(values) for p, values in totals.items()},
        combined={k: sum(v[k] for v in totals.values()) for k in fields},
    )


def summarize(root: Path, recordings=None):
    data = root / "atompile"
    dataset = load(data / "manifest.json")
    coverage = load(data / "provenance/coverage.json")
    adapters = {"placement": root / "nanollm", "assembly": root / "nanollm-assembly"}
    summaries = {k: verify(path) for k, path in adapters.items()}
    if "idler_motion" in dataset["counts"]:
        path = data / "provenance/idler/report.json"
        recorded = load(path)["predictions"]
        folder = adapters["assembly"]
        if recorded["weights"] != [
            digest(folder / WEIGHTS),
            digest(folder / "assembly.json"),
        ] or any(
            dataset["files"][f"provenance/idler/{tag}.json"]["sha256"] != sha
            for tag, sha in recorded["recordings"].items()
        ):
            raise ValueError("Shared-idler predictions used another assembly adapter")
    p, placement_inputs, comparison = placement(adapters["placement"], dataset["files"])
    a, assembly_inputs = assembly(adapters["assembly"], p, data, dataset)
    for key, rec, inputs in [("placement", p, placement_inputs), ("assembly", a, assembly_inputs)]:
        choice = rec["choice"]
        selected = choice["recommended"]
        scores = load(adapters[key] / "test.json")["results"]
        summaries[key].update(
            selected=selected,
            epoch=choice["alternatives"][selected]["epoch"],
            exposure=inputs,
            training=rec["training"],
            test_scores={m: r["score"] for m, r in scores.items()},
        )
    programs = root / "nanollm-library"
    if programs.exists() or "library_prompts" in dataset["counts"]:
        summary = verify(programs)
        rec, inputs = library(programs, a, data, dataset)
        choice = rec["choice"]
        selected = choice["recommended"]
        scores = load(programs / "test.json")["familiar"]["methods"]
        summary.update(
            selected=selected,
            epoch=choice["alternatives"][selected]["epoch"],
            exposure=inputs,
            training=rec["training"],
            test_scores={k: v["score"] for k, v in scores.items()},
        )
        summaries["library"] = summary
    powered = root / "nanollm-motor"
    if powered.exists() or "powered_prompts" in dataset["counts"]:
        from nanollm.library.motor_release import receipt

        summary = verify(powered)
        rec, inputs = receipt(powered, a, data, dataset, exposure)
        if inputs != summaries["library"]["exposure"]:
            raise ValueError("Motor policies used different prompts or cache sizes")
        choice = rec["choice"]
        selected = choice["recommended"]
        scores = load(powered / "test.json")["results"]["familiar"]["overall"]
        summary.update(
            selected=selected,
            epoch=choice["alternatives"][selected]["epoch"],
            exposure=inputs,
            training=rec["training"],
            test_scores={k: v["credit"] for k, v in scores.items()},
        )
        summaries["motor"] = summary
    forces = root / "nanollm-force"
    if forces.exists():
        summary = verify(forces)
        rec, inputs = force(forces, p, data, dataset)
        choice = rec["choice"]
        selected = choice["recommended"]
        scores = load(forces / "test.json")["results"]["local"]
        summary.update(
            selected=selected,
            epoch=choice["alternatives"][selected]["epoch"],
            exposure=inputs,
            training=rec["training"],
            test_scores={k: stat["summary"]["alignment"] for k, stat in scores.items()},
        )
        summaries["force"] = summary
    revision = root / "nanollm-revision"
    if revision.exists() or "drive_revisions" in dataset["counts"]:
        summary = verify(revision)
        rec, inputs = revisions(revision, p, data, dataset)
        choice = rec["choice"]
        selected = choice["recommended"]
        scores = load(revision / "test.json")["summary"]["policies"]
        summary.update(
            selected=selected,
            epoch=choice["alternatives"][selected]["epoch"],
            exposure=inputs,
            training=rec["training"],
            test_scores={k: v["mean_utility"] for k, v in scores.items()},
        )
        summaries["revision"] = summary
    commissioning = root / "nanollm-commission"
    if commissioning.exists() or "commission_motion" in dataset["counts"]:
        from nanollm.transmission.commission_release import bundle as calibration

        summaries["commission"] = calibration(commissioning, data, dataset, p)
    return dict(
        format="nanollm-bundle-v1",
        base=p["base"],
        revision=p["revision"],
        trial=comparison,
        models=summaries,
        optimization=optimization(root, summaries),
        dataset=dict(
            sha256=digest(data / "manifest.json"),
            files=len(dataset["files"]),
            bytes=sum(r["bytes"] for r in dataset["files"].values()),
            counts=dataset["counts"],
            verified_sources=coverage["verified_sources"],
            complete_sources=coverage["complete_sources"],
            totals=coverage["totals"],
        ),
        recordings=check_recordings(recordings, adapters) if recordings else None,
    )
