"""Connect the post-v1 research folders to the audits that produced them."""

import argparse
import json
from pathlib import Path

from atompile import integrity, storage
from atompile.fetch import atomic_json, digest


def read(path):
    return json.loads(path.read_bytes())


def full_adapter(folder, reports):
    record = read(reports / "turn-export.json")
    check = integrity.verify(folder, sha256=record["sha256"])
    fields = {
        "README.md": "card",
        "settings.json": "config",
        "selection.json": "selection",
        "example.json": "example",
        "replay.json": "replay",
    }
    refs = {key: record[field] for key, field in fields.items()}
    selection = read(folder / "selection.json")
    scores = read(reports / "full-choices.json")
    opts = [f"full.league.{s}" for s in read(folder / "settings.json")["seeds"]]
    winner = max(opts, key=lambda k: scores["validation_scores"][k]["mean"])
    fits = read(reports / "full-fits.json")
    if (
        check["experiment"] != integrity.FULL_HEAD
        or record["version"] != integrity.FULL_HEAD
        or read(folder / "report.json") != {k: v for k, v in record.items() if k != "sha256"}
        or record["script"] != digest(Path("scripts/turn_export.py"))
        or record["card"] != digest(Path("cards/full-head.md"))
        or record["config"] != digest(Path("configs/full-policy.json"))
        or record["training"] != digest(reports / "full-fits.json")
        or scores["fits"] != record["training"]
        or scores["protocol"] != record["config"]
        or scores["validation"] != digest(reports / "full-validation.json")
        or selection["decisions"] != digest(reports / "full-choices.json")
        or selection["trained"] != fits["fits"][winner]
        or selection["supervised"] != fits["fits"][winner.replace("league", "sft")]
        or not (record["name"] == selection["name"] == scores["selected"] == winner)
        or set(record["files"]) != {"adapter_config.json", "adapter_model.safetensors"}
        or any(digest(folder / k) != v for k, v in (refs | record["files"]).items())
    ):
        raise ValueError("Different Full Turns training or selected model")
    policy = fits["plan"]
    if (
        policy["states"] != digest(reports / "full-states.json")
        or policy["short"] != digest(reports / "full-short.json")
        or policy["cycles"] != digest(reports / "full-train.json")
        or policy["parent"] != digest(reports / "full-fits-short.json")
        or policy["protocol"] != record["config"]
    ):
        raise ValueError("Different training observations")
    replay = read(folder / "replay.json")
    if (
        (replay["rows"], replay["frozen"], replay["vocab"]) != (75, 201013, 201088)
        or replay["states"] != policy["states"]
        or {k: v["requests"] for k, v in replay["roles"].items()}
        != {"train": 4800, "play": 4800, "validation": 384, "test": 960}
        or any(row["changed"] or row["before"] != row["after"] for row in replay["roles"].values())
    ):
        raise ValueError("Changed Full Turns replay")
    controls = {}
    for group, n in (("short", 8), ("scans", 16), ("cycles", 16)):
        report = read(reports / f"heads-{group}.json")
        key = f"controls/turn-{group}-heads.safetensors"
        if (
            report["features"] != policy["states"]
            or digest(Path("weights") / Path(key).name) != report["sha256"]
            or digest(folder / key) != report["sha256"]
            or report["comparisons"] != 960 * n
        ):
            raise ValueError("Changed compact control")
        controls[key] = report["sha256"]
    if controls != record["controls"]:
        raise ValueError("Different control file list")
    return check


def full_dataset(folder, reports, machines, record, check):
    audit = read(reports / "full-audit.json")
    schedule = digest(reports / "full-menu.json")
    origin = folder / "provenance"
    counts = {"train": 4800, "play": 4800, "validation": 384, "test": 960}
    expected = {k: counts for k in ("prompts", "states", "short", "cycles")}
    motions = {"train": 75897, "validation": 27510, "test": 43665}
    if (
        audit["dataset"] != check["sha256"]
        or (audit["questions"], audit["motions"], audit["grades"]) != (10944, 147072, 3283200)
        or record["counts"] != dict(expected, motions=motions)
        or {k: r["motions"] for k, r in audit["splits"].items()} != motions
        or record["schedule"] != schedule
        or record["machines"] != machines
        or record["files"] != check["files"]
        or digest(origin / "full-menu.json") != schedule
        or digest(origin / "full-policy.json") != digest(Path("configs/full-policy.json"))
        or digest(origin / "full-turns.json") != digest(Path("configs/full-turns.json"))
        or any(
            digest(origin / f"full-{s}.json") != digest(reports / f"full-{s}.json")
            for s in ("states", "short", *motions)
        )
    ):
        raise ValueError("Different Full Turns grades, schedule or parent")


def joint_adapter(folder, reports):
    record = read(reports / "joint-head.json")
    receipt = integrity.verify(folder, sha256=record["sha256"])
    inputs = {
        "README.md": Path("cards/joint-head.md"),
        "training.json": reports / "joint-fit.json",
        "settings.json": Path("configs/joint-design.json"),
        "replay.json": reports / "joint-agent.json",
        **{
            f"joint-{k}.safetensors": Path("weights") / f"joint-{k}.safetensors"
            for k in ("suggested", "matched")
        },
    }
    sources = {k: digest(p) for k, p in inputs.items()}
    if record != dict(
        **receipt,
        sources=sources,
        architecture=digest(folder / "architecture.json"),
        example=digest(folder / "example.json"),
        result=digest(reports / "joint-design.json"),
        command=digest(Path("scripts/joint_head.py")),
    ) or any(digest(folder / k) != s for k, s in sources.items()):
        raise ValueError("Unexpected joint selection weights or inputs")
    layout = read(folder / "architecture.json")
    training = read(folder / "training.json")
    replay = read(folder / "replay.json")
    example = read(folder / "example.json")
    study = read(reports / "joint-design.json")
    if (
        receipt["experiment"] != integrity.JOINT_HEAD
        or layout["format"] != integrity.JOINT_HEAD
        or layout["training"] != sources["training.json"]
        or layout["measurement"] != record["result"]
        or layout["frozen"] != digest(reports / "joint-lock.json")
        or replay["lock"] != layout["frozen"]
        or replay["reader"] != digest(Path("src/nanollm/gears/joint_agent.py"))
        or replay["script"] != digest(Path("scripts/check_joint_agent.py"))
        or layout["study"] != sources["settings.json"]
        or layout["primary"] != study["primary"]
        or set(layout["entries"]) != {"suggested", "matched"}
        or set(example) != set(layout["entries"])
    ):
        raise ValueError("Unexpected joint selector version or evaluation")
    for k, r in layout["entries"].items():
        if (
            r["file"] != f"joint-{k}.safetensors"
            or r["sha256"] != sources[r["file"]]
            or r["sha256"] != training["models"][k]["sha256"]
            or r["sha256"] != replay["models"][k]["weights"]
            or replay["models"][k]["locked"] != 896
            or example[k]["index"] != 1
        ):
            raise ValueError("Unexpected portable chooser")
    return receipt


def repair_pair(root, reports, name, source_map, model, model_card, model_sha):
    """Bind the language or geometry policy to its data, analysis and audit."""
    record = read(reports / f"{name}-dataset.json")
    audit = read(reports / f"{name}-audit.json")
    folder = root / name
    origin = folder / "provenance"
    paths = {
        **{f"{k}.json": Path(f"configs/{k}.json") for k in ("rivals", "robust", "joint-design")},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        **source_map,
    }
    inputs = {k: digest(src) for k, src in paths.items()}
    counts = record["dataset"].get("counts", record.get("counts"))
    check = integrity.verify(root / model, sha256=model_sha)
    settings = "rivals.json" if name == "rivals" else "repair-training.json"
    expected = {k: inputs[k] for k in ("selection.json", "results.json")}
    expected.update({"settings.json": inputs[settings], "README.md": model_card})
    if (
        record["sources"] != inputs
        or any(digest(origin / k) != sha for k, sha in inputs.items())
        or record["dataset"]["sha256"] != audit["dataset"]
        or audit["selection"] != inputs["selection.json"]
        or {k: sum(v.values()) for k, v in counts.items()} != audit["counts"]
        or check["experiment"] != integrity.HEADS[model]
        or any(digest(root / model / file) != value for file, value in expected.items())
        or model_card != digest(Path(f"cards/{model}.md"))
    ):
        raise ValueError("Changed machine data, selections or weights")
    return check, record, audit, inputs, counts


def repair_sources(names):
    paths = {f"nanollm.{s}": Path("src/nanollm") / (s.replace(".", "/") + ".py") for s in names}
    return dict(
        protocol=digest(Path("configs/repair-training.json")),
        modules={k: digest(v) for k, v in paths.items()},
    )


def repair_adapter(folder, reports):
    data = read(reports / "repair-export.json")
    tests = read(reports / "repair-peft.json")
    layout = read(reports / "repair-transformers.json")
    files = {
        "repair-training.json": Path("configs/repair-training.json"),
        "repairs.json": Path("configs/repairs.json"),
        "selection.json": reports / "repair-training-selection.json",
        "results.json": reports / "repair-training.json",
        "controls-selection.json": reports / "repairs-selection.json",
        "controls-results.json": reports / "repairs.json",
    }
    receipt, record, audit, inputs, counts = repair_pair(
        folder.parent, reports, "repairs", files, "repair", data["card"], data["model"]["sha256"]
    )
    code = Path("src/nanollm/workshop")
    scripts = [
        "rival.program",
        "rival.session",
        "workshop.traces",
        "workshop.assess",
        "workshop.experience",
        "workshop.evaluations",
        "workshop.evidence",
    ]
    sources = [
        "workshop.adapter",
        "posttrain.decoder",
        "workshop.traces",
        "workshop.head",
        "workshop.supervised",
        "workshop.assess",
        "workshop.compare",
    ]
    if (
        receipt != data["model"]
        or receipt != tests["model"]
        or receipt != layout["model"]
        or layout["reader"] != digest(code / "transformers_policy.py")
        or layout["script"] != digest(Path("scripts/workshop/hf_probe.py"))
        or set(layout["factors"]) != {"league", "sft"}
        or any(len(items) != 10 for items in layout["factors"].values())
        or set(layout["prompts"]) != {"base", "sft", "league"}
        or any(len(rows) != 2 for rows in layout["prompts"].values())
        or data["settings"] != inputs["repair-training.json"]
        or data["selection"] != audit["selection"]
        or data["results"] != inputs["results.json"]
        or data["models"] != read(files["selection.json"])["models"]
        or data["models"] != record["models"]
        or data["models"] != audit["models"]
        or data["sources"] != repair_sources(sources)
        or data["export"] != digest(code / "publication.py")
        or record["scripts"] != repair_sources(scripts)
        or record["package"] != digest(code / "dataset.py")
        or record["card"] != digest(Path("cards/repairs.md"))
        or tests["script"] != digest(code / "peft_check.py")
        or tests["parameters"] != 851776
        or tests["zero_rows"] != 201027
        or audit["controls"] != inputs["controls-selection.json"]
        or counts["decisions"] != {"train": 288}
        or counts["launches"] != {"train": 5760}
        or counts["sessions"] != {"test": 1248}
        or counts["trials"] != {"test": 11520}
    ):
        raise ValueError("Changed repairs archive, GPT-OSS factors or policy choice")
    return receipt


def rivals_adapter(folder, reports):
    data = read(reports / "rivals-dataset.json")
    files = {
        "rivals-targets.json": Path("configs/rivals-targets.json"),
        "label-audit.json": reports / "rivals-targets.json",
        "selection.json": reports / "rivals-selection.json",
        "candidates.json": reports / "rivals-candidates.json",
        "results.json": reports / "rivals.json",
    }
    name = "rival-policies"
    receipt, record, audit, inputs, counts = repair_pair(
        folder.parent,
        reports,
        "rivals",
        files,
        name,
        data["cards"][name],
        data["policies"]["sha256"],
    )
    root = Path("src/nanollm/rival")
    modules = {
        f"{k}.py": digest(root / f"{k}.py")
        for k in ("package", "archive", "checkpoint", "drawings", "endurance", "program")
    }
    modules["examples.py"] = digest(root.parent / "workshop/examples.py")
    if (
        receipt != record["policies"]
        or receipt["sha256"] != audit["model"]
        or record["cards"]["rivals"] != digest(Path("cards/rivals.md"))
        or record["scripts"] != modules
        or record["dataset"]["layout"] != digest(folder.parent / "rivals/provenance/layout.json")
        or audit["analysis"] != inputs["results.json"]
        or audit["primary"] != read(files["results.json"])["primary"]
        or audit["weights"] != digest(folder / "policies.safetensors")
        or read(folder / "architecture.json")["weights"] != audit["weights"]
        or counts["decisions"] != {"train": 2304, "validation": 1152}
        or counts["targets"] != counts["decisions"]
    ):
        raise ValueError("Changed rivals archive, model choices or primary result")
    return receipt


def credit_adapter(folder, reports):
    data = read(reports / "repair-credit-export.json")
    tests = read(reports / "repair-credit-peft.json")
    loaded = read(reports / "repair-credit-transformers.json")
    files = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("repairs", "repair-training", "repair-credit", "repair-readings")
        },
        "selection.json": reports / "repair-credit-selection.json",
        "blind-selection.json": reports / "repair-blind-selection.json",
        "results.json": reports / "repair-credit.json",
        "blind-results.json": reports / "repair-readings.json",
    }
    receipt, record, audit, inputs, counts = repair_pair(
        folder.parent,
        reports,
        "edit-credit",
        files,
        "repair-credit",
        data["card"],
        data["model"]["sha256"],
    )
    code = Path("src/nanollm/workshop")
    scripts = [
        "workshop." + s
        for s in (
            "credit_examples",
            "credit_sessions",
            "credit_test",
            "evaluations",
            "evidence",
            "withhold",
        )
    ]
    sources = [
        "workshop.adapter",
        "posttrain.decoder",
        "workshop.traces",
        "workshop.head",
        "workshop.filtered",
        "workshop.preferences",
        "workshop.credit_test",
    ]
    details = record["layout"]
    other = folder.parent / "edit-credit" / "provenance/layout.json"
    names = {"random", "gain", "preference"}
    if (
        receipt != data["model"]
        or receipt != tests["model"]
        or receipt != loaded["model"]
        or data["settings"] != inputs["repair-credit.json"]
        or digest(folder / "credit.json") != data["settings"]
        or data["selection"] != audit["selection"]
        or data["results"] != inputs["results.json"]
        or data["models"] != read(files["selection.json"])["models"]
        or data["models"] != details["models"]
        or any(
            data["models"]["training"][k] != digest(folder / "training" / (k + ".json"))
            for k in names
        )
        or data["sources"] != repair_sources(sources)
        or data["export"] != digest(code / "credit_publication.py")
        or data["pairs"] != details["pairs"]
        or data["masks"] != digest(reports / "repair-credit-masks.json.gz")
        or record["scripts"] != repair_sources(scripts)
        or record["card"] != digest(Path("cards/edit-credit.md"))
        or record["package"] != digest(code / "credit_archive.py")
        or record["package"] != audit["package"]
        or details != read(other)
        or digest(other) != audit["layout"]
        or audit["blind"] != inputs["blind-selection.json"]
        or audit["blind"] != details["blind"]
        or audit["parents"] != details["parents"]
        or details["parents"]
        != {k: digest(folder.parent / k / "manifest.json") for k in ("rivals", "repairs")}
        or tests["script"] != digest(code / "peft_check.py")
        or tests["parameters"] != 851776
        or tests["zero_rows"] != 201027
        or loaded["reader"] != digest(code / "transformers_policy.py")
        or loaded["script"] != digest(Path("scripts/workshop/hf_probe.py"))
        or set(loaded["factors"]) != names
        or any(len(v) != 10 for v in loaded["factors"].values())
        or set(loaded["prompts"]) != names
        or any(len(v) != 2 for v in loaded["prompts"].values())
        or counts["supervision"] != {"train": 2304}
        or counts["preferences"] != {"train": 288}
        or counts["sessions"] != {"test": 480}
        or counts["trials"] != {"test": 3840}
        or audit["eligible"] != details["eligible"]
        or audit["shared"] != 621
    ):
        raise ValueError("Mismatched supervision and deployment data")
    return receipt


def reset_adapter(folder, reports):
    data = read(reports / "repair-reset-export.json")
    tests = read(reports / "repair-reset-peft.json")
    loaded = read(reports / "repair-reset-transformers.json")
    files = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("repairs", "repair-training", "repair-reset")
        },
        "selection.json": reports / "repair-reset-selection.json",
        "results.json": reports / "repair-reset.json",
        "contrast.json": reports / "repair-reset-contrast.json",
    }
    receipt, record, audit, inputs, counts = repair_pair(
        folder.parent,
        reports,
        "repair-episodes",
        files,
        "repair-reset",
        data["card"],
        data["model"]["sha256"],
    )
    code = Path("src/nanollm/workshop")
    scripts = [
        "workshop." + s
        for s in (
            "episodes",
            "contrast",
            "reset_test",
            "assess",
            "experience",
            "traces",
            "evaluations",
            "evidence",
        )
    ]
    sources = [
        "workshop.adapter",
        "posttrain.decoder",
        "workshop.traces",
        "workshop.head",
        "workshop.episodes",
        "workshop.reset_test",
    ]
    details = record["layout"]
    other = folder.parent / "repair-episodes" / "provenance/layout.json"
    if (
        receipt != data["model"]
        or receipt != tests["model"]
        or receipt != loaded["model"]
        or data["settings"] != inputs["repair-reset.json"]
        or digest(folder / "reset.json") != data["settings"]
        or data["selection"] != audit["selection"]
        or data["results"] != inputs["results.json"]
        or data["models"] != read(files["selection.json"])["models"]
        or data["models"] != details["models"]
        or data["models"]["updates"] != digest(folder / "league.json")
        or data["models"]["updates"] != digest(reports / "repair-reset-league.json")
        or data["sources"] != repair_sources(sources)
        or data["export"] != digest(code / "reset_publication.py")
        or loaded["reader"] != digest(code / "transformers_policy.py")
        or loaded["script"] != digest(Path("scripts/workshop/hf_probe.py"))
        or set(loaded["factors"]) != {"reset"}
        or len(loaded["factors"]["reset"]) != 10
        or set(loaded["prompts"]) != {"reset"}
        or len(loaded["prompts"]["reset"]) != 2
        or audit["layout"] != digest(other)
        or details != read(other)
        or details["repairs"] != read(reports / "repairs-dataset.json")["dataset"]["sha256"]
        or details["repairs"] != audit["repairs"]
        or details["first"] != 96
        or details["stop"] != 192
        or record["scripts"] != repair_sources(scripts)
        or record["package"] != digest(code / "episode_archive.py")
        or record["card"] != digest(Path("cards/repair-episodes.md"))
        or tests["script"] != digest(code / "peft_check.py")
        or tests["parameters"] != 851776
        or tests["zero_rows"] != 201027
        or counts["decisions"] != {"train": 288}
        or counts["launches"] != {"train": 5760}
        or counts["sessions"] != {"test": 288}
        or counts["trials"] != {"test": 3072}
    ):
        raise ValueError("Changed two-round training, deployment study or adapter")
    return receipt


def motor_adapter(folder, reports):
    data = read(reports / "motor-repair-export.json")
    tests = read(reports / "motor-repair-peft.json")
    loaded = read(reports / "motor-repair-transformers.json")
    receipt = integrity.verify(folder, sha256=data["model"]["sha256"])
    files = {
        "settings.json": Path("configs/repair-training.json"),
        "motor.json": Path("configs/motor-league.json"),
        "README.md": Path("cards/motor-repair.md"),
        "league.json": reports / "motor-online.json",
        "selection.json": reports / "motor-edits.json",
        "results.json": reports / "motor-repairs.json",
    }
    code = Path("src/nanollm/workshop")
    sources = [
        "workshop.adapter",
        "posttrain.decoder",
        "rival.program",
        "workshop.head",
        "workshop.motor_game",
        "workshop.motor_play",
        "workshop.motor_live",
    ]
    inputs = {k: digest(p) for k, p in files.items()}
    record = read(reports / "motor-league-dataset.json")
    if (
        receipt != data["model"]
        or receipt != tests["model"]
        or receipt != loaded["model"]
        or receipt["experiment"] != integrity.MOTOR_EDIT
        or data["settings"] != inputs["motor.json"]
        or data["settings"] != record["protocol"]
        or data["selection"] != record["edits"]
        or data["selection"] != inputs["selection.json"]
        or data["results"] != inputs["results.json"]
        or data["card"] != inputs["README.md"]
        or any(digest(folder / k) != v for k, v in inputs.items())
        or data["models"] != read(files["selection.json"])["models"]
        or data["models"]["updates"] != inputs["league.json"]
        or data["models"]["motor"] != digest(folder / "compact/motor.safetensors")
        or data["models"]["motor"] != read(files["league.json"])["adapter"]
        or data["sources"] != repair_sources(sources)
        or data["export"] != digest(code / "motor_publication.py")
        or loaded["reader"] != digest(code / "motor_editor.py")
        or loaded["script"] != digest(Path("scripts/workshop/export_motor.py"))
        or loaded["probe"] != digest(Path("scripts/workshop/hf_probe.py"))
        or set(loaded["factors"]) != {"motor"}
        or len(loaded["factors"]["motor"]) != 10
        or set(loaded["prompts"]) != {"motor"}
        or len(loaded["prompts"]["motor"]) != 1
        or tests["script"] != digest(code / "peft_check.py")
        or tests["parameters"] != 851776
        or tests["zero_rows"] != 201027
    ):
        raise ValueError("Changed torque editor, targets or PEFT weights")
    return receipt


def selection_adapter(folder, reports):
    release = read(reports / "drive-selector-export.json")
    checked = read(reports / "drive-selector-audit.json")
    inputs = {
        "README.md": Path("cards/drive-selector.md"),
        "settings.json": Path("configs/drive-selector.json"),
        "hardware.json": reports / "two-drives-selection.json",
        "training.json": reports / "drive-selector-fit.json",
        "choices.json": reports / "drive-selector-choices.json",
        "results.json": reports / "drive-selector.json",
    }
    pins = {k: digest(p) for k, p in inputs.items()}
    code = Path("src/nanollm/workshop")
    catalog = read(reports / "two-drives-dataset.json")
    fit = read(inputs["training.json"])
    plan = read(inputs["choices.json"])
    results = read(inputs["results.json"])
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    if (
        receipt != release["model"]
        or checked["model"] != receipt
        or receipt["experiment"] != integrity.DRIVE_SELECTOR
        or pins != release["sources"]
        or any(digest(folder / k) != v for k, v in pins.items())
        or release["dataset"] != catalog["sha256"]
        or checked["recovery"]["dataset"] != release["dataset"]
        or checked["recovery"]["replay"] != fit["checks"]
        or checked["recovery"]["requests"] != 48
        or checked["recovery"]["predictions"] != 192
        or checked["recovery"]["panels"] != dict(test=192, refine=24, endurance=32)
        or checked["recovery"]["menus"] != fit["training"]["menus"]
        or checked["recovery"]["questions"] != fit["training"]["options"]
        or len(checked["shapes"]) != 8
        or len(checked["prompts"]) != len(plan["options"])
        or len(plan["choices"]) != 4
        or any(len(v["suffix"]) != 48 for v in plan["choices"].values())
        or checked["tokenizer"] != fit["run"]["tokenizer"]
        or release["package"] != digest(code / "drive_package.py")
        or release["package"] != checked["package"]
        or checked["targets"] != digest(code / "peft_check.py")
        or release["analysis"] != digest(code / "drive_metrics.py")
        or release["reader"] != digest(code / "drive_player.py")
        or checked["script"] != digest(Path("scripts/workshop/export_selector.py"))
        or checked["probe"] != digest(Path("scripts/workshop/hf_probe.py"))
        or pins["settings.json"] != plan["protocol"]
        or pins["settings.json"] != results["protocol"]
        or pins["training.json"] != plan["training"]
        or pins["choices.json"] != results["choices"]
        or pins["hardware.json"] != catalog["selection"]
        or pins["hardware.json"] != plan["selection"]
        or pins["hardware.json"] != results["selection"]
        or pins["hardware.json"] != plan["deployment"]["selection"]
        or digest(folder / "fit-scores.json") != fit["run"]["scores"]
        or digest(folder / "training-trace.json") != fit["run"]["trace"]
        or release["adapters"] != plan["run"]["adapters"]
        or release["adapters"] != fit["run"]["adapters"]
        or set(release["adapters"]) != {"supervised", "direct", "league"}
        or checked["operators"].keys() != release["adapters"].keys()
        or any(
            len(ops) != 4 or any(m["rows"] != 6 for m in ops.values())
            for ops in checked["operators"].values()
        )
    ):
        raise ValueError("Changed selector, commitments, data, weights or loader")
    for name, sub in {"league": ".", "direct": "direct", "supervised": "supervised"}.items():
        if release["adapters"][name] != digest(folder / sub / "adapter_model.safetensors"):
            raise ValueError("Changed selector PEFT weights")
    modules = {
        name: digest(Path("src") / Path(*name.split(".")).with_suffix(".py"))
        for name in (
            "nanollm.workshop.drive_fit",
            "nanollm.workshop.drive_selection",
            "nanollm.workshop.blocks",
            "nanollm.workshop.head",
            "nanollm.workshop.stream",
            "nanollm.workshop.cache",
            "nanollm.posttrain.decoder",
            "nanollm.posttrain.packed",
            "nanollm.posttrain.text",
            "atompile.drive_choices",
        )
    }
    for run in (fit["run"], plan["run"]):
        if (
            run["modules"] != modules
            or run["parameters"] != 331776
            or run["protocol"] != pins["settings.json"]
        ):
            raise ValueError("Different selector implementation or training protocol")
    return receipt


def shim_adapter(folder, reports):
    release = read(reports / "shim-players-export.json")
    verified = read(reports / "shim-players-audit.json")
    inputs = {
        "README.md": Path("cards/shim-players.md"),
        "settings.json": Path("configs/shims.json"),
        "hardware.json": reports / "two-drives-selection.json",
        "measurements.json": reports / "shims-train.json",
        "training.json": reports / "shims-fit.json",
        "choices.json": reports / "shims-choices.json",
        "results.json": reports / "shims.json",
    }
    pins = {k: digest(p) for k, p in inputs.items()}
    code = Path("src/nanollm/workshop")
    catalog = read(reports / "shims-dataset.json")
    fit = read(inputs["training.json"])
    plan = read(inputs["choices.json"])
    cfg = read(inputs["settings.json"])
    results = read(inputs["results.json"])
    layout = read(folder / "architecture.json")
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    roles = ("supervised", "direct", "league", "tester")
    seeds = cfg["fit"]["seeds"]
    paths = {
        f"{s}-{k}": (("." if k == "league" else k) if i == 0 else f"{s}/{k}")
        for i, s in enumerate(seeds)
        for k in roles
    }
    panels = {k: v["count"] for k, v in cfg["panels"].items() if k != "train"}
    recovery = dict(
        dataset=catalog["sha256"],
        examples=fit["rows"],
        games=fit["checks"],
        panels=panels,
        predictions=panels["test"] * (1 + len(paths)),
        choices=pins["choices.json"],
        primary=results["primary"],
    )
    if (
        receipt != release["model"]
        or verified["model"] != receipt
        or receipt["experiment"] != integrity.SHIM_PLAYERS
        or pins != release["sources"]
        or len(seeds) != 3
        or any(digest(folder / k) != v for k, v in pins.items())
        or release["dataset"] != catalog["sha256"]
        or verified["recovery"] != recovery
        or len(plan["scores"]["choices"]) != 13
        or not all(len(v) == panels["test"] for v in plan["scores"]["choices"].values())
        or verified["tokenizer"] != fit["run"]["prefix"]["plan"]["tokenizer"]
        or release["package"] != digest(code / "shim_package.py")
        or release["package"] != verified["package"]
        or verified["targets"] != digest(code / "peft_check.py")
        or verified["loader"] != digest(code / "drive_package.py")
        or release["analysis"] != digest(code / "shim_match.py")
        or release["reader"] != digest(code / "shim_player.py")
        or release["audit"] != digest(code / "shim_audit.py")
        or verified["script"] != digest(Path("scripts/workshop/export_shims.py"))
        or verified["probe"] != digest(Path("scripts/workshop/hf_probe.py"))
        or fit["audit"] != release["audit"]
        or fit["rows"] != cfg["panels"]["train"]["count"]
        or any(
            d["protocol"] != pins["settings.json"] or d["training"] != pins["measurements.json"]
            for d in (plan, fit, results)
        )
        or pins["choices.json"] != results["choices"]
        or pins["hardware.json"] != cfg["selection"]
        or pins["training.json"] != plan["run"]["fit"]
        or results["fit"] != pins["training.json"]
        or release["adapters"].keys() != paths.keys()
        or verified["operators"].keys() != paths.keys()
        or len(set(release["adapters"].values())) != 12
        or layout["paths"] != paths
        or layout["parameters"] != 331776
        or layout["adapter"] != cfg["adapter"]
        or layout["dataset"] != release["dataset"]
        or layout["revision"] != cfg["revision"]
        or layout["prompt_module"] != digest(code / "shim_prefix.py")
        or any(
            len(ops) != 4 or any(m["rows"] != 6 for m in ops.values())
            for ops in verified["operators"].values()
        )
    ):
        raise ValueError("Changed Shims weights, training records, choices or loader")
    logits = folder / "logits"
    for k in ("scores", "alternate"):
        if digest(logits / (k + ".safetensors")) != plan["run"][k]:
            raise ValueError("Changed held-out scores")
    if digest(logits / "base.safetensors") != fit["run"]["base"]:
        raise ValueError("Different base scores")
    for seed in seeds:
        batch = fit["run"]["seeds"][str(seed)]
        for k in ("scores", "trace"):
            if digest(logits / f"{seed}-{k}.safetensors") != batch["files"][k + ".safetensors"]:
                raise ValueError("Changed training records")
        for k in roles:
            name = f"{seed}-{k}"
            pin = release["adapters"][name]
            if pin != batch["files"][k + ".safetensors"] or pin != digest(
                folder / paths[name] / "adapter_model.safetensors"
            ):
                raise ValueError("Changed Shims adapter")
    modules = {
        name: digest(Path("src") / Path(*name.split(".")).with_suffix(".py"))
        for name in (
            "nanollm.workshop.drive_fit",
            "nanollm.workshop.drive_selection",
            "nanollm.workshop.blocks",
            "nanollm.workshop.head",
            "nanollm.workshop.stream",
            "nanollm.workshop.cache",
            "nanollm.posttrain.decoder",
            "nanollm.posttrain.packed",
            "nanollm.posttrain.text",
            "atompile.drive_choices",
            "nanollm.workshop.shim_fit",
            "nanollm.workshop.shim_prefix",
        )
    }
    for run in (fit["run"], plan["run"]):
        if run["source"] != modules or run["protocol"] != pins["settings.json"]:
            raise ValueError("Different Shims implementation or training protocol")
    replay = read(reports / "shim-replay.json")
    proof = dict(policies=13, decisions=13 * panels["test"], logits=92 * panels["test"])
    if replay != dict(
        model=receipt["sha256"],
        choices=pins["choices.json"],
        script=digest(Path("scripts/workshop/replay_shim_players.py")),
        loader=release["package"],
        activations=plan["run"]["prefix"]["sha256"],
        inputs=plan["run"]["prefix"]["plan"]["tokens"]["inputs"],
        rows=panels["test"],
        checks=dict(scores=proof, alternate=proof),
    ):
        raise ValueError("Different prediction replay")
    return receipt


def rebuild_adapter(folder, reports):
    release = read(reports / "rebuild-players-export.json")
    proof = read(reports / "rebuild-players-audit.json")
    sources = {
        "README.md": Path("cards/rebuild-players.md"),
        "settings.json": Path("configs/rebuild.json"),
        "shims.json": Path("configs/shims.json"),
        "hardware.json": reports / "two-drives-selection.json",
        "measurements.json": reports / "rebuild-train.json",
        "training.json": reports / "rebuild-fit.json",
        **{
            k + ".json": reports / ("rebuild-" + k + ".json")
            for k in ("opening", "choices", "screen", "final")
        },
        "results.json": reports / "rebuild.json",
    }
    pins = {name: digest(path) for name, path in sources.items()}
    code = Path("src/nanollm/workshop")
    catalog = read(reports / "rebuild-dataset.json")
    plan = read(sources["settings.json"])
    cfg = read(sources["shims.json"])
    fit, answers, results = [read(sources[k + ".json"]) for k in ("training", "choices", "results")]
    layout = read(folder / "architecture.json")
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    seeds = cfg["fit"]["seeds"]
    roles = ("supervised", "direct", "league", "tester")
    paths = {
        f"{s}-{k}": (("." if k == "league" else k) if i == 0 else f"{s}/{k}")
        for i, s in enumerate(seeds)
        for k in roles
    }
    panels = {k: v["count"] for k, v in plan["panels"].items() if k not in ("train", "opening")}
    n = panels["screen"]
    recovered = dict(
        dataset=catalog["sha256"],
        examples=fit["rows"],
        games=fit["checks"],
        panels=panels,
        predictions=2 * n * (1 + len(paths)),
        decisions=30 * n,
        choices=pins["choices.json"],
        retention=pins["final.json"],
        primary=results["primary"],
    )
    if (
        receipt != release["model"]
        or proof["model"] != receipt
        or receipt["experiment"] != integrity.REBUILD_PLAYERS
        or pins != release["sources"]
        or len(seeds) != 3
        or any(digest(folder / k) != v for k, v in pins.items())
        or release["dataset"] != catalog["sha256"]
        or proof["recovery"] != recovered
        or proof["tokenizer"] != fit["run"]["prefix"]["plan"]["tokenizer"]
        or release["package"] != digest(code / "rebuild_package.py")
        or release["package"] != proof["package"]
        or proof["targets"] != digest(code / "peft_check.py")
        or proof["loader"] != digest(code / "drive_package.py")
        or release["shared"] != digest(code / "role_io.py")
        or proof["shared"] != release["shared"]
        or release["analysis"] != digest(code / "rebuild_report.py")
        or release["reader"] != digest(code / "rebuild_player.py")
        or release["fit"] != digest(code / "rebuild_fit.py")
        or release["common"] != digest(code / "shim_package.py")
        or proof["script"] != digest(Path("scripts/workshop/export_rebuild.py"))
        or proof["probe"] != digest(Path("scripts/workshop/hf_probe.py"))
        or fit["rows"] != plan["panels"]["train"]["count"]
        or pins["hardware.json"] != plan["selection"]
        or release["adapters"].keys() != paths.keys()
        or proof["operators"].keys() != paths.keys()
        or len(set(release["adapters"].values())) != 12
        or layout["paths"] != paths
        or layout["parameters"] != 331776
        or layout["adapter"] != cfg["adapter"]
        or layout["dataset"] != release["dataset"]
        or layout["revision"] != cfg["revision"]
        or layout["prompt_module"] != digest(Path("src/atompile/rebuild_game.py"))
        or layout["inference"] != release["reader"]
        or layout["inference_batch"] != 1
        or layout["width"] != 384
        or layout["training_batch"] != cfg["fit"]["batch"]
        or any(
            len(ops) != 4 or any(m["rows"] != 6 for m in ops.values())
            for ops in proof["operators"].values()
        )
    ):
        raise ValueError("Changed Rebuild players, export sources or operator checks")
    features = rebuild_digests("""
    atompile.drive_choices atompile.rebuild_game atompile.shim_game
    nanollm.posttrain.backbone nanollm.posttrain.decoder nanollm.posttrain.packed nanollm.posttrain.text
    nanollm.rival.league nanollm.workshop.blocks nanollm.workshop.cache nanollm.workshop.drive_fit
    nanollm.workshop.drive_selection nanollm.workshop.head nanollm.workshop.rebuild nanollm.workshop.rebuild_fit
    nanollm.workshop.rebuild_inputs nanollm.workshop.shim_audit nanollm.workshop.shim_fit
    nanollm.workshop.shim_prefix nanollm.workshop.shims nanollm.workshop.stream
    """)
    logits = folder / "logits"
    modes = ("observed", "swapped")
    if (
        digest(logits / "base.safetensors") != fit["run"]["base"]
        or answers["source"] != features
        or fit["run"]["source"] != features
    ):
        raise ValueError("Changed Rebuild prefix code or scores")
    checks = {}
    for mode in modes:
        m = answers[mode]
        prefix = m["run"]["prefix"]
        q = prefix["plan"]
        if (
            m["run"]["source"] != features
            or m["run"]["fit"] != pins["training.json"]
            or m["run"]["scores"] != digest(logits / (mode + ".safetensors"))
            or q["microbatch"] != 1
            or q["final_batch"] != 1
            or q["mode"] != mode
            or len(m["choices"]) != 13
            or any(len(v) != n for v in m["choices"].values())
        ):
            raise ValueError("Different Rebuild deployment scores")
        checks[mode] = dict(
            policies=13,
            decisions=13 * n,
            logits=92 * n,
            activations=prefix["sha256"],
            inputs=q["tokens"]["inputs"],
        )
    for s in seeds:
        files = fit["run"]["seeds"][str(s)]["files"]
        for k in ("scores", "trace"):
            if digest(logits / f"{s}-{k}.safetensors") != files[k + ".safetensors"]:
                raise ValueError("Changed Rebuild training trace")
        for k in roles:
            name = f"{s}-{k}"
            pin = release["adapters"][name]
            if pin != files[k + ".safetensors"] or pin != digest(
                folder / paths[name] / "adapter_model.safetensors"
            ):
                raise ValueError("Changed Rebuild adapter")
    replay = read(reports / "rebuild-players-replay.json")
    if replay != dict(
        model=receipt["sha256"],
        choices=pins["choices.json"],
        script=digest(Path("scripts/workshop/replay_rebuild.py")),
        loader=release["package"],
        inference=release["reader"],
        rows=n,
        checks=checks,
        example=digest(folder / "example.json"),
    ):
        raise ValueError("Different Rebuild prediction replay")
    return receipt


def sector_adapter(folder, reports):
    release = read(reports / "sector-players-export.json")
    proof = read(reports / "sector-players-audit.json")
    sources = {
        "README.md": Path("cards/sector-players.md"),
        "settings.json": Path("configs/sectors.json"),
        "shims.json": Path("configs/shims.json"),
        "hardware.json": reports / "two-drives-selection.json",
        "measurements.json": reports / "sector-train.json",
        "training.json": reports / "sector-fit.json",
        "menus.json": reports / "sector-menus.json",
        "choices.json": reports / "sector-choices.json",
        "evaluation.json": reports / "sector-test.json",
        "results.json": reports / "sectors.json",
    }
    pins = {name: digest(path) for name, path in sources.items()}
    code = Path("src/nanollm/workshop")
    catalog = read(reports / "sectors-dataset.json")
    plan = read(sources["settings.json"])
    cfg = read(sources["shims.json"])
    fit, answers, results = [read(sources[k + ".json"]) for k in ("training", "choices", "results")]
    layout = read(folder / "architecture.json")
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    seeds = cfg["fit"]["seeds"]
    roles = ("supervised", "direct", "league", "tester")
    paths = {
        f"{s}-{k}": (("." if k == "league" else k) if i == 0 else f"{s}/{k}")
        for i, s in enumerate(seeds)
        for k in roles
    }
    n = plan["pools"]["test"]
    recovered = dict(
        dataset=catalog["sha256"],
        examples=fit["rows"],
        games=fit["checks"],
        predictions=2 * n * (1 + len(paths)),
        decisions=31 * n,
        choices=pins["choices.json"],
        primary=results["primary"],
    )
    if (
        receipt != release["model"]
        or proof["model"] != receipt
        or receipt["experiment"] != integrity.SECTOR_PLAYERS
        or pins != release["sources"]
        or len(seeds) != 3
        or any(digest(folder / k) != v for k, v in pins.items())
        or release["dataset"] != catalog["sha256"]
        or proof["recovery"] != recovered
        or proof["tokenizer"] != fit["run"]["prefix"]["plan"]["tokenizer"]
        or release["package"] != digest(code / "sector_package.py")
        or release["package"] != proof["package"]
        or proof["targets"] != digest(code / "peft_check.py")
        or proof["loader"] != digest(code / "drive_package.py")
        or release["shared"] != digest(code / "role_io.py")
        or proof["shared"] != release["shared"]
        or release["analysis"] != digest(Path("src/atompile/sector_results.py"))
        or release["reader"] != digest(code / "sector_player.py")
        or release["fit"] != digest(code / "sector_fit.py")
        or release["common"] != digest(code / "shim_package.py")
        or proof["script"] != digest(Path("scripts/workshop/export_sectors.py"))
        or proof["probe"] != digest(Path("scripts/workshop/hf_probe.py"))
        or fit["rows"] != plan["pools"]["train"]
        or pins["menus.json"] != catalog["menus"]
        or layout["menus"] != catalog["menus"]
        or release["adapters"].keys() != paths.keys()
        or proof["operators"].keys() != paths.keys()
        or len(set(release["adapters"].values())) != 12
        or layout["paths"] != paths
        or layout["parameters"] != 331776
        or layout["adapter"] != cfg["adapter"]
        or layout["dataset"] != release["dataset"]
        or layout["revision"] != cfg["revision"]
        or layout["prompt_module"] != digest(Path("src/atompile/sectors.py"))
        or layout["inference"] != release["reader"]
        or layout["inference_batch"] != 1
        or layout["width"] != 384
        or layout["training_batch"] != cfg["fit"]["batch"]
        or any(
            len(ops) != 4 or any(m["rows"] != 6 for m in ops.values())
            for ops in proof["operators"].values()
        )
    ):
        raise ValueError("Changed Sectors players, export sources or operator checks")
    features = rebuild_digests("""
    atompile.drive_choices atompile.sectors nanollm.posttrain.backbone nanollm.posttrain.decoder
    nanollm.posttrain.packed nanollm.posttrain.text nanollm.rival.league nanollm.workshop.blocks nanollm.workshop.cache
    nanollm.workshop.drive_fit nanollm.workshop.drive_selection nanollm.workshop.head nanollm.workshop.rebuild_fit
    nanollm.workshop.sector_answers nanollm.workshop.sector_fit nanollm.workshop.sector_inputs nanollm.workshop.sector_prefix
    nanollm.workshop.shim_audit nanollm.workshop.shim_fit nanollm.workshop.shim_prefix nanollm.workshop.stream
    """)
    for stem in ("shims", "blocks", "cache", "stream", "shim_prefix", "text", "backbone", "packed"):
        area = "posttrain" if stem in ("text", "backbone", "packed") else "workshop"
        features[stem + ".py"] = digest(Path("src/nanollm") / area / (stem + ".py"))
    logits = folder / "logits"
    modes = ("ordered", "relabelled")
    if (
        digest(logits / "base.safetensors") != fit["run"]["base"]
        or answers["source"] != features
        or fit["run"]["source"] != features
    ):
        raise ValueError("Changed Sectors prefix code or scores")
    checks = {}
    for mode in modes:
        m = answers[mode]
        prefix = m["run"]["prefix"]
        q = prefix["plan"]
        if (
            m["run"]["source"] != features
            or m["run"]["fit"] != pins["training.json"]
            or m["run"]["scores"] != digest(logits / (mode + ".safetensors"))
            or q["microbatch"] != 1
            or q["final_batch"] != 1
            or q["mode"] != mode
            or len(m["choices"]) != 13
            or any(len(v) != n for v in m["choices"].values())
        ):
            raise ValueError("Different Sectors deployment scores")
        checks[mode] = dict(
            policies=13,
            decisions=13 * n,
            logits=92 * n,
            activations=prefix["sha256"],
            inputs=q["tokens"]["inputs"],
        )
    for s in seeds:
        files = fit["run"]["seeds"][str(s)]["files"]
        for k in ("scores", "trace"):
            if digest(logits / f"{s}-{k}.safetensors") != files[k + ".safetensors"]:
                raise ValueError("Changed Sectors training trace")
        for k in roles:
            name = f"{s}-{k}"
            pin = release["adapters"][name]
            if pin != files[k + ".safetensors"] or pin != digest(
                folder / paths[name] / "adapter_model.safetensors"
            ):
                raise ValueError("Changed Sectors adapter")
    replay = read(reports / "sector-players-replay.json")
    if replay != dict(
        model=receipt["sha256"],
        choices=pins["choices.json"],
        script=digest(Path("scripts/workshop/replay_sectors.py")),
        loader=release["package"],
        inference=release["reader"],
        rows=n,
        checks=checks,
        example=digest(folder / "example.json"),
    ):
        raise ValueError("Different Sectors prediction replay")
    return receipt


def ranking_adapter(folder, reports):
    release = read(reports / "ranking-players-export.json")
    proof = read(reports / "ranking-players-audit.json")
    sources = {
        "README.md": Path("cards/ranking-players.md"),
        "settings.json": Path("configs/edit-ranking.json"),
        "shims.json": Path("configs/shims.json"),
        "hardware.json": reports / "two-drives-selection.json",
        "measurements.json": reports / "sector-train.json",
        "training.json": reports / "ranking-fit.json",
        "menus.json": reports / "ranking-menus.json",
        "choices.json": reports / "ranking-choices.json",
        "evaluation.json": reports / "ranking-test.json",
        "results.json": reports / "edit-ranking.json",
    }
    pins = {name: digest(path) for name, path in sources.items()}
    code = Path("src/nanollm/workshop")
    catalog = read(reports / "edit-ranking-dataset.json")
    plan = read(sources["settings.json"])
    cfg = read(sources["shims.json"])
    fit, answers, results = [read(sources[k + ".json"]) for k in ("training", "choices", "results")]
    layout = read(folder / "architecture.json")
    receipt = integrity.verify(folder, sha256=release["model"]["sha256"])
    seeds = cfg["fit"]["seeds"]
    roles = ("supervised", "direct", "league", "tester")
    views = ("plain", "ranked")
    paths = {
        f"{view}.{s}-{k}": str(
            Path("." if view == "plain" else view)
            / (("." if k == "league" else k) if i == 0 else f"{s}/{k}")
        )
        for view in views
        for i, s in enumerate(seeds)
        for k in roles
    }
    n = plan["parents"]
    recovered = dict(
        dataset=catalog["sha256"],
        examples=plan["train"],
        menus=n,
        predictions=39 * n,
        decisions=45 * n,
        active_logits=716 * n,
        choices=pins["choices.json"],
        primary=results["primary"],
    )
    if (
        receipt != release["model"]
        or proof["model"] != receipt
        or receipt["experiment"] != integrity.RANKING_PLAYERS
        or pins != release["sources"]
        or len(seeds) != 3
        or any(digest(folder / k) != v for k, v in pins.items())
        or release["dataset"] != catalog["sha256"]
        or proof["recovery"] != recovered
        or proof["tokenizer"] != fit["views"]["plain"]["run"]["prefix_plan"]["tokenizer"]
        or release["package"] != digest(code / "ranking_package.py")
        or release["package"] != proof["package"]
        or proof["targets"] != digest(code / "peft_check.py")
        or proof["loader"] != digest(code / "drive_package.py")
        or release["shared"] != digest(code / "shim_package.py")
        or release["analysis"] != digest(Path("src/atompile/ranking_results.py"))
        or release["reader"] != digest(code / "ranking_player.py")
        or release["fit"] != digest(code / "ranking_fit.py")
        or proof["script"] != digest(Path("scripts/workshop/export_ranking.py"))
        or proof["probe"] != digest(Path("scripts/workshop/hf_probe.py"))
        or pins["menus.json"] != catalog["menus"]
        or layout["menus"] != catalog["menus"]
        or release["adapters"].keys() != paths.keys()
        or proof["operators"].keys() != paths.keys()
        or len(set(release["adapters"].values())) != 24
        or layout["paths"] != paths
        or layout["parameters"] != 331776
        or layout["adapter"] != cfg["adapter"]
        or layout["dataset"] != release["dataset"]
        or layout["revision"] != cfg["revision"]
        or layout["prompt_module"] != digest(Path("src/atompile/edit_ranking.py"))
        or layout["inference"] != release["reader"]
        or layout["inference_batch"] != 1
        or layout["width"] != 208
        or layout["training_batch"] != cfg["fit"]["batch"]
        or layout["requests_per_menu"] != 6
        or layout["baseline"] != plan["original_model"]
        or layout["primary"] != "plain.2731503-league"
        or any(
            len(ops) != 4 or any(m["rows"] != 6 for m in ops.values())
            for ops in proof["operators"].values()
        )
    ):
        raise ValueError("Changed ranking players, export sources or operator checks")
    features = rebuild_digests("""
    atompile.drive_choices atompile.sectors atompile.edit_ranking nanollm.posttrain.backbone nanollm.posttrain.decoder
    nanollm.posttrain.packed nanollm.posttrain.text nanollm.rival.league nanollm.workshop.blocks nanollm.workshop.cache
    nanollm.workshop.drive_fit nanollm.workshop.drive_selection nanollm.workshop.head nanollm.workshop.rebuild_fit
    nanollm.workshop.sector_answers nanollm.workshop.sector_fit nanollm.workshop.sector_inputs nanollm.workshop.sector_prefix
    nanollm.workshop.shim_audit nanollm.workshop.shim_fit nanollm.workshop.shim_prefix nanollm.workshop.stream
    nanollm.workshop.ranking_fit nanollm.workshop.ranking_menus nanollm.workshop.ranking_prefix
    """)
    for stem in ("shims", "blocks", "cache", "stream", "shim_prefix", "text", "backbone", "packed"):
        area = "posttrain" if stem in ("text", "backbone", "packed") else "workshop"
        features[stem + ".py"] = digest(Path("src/nanollm") / area / (stem + ".py"))
    inference = features | rebuild_digests("""
        atompile.ranking_choices atompile.sector_results nanollm.workshop.regrow_players
        nanollm.workshop.ranking_players nanollm.workshop.role_io
    """)
    if answers["source"] != inference or fit["source"] != features:
        raise ValueError("Changed ranking prefix code")
    checks = {}
    for view in ("original", *views):
        run = answers["runs"][view]
        prefix = run["prefix"]
        q = prefix["plan"]
        if (
            run["source"] != inference
            or run["fit"] != pins["training.json"]
            or run["scores"] != digest(folder / "logits" / (view + ".safetensors"))
            or q["microbatch"] != (1 if view == "original" else 6)
            or q["final_batch"] != 1
            or q.get("view", q.get("mode")) != view
            or len(answers["views"][view]["choices"]) != 13
            or any(len(v) != n for v in answers["views"][view]["choices"].values())
        ):
            raise ValueError("Different ranking deployment scores")
        checks[view] = dict(
            policies=13,
            decisions=13 * n,
            logits=(92 if view == "original" else 312) * n,
            orders_verified=(0 if view == "original" else 720 * n),
            activations=prefix["sha256"],
            inputs=q["tokens"]["inputs"],
        )
    for view in views:
        logits = (folder if view == "plain" else folder / view) / "logits"
        job = fit["views"][view]["run"]
        if (
            job["source"] != features
            or job["prefix_plan"]["view"] != view
            or job["base"] != digest(logits / "base.safetensors")
            or fit["views"][view]["rows"] != plan["train"]
        ):
            raise ValueError("Different ranking training run")
        for s in seeds:
            files = job["seeds"][str(s)]["files"]
            for k in ("scores", "trace"):
                if digest(logits / f"{s}-{k}.safetensors") != files[k + ".safetensors"]:
                    raise ValueError("Changed ranking training trace")
            for k in roles:
                name = f"{view}.{s}-{k}"
                pin = release["adapters"][name]
                if pin != files[k + ".safetensors"] or pin != digest(
                    folder / paths[name] / "adapter_model.safetensors"
                ):
                    raise ValueError("Changed ranker weights")
    replay = read(reports / "ranking-players-replay.json")
    if replay != dict(
        model=receipt["sha256"],
        reference=plan["original_model"],
        choices=pins["choices.json"],
        script=digest(Path("scripts/workshop/ranking_replay.py")),
        source=digest(code / "ranking_replay.py"),
        loader=release["package"],
        inference=release["reader"],
        rows=n,
        checks=checks,
        example=digest(folder / "example.json"),
    ):
        raise ValueError("Different ranking prediction replay")
    return receipt


def adapter(folder, name, reports, machines, robust):
    if name == "preserve-players":
        from atompile import preserve_release

        return preserve_release.adapter(folder, reports)
    if name == "support-players":
        from atompile import support_release

        return support_release.adapter(folder, reports)
    if name == "bridge-players":
        from atompile import bridge_release

        return bridge_release.adapter(folder, reports)
    if name == "sign-players":
        from atompile import sign_release

        return sign_release.adapter(folder, reports)
    if name == "inspection-players":
        from atompile import inspection_release

        return inspection_release.adapter(folder, reports)
    if name == "brake-players":
        from atompile import brake_release

        return brake_release.adapter(folder, reports)
    if name == "shuffled-players":
        from atompile import permutation_release

        return permutation_release.adapter(folder, reports)
    if name == "separate-players":
        from atompile import separate_release

        return separate_release.adapter(folder, reports)
    if name == "centered-players":
        from atompile import centered_release

        return centered_release.adapter(folder, reports)
    if name == "neighbor-players":
        from atompile import neighbor_release

        return neighbor_release.adapter(folder, reports)
    if name == "start-players":
        from atompile import start_release

        return start_release.adapter(folder, reports)
    if name == "bounded-players":
        from atompile import limited_release

        return limited_release.adapter(folder, reports)
    if name == "reply-designers":
        from atompile import reply_release

        return reply_release.adapter(folder, reports)
    if name == "chain-players":
        from atompile import chain_release

        return chain_release.adapter(folder, reports)
    if name == "exchange-players":
        from atompile import exchange_release

        return exchange_release.adapter(folder, reports)
    if name == "feedback-designers":
        from atompile import feedback_releases

        return feedback_releases.adapter(folder, reports)
    if name == "pair-designers":
        from atompile import pair_releases

        return pair_releases.adapter(folder, reports)
    if name == "tooth-repairers":
        from atompile import repair_releases

        return repair_releases.adapter(folder, reports)
    if name == "combination-players":
        from atompile import pattern_releases

        return pattern_releases.adapter(folder, reports, combined=True)
    if name == "pattern-players":
        from atompile import pattern_releases

        return pattern_releases.adapter(folder, reports, combined=False)
    if name == "ranking-players":
        return ranking_adapter(folder, reports)
    if name == "sector-players":
        return sector_adapter(folder, reports)
    if name == "rebuild-players":
        return rebuild_adapter(folder, reports)
    if name == "shim-players":
        return shim_adapter(folder, reports)
    if name == "drive-selector":
        return selection_adapter(folder, reports)
    if name == "motor-repair":
        return motor_adapter(folder, reports)
    if name == "repair-reset":
        return reset_adapter(folder, reports)
    if name == "repair-credit":
        return credit_adapter(folder, reports)
    if name == "rival-policies":
        return rivals_adapter(folder, reports)
    if name == "repair":
        return repair_adapter(folder, reports)
    if name == "joint-head":
        return joint_adapter(folder, reports)
    if name == "full-head":
        return full_adapter(folder, reports)
    study = name.removesuffix("-head")
    ref = reports / (study + "-study.json")
    result = read(ref)
    if (
        result["version"] != integrity.HEADS[name]
        or result["cfg"]["machines"] != machines
        or result["cfg"]["labels"] != robust
        or digest(ref) != digest(folder / "report.json")
        or digest(reports / (study + "-replay.json")) != digest(folder / "replay.json")
        or digest(folder / "selection.json") != result["selection"]
        or read(folder / "settings.json") != result["cfg"].get("protocol", result["cfg"])
        or set(result["export"]["files"]) != {"adapter_config.json", "adapter_model.safetensors"}
        or any(digest(folder / k) != v for k, v in result["export"]["files"].items())
        or (folder / "README.md").read_bytes() != Path("cards", name + ".md").read_bytes()
    ):
        raise ValueError("Different selection, training inputs or checked adapter weights")
    return integrity.verify(folder, sha256=digest(folder / "manifest.json"))


def bevel_dataset(folder, reports, record, receipt):
    origin = folder / "provenance"
    audit = read(reports / "bevel-audit.json")
    counts = read(folder / "manifest.json")["counts"]
    source = digest(origin / "sources.json")
    inputs = read(origin / "sources.json")
    if record != dict(
        **receipt,
        counts=counts,
        sources=source,
        cad=read(origin / "bevel.json")["source"],
        reader=digest(Path("src/nanollm/bevel/data.py")),
        command=digest(Path("scripts/bevel_package.py")),
    ):
        raise ValueError("Changed right-angle package")
    if (
        audit
        != dict(
            **receipt,
            bearing_paths=audit["bearing_paths"],
            registrations=sum(counts["bearings"].values()),
            winner=read(reports / "bevel-selection.json")["winner"],
            motors=506,
            transfer=512,
            sources=source,
            script=digest(Path("scripts/check_bevel.py")),
        )
        or not 900 <= audit["bearing_paths"] <= audit["registrations"]
        or counts["bearings"]["train"] != 31104
        or sum(counts["motors"].values()) != 506
        or sum(counts["transfer"].values()) != 512
        or inputs["transfer"]["archive"] != digest(reports / "bevel-transfer-runs.json.gz")
        or counts["sites"] != {"train": 10092}
        or counts["bonds"] != {"train": 14810}
        or counts["supports"] != {"train": 8192}
        or counts["designs"] != {"train": 2592}
        or any(
            digest(origin / k) != digest(Path("configs") / k)
            for k in ("bevel.json", "bevel-motor.json", "bevel-transfer.json")
        )
        or any(
            digest(origin / f"bevel-{k}.json") != digest(reports / f"bevel-{k}.json")
            for k in ("shortlist", "selection", "checks", "motor-check")
        )
        or inputs["motors"]["archive"] != digest(reports / "bounded-bevel-runs.json.gz")
        or set(inputs["bearings"])
        != {"training", "validation", "testing", "diagnostic", "cold", "duration", "refinement"}
        or any(
            p
            != {
                "source": digest(reports / f"bevel-{s}.json"),
                "archive": digest(reports / f"bevel-{s}.json.gz"),
            }
            or p["source"] != digest(origin / f"bevel-{s}.json")
            for s, p in inputs["bearings"].items()
        )
    ):
        raise ValueError("Different bearing game or motor comparison")


def edited_dataset(folder, reports, record, receipt):
    audit = read(reports / "edited-fields-audit.json")
    scans = read(reports / "joint-scans.json")
    forecasts = read(reports / "joint-forecasts.json")
    counts = read(folder / "manifest.json")["counts"]
    inputs = [
        Path("sources/catalog.json"),
        Path("sources/objects.csv"),
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
        Path("configs/joint-design.json"),
        reports / "joint-menu.json",
        Path("configs/robust.json"),
        reports / "joint-scans.json",
        reports / "joint-stock.json",
        reports / "joint-forecasts.json",
    ]
    if record != dict(
        **receipt,
        counts=counts,
        sources={p.name: digest(p) for p in inputs},
        reader=digest(Path("src/nanollm/gears/edited_fields.py")),
        command=digest(Path("scripts/edited_fields_package.py")),
        card=digest(Path("cards/edited-fields.md")),
    ) or any(digest(folder / "provenance" / p.name) != digest(p) for p in inputs):
        raise ValueError("Changed drawings, stationary fields or forecasts")
    sizes = {"train": 8, "validation": 2, "test": 5}
    if (
        counts
        != dict(
            programs={"train": 15},
            sites={"train": 149268},
            bonds={"train": 227214},
            fields={k: n * 9172800 for k, n in sizes.items()},
            estimates={k: n * 15180 for k, n in sizes.items()},
        )
        or {k: audit[k] for k in receipt} != receipt
        or audit["counts"] != counts
        or audit["audit"] != digest(Path("scripts/check_edited_fields.py"))
        or audit["drawings"] != 16
        or audit["files_digest"] != scans["content"]
        or audit["samples"] != scans["poses"]
        or audit["samples"] != 137592000
        or audit["slabs"] != 1125
        or audit["recalculated"] != 3375
        or not 0 <= audit["peak_scaled_moment_residual"] <= audit["limit"] == 2e-6
        or not (audit["atol"] == audit["rtol"] == 1e-5)
        or audit["estimates"] != forecasts["observations"]
        or forecasts["sha256"] != digest(Path("examples/drive/joint-estimates.parquet"))
        or forecasts["scans"] != digest(reports / "joint-scans.json")
        or forecasts["repeated_stock"] != digest(reports / "joint-stock.json")
    ):
        raise ValueError("Unexpected edited field contents or checks")


def flex_dataset(folder, reports, record, receipt):
    origin = folder / "provenance"
    audit = read(reports / "bevel-flex-audit.json")
    impl = read(reports / "bevel-flex-replay.json")
    source = digest(reports / "bevel-flex-runs.json.gz")
    counts = read(folder / "manifest.json")["counts"]
    table = read(reports / "bevel-flex.json")
    n = table["all_poses"]["measured"]
    if n % 2:
        raise ValueError("Both supports must have a common starting state")
    facts = dict(starts=387, settled=n, archive=source, force_vectors=(n + n // 2) * 10092)
    if (
        record
        != dict(
            **receipt,
            **facts,
            counts=counts,
            command=digest(Path("scripts/bevel_flex_package.py")),
            reader=digest(Path("src/nanollm/bevel/relaxed.py")),
        )
        or audit != dict(**receipt, **facts, script=digest(Path("scripts/check_bevel_flex.py")))
        or impl["dataset"] != record["sha256"]
        or impl["states"] != 387 + n
        or impl["components"] != 3 * facts["force_vectors"]
        or impl["check"] != digest(Path("scripts/recompute_flex.py"))
        or impl["potential"] != read(origin / "bevel-flex-plan.json")["potential"]
        or max(impl["max_force_ev_a"], impl["max_energy_ev"]) > 2e-6
        or table["archive"] != source
        or digest(origin / "bevel-flex-runs.json.gz") != source
        or table != read(origin / "bevel-flex.json")
        or counts
        != {
            "contacts": {"test": 774},
            "states": {"test": 387 + n},
            "sites": {"test": 10092},
            "bonds": {"test": 14810},
        }
    ):
        raise ValueError("Different relaxation conditions or force audit")


def control_dataset(folder, reports, record, receipt):
    source = folder / "provenance"
    counts = read(folder / "manifest.json")["counts"]
    checks = read(reports / "bevel-control-audit.json")
    score = read(reports / "bevel-control.json")
    files = read(source / "sources.json")
    plan = digest(source / "bevel-control.json")
    facts = dict(**receipt, protocol=plan, sources=digest(source / "sources.json"))
    phases = ("train", "validation", "test", "repeat", "duration")
    counts_by_stage = counts["launches"]
    labels = read(source / "bevel-control-validation.json")["roles"]
    if (
        plan != digest(Path("configs/bevel-control.json"))
        or score["protocol"] != plan
        or labels != score["roles"]
        or record
        != dict(
            **facts,
            counts=counts,
            command=digest(Path("scripts/bevel_control_package.py")),
            reader=digest(Path("src/nanollm/bevel/control_data.py")),
        )
        or checks
        != dict(
            **facts,
            paths=sum(counts_by_stage.values()),
            training=5184,
            roles=labels,
            table=score["table"],
            command=digest(Path("scripts/check_bevel_control.py")),
        )
        or counts_by_stage["train"] != 5184
        or set(counts_by_stage) != set(phases)
        or counts["programs"] != {"train": 81, "control": 1}
        or counts["installations"] != {"train": 16, "validation": 16, "test": 64}
        or digest(source / "outcomes.json") != digest(reports / "bevel-control.json")
        or score["table"] != digest(reports / "bevel-control.csv")
        or set(score["records"]) != set(phases)
        or set(files) != set(phases)
    ):
        raise ValueError("Changed capped motor report or tables")
    for stage in phases:
        p = "bevel-control-" + stage
        entry = files[stage]
        actual = digest(reports / (p + ".json.gz"))
        expected = dict(table=actual, measurements=entry["results"])
        if stage in phases[:2]:
            expected["decision"] = digest(reports / (p + ".json"))
            if expected["decision"] != digest(source / (p + ".json")):
                raise ValueError("Changed capped-motor strategy")
        if (
            score["records"][stage] != expected
            or entry["archive"] != actual
            or entry["plan"]["count"] != counts_by_stage[stage]
            or entry["plan"]["protocol"] != plan
        ):
            raise ValueError("Mismatched torque panel")


def cold_dataset(folder, reports, record, receipt):
    p = folder / "provenance"
    counts = read(folder / "manifest.json")["counts"]
    audit = read(reports / "cold-starts-audit.json")
    sources = read(p / "sources.json")
    measured = counts["starts"]
    if (
        record
        != dict(
            **receipt,
            counts=counts,
            sources=digest(p / "sources.json"),
            command=digest(Path("scripts/cold_package.py")),
            reader=digest(Path("src/nanollm/transmission/cold.py")),
        )
        or audit["reader"] != digest(Path("scripts/check_cold.py"))
        or any(audit[k] != v for k, v in receipt.items())
        or set(counts) != {"starts", "pairs"}
        or measured
        != dict(train=3492, validation=306, test=512, repeat=512, duration=80, duration_repeat=80)
        or measured != {k: 2 * v for k, v in counts["pairs"].items()}
        or audit["unique_training_pairs"] != 1737
        or set(audit["games"]) != {"parallel", "opposed", "index"}
        or audit["installations"]
        != dict(train=9, validation=33, test=64, repeat=64, duration=16, duration_repeat=16)
        or set(sources) != {"bidirectional", "tooth-index"}
        or digest(p / "tooth-static.json") != digest(reports / "tooth-static.json")
    ):
        raise ValueError("Changed paired launch tables or game")
    for name, n in (("bidirectional", 3856), ("tooth-index", 1126)):
        result = read(reports / f"{name}.json")
        check = audit["studies"][name]
        locked = read(reports / f"{name}-choice.json")
        if (
            digest(p / f"{name}-choice.json") != digest(reports / f"{name}-choice.json")
            or result != read(p / f"{name}-outcomes.json")
            or result["protocol"] != digest(p / f"{name}.json")
            or result["protocol"] != digest(Path("configs") / f"{name}.json")
            or result["protocol"] != locked["protocol"]
            or result["trials"] != n
            or check["trials"] != n
            or check["steps"] != result["steps"]
            or check["roles"] != result["roles"]
            or check["roles"] != locked["comparison"]
            or check["readings"] != result["readings"]
            or result["readings"] != digest(reports / f"{name}.csv")
            or result["archive"] != digest(reports / f"{name}-runs.json.gz")
            or any(sources[name][k] != result[k] for k in ("shortlist", "selection"))
        ):
            raise ValueError("Changed bidirectional design or launch archive")


def joint_dataset(folder, reports, record, receipt):
    audit = read(reports / "joint-dataset-audit.json")
    counts = read(folder / "manifest.json")["counts"]
    origin = folder / "provenance"
    locations = {
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        "joint-design.json": Path("configs/joint-design.json"),
        "robust.json": Path("configs/robust.json"),
        "analysis.json": reports / "joint-design.json",
        "decisions.csv": reports / "joint-design.csv",
        "edited-fields.json": reports / "edited-fields.json",
        **{
            f"joint-{k}.json": reports / f"joint-{k}.json"
            for k in (
                "scans",
                "menu",
                "stock",
                "forecasts",
                "mounts",
                "fit",
                "lock",
                "train",
                "validation",
                "test",
                "refine",
            )
        },
    }
    code_files = [
        Path("src/nanollm/gears/joint_archive.py"),
        Path("src/nanollm/gears/joint_game.py"),
        Path("scripts/edited_fields_package.py"),
        Path("src/nanollm/gears/edited_fields.py"),
        Path("scripts/joint_package.py"),
    ]
    if record != dict(
        **receipt,
        counts=counts,
        layout=digest(origin / "layout.json"),
        code={p.name: digest(p) for p in code_files},
        card=digest(Path("cards/joint-design.md")),
        sources={k: digest(p) for k, p in locations.items()},
    ) or any(digest(origin / k) != digest(p) for k, p in locations.items()):
        raise ValueError("Changed joint design archive")
    requests = dict(train=160, validation=48, test=112)
    panels = {s: read(reports / f"joint-{s}.json") for s in (*requests, "refine")}
    if (
        counts
        != dict(
            requests=requests,
            payoffs=requests,
            installations=requests,
            programs={"train": 15},
            sites={"train": 149268},
            bonds={"train": 227214},
            choices={"test": 23 * 112},
            launches={s: x["launches"] for s, x in panels.items()},
        )
        or counts["launches"]["train"] != 9600
        or counts["launches"]["validation"] != 2880
        or {k: audit[k] for k in receipt} != receipt
        or audit["counts"] != counts
        or audit["layout"] != record["layout"]
        or audit["script"] != digest(Path("scripts/check_joint.py"))
        or audit["decisions"] != 1792
        or any(
            audit["stages"][s][k] != x[k]
            for s, x in panels.items()
            for k in ("launches", "readings", "steps", "requests")
        )
        or read(origin / "analysis.json")["lock"] != digest(origin / "joint-lock.json")
        or read(origin / "analysis.json")["table"] != digest(origin / "decisions.csv")
        or any(digest(reports / f"joint-{s}.json.gz") != p["sha256"] for s, p in panels.items())
    ):
        raise ValueError("Different joint design experiments or decisions")


def launch_dataset(folder, reports, record, receipt):
    origin = folder / "provenance"
    audit = read(reports / "bevel-launch-audit.json")
    replay = read(reports / "bevel-launch-replay.json")
    table = read(reports / "bevel-launch.json")
    source = digest(reports / "bevel-launch-runs.json.gz")
    counts = read(folder / "manifest.json")["counts"]
    facts = dict(
        frames=1510, force_vectors=1510 * 10092, samples=2280046, trajectories=46, archive=source
    )
    required = dict(sites=10092, bonds=14810, relaxations=3, runs=46, steps=2280046, frames=1510)
    if (
        record
        != dict(
            **receipt,
            **facts,
            counts=counts,
            command=digest(Path("scripts/launch_package.py")),
            reader=digest(Path("src/nanollm/bevel/launch_data.py")),
        )
        or audit != dict(**receipt, **facts, script=digest(Path("scripts/check_launch.py")))
        or replay["archive"] != source
        or replay["states"] != 1516
        or replay["checker"] != digest(Path("scripts/launch_audit.py"))
        or max(replay["energy_ev"], replay["force_ev_a"]) > 2e-6
        or digest(origin / "bevel-launch-runs.json.gz") != source
        or replay != read(origin / "bevel-launch-replay.json")
        or table["archive"] != source
        or table != read(origin / "outcomes.json")
        or table["protocol"] != digest(origin / "plan.json")
        or counts != {k: dict(train=v) for k, v in required.items()}
    ):
        raise ValueError("Different mobile launches, motion or force replay")


def force_dataset(folder, reports, record, receipt):
    origin = folder / "provenance"
    audit = read(reports / "bevel-forces-audit.json")
    scores = read(reports / "bevel-forces.json")
    pieces = read(reports / "bevel-patches.json")
    import gzip
    import hashlib

    archive = reports / "bevel-patch-data.json.gz"
    source = hashlib.sha256(
        json.dumps(
            json.loads(gzip.decompress(archive.read_bytes())), sort_keys=True, allow_nan=False
        ).encode()
    ).hexdigest()
    counts = read(folder / "manifest.json")["counts"]
    command = digest(Path("scripts/bevel_force_package.py"))
    reader = digest(Path("src/nanollm/bevel/crosscheck.py"))
    models = scores["predictions"]["outputs"]
    required = dict(
        sites=dict(test=10092),
        bonds=dict(test=14810),
        states=dict(test=508, diagnostic=1),
        predictions=dict(test=508),
        diagnostics=dict(test=508),
        fragments=dict(diagnostic=12),
        derivatives=dict(diagnostic=audit["derivatives"]),
    )
    if (
        record
        != dict(
            **receipt,
            counts=counts,
            command=command,
            reader=reader,
            fragments=source,
            predictions=models,
            source=read(reports / "bevel-flex-dataset.json")["sha256"],
        )
        or audit
        != dict(
            dataset=receipt["sha256"],
            command=command,
            reader=reader,
            states=508,
            vectors=508 * 4 * 10092,
            fragments=12,
            derivatives=audit["derivatives"],
            flagged=audit["flagged"],
            models=models,
            contrasts=digest(reports / "bevel-forces.json"),
            fragment_archive=source,
        )
        or not 0 <= audit["flagged"] <= audit["derivatives"]
        or audit["derivatives"] < 60
        or scores["comparison"] != digest(Path("configs/bevel-forces.json"))
        or scores["predictions"]["states"] != 508
        or scores["vectors"] != audit["vectors"]
        or scores != read(origin / "bevel-forces.json")
        or pieces != read(origin / "bevel-patches.json")
        or pieces["archive"] != source
        or digest(origin / "bevel-patch-data.json.gz") != digest(archive)
        or any(
            digest(origin / (name + "-plan.json")) != digest(Path("configs") / (name + ".json"))
            for name in ("bevel-forces", "bevel-patches")
        )
        or counts != required
    ):
        raise ValueError("Different force members, boundary checks or structural records")


def restart_dataset(folder, reports, record, receipt):
    origin = folder / "provenance"
    audit = read(reports / "bevel-restart-audit.json")
    report = read(reports / "bevel-restart.json")
    start = read(reports / "bevel-launch-dataset.json")
    pin = digest(reports / "bevel-restart.json")
    diagnostics = read(reports / "bevel-restart-work.json")
    work = digest(reports / "bevel-restart-work.json")
    counts = read(folder / "manifest.json")["counts"]
    facts = dict(
        trajectories=8,
        frames=1208,
        force_vectors=1208 * 10092,
        member_vectors=2416 * 10092,
        report=pin,
        work=work,
    )
    required = dict(
        sites=10092, bonds=14810, starts=2, runs=8, steps=1208, frames=1208, members=2416
    )
    if (
        record
        != dict(
            **receipt,
            **facts,
            counts=counts,
            builder=digest(Path("scripts/restart_package.py")),
            reader=digest(Path("src/nanollm/bevel/restart_data.py")),
        )
        or audit != record
        or report["source"] != start["sha256"]
        or start != read(origin / "bevel-launch-dataset.json")
        or digest(origin / "bevel-restart.json") != pin
        or digest(origin / "bevel-restart-work.json") != work
        or diagnostics["results"] != pin
        or diagnostics["runner"] != digest(Path("scripts/restart_work.py"))
        or diagnostics["work"] != digest(Path("src/nanollm/bevel/work.py"))
        or set(diagnostics["runs"]) != set(report["runs"])
        or any(
            v["data_sha256"] != report["runs"][k]["outcome"]["data_sha256"]
            or v["use"]
            != ("extrapolation_diagnostic" if "-ensemble-" in k else "reference_continuation")
            for k, v in diagnostics["runs"].items()
        )
        or len(report["runs"]) != 8
        or len(report["paired"]) != 2
        or digest(reports / "bevel-force-precision.json")
        != digest(origin / "bevel-force-precision.json")
        or report["engines"]["ensemble"]["calibration"]
        != digest(origin / "bevel-force-precision.json")
        or digest(Path("configs/bevel-restart.json")) != report["protocol"]
        or digest(origin / "bevel-restart-plan.json") != report["protocol"]
        or counts != {k: dict(train=v) for k, v in required.items()}
    ):
        raise ValueError("Different gear force continuation or coupled motion data")


def static_dataset(folder, reports, record, receipt):
    import hashlib

    def fingerprint(value):
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    origin = folder / "provenance"
    audit = read(reports / "static-load-audit.json")
    pairs = read(reports / "repair-load.json")
    permanent = read(reports / "static-load.json")
    plan = read(reports / "static-load-plan.json")
    trials = read(reports / "repair-load-plan.json")
    counts = read(folder / "manifest.json")["counts"]
    required = dict(
        diagnostic=1, test=len(plan["study"]["jobs"]), repair=len(trials["study"]["jobs"])
    )
    key = fingerprint(plan)
    pairing = fingerprint(trials)
    if (
        record
        != dict(
            **receipt,
            counts=counts,
            schedule=key,
            code=digest(Path("scripts/rival/seat_package.py")),
            reader=digest(Path("src/nanollm/rival/seat_tables.py")),
            vectors=permanent["vectors"],
            repair_schedule=pairing,
            repair_vectors=pairs["vectors"],
        )
        or audit["snapshot"] != receipt
        or audit["rows"] != required["test"]
        or audit["repairs"]["rows"] != required["repair"]
        or audit["repairs"]["comparison"] != fingerprint(pairs)
        or audit["comparison"] != fingerprint(permanent)
        or pairs["sessions"] != 18
        or read(origin / "results.json") != permanent
        or read(origin / "repair_results.json") != pairs
        or read(origin / "schedule.json") != plan
        or read(origin / "repair_schedule.json") != trials
        or plan["selection"] != digest(reports / "rivals-selection.json")
        or pairs["selection"] != digest(reports / "repair-training-selection.json")
        or pairs["controls"] != digest(reports / "repairs-selection.json")
        or read(origin / "check.json") != read(reports / "static-load-replay.json")
        or read(origin / "repair_check.json") != read(reports / "repair-load-replay.json")
        or counts != {"trials": required, "atoms": required}
    ):
        raise ValueError("Different deployment, force or balance comparison")


def fixed_dataset(folder, reports, record, receipt):
    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("permanent", "repair-training", "rivals", "joint-design", "robust")
        },
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        "repair-league.json": reports / "repair-league.json",
        "rivals-selection.json": reports / "rivals-selection.json",
        "selection.json": reports / "permanent-selection.json",
        "results.json": reports / "permanent.json",
    }
    inputs = {k: digest(p) for k, p in paths.items()}
    stats = read(paths["results.json"])
    plans = read(paths["selection.json"])["deployments"]
    module = "nanollm."
    files = ["workshop.permanent", "workshop.permanent_results"] + [
        "rival." + s
        for s in ("evaluation", "results", "archive", "bench", "drawings", "package", "endurance")
    ]
    scripts = {
        module + name: digest(Path("src/nanollm") / (name.replace(".", "/") + ".py"))
        for name in files
    }
    version = digest(Path("src/nanollm/workshop/fixed_gears.py"))
    counts = read(folder / "manifest.json")["counts"]
    audit = read(reports / "fixed-gears-audit.json")
    if (
        record
        != dict(
            **receipt,
            counts=counts,
            selection=inputs["selection.json"],
            scripts=scripts,
            package=version,
            card=digest(Path("cards/fixed-gears.md")),
            sources=inputs,
            deployments=plans,
        )
        or any(digest(folder / "provenance" / k) != v for k, v in inputs.items())
        or audit
        != dict(
            dataset=receipt["sha256"],
            selection=inputs["selection.json"],
            counts=counts,
            programs=9,
            package=version,
        )
        or counts["evaluations"] != dict(validation=48, test=296)
        or counts["measurements"]
        != dict(validation=stats["selection_launches"], test=stats["test_launches"])
        or any(4 * v != counts["measurements"][k] for k, v in counts["panels"].items())
        or stats["primary"]["installations"] != 192
        or stats["selection"] != inputs["selection.json"]
        or stats["deployments"] != plans
    ):
        raise ValueError("Changed fixed designs, panels or work")
    for name, program in plans.items():
        item = dict(
            machine=dict(
                zip(("driver", "follower", "span", "axial", "clock"), program, strict=True)
            ),
            installation=dict(
                start=0,
                span_error_angstrom=0.0,
                axial_error_angstrom=0.0,
                load_pn_nm=925.0,
                pitch_ps=42.0,
                sigma_multiplier=1.0,
            ),
        )
        if read(folder / "requests" / (name + ".json")) != item:
            raise ValueError("Different nominal machine")


def pitch_dataset(folder, reports, record, receipt):
    origin = folder / "provenance"
    audit = read(reports / "bevel-pitch-audit.json")
    replay = read(reports / "bevel-pitch-replay.json")
    comparison = read(reports / "bevel-pitch.json")
    source = digest(reports / "bevel-pitch-runs.json.gz")
    counts = read(folder / "manifest.json")["counts"]
    stats = replay["summary"]
    facts = dict(
        frames=1160,
        force_vectors=1160 * 10092,
        samples=2160008,
        trajectories=8,
        intervals=576,
        archive=source,
    )
    required = dict(
        sites=10092, bonds=14810, relaxations=1, runs=8, steps=2160008, frames=1160, intervals=576
    )
    if (
        record
        != dict(
            **receipt,
            **facts,
            counts=counts,
            script=digest(Path("scripts/pitch_package.py")),
            reader=digest(Path("src/nanollm/bevel/launch_data.py")),
        )
        or audit != record
        or stats["states"] != 1160
        or not all(0 <= stats[k] <= 2e-6 for k in ("energy_ev", "force_ev_a"))
        or digest(origin / "bevel-pitch-runs.json.gz") != source
        or digest(origin / "bevel-launch-runs.json.gz")
        != digest(reports / "bevel-launch-runs.json.gz")
        or replay != read(origin / "bevel-pitch-replay.json")
        or replay["observations"] != comparison["trajectories"]
        or comparison["extra_steps"] != 1890000
        or comparison != read(origin / "outcomes.json")
        or digest(Path("configs/bevel-pitch.json")) != digest(origin / "plan.json")
        or counts != {k: dict(train=v) for k, v in required.items()}
    ):
        raise ValueError("Different motor decisions, paired histories or force replay")


def mounting_dataset(folder, reports, record, receipt):
    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("permanent", "repair-training", "rivals", "joint-design", "robust")
        },
        "mounting-changes.json": Path("configs/mounting-changes.json"),
        "effects.json": reports / "mounting-changes.json",
        "fixed-gears-dataset.json": reports / "fixed-gears-dataset.json",
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        "repair-league.json": reports / "repair-league.json",
        "rivals-selection.json": reports / "rivals-selection.json",
        "selection.json": reports / "permanent-selection.json",
        "results.json": reports / "permanent.json",
    }
    inputs = {k: digest(p) for k, p in paths.items()}
    effects = read(paths["effects.json"])
    parent = read(paths["fixed-gears-dataset.json"])["sha256"]
    scripts = {
        k + ".py": digest(Path("src/nanollm") / name / (k + ".py"))
        for name, modules in (
            (
                "workshop",
                ("mounting_changes", "mounting_effects", "fixed_gears", "permanent_results"),
            ),
            ("rival", ("archive", "package")),
        )
        for k in modules
    }
    version = digest(Path("scripts/workshop/pack_mountings.py"))
    counts = read(folder / "manifest.json")["counts"]
    audit = read(reports / "mounting-changes-audit.json")
    if (
        record
        != dict(
            **receipt,
            counts=counts,
            parent=parent,
            scripts=scripts,
            package=version,
            card=digest(Path("cards/mounting-changes.md")),
            sources=inputs,
        )
        or any(digest(folder / "provenance" / k) != v for k, v in inputs.items())
        or audit
        != dict(
            dataset=receipt["sha256"],
            parent=parent,
            counts=counts,
            package=version,
            effects=inputs["effects.json"],
        )
        or counts
        != {"evaluations": {"test": 192}, "panels": {"test": 1152}, "measurements": {"test": 4608}}
        or effects["fixed_gears"] != parent
        or effects["selection"] != inputs["selection.json"]
        or effects["protocol"] != inputs["mounting-changes.json"]
        or effects["additional"] != 4608
        or effects["reference"] != read(paths["results.json"])["panels"]["test"]["inputs"]
    ):
        raise ValueError("Changed settings, endpoints or mounting effects")


def balance_dataset(folder, reports, record, receipt):
    import hashlib

    names = (
        "fixed-load-plan",
        "fixed-load-replay",
        "permanent-selection",
        "hold-and-turn",
        "fixed-load",
        "fixed-relax",
        "static-relax",
        "static-relax-plan",
        "static-relax-replay",
        "fixed-relax-plan",
        "fixed-relax-replay",
    )
    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("static-load", "static-relax", "fixed-load", "permanent")
        },
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        **{"reports/" + k + ".json": reports / (k + ".json") for k in names},
    }
    scripts = {}
    for base, names in (
        ("scripts/rival", ("fixed_balance", "relax", "relax_results", "seat_package")),
        ("src/nanollm/rival", ("seat_tables", "relaxation")),
        ("src/nanollm/workshop", ("fixed_load", "load_motion")),
    ):
        scripts.update({s + ".py": digest(Path(base) / (s + ".py")) for s in names})
    version = digest(Path("scripts/rival/balance_package.py"))
    counts = read(folder / "manifest.json")["counts"]
    proof = read(reports / "gear-balance-audit.json")
    parents = {
        k: read(reports / (k + "-dataset.json"))["sha256"] for k in ("static-load", "fixed-gears")
    }
    results = {
        split: hashlib.sha256(
            json.dumps(read(reports / (name + ".json")), sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        for split, name in (
            ("fixed", "fixed-load"),
            ("static_relaxed", "static-relax"),
            ("fixed_relaxed", "fixed-relax"),
        )
    }
    additional = len(read(reports / "fixed-relax-plan.json")["study"]["jobs"])
    extra = dict(static_relaxed=38)
    if additional:
        extra["fixed_relaxed"] = additional
    trials = dict(fixed=128, **extra)
    if (
        record
        != dict(
            **receipt,
            counts=counts,
            parents=parents,
            code=version,
            scripts=scripts,
            card=digest(Path("cards/gear-balance.md")),
        )
        or any(digest(folder / "provenance" / k) != digest(v) for k, v in paths.items())
        or proof != dict(snapshot=receipt, parents=parents, counts=counts, results=results)
        or counts != dict(trials=trials, atoms=trials, continuations=extra)
        or read(paths["static-relax.json"])["published"] != parents["static-load"]
        or read(reports / "fixed-load.json")["moving"] != parents["fixed-gears"]
    ):
        raise ValueError("Changed parent links, restart trials or fixed measurements")


def fixed_torque_dataset(folder, reports, record, receipt):
    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("permanent", "repair-training", "rivals", "joint-design", "robust")
        },
        "fixed-torque.json": Path("configs/fixed-torque.json"),
        "effects.json": reports / "fixed-torque.json",
        "fixed-gears-dataset.json": reports / "fixed-gears-dataset.json",
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        "repair-league.json": reports / "repair-league.json",
        "rivals-selection.json": reports / "rivals-selection.json",
        "selection.json": reports / "permanent-selection.json",
        "results.json": reports / "permanent.json",
    }
    inputs = {k: digest(p) for k, p in paths.items()}
    effects = read(paths["effects.json"])
    parent = read(paths["fixed-gears-dataset.json"])["sha256"]
    scripts = {
        k + ".py": digest(Path("src/nanollm") / name / (k + ".py"))
        for name, modules in (
            (
                "workshop",
                ("constant_motor", "constant_results", "fixed_gears", "permanent_results"),
            ),
            ("rival", ("archive", "package")),
        )
        for k in modules
    }
    version = digest(Path("scripts/workshop/pack_torque.py"))
    counts = read(folder / "manifest.json")["counts"]
    audit = read(reports / "fixed-torque-audit.json")
    if (
        record
        != dict(
            **receipt,
            counts=counts,
            parent=parent,
            scripts=scripts,
            package=version,
            card=digest(Path("cards/fixed-torque.md")),
            sources=inputs,
        )
        or any(digest(folder / "provenance" / k) != v for k, v in inputs.items())
        or audit
        != dict(
            dataset=receipt["sha256"],
            parent=parent,
            counts=counts,
            package=version,
            effects=inputs["effects.json"],
        )
        or counts
        != {
            "evaluations": {"test": 248},
            "panels": {"test": 744},
            "measurements": {"test": 2976},
            "motion": {"test": effects["samples"]},
        }
        or effects["fixed"] != parent
        or effects["selection"] != inputs["selection.json"]
        or effects["protocol"] != inputs["fixed-torque.json"]
        or effects["launches"] != 2976
        or any(
            effects["panels"][k]["prior"] != read(paths["results.json"])["panels"][k]["inputs"]
            for k in ("test", "refine", "endurance")
        )
    ):
        raise ValueError("Changed settings, endpoints or torque measurements")


def designer_dataset(folder, reports, record, receipt):
    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("designer-control", "repair-training", "rivals")
        },
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        "repair-league.json": reports / "repair-league.json",
        "repair-supervised.json": reports / "repair-supervised.json",
        **{
            k + ".json": reports / ("designer-" + k + ".json") for k in ("local", "known", "frozen")
        },
        "selection.json": reports / "designer-selection.json",
        "results.json": reports / "designer-control.json",
    }
    inputs = {k: digest(p) for k, p in paths.items()}
    stats = read(paths["results.json"])
    plans = read(paths["selection.json"])["winners"]
    files = [
        "workshop." + s
        for s in ("designer_control", "control_panels", "experience", "evidence", "fixed_gears")
    ] + ["rival.archive", "rival.package"]
    scripts = {
        "nanollm." + name: digest(Path("src/nanollm") / (name.replace(".", "/") + ".py"))
        for name in files
    }
    version = digest(Path("src/nanollm/workshop/control_archive.py"))
    counts = read(folder / "manifest.json")["counts"]
    audit = read(reports / "designer-control-audit.json")
    previous = read(reports / "repairs-dataset.json")["dataset"]["sha256"]
    takes = dict(validation=stats["selection_launches"], test=stats["test_launches"])
    expected = {
        k: dict(train=n)
        for k, n in dict(
            decisions=852, replies=3408, offers=27264, launches=17040, receipts=294
        ).items()
    }
    expected.update(
        evaluations=dict(validation=24, test=248),
        measurements=takes,
        panels={k: v // 4 for k, v in takes.items()},
    )
    if (
        record
        != dict(
            **receipt,
            counts=counts,
            selection=inputs["selection.json"],
            scripts=scripts,
            package=version,
            card=digest(Path("cards/designer-control.md")),
            sources=inputs,
            original=previous,
        )
        or read(paths["designer-control.json"])["parents"] != previous
        or any(digest(folder / "provenance" / k) != v for k, v in inputs.items())
        or audit
        != dict(
            dataset=receipt["sha256"],
            selection=inputs["selection.json"],
            counts=counts,
            package=version,
            reports=inputs,
        )
        or counts != expected
        or stats["search_launches"] != 17040
        or len(plans) != 6
        or stats["primary"]["installations"] != 192
        or stats["selection"] != inputs["selection.json"]
        or stats["deployments"] != plans
    ):
        raise ValueError("Inconsistent controls or missing designer measurements")


def open_dataset(folder, reports, record, receipt):
    origin = folder / "provenance"
    audit = read(reports / "bevel-open-loop-audit.json")
    replay = read(reports / "bevel-open-loop-replay.json")
    comparison = read(reports / "bevel-open-loop.json")
    source = digest(reports / "bevel-open-loop-runs.json.gz")
    counts = read(folder / "manifest.json")["counts"]
    stats = replay["summary"]
    facts = dict(
        frames=870,
        force_vectors=870 * 10092,
        samples=1620006,
        trajectories=6,
        intervals=432,
        archive=source,
    )
    required = dict(
        sites=10092, bonds=14810, relaxations=1, runs=6, steps=1620006, frames=870, intervals=432
    )
    if (
        record
        != dict(
            **receipt,
            **facts,
            counts=counts,
            script=digest(Path("scripts/open_package.py")),
            reader=digest(Path("src/nanollm/bevel/launch_data.py")),
        )
        or audit != record
        or stats["states"] != 870
        or not all(0 <= stats[k] <= 2e-6 for k in ("energy_ev", "force_ev_a"))
        or digest(origin / "bevel-open-loop-runs.json.gz") != source
        or digest(origin / "bevel-pitch-runs.json.gz")
        != digest(reports / "bevel-pitch-runs.json.gz")
        or digest(origin / "bevel-launch-runs.json.gz")
        != digest(reports / "bevel-launch-runs.json.gz")
        or replay != read(origin / "bevel-open-loop-replay.json")
        or replay["observations"] != comparison["trajectories"]
        or comparison["extra_steps"] != 1256250
        or comparison != read(origin / "outcomes.json")
        or digest(Path("configs/bevel-open-loop.json")) != digest(origin / "plan.json")
        or comparison["inherited_samples"] != 363756
        or counts != {k: dict(train=v) for k, v in required.items()}
    ):
        raise ValueError("Different prescribed drive data or verification")


def motor_dataset(folder, reports, record, receipt):
    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("repair-training", "rivals", "fixed-torque", "designer-control")
        },
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        "repair-league.json": reports / "repair-league.json",
        "repair-supervised.json": reports / "repair-supervised.json",
        "plan.json": Path("configs/motor-league.json"),
        "motor.json": reports / "motor-online.json",
        "known.json": reports / "motor-known.json",
        "frozen.json": reports / "motor-frozen.json",
        "hardware-selection.json": reports / "motor-selection.json",
        "hardware-results.json": reports / "motor-comparison.json",
        "editor-actions.json": reports / "motor-edits.json",
        "editor-results.json": reports / "motor-repairs.json",
        "reassignment.json": Path("configs/motor-reassignment.json"),
        "assignment-results.json": reports / "motor-reassignment.json",
    }
    pins = {k: digest(p) for k, p in paths.items()}
    results = read(paths["hardware-results.json"])
    chosen = read(paths["hardware-selection.json"])
    edits = read(paths["editor-results.json"])
    jobs = read(paths["editor-actions.json"])
    assignment = read(paths["assignment-results.json"])
    scripts = repair_sources(
        [
            "workshop." + s
            for s in (
                "motor_game",
                "motor_play",
                "motor_panels",
                "motor_live",
                "constant_results",
                "motor_reassignment",
            )
        ]
        + ["rival.archive", "rival.package"]
    )
    scripts["modules"]["atompile.reassignment"] = digest(Path("src/atompile/reassignment.py"))
    code = digest(Path("src/nanollm/workshop/motor_archive.py"))
    counts = read(folder / "manifest.json")["counts"]
    proof = read(reports / "motor-league-audit.json")
    physical = dict(
        validation=results["validation_launches"],
        test=results["test_launches"],
        editor=edits["prompts"]["launches"] + edits["fine"]["launches"],
        assignment=272 * 4,
    )
    expected = {
        k: dict(train=n) for k, n in dict(decisions=852, replies=3408, offers=27264).items()
    }
    expected.update(
        measurements=dict(train=17040, **physical),
        panels={k: v // 4 for k, v in physical.items()},
        members=dict(
            validation=(12 * 4 + 6 + 3) * 24, test=248 * 8, editor=96 * 5, assignment=96 * 18
        ),
        edits=dict(editor=288),
        receipts=dict(train=290, validation=24, test=248, editor=204, assignment=82),
    )
    details = dict(
        selection=pins["hardware-selection.json"],
        edits=pins["editor-actions.json"],
        protocol=pins["plan.json"],
        package=code,
        counts=counts,
    )
    if (
        record
        != dict(
            **receipt,
            **details,
            scripts=scripts,
            card=digest(Path("cards/motor-league.md")),
            sources=pins,
        )
        or any(digest(folder / "provenance" / k) != v for k, v in pins.items())
        or proof != dict(dataset=receipt["sha256"], **details, reports=pins)
        or counts != expected
        or results["training_launches"] != 17040
        or len(chosen["winners"]) != 8
        or results["primary"]["installations"] != 192
        or results["selection"] != details["selection"]
        or results["deployments"] != chosen["winners"]
        or edits["selection"] != details["edits"]
        or edits["comparison"]["installations"] != 96
        or assignment["protocol"] != pins["reassignment.json"]
        or assignment["edits"] != details["edits"]
        or assignment["live"]["receipts"] != edits["fine"]["receipts"]
        or assignment["additional"]["launches"] != 452
        or abs(assignment["results"]["score"]["motor"] - edits["fine"]["arms"]["motor"]["score"])
        > 1e-11
        or len(jobs["requests"]) != 96
        or jobs["models"] != edits["models"]
        or edits["models"]["updates"] != pins["motor.json"]
        or edits["models"]["reference"] != pins["repair-league.json"]
        or any(read(paths[k + ".json"])["launches"] != 5760 for k in ("motor", "known", "frozen"))
    ):
        raise ValueError("Inconsistent motor experiment or incomplete physical measurements")


def two_drives(folder, reports, record, receipt):
    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("rivals", "motor-league", "robust", "joint-design", "two-drive-verifier")
        },
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        "plan.json": Path("configs/two-drives.json"),
        "selection.json": reports / "two-drives-selection.json",
        "results.json": reports / "two-drives.json",
        **{
            k + ".json": reports / (k + ".json")
            for k in ("repair-league", "motor-online", "designer-known", "motor-known")
        },
    }
    inputs = {k: digest(path) for k, path in paths.items()}
    plan = read(paths["plan.json"])
    selection = read(paths["selection.json"])
    report = read(paths["results.json"])
    code = digest(Path("src/nanollm/workshop/two_archive.py"))
    modules = repair_sources(
        [
            "workshop.tooth_rows",
            "workshop.two_drives",
            "workshop.two_results",
            "gears.carve",
            "rival.archive",
            "rival.package",
            "workshop.motor_archive",
        ]
    )["modules"]
    proof = read(reports / "two-drives-audit.json")
    counts = read(folder / "manifest.json")["counts"]
    details = dict(
        protocol=inputs["plan.json"],
        selection=inputs["selection.json"],
        package=code,
        counts=counts,
    )
    if (
        record
        != dict(
            **receipt,
            **details,
            card=digest(Path("cards/two-drives.md")),
            sources=inputs,
            scripts=modules,
        )
        or proof != dict(dataset=receipt["sha256"], **details, reports=inputs)
        or any(digest(folder / "provenance" / k) != v for k, v in inputs.items())
        or selection["inputs"] != plan["sources"]
        or plan["rivals"] != inputs["rivals.json"]
        or plan["motor"] != inputs["motor-league.json"]
        or any(inputs[k + ".json"] != v for k, v in selection["inputs"].items())
        or report["protocol"] != details["protocol"]
        or selection["protocol"] != details["protocol"]
        or report["selection"] != details["selection"]
        or report["primary"] != report["panels"]["test"]["paired"]["new-catalog"]["complete"]
    ):
        raise ValueError("Inconsistent two-drive sources, code, selection or test")
    roles = set(plan["selection"]["groups"] + plan["analysis"]["extra"])
    slots = selection["slots_per_arm"]
    if (
        slots != dict.fromkeys(("new", "catalog", "mount"), 2968)
        or set(selection["winners"]) != roles
        or len(roles) != 9
        or set(report["panels"]) != {"test", "refine", "endurance"}
    ):
        raise ValueError("Incomplete two-drive comparison")
    expected = dict(
        rotors={"geometry": 2},
        masks={"geometry": 2048},
        members={},
        panels={},
        measurements={},
        receipts={},
    )
    for split, stages in {
        "train": plan["search"]["stages"],
        "validation": {"validation": 32},
        "test": {"test": 192, "refine": 24, "endurance": 32},
    }.items():
        members = panels = batches = 0
        for stage, n in stages.items():
            if split == "test":
                item = report["panels"][stage]
                stamp = item["stamp"]
                if (
                    set(item["members"]) != roles
                    or set(item["results"]) != roles
                    or set(item["members"].values()) != set(range(stamp["machines"]))
                ):
                    raise ValueError("Unexpected two-drive roles")
            else:
                stamp = selection["stages"][stage]
            designs = stamp["machines"]
            count = sum(stamp["slots"].values())
            if (
                not 1 <= designs <= count
                or stamp["installations"] != n
                or stamp["launches"] != 8 * n * designs
                or stamp["batches"] != n * ((designs + 11) // 12)
            ):
                raise ValueError("Unexpected number of eight-start measurements")
            members += count
            panels += designs * n
            batches += stamp["batches"]
        for table, value in (
            ("members", members),
            ("panels", panels),
            ("measurements", panels * 8),
            ("receipts", batches),
        ):
            expected[table][split] = value
    if counts != expected:
        raise ValueError("Incomplete sets of two-drive measurements")


def shims_games(folder, reports, record, receipt):
    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("rivals", "two-drives", "two-drive-verifier", "robust", "joint-design")
        },
        "plan.json": Path("configs/shims.json"),
        "selection.json": reports / "two-drives-selection.json",
        "training.json": reports / "shims-train.json",
        "resolution-plan.json": Path("configs/shim-resolution.json"),
        "resolution.json": reports / "shim-resolution.json",
        "choices.json": reports / "shims-choices.json",
        "results.json": reports / "shims.json",
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    pins = {k: digest(v) for k, v in paths.items()}
    plan = read(paths["plan.json"])
    training = read(paths["training.json"])
    repeats = read(paths["resolution.json"])
    decisions = read(paths["choices.json"])
    result = read(paths["results.json"])
    code = Path("src/nanollm/workshop")
    modules = repair_sources(
        [
            "workshop.shims",
            "workshop.shim_fit",
            "workshop.shim_audit",
            "workshop.shim_match",
            "workshop.shim_prefix",
            "workshop.two_drives",
            "workshop.tooth_rows",
            "workshop.two_archive",
            "workshop.motor_archive",
            "rival.package",
            "workshop.shim_resolution",
        ]
    )["modules"]
    modules["atompile.shim_game"] = digest(Path("src/atompile/shim_game.py"))
    proof = read(reports / "shims-audit.json")
    counts = read(folder / "manifest.json")["counts"]
    details = dict(
        protocol=pins["plan.json"],
        choices=pins["choices.json"],
        package=digest(code / "shim_archive.py"),
        counts=counts,
        sources=pins,
    )
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/shims.md")), scripts=modules)
        or proof != dict(dataset=receipt["sha256"], **details)
        or any(digest(folder / "provenance" / k) != v for k, v in pins.items())
        or any(item["protocol"] != pins["plan.json"] for item in (training, decisions, result))
        or plan["study"] != pins["two-drives.json"]
        or plan["selection"] != pins["selection.json"]
        or result["choices"] != pins["choices.json"]
        or result["training"] != pins["training.json"]
        or decisions["training"] != pins["training.json"]
        or result["analysis"] != modules["nanollm.workshop.shim_match"]
        or result["primary"] != result["panels"]["test"]["paired"]["league-supervised"]["score"]
        or repeats["protocol"] != pins["resolution-plan.json"]
        or repeats["host"] != training["host"]
        or repeats["reader"] != modules["atompile.shim_game"]
        or repeats["plan"]["module"] != modules["nanollm.workshop.shim_resolution"]
        or decisions["schedule"] != result["panels"]["test"]["stamp"]["schedule"]
        or set(result["panels"]) != {"test", "refine", "endurance"}
    ):
        raise ValueError("Inconsistent Shims plans, simulator code, choices or results")
    stages = {"train": training, **{k: v["stamp"] for k, v in result["panels"].items()}}
    for panel, stamp in stages.items():
        schedule = stamp["schedule"]
        spec = plan["panels"][panel]
        if (
            stamp["count"] != spec["count"]
            or schedule["count"] != stamp["count"]
            or stamp["launches"] != schedule["launches"]
            or stamp["launches"] != 8 * schedule["integrations"]
            or schedule["mode"] != {k: spec[k] for k in ("pitches", "dt")}
            or stamp["choices"] != (None if panel == "train" else pins["choices.json"])
            or schedule["selection"] != plan["selection"]
            or schedule["module"] != modules["nanollm.workshop.shims"]
            or not 0 < schedule["integrations"] <= 6 * stamp["count"]
        ):
            raise ValueError("Different Shims panel or count")
    plan_check = read(paths["resolution-plan.json"])
    repeated = repeats["plan"]
    if (
        repeated["count"] != plan_check["sample"]["count"]
        or repeated["launches"] != 6096
        or plan_check["shims"] != pins["plan.json"]
        or repeated["mode"] != stages["test"]["schedule"]["mode"]
    ):
        raise ValueError("Missing training repeats")
    n = sum(s["count"] for k, s in stages.items() if k != "train")
    sites = dict(train=training["count"], test=n, resolution=repeated["count"])
    measured = dict(
        train=training["launches"],
        test=sum(s["launches"] for k, s in stages.items() if k != "train"),
        resolution=repeated["launches"],
    )
    expected = dict(
        rotors={"geometry": 2},
        games=sites,
        receipts=sites,
        measurements=measured,
        decisions={"test": 17 * n},
    )
    if counts != expected:
        raise ValueError("Incomplete Shims tables")


def mounting_repeats(folder, reports, record, receipt):
    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in (
                "rivals",
                "two-drives",
                "two-drive-verifier",
                "robust",
                "joint-design",
                "shims",
            )
        },
        "selection.json": reports / "two-drives-selection.json",
        "resolution-plan.json": Path("configs/shim-resolution.json"),
        "resolution.json": reports / "shim-resolution.json",
        "plan.json": Path("configs/mounting-repeats.json"),
        "results.json": reports / "mounting-repeats.json",
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    pins = {k: digest(v) for k, v in paths.items()}
    modules = repair_sources(
        [
            "workshop.shims",
            "workshop.shim_fit",
            "workshop.shim_audit",
            "workshop.shim_match",
            "workshop.shim_prefix",
            "workshop.two_drives",
            "workshop.tooth_rows",
            "workshop.two_archive",
            "workshop.motor_archive",
            "rival.package",
            "workshop.shim_resolution",
            "workshop.shim_archive",
            "workshop.evidence",
            "workshop.mounting_repeats",
            "workshop.repeat_report",
        ]
    )["modules"]
    for name in ("shim_game", "shim_results", "mounting_labels"):
        modules["atompile." + name] = digest(Path("src/atompile") / (name + ".py"))
    proof = read(reports / "mounting-repeats-audit.json")
    counts = dict(
        rotors={"geometry": 2},
        games={"train": 640},
        labels={"train": 128},
        windows={"train": 3024},
        measurements={"train": 30432},
        receipts={"train": 640},
    )
    details = dict(
        protocol=pins["plan.json"],
        package=digest(Path("src/nanollm/workshop/repeat_archive.py")),
        sources=pins,
        counts=counts,
    )
    cfg = read(paths["plan.json"])
    report = read(paths["results.json"])
    if (
        record
        != dict(
            **receipt, **details, card=digest(Path("cards/mounting-repeats.md")), scripts=modules
        )
        or proof != dict(dataset=receipt["sha256"], **details)
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in pins.items())
        or cfg["source"] != pins["resolution.json"]
        or cfg["study"] != pins["shims.json"]
        or report["source"] != cfg["source"]
        or report["protocol"] != pins["plan.json"]
        or report["reader"] != modules["atompile.mounting_labels"]
        or report["module"] != modules["nanollm.workshop.repeat_report"]
        or report["primary"] != report["paired"]["resolution-quarter"]["loss"]
        or {k: v["launches"] for k, v in report["runs"].items()}
        != {"half": 6096, "quarter": 6096, "long": 3024, "deep": 3024}
        or {k: v["sites"] for k, v in report["stability"].items()} != {"short": 128, "extended": 64}
        or any(
            v["schedule"]["module"] != modules["nanollm.workshop.mounting_repeats"]
            for v in report["runs"].values()
        )
    ):
        raise ValueError("Inconsistent paired training repeats")


def rebuild_digests(names):
    return {m: digest(Path("src") / Path(*m.split(".")).with_suffix(".py")) for m in names.split()}


def rebuild_games(folder, reports, record, receipt):
    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in (
                "rivals",
                "two-drives",
                "two-drive-verifier",
                "robust",
                "joint-design",
                "shims",
            )
        },
        "plan.json": Path("configs/rebuild.json"),
        "selection.json": reports / "two-drives-selection.json",
        "training.json": reports / "rebuild-train.json",
        **{
            k + ".json": reports / ("rebuild-" + k + ".json")
            for k in ("fit", "opening", "choices", "screen", "final")
        },
        "results.json": reports / "rebuild.json",
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    pins = {k: digest(v) for k, v in paths.items()}
    plan = read(paths["plan.json"])
    proof = read(reports / "rebuild-audit.json")
    counts = read(folder / "manifest.json")["counts"]
    scripts = rebuild_digests("""
    atompile.rebuild_game atompile.rebuild_geometry atompile.rebuild_results
    atompile.shim_game atompile.shim_lookup atompile.shim_results
    nanollm.gears.carve nanollm.rival.archive nanollm.rival.package
    nanollm.workshop.evidence nanollm.workshop.rebuild nanollm.workshop.rebuild_inputs
    nanollm.workshop.rebuild_report nanollm.workshop.shim_archive nanollm.workshop.shims
    nanollm.workshop.tooth_rows nanollm.workshop.two_archive nanollm.workshop.two_drives
    """)
    details = dict(
        protocol=pins["plan.json"],
        retention=pins["final.json"],
        package=digest(Path("src/nanollm/workshop/rebuild_archive.py")),
        counts=counts,
        reused=33624,
        sources=pins,
        shims=read(reports / "shims-dataset.json")["sha256"],
    )
    expected = dict(
        rotors=dict(geometry=5),
        games=dict(train=1408, test=848),
        decisions=dict(test=11520),
        measurements=dict(train=78680, test=47296),
        receipts=dict(train=1408, test=1232),
    )
    starts = proof["starts"]
    if (
        counts != expected
        or any(digest(folder / "provenance" / k) != v for k, v in pins.items())
        or record
        != dict(**receipt, **details, card=digest(Path("cards/rebuild.md")), scripts=scripts)
        or proof != dict(dataset=receipt["sha256"], starts=starts, **details)
        or plan["manifest"] != details["shims"]
        or plan["shims"] != pins["shims.json"]
        or plan["selection"] != pins["selection.json"]
        or set(starts) != {"train", "test"}
    ):
        raise ValueError("Changed Rebuild archive, provenance or parent")
    for split, d in starts.items():
        if (
            d["games"] != counts["games"][split]
            or d["measurements"] != counts["measurements"][split]
            or 2 * d["torque"] != d["measurements"]
            or not 0 <= d["unseated"] <= d["measurements"]
            or not 0 <= d["phase_disagreements"] <= d["torque"]
        ):
            raise ValueError("Incomplete geometry check")
    fit, proposal, final, result = [
        read(paths[k + ".json"]) for k in ("fit", "choices", "final", "results")
    ]
    stages = dict(
        train=read(paths["training.json"]),
        opening=read(paths["opening.json"]),
        screen=read(paths["screen.json"]),
        **result["grades"],
    )
    if (
        set(stages) != set(plan["panels"])
        or set(result["panels"]) != {"test", "screen", "refine", "endurance"}
        or result["primary"]
        != result["panels"]["test"]["differences"]["league-supervised"]["score"]
        or any(
            m["protocol"] != pins["plan.json"]
            or m["training"] != pins["training.json"]
            or m["schedule"] != stages["test"]["schedule"]
            for m in (fit, proposal, final, result)
        )
        or any(
            m["fit"] != pins["fit.json"] or m["opening"] != pins["opening.json"]
            for m in (proposal, final, result)
        )
        or any(
            m["choices"] != pins["choices.json"] or m["screen"] != pins["screen.json"]
            for m in (final, result)
        )
        or result["retention"] != pins["final.json"]
        or result["ledger"]["training"] != fit["run"]["games"]
        or final["launches"] != result["panels"]["screen"]["policy_starts"]
        or result["sources"]
        != {
            k: scripts[k]
            for k in (
                "nanollm.workshop.rebuild",
                "nanollm.workshop.rebuild_inputs",
                "atompile.rebuild_game",
                "atompile.rebuild_results",
                "atompile.shim_game",
                "atompile.shim_results",
                "nanollm.workshop.rebuild_report",
            )
        }
    ):
        raise ValueError("Broken Rebuild measurement chain")
    for name, m in stages.items():
        q = m["schedule"]
        spec = plan["panels"][name]
        seal = {"train": None, "opening": pins["fit.json"], "screen": pins["choices.json"]}.get(
            name, pins["final.json"]
        )
        if (
            m["protocol"] != pins["plan.json"]
            or m["seal"] != seal
            or m["count"] != spec["count"]
            or q["count"] != spec["count"]
            or q["panel"] != name
            or m["launches"] != q["launches"]
            or m["launches"] != 8 * q["physical"]
            or q["assignments"] != spec["count"] * len(spec["builds"])
            or q["physical"] > q["assignments"]
            or q["mode"] != {k: spec[k] for k in ("dt", "pitches")}
            or q["module"] != scripts["nanollm.workshop.rebuild"]
            or q["shims"] != scripts["nanollm.workshop.shims"]
        ):
            raise ValueError("Different Rebuild schedule or launch count")
    if sum(v["launches"] for v in stages.values()) != 92352 or stages["train"]["launches"] != 45056:
        raise ValueError("Missing physical measurements")


def gear_bodies(folder, reports, record, receipt):
    paths = {
        "five-loads-rules.json": Path("configs/five-loads.json"),
        "compliance-rules.json": Path("configs/compliance.json"),
        **{
            k + ".json": reports / (k + ".json")
            for k in (
                "five-loads-plan",
                "compliance",
                "compliance-audit",
                "five-loads",
                "body-search",
                "body-screen",
                "body-topology",
                "body-drives",
                "body-routes",
                "body-twist",
                "body-settled",
                "body-endpoints",
                "body-paths-twist",
            )
        },
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in ("body-paths", "body-programs", "five-loads")
    }
    scripts = rebuild_digests("""
        atompile.gear_states atompile.gear_bodies atompile.rebuild_geometry
        atompile.compliance atompile.five_loads atompile.brake
        nanollm.workshop.body_cuts nanollm.workshop.body_topology nanollm.workshop.five_loads
        nanollm.workshop.tooth_rows nanollm.workshop.two_archive nanollm.rival.package
        nanollm.gears.carve nanollm.gears.turn_live nanollm.gears.tandem
    """)
    proof = read(reports / "gear-bodies-audit.json")
    counts = {
        "rotors": {"geometry": 13},
        **{
            k: {"practice": n}
            for k, n in dict(
                pairs=12,
                proposals=5632,
                twists=55,
                cycles=99,
                states=99,
                measurements=7680,
                tasks=2,
            ).items()
        },
    }
    details = dict(
        protocol=sources["five-loads-plan.json"],
        counts=counts,
        package=digest(Path("src/nanollm/workshop/body_archive.py")),
        reused=384,
        sources=sources,
        raw=raw,
        scripts=scripts,
    )
    loads = read(paths["five-loads.json"])
    cycles = read(paths["compliance.json"])
    audit = read(paths["compliance-audit.json"])
    history = proof["proposal_summary"]
    starts = proof["launches"]
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/gear-bodies.md")))
        or proof
        != dict(
            dataset=receipt["sha256"],
            **details,
            proposal_summary=history,
            launches=starts,
            atom_records=audit["atom_records"],
        )
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or read(paths["five-loads-plan.json"])["plans"]["configs/five-loads.json"]
        != sources["five-loads-rules.json"]
        or {loads["plan"], cycles["plan"]} != {details["protocol"]}
        or loads["previous"] != sources["body-drives.json"]
        or loads["scorer"] != scripts["atompile.five_loads"]
        or loads["launches"] != 7680
        or loads["repeated"]["launches"] != 240
        or starts["seated"] + starts["unseated"] != 7680
        or history["constructed"] != 2929
        or history["distinct"] != 2814
        or sum(history["outcomes"].values()) != 5632
        or cycles["config_sha256"] != sources["compliance-rules.json"]
        or audit["observations"] != sources["compliance.json"]
        or audit["state_reader"] != scripts["atompile.gear_states"]
        or len(audit["points"]) != 99
    ):
        raise ValueError("Inconsistent gear body evidence")


def sector_games(folder, reports, record, receipt):
    import hashlib

    sources = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("sectors", "shims", "material-swaps")
        },
        **{
            "sector-" + k + ".json": reports / ("sector-" + k + ".json")
            for k in ("menus", "train", "fit", "choices", "test")
        },
        "results.json": reports / "sectors.json",
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    pins = {k: digest(path) for k, path in sources.items()}
    scripts = rebuild_digests("""
    atompile.gear_bodies atompile.rebuild_geometry atompile.sector_results atompile.sector_tables atompile.sectors
    nanollm.gears.turn_live nanollm.rival.package nanollm.workshop.body_archive nanollm.workshop.body_cuts
    nanollm.workshop.body_response nanollm.workshop.patches nanollm.workshop.sector_answers nanollm.workshop.sector_inputs
    nanollm.workshop.sectors
    """)
    raw = {
        p.name: digest(p)
        for p in (reports / ("sector-" + k + ".json.gz") for k in ("menus", "train", "test"))
    }
    menus = read(sources["sector-menus.json"])
    plan = read(sources["sectors.json"])
    counts = dict(
        rotors=dict(geometry=3),
        games=plan["pools"],
        measurements={k: 7 * v for k, v in plan["pools"].items()},
        decisions=dict(test=31 * plan["pools"]["test"]),
    )
    info = dict(
        protocol=pins["sectors.json"],
        menus=pins["sector-menus.json"],
        counts=counts,
        package=digest(Path("src/nanollm/workshop/sector_archive.py")),
        scripts=scripts,
        sources=pins,
        raw=raw,
    )
    proof = read(reports / "sectors-audit.json")
    scores = read(sources["results.json"])
    actual = {k: scores[k] for k in ("count", "groups", "panels", "primary")}
    signature = hashlib.sha256(
        json.dumps(actual, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    if (
        any(record[k] != v or proof[k] != v for k, v in info.items())
        or any(record[k] != v for k, v in receipt.items())
        or pins["shims.json"] != plan["sources"]["configs/shims.json"]
        or record["card"] != digest(Path("cards/sectors.md"))
        or any(digest(folder / "provenance" / k) != v for k, v in pins.items())
        or read(folder / "manifest.json")["counts"] != counts
        or scores["training"] != pins["sector-train.json"]
        or scores["protocol"] != pins["sectors.json"]
        or scores["menus"] != pins["sector-menus.json"]
        or scores["fit"] != pins["sector-fit.json"]
        or scores["choices"] != pins["sector-choices.json"]
        or scores["test"] != pins["sector-test.json"]
        or scores["grader"] != digest(Path("scripts/workshop/sector_report.py"))
        or scores["analysis"] != scripts["atompile.sector_results"]
        or scores["game"] != scripts["atompile.sectors"]
        or scores["primary"] != actual["panels"]["main.2000"]["league_minus"]["supervised"]
        or proof["groups"] != menus["summary"]
        or proof["result"] != signature
        or proof["dataset"] != receipt["sha256"]
        or proof["drawings"] != sum(counts["measurements"].values())
        or proof["unique"] != sum(r["children"] + r["parents"] for r in proof["groups"].values())
    ):
        raise ValueError("Changed Sectors package, scores or raw measurements")
    for split, n in plan["pools"].items():
        measure = read(sources["sector-" + split + ".json"])
        expected = pins["sector-menus.json" if split == "train" else "sector-choices.json"]
        if (
            measure["seal"] != expected
            or measure["rows"] != n
            or measure["solves"] != 7 * n
            or measure["loads"] != 112 * n
            or measure["stage"] != split
            or measure["menus"] != record["menus"]
            or measure["protocol"] != record["protocol"]
        ):
            raise ValueError("Different Sectors measurement conditions")


def elastic_gears(folder, reports, record, receipt):
    rules = (
        "compliance",
        "lighter-gears",
        "material-swaps",
        "regrow",
        "sector-flex",
        "sector-restarts",
    )
    docs = (
        "lighter-response",
        "lighter-response-audit",
        "lighter-gears",
        "swap-choices",
        "swap-twist",
        "regrow-start",
        "regrow-choices",
        "regrow-replay",
        "regrow",
        "regrow-audit",
        "regrow-results",
        "sector-flex-plan",
        "sector-reference",
        "sector-refined",
        "sector-minima",
        "sector-flex",
        "sector-flex-audit",
        "sector-flex-repeat",
        "sector-restarts-audit",
        "sector-restarts",
        "angle-guard",
        "lighter-guard",
        "torque-probes",
        "lighter-probes",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in (
            "lighter-paths.json.gz",
            "material-swaps.json.gz",
            "regrow-paths.json.gz",
            "sector-menus.json.gz",
            "body-topology.json",
            "compliance.json",
        )
    }
    scripts = rebuild_digests("""
        atompile.elastic_gears atompile.elastic_search nanollm.workshop.body_archive
        nanollm.workshop.elastic_points nanollm.workshop.elastic_paths nanollm.workshop.elastic_diagnostics
        atompile.gear_states atompile.free_states atompile.gear_bodies atompile.sector_tables
        atompile.compliance atompile.sector_flex atompile.regrow atompile.regrow_paths
        nanollm.workshop.regrow_sim nanollm.workshop.regrow nanollm.workshop.body_cuts
        nanollm.workshop.flex_panel nanollm.rival.package nanollm.gears.turn_live
    """)
    proof = read(reports / "elastic-gears-audit.json")
    choices = read(paths["regrow-choices.json"])
    replay = read(paths["regrow-replay.json"])
    repeat = read(paths["sector-flex-repeat.json"])
    direct = read(paths["sector-flex-audit.json"])
    trials = dict(lighter=12, regrow=len(choices["finalists"]), direct=42, restart=12, control=3)
    states = {k: proof["findings"][k]["states"] for k in trials}
    counts = dict(
        rotors=dict(geometry=3),
        trials=trials,
        readings=states,
        states=states,
        rules=dict(cycle=1, arc=1, regrow=1),
        wide=dict(original=18, lighter=27),
        probes=dict(original=99, lighter=108),
        **{
            k: dict(practice=n)
            for k, n in dict(
                twists=30,
                swaps=144,
                thinning=3072,
                paths=choices["cost"]["charged"]["selections"],
                queries=choices["cost"]["computed"]["prompts"],
            ).items()
        },
    )
    details = dict(
        package=digest(Path("src/nanollm/workshop/elastic_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    findings = proof["findings"]
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/elastic-gears.md")))
        or proof
        != dict(
            **details,
            dataset=receipt["sha256"],
            findings=findings,
            states=sum(states.values()),
            atom_records=sum(x["sites"] for x in findings.values()),
            unique_endpoints=proof["unique_endpoints"],
            repairs=len(choices["paths"]),
        )
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or trials != {k: v["gears"] for k, v in findings.items()}
        or len(choices["paths"]) != 30
        or not 1 <= trials["regrow"] <= 30
        or choices["history"] != replay["history"]
        or choices["model"] != replay["model"]
        or states["lighter"] != 108
        or states["regrow"] > 9 * trials["regrow"]
        or states["control"] != 16
        or states["restart"] > 120
        or states["direct"] != repeat["states"]
        or findings["direct"]["sites"] * 48 != repeat["state_bytes"]
        or direct["measurements"] != repeat["measurements"]
        or direct["inputs"] != repeat["inputs"]
        or any(v["checked"] > v["states"] for v in findings.values())
        or not 1 <= proof["unique_endpoints"] <= sum(trials.values())
    ):
        raise ValueError("Inconsistent elastic responses and search records")


def ranking_games(folder, reports, record, receipt):
    import hashlib

    paths = {
        **{
            k + ".json": Path("configs") / (k + ".json")
            for k in ("sectors", "shims", "material-swaps", "edit-ranking")
        },
        **{
            k + ".json": reports / (k + ".json")
            for k in (
                "sector-menus",
                "sector-train",
                "sector-fit",
                "lighter-gears",
                "ranking-menus",
                "ranking-fit",
                "ranking-choices",
                "ranking-test",
            )
        },
        "results.json": reports / "edit-ranking.json",
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    pins = {k: digest(path) for k, path in paths.items()}
    scripts = rebuild_digests("""
    atompile.ranking_archive atompile.ranking_results atompile.sector_tables atompile.ranking_choices
    atompile.sectors atompile.edit_ranking nanollm.workshop.sector_answers nanollm.workshop.ranking_menus
    nanollm.workshop.ranking_loads nanollm.workshop.sector_inputs nanollm.workshop.sector_archive
    nanollm.workshop.body_archive nanollm.gears.turn_live nanollm.rival.package
    """)
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (
            "sector-menus",
            "sector-train",
            "lighter-paths",
            "ranking-menus",
            "ranking-test",
            "ranking-logits",
        )
    }
    cfg = read(paths["edit-ranking.json"])
    n, m = cfg["parents"], cfg["train"]
    counts = dict(
        rotors=dict(geometry=3),
        games=dict(train=m, test=n),
        measurements=dict(train=7 * m, test=7 * n),
        decisions=dict(test=45 * n),
        coefficients=dict(train=2),
    )
    info = dict(
        protocol=pins["edit-ranking.json"],
        menus=pins["ranking-menus.json"],
        counts=counts,
        package=digest(Path("src/nanollm/workshop/ranking_archive.py")),
        scripts=scripts,
        sources=pins,
        raw=raw,
    )
    proof = read(reports / "edit-ranking-audit.json")
    scores = read(paths["results.json"])
    actual = {k: scores[k] for k in ("count", "groups", "panels", "primary")}
    signature = hashlib.sha256(
        json.dumps(actual, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    menus = read(paths["ranking-menus.json"])["summary"]
    test = read(paths["ranking-test.json"])
    source = {
        k: scripts[k]
        for k in (
            "atompile.ranking_results",
            "atompile.sectors",
            "atompile.ranking_choices",
            "nanollm.workshop.ranking_loads",
        )
    }
    source["script"] = digest(Path("scripts/workshop/ranking_report.py"))
    source["atompile.sector_results"] = digest(Path("src/atompile/sector_results.py"))
    if (
        any(record[k] != v or proof[k] != v for k, v in info.items())
        or any(record[k] != v for k, v in receipt.items())
        or any(digest(Path(k)) != v for k, v in cfg["sources"].items())
        or record["card"] != digest(Path("cards/edit-ranking.md"))
        or any(digest(folder / "provenance" / k) != v for k, v in pins.items())
        or read(folder / "manifest.json")["counts"] != counts
        or scores["source"] != source
        or scores["protocol"] != pins["edit-ranking.json"]
        or scores["menus"] != pins["ranking-menus.json"]
        or scores["fit"] != pins["ranking-fit.json"]
        or scores["original"] != pins["sector-fit.json"]
        or scores["choices"] != pins["ranking-choices.json"]
        or scores["test"] != pins["ranking-test.json"]
        or scores["primary"]
        != actual["panels"]["main.2000"]["contrasts"]["plain.league minus original.league"]
        or test["choices"] != scores["choices"]
        or test["rows"] != n
        or test["drawings"] != 7 * n
        or test["loads"] != 112 * n
        or menus["distinct_children"] != 6 * n
        or menus["groups"] != actual["groups"]
        or proof["result"] != signature
        or proof["dataset"] != receipt["sha256"]
        or proof["drawings"] != 7 * (n + m)
        or proof["unique"] != read(paths["sector-train.json"])["distinct"] + 7 * n
    ):
        raise ValueError("Changed ranking decisions, measurements, source code or transfer data")


def whole_pattern_games(folder, reports, record, receipt):
    from atompile import pattern_releases

    pattern_releases.dataset(folder, reports, record, receipt, combined=False)


def rim_responses(folder, reports, record, receipt):
    rules = (
        "compliance",
        "sector-flex",
        "rim-recovery",
        "reinforce",
        "reinforce-guard",
        "rim-arcs",
    )
    docs = (
        "reinforce",
        "reinforce-loads",
        "reinforce-audit",
        "reinforce-results",
        "reinforce-guard",
        "rim-release-plan",
        "rim-release-audit",
        "rim-recovery",
        "rim-arcs-plan",
        "rim-arcs",
        "sector-flex-plan",
        "sector-flex-audit",
        "sector-restarts-audit",
        "lighter-gears",
        "lighter-response",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in ("reinforce.json.gz", "rim-arcs.json.gz", "sector-menus.json.gz")
    }
    scripts = rebuild_digests("""
        atompile.rim_responses atompile.rim_edits atompile.reinforce atompile.regrow_results
        atompile.rim_arcs atompile.rim_recovery atompile.elastic_gears atompile.compliance
        atompile.gear_states atompile.free_states atompile.gear_bodies atompile.sector_tables
        atompile.sector_flex nanollm.workshop.elastic_archive nanollm.workshop.elastic_points
        nanollm.workshop.flex_panel nanollm.workshop.response_points nanollm.workshop.body_archive
        nanollm.rival.package nanollm.gears.turn_live
    """)
    proof = read(reports / "rim-responses-audit.json")
    trials = dict(reinforce=18, travel=11, direct=42, restarted=12, arcs=3)
    findings = proof["findings"]
    states = {k: findings[k]["states"] for k in trials}
    counts = dict(
        rotors=dict(geometry=3),
        trials=trials,
        readings=states,
        states=states,
        rules=dict(settings=6),
        **{
            k: dict(search=n)
            for k, n in dict(parents=2, steps=56, proposals=606, history=1).items()
        },
    )
    details = dict(
        package=digest(Path("src/nanollm/workshop/response_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    start = read(paths["rim-release-plan.json"])
    reread = read(paths["rim-release-audit.json"])["states"]
    arc = read(paths["rim-arcs.json"])
    returns = sum(v["record"] is not None for t in reread.values() for v in t.values())
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/rim-responses.md")))
        or proof
        != dict(
            **details,
            dataset=receipt["sha256"],
            findings=findings,
            states=sum(states.values()),
            unique_states=proof["unique_states"],
            atom_records=sum(x["sites"] for x in findings.values()),
            bodies=proof["bodies"],
            elastic_origins=468,
            releases=returns + findings["arcs"].get("releases", 0),
        )
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or trials != {k: v["trials"] for k, v in findings.items()}
        or states["reinforce"] != 150
        or states["travel"] > 99
        or states["arcs"] != arc["measured"]
        or states["direct"] + states["restarted"] != 468 + returns
        or len(start["records"]) != 54
        or len(reread) != 52
        or sum(map(len, reread.values())) != 416
        or sum(v.get("reused", 0) for v in findings.values()) != 468
        or not 1 <= proof["unique_states"] <= sum(states.values())
        or not 18 <= proof["bodies"] <= sum(trials.values())
    ):
        raise ValueError("Inconsistent atomic responses or search history")


def tooth_combinations_games(folder, reports, record, receipt):
    from atompile import pattern_releases

    pattern_releases.dataset(folder, reports, record, receipt, combined=True)


def one_tooth_games(folder, reports, record, receipt):
    from atompile import repair_releases

    repair_releases.dataset(folder, reports, record, receipt)


def fixed_rim(folder, reports, record, receipt):
    labels = (
        "fixed-rim-designs",
        "fixed-rim-plan",
        "fixed-rim",
        "fixed-rim-grids",
        "fixed-rim-training",
        "fixed-rim-interactions",
        "fixed-rim-transfer",
        "pattern-inputs",
        "pattern-train",
        "whole-pattern-dataset",
    )
    paths = {
        **{k + ".json": reports / (k + ".json") for k in labels},
        "fixed-rim-rules.json": Path("configs/fixed-rim.json"),
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in ("fixed-rim-proof", "fixed-rim-costs")
    }
    scripts = rebuild_digests("""
        atompile.fixed_tables atompile.fixed_rim atompile.tooth_interactions atompile.gear_rims
        atompile.pattern_costs atompile.whole_pattern atompile.pattern_tables nanollm.workshop.pattern_archive
        nanollm.workshop.rim_drawings nanollm.workshop.fixed_rim_scores nanollm.workshop.fixed_rim_measures
        nanollm.workshop.fixed_rim nanollm.rival.package
    """)
    parent = "f00924115e71042aed150114bd7463eac547cb6d6ebd72e83fdf2299b4cbedaf"
    designs = read(paths["fixed-rim-designs.json"])
    plan = read(paths["fixed-rim-plan.json"])
    first = read(paths["fixed-rim-training.json"])
    result = read(paths["fixed-rim.json"])
    proof = read(reports / "fixed-rim-audit.json")
    n1, n2 = first["readings"], result["reactions"]
    counts = dict(
        rotors=dict(geometry=3),
        edits=dict(geometry=224),
        layouts=dict(size=40, mixed=21),
        excluded=dict(geometry=17619),
        designs=dict(geometry=49),
        selections=dict(train=45),
        sites=dict(train=64, test=64),
        costs=dict(train=2048, test=2192),
        panels=dict(train=524288, test=1122304),
    )
    details = dict(
        package=digest(Path("src/nanollm/workshop/fixed_archive.py")),
        parent=parent,
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    test = proof["test"]
    expected = dict(
        **details,
        dataset=receipt["sha256"],
        drawings=49,
        readings=n1 + n2,
        primary=result["primary"],
        secondary=result["secondary"],
        train=dict(readings=n1, missed=0, clipped=0),
        test=test,
    )
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/fixed-rim.md")))
        or proof != expected
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or (n1, n2) != (19922944, 40402944)
        or set(test) != {"readings", "missed", "clipped"}
        or test["readings"] != n2
        or any(type(v) is not int or v < 0 for v in test.values())
        or test["missed"] + test["clipped"] > n2
        or designs["archive"] != parent
        or designs["training"] != sources["pattern-train.json"]
        or designs["settings"] != sources["fixed-rim-rules.json"]
        or designs["inputs"] != sources["pattern-inputs.json"]
        or designs["proof"] != raw["fixed-rim-proof.json.gz"]
        or result["costs"] != raw["fixed-rim-costs.json.gz"]
        or result["grid"] != sources["fixed-rim-grids.json"]
        or result["scorer"] != scripts["nanollm.workshop.fixed_rim_scores"]
        or result["designs"] != sources["fixed-rim-designs.json"]
        or plan["designs"] != result["designs"]
        or result["plan"] != sources["fixed-rim-plan.json"]
        or first["plan"] != result["plan"]
        or read(paths["fixed-rim-transfer.json"])["summary"] != sources["fixed-rim.json"]
        or read(paths["fixed-rim-interactions.json"])["summary"]
        != sources["fixed-rim-training.json"]
        or read(paths["whole-pattern-dataset.json"])["sha256"] != parent
        or len(plan["geometries"]) != 49
        or len(plan["subsets"]) != 32
        or sum(len(x["words"]) for x in plan["jobs"]) != 2192
    ):
        raise ValueError("Changed fixed drawing, signed measurements or audit")


def pair_trial_games(folder, reports, record, receipt):
    from atompile import pair_releases

    pair_releases.dataset(folder, reports, record, receipt)


def rim_histories(folder, reports, record, receipt):
    rules = ("sector-flex", "rim-reversal", "shape-change")
    docs = (
        "rim-responses-dataset",
        "rim-responses-audit",
        "sector-flex-audit",
        "sector-restarts-audit",
        "rim-release-plan",
        "rim-release-audit",
        "rim-recovery",
        "shape-change-plan",
        "rim-reversal",
        "shape-change",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k + ".json.gz": digest(reports / (k + ".json.gz")) for k in rules[1:]}
    scripts = rebuild_digests("""
        atompile.rim_histories atompile.history_states atompile.rim_reversal atompile.rim_recovery
        atompile.shape_change atompile.rim_signals atompile.rim_responses atompile.elastic_gears
        atompile.gear_states atompile.free_states nanollm.workshop.history_rows nanollm.workshop.history_forces
        nanollm.workshop.signal_rows nanollm.workshop.elastic_points nanollm.workshop.elastic_archive
        nanollm.workshop.body_archive nanollm.rival.package nanollm.gears.turn_live
    """)
    parent = "4484e7d4b6ca0cf3ebbe507b624c02497935391a7d28d6b75c487048b0aa32b7"
    first = read(paths["rim-reversal.json"])
    second = read(paths["shape-change.json"])
    schedule = read(paths["shape-change-plan.json"])
    headers = schedule["trials"]
    proof = read(reports / "rim-histories-audit.json")
    sizes = dict(cycle=8, hold=1, write=2, other=2, strong=2)
    attempts = pulses = sites = knots = path_sites = 0
    for uid, ref in headers.items():
        trial = first["trials"][uid]
        arms = trial["arms"]
        ng = ref["sites"]
        if set(arms) != set(sizes) - ({"strong"} if ref["torque"] == 1000 else set()) or any(
            trial[k] != ref[k] for k in ("initial", "changed")
        ):
            raise ValueError("Unexpected reversal schedule")
        for arm, branch in arms.items():
            stop = branch["stop"]
            num = sizes[arm] if stop is None else stop["index"] + 1
            count = num - int(stop is not None and stop["reason"] == "stopped")
            attempts += num
            pulses += count
            sites += count * ng
        if second["histories"][uid]["stop"] is None:
            knots += 65
            path_sites += 65 * ng
    measures = dict(
        origin=(51, 511224),
        pulse=(pulses, sites),
        straight=(knots, path_sites),
        bent=(knots, path_sites),
    )
    panels = proof["panels"]
    if (
        set(panels) != set(measures)
        or panels["origin"]["unique"] != 42
        or any(
            (v["states"], v["sites"]) != measures[k]
            or not (0 if not v["states"] else 1) <= v["unique"] <= v["states"]
            for k, v in panels.items()
        )
        or not max(z["unique"] for z in panels.values())
        <= proof["unique_states"]
        <= sum(z["unique"] for z in panels.values())
    ):
        raise ValueError("Wrong signed or sampled state counts")
    counts = dict(
        trials=dict(histories=17),
        rules=dict(settings=1),
        rotors=dict(geometry=6),
        pulses=dict(branches=attempts),
        states={k: n for k, (n, m) in measures.items() if n},
    )
    if knots:
        counts["samples"] = dict(straight=knots, bent=knots)
    details = dict(
        package=digest(Path("src/nanollm/workshop/history_archive.py")),
        parent=parent,
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    expected = dict(
        **details,
        dataset=receipt["sha256"],
        panels=panels,
        unique_states=proof["unique_states"],
        outcomes=dict(pulses=first["counts"], paths=second["counts"]),
        states=sum(counts["states"].values()),
        atom_records=sum(v["sites"] for v in panels.values()),
    )
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/rim-histories.md")))
        or proof != expected
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or first["raw"] != raw["rim-reversal.json.gz"]
        or first["study"] != sources["rules-rim-reversal.json"]
        or second["samples"] != raw["shape-change.json.gz"]
        or second["plan"] != sources["shape-change-plan.json"]
        or schedule["study"] != sources["rules-shape-change.json"]
        or schedule["base"] != first["study"]
        or len(headers) != 17
        or set(headers) != set(first["trials"])
        or set(headers) != set(second["histories"])
        or 3 * sum(q["sites"] for q in headers.values()) != 511224
        or read(paths["rim-responses-dataset.json"])["sha256"] != parent
    ):
        raise ValueError("Changed preparation, histories or release counts")


def rim_angles(folder, reports, record, receipt):
    labels = (
        "angle-transfer-plan",
        "angle-tables",
        "pattern-test",
        "angle-transfer",
        "whole-pattern",
        "fixed-rim-training",
        "fixed-rim",
        "rim-cross",
        "fixed-rim-plan",
        "whole-pattern-dataset",
        "fixed-rim-dataset",
    )
    paths = {
        **{k + ".json": reports / (k + ".json") for k in labels},
        "angle-rules.json": Path("configs/angle-transfer.json"),
        "fixed-rules.json": Path("configs/fixed-rim.json"),
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in ("angle-transfer", "rim-cross-phases")
    }
    scripts = rebuild_digests("""
        atompile.rim_angles atompile.angle_transfer atompile.fixed_tables atompile.whole_pattern
        atompile.pattern_costs atompile.pattern_tables nanollm.workshop.angle_tables nanollm.workshop.angle_transfer
        nanollm.workshop.rim_cross nanollm.workshop.rim_cross_scores nanollm.workshop.pattern_archive nanollm.rival.package
    """)
    counts = dict(
        rotors=dict(geometry=3),
        edits=dict(geometry=224),
        layouts=dict(size=40, mixed=21),
        excluded=dict(geometry=17619),
        questions=dict(test=480),
        choices=dict(test=13440),
        settings=dict(test=256),
        panels=dict(test=65536),
        mounts=dict(fixed=128),
        pairs=dict(fixed=262144),
    )
    parent = "f00924115e71042aed150114bd7463eac547cb6d6ebd72e83fdf2299b4cbedaf"
    fixed = "ec31d6e6b5572c373333dd81054bac8d56de78e3504e454705bd5a621cace8fe"
    details = dict(
        parent=parent,
        fixed=fixed,
        package=digest(Path("src/nanollm/workshop/angle_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    full = read(paths["angle-transfer.json"])
    panels = read(paths["angle-tables.json"])
    pair = read(paths["rim-cross.json"])
    proof = read(reports / "rim-angles-audit.json")
    n = panels["readings"] + panels["original_readings"]
    n_pair = pair["contacts"]
    choices = proof["verified_choices"]
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/rim-angles.md")))
        or proof
        != dict(
            **details,
            dataset=receipt["sha256"],
            test_ticks=n,
            paired_ticks=n_pair,
            readings=n + n_pair,
            verified_choices=choices,
        )
        or read(folder / "manifest.json")["counts"] != counts
        or not 480 <= choices <= 13440
        or type(choices) is not int
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or read(paths["whole-pattern-dataset.json"])["sha256"] != parent
        or read(paths["fixed-rim-dataset.json"])["sha256"] != fixed
        or panels["source"] != sources["pattern-test.json"]
        or panels["original_readings"] != read(paths["pattern-test.json"])["readings"]
        or len(panels["rows"]) != 224
        or sum(v["readings"] for v in panels["rows"]) != panels["readings"]
        or full["plan"] != sources["angle-transfer-plan.json"]
        or panels["plan"] != full["plan"]
        or full["tables"] != sources["angle-tables.json"]
        or full["spec"] != sources["angle-rules.json"]
        or full["inputs"] != sources["whole-pattern.json"]
        or full["outcomes"] != raw["angle-transfer.json.gz"]
        or full["sources"]["implementation"] != scripts["nanollm.workshop.angle_transfer"]
        or pair["phases"] != raw["rim-cross-phases.json.gz"]
        or pair["scorer"] != scripts["nanollm.workshop.rim_cross_scores"]
        or pair["study"]["archive"] != fixed
        or pair["study"]["plan"] != sources["fixed-rim-plan.json"]
        or pair["results"] != [sources["fixed-rim-training.json"], sources["fixed-rim.json"]]
        or pair["reproduced"] != 3604480
        or n_pair != 19398656
        or len(pair["cells"]) != 24
    ):
        raise ValueError("Different angle grids, declarations or scores")


def rim_limits(folder, reports, record, receipt):
    rules = (
        "opposed-loads",
        "load-paths",
        "service-loads",
        "rim-thresholds",
        "torque-precision",
        "conditioned-rim",
        "shared-load",
        "rim-arcs",
    )
    docs = (
        "opposed-loads-plan",
        "load-paths-plan",
        "service-loads-plan",
        "shared-load-plan",
        "shared-load-bounds",
        "rim-arcs-plan",
        "path-openings",
        *rules[:6],
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (*rules[:6], "load-paths-search")
    }
    scripts = rebuild_digests("""
        atompile.rim_limits atompile.limit_states atompile.rim_signals atompile.opposed_loads atompile.conditioned_rim
        atompile.path_results atompile.service_loads atompile.rim_thresholds atompile.torque_precision
        atompile.gear_states atompile.shared_states atompile.rim_recovery atompile.rim_arcs
        atompile.shared_load atompile.free_states atompile.rim_responses
        nanollm.workshop.limit_rows nanollm.workshop.five_loads nanollm.workshop.body_cuts
        nanollm.workshop.signal_rows nanollm.workshop.signal_archive nanollm.workshop.elastic_archive
        nanollm.workshop.elastic_points nanollm.workshop.body_archive nanollm.rival.package
        nanollm.gears.turn_live
    """)
    proof = read(reports / "rim-limits-audit.json")
    trials = dict(opposed=4, paths=10, service=36, threshold=3, precision=1, conditioned=2)
    loads = dict(opposed=40, paths=100, service=288, threshold=24, precision=14, conditioned=20)
    limits = dict(opposed=84, paths=210, service=612, threshold=51, precision=16, conditioned=42)
    panels = proof["panels"]
    if set(panels) != set(limits) or any(
        not 0 <= v["unique"] <= v["states"] <= limits[k]
        or not 9000 * v["states"] <= v["sites"] <= 11274 * v["states"]
        for k, v in panels.items()
    ):
        raise ValueError("Changed number of signed load states")
    states = {k: v["states"] for k, v in panels.items() if v["states"]}
    counts = dict(
        rotors=dict(geometry=18),
        plans=dict(settings=6),
        proposals=dict(search=2304),
        trials=trials,
        loads=loads,
        states=states,
    )
    details = dict(
        package=digest(Path("src/nanollm/workshop/limit_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    proposals = {
        "boundary cycle": 123,
        "cap clearance": 27,
        "disconnected": 30,
        "duplicate": 336,
        "empty": 5,
        "imbalance": 665,
        "measured": 1118,
    }
    expected = dict(
        **details,
        dataset=receipt["sha256"],
        panels=panels,
        proposals=proposals,
        states=sum(states.values()),
        atom_records=sum(v["sites"] for v in panels.values()),
    )
    assignment = read(paths["service-loads-plan.json"])
    result = read(paths["service-loads.json"])
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/rim-limits.md")))
        or proof != expected
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or any(read(paths[k + ".json"])["raw"] != raw[k + ".json.gz"] for k in rules[:6])
        or any(read(paths[k + ".json"])["plan"] != sources[k + "-plan.json"] for k in rules[:3])
        or any(
            read(paths[k + "-plan.json"])["rules"] != sources["rules-" + k + ".json"]
            for k in rules[:3]
        )
        or states.get("conditioned", 0) < 2
        or read(paths["conditioned-rim.json"])["source"] != sources["opposed-loads.json"]
        or read(paths["conditioned-rim.json"])["rules"] != sources["rules-conditioned-rim.json"]
        or read(paths["conditioned-rim.json"])["prepared"]
        != read(paths["rules-conditioned-rim.json"])["starts"]
        or states["threshold"] != 51
        or states["precision"] != 16
        or read(paths["torque-precision.json"])["preserved"] != 14
        or read(paths["load-paths-plan.json"])["search"] != raw["load-paths-search.json.gz"]
        or assignment["calibrators"] != sources["opposed-loads.json"]
        or assignment["nominees"] != sources["load-paths-plan.json"]
        or assignment["controls"] != sources["opposed-loads-plan.json"]
        or result["torques"] != assignment["torques"]
        or result["summary"]["pushes"] != 240
        or result["calibration_checks"]["pushes"] != 48
    ):
        raise ValueError("Changed free rim tests or selection")


def loaded_mesh(folder, reports, record, receipt):
    paths = {
        **{
            "rules-" + k + ".json": Path("configs") / (k + ".json")
            for k in ("loaded-mesh", "mixed-teeth")
        },
        **{
            k + ".json": reports / (k + ".json")
            for k in (
                "mesh-control",
                "mesh-plan",
                "mesh-contact",
                "mesh-audit",
                "loaded-mesh",
                "tooth-patterns",
                "tooth-scan",
            )
        },
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k: digest(reports / k) for k in ("mesh-contact.json.gz", "tooth-scan.json.gz")}
    scripts = rebuild_digests("""
        atompile.loaded_gears atompile.gear_states atompile.mesh_results atompile.mesh_state
        nanollm.workshop.body_archive nanollm.workshop.rim_archive nanollm.workshop.mesh_trials
        nanollm.workshop.loaded_pair nanollm.workshop.loaded_mesh nanollm.workshop.sector_metric
        nanollm.gears.stationary nanollm.workshop.tooth_scan nanollm.workshop.tooth_loading
        nanollm.workshop.tooth_patterns nanollm.workshop.mixed_teeth nanollm.workshop.small_rim
        nanollm.workshop.five_loads nanollm.gears.turn_live nanollm.rival.package
    """)
    proof = read(reports / "loaded-mesh-audit.json")
    audit = read(paths["mesh-audit.json"])
    comp = read(paths["loaded-mesh.json"])
    n = audit["endpoints"]
    n_sites = n * 13880
    ok = 1024 - len(comp["unavailable"])
    counts = dict(
        rotors=dict(geometry=4),
        measurements=dict(calibration=1, practice=1024),
        states=dict(calibration=1, practice=n),
        task=dict(practice=1),
    )
    checked = dict(
        calibration=dict(checked=1, atom_records=15792, usable=1),
        practice=dict(checked=n, atom_records=n_sites, usable=ok),
    )
    details = dict(
        package=digest(Path("src/nanollm/workshop/mesh_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/loaded-mesh.md")))
        or proof
        != dict(
            **details,
            dataset=receipt["sha256"],
            states=n + 1,
            atom_records=15792 + n_sites,
            verified=checked,
        )
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or not 1 <= n <= 1024
        or not 0 <= ok <= n
        or audit["cases"] != 1024
        or audit["atom_records"] != n_sites
        or comp["plan"] != sources["mesh-plan.json"]
        or comp["measurements"] != sources["mesh-contact.json"]
        or comp["audit"] != sources["mesh-audit.json"]
        or audit["plan"] != comp["plan"]
        or audit["record"] != comp["measurements"]
        or sum(d["accepted"] for d in comp["overall"]["designs"].values()) != ok
    ):
        raise ValueError("Different Loaded Mesh bodies, forces or signed comparisons")


def gear_rims(folder, reports, record, receipt):
    paths = {
        **{
            "rules-" + k + ".json": Path("configs") / (k + ".json")
            for k in ("small-rim", "mixed-teeth", "five-loads", "compliance")
        },
        **{
            k + ".json": reports / (k + ".json")
            for k in (
                "small-rim-plan",
                "small-rim-elastic",
                "small-rim-audit",
                "small-rim-drives",
                "small-rim",
                "mixed-teeth",
                "tooth-loading",
                "tooth-patterns",
                "tooth-scan",
                "tooth-motion",
                "mixed-results",
            )
        },
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in (
            "small-rim-elastic.json.gz",
            "small-rim-drives.json.gz",
            "tooth-loading.json.gz",
            "tooth-scan.json.gz",
            "tooth-motion.json.gz",
            "compliance.json",
            "lighter-response.json",
            "body-drives.json",
            "shape-budget.json",
            "body-search.json",
            "lighter-gears.json",
        )
    }
    scripts = rebuild_digests("""
        atompile.gear_rims atompile.rim_results atompile.rebuild_geometry nanollm.gears.carve
        atompile.gear_states atompile.tooth_patterns nanollm.workshop.body_cuts atompile.five_loads
        atompile.small_rim atompile.regrow_results atompile.tooth_motion nanollm.workshop.rim_drawings
        nanollm.workshop.rim_measurements nanollm.workshop.small_rim nanollm.workshop.body_archive
        nanollm.workshop.tooth_scan nanollm.workshop.tooth_loading nanollm.workshop.tooth_patterns
        nanollm.workshop.mixed_teeth nanollm.workshop.five_loads nanollm.workshop.tooth_motion
        nanollm.workshop.small_rim_drive nanollm.workshop.two_archive nanollm.rival.package nanollm.gears.turn_live
    """)
    proof = read(reports / "gear-rims-audit.json")
    size = read(paths["small-rim.json"])
    audit = read(paths["small-rim-audit.json"])
    mixed = read(paths["mixed-results.json"])
    plan = read(paths["tooth-patterns.json"])
    states = 36 + audit["points"]
    counts = dict(
        rotors=dict(geometry=3),
        edits=dict(geometry=224),
        layouts=dict(size=40, mixed=21),
        parts=dict(geometry=60),
        costs=dict(mixed=256),
        tasks=dict(size=1, mixed=1),
        trials=dict(size=40),
        cycles=dict(size=states),
        states=dict(size=states),
        equilibria=dict(mixed=53760),
        launches=dict(size=9728, mixed=2560),
    )
    details = dict(
        package=digest(Path("src/nanollm/workshop/rim_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    motion = proof["motion"]
    optima = proof["optima"]
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/gear-rims.md")))
        or proof
        != dict(
            **details,
            dataset=receipt["sha256"],
            states=states,
            trials=40,
            drawings=60,
            stationary_drawings=21,
            atom_records=357516 + audit["atom_records"],
            new_atom_records=audit["atom_records"],
            motion=motion,
            shared=128,
            distinct_starts=12160,
            optima=optima,
        )
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or not 36 <= states <= 360
        or size["cycles"] != sources["small-rim-elastic.json"]
        or size["audit"] != sources["small-rim-audit.json"]
        or size["launches"] != sources["small-rim-drives.json"]
        or mixed["motion_report"] != sources["tooth-motion.json"]
        or mixed["stationary_report"] != sources["tooth-scan.json"]
        or mixed["choices"] != sources["tooth-patterns.json"]
        or {k: v["starts"] for k, v in motion.items()} != counts["launches"]
        or {k: v["reused"] for k, v in motion.items()} != {"size": 256, "mixed": 0}
        or any(v["shared"] != 128 for v in motion.values())
        or {k: v["pattern"] for k, v in optima.items()}
        != {k: v["name"] for k, v in plan["best"].items()}
    ):
        raise ValueError("Different Gear Rims geometry, trials or scores")


def machine_practice(folder, reports, record, receipt):
    from atompile import practice as scorer
    from atompile import practice_pairs, practice_scores

    entries = (
        "practice-questions",
        "practice-players",
        "practice-replay",
        "inkling-practice",
        "inkling-practice-replay",
        "practice-answers",
        "practice-scores",
        "inkling-practice-scores",
    )
    files = {
        **{k + ".json": reports / (k + ".json") for k in entries},
        "machine-practice.json": Path("configs/machine-practice.json"),
        "inkling-settings.json": Path("configs/inkling-practice.json"),
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(path) for k, path in files.items()}
    scripts = rebuild_digests("""
        atompile.practice atompile.practice_scores atompile.practice_compare atompile.inkling_practice
        atompile.practice_tables atompile.practice_pairs
    """)
    counts = dict(
        questions=dict(original=384, rotated=288),
        answers=dict(practice=384),
        options=dict(practice=2304),
        decisions=dict(original=11136, rotated=8352),
    )
    home = Path("examples/benchmark")
    key = home / "key.json"
    games = scorer.load(key, digest(key))
    r = read(reports / "practice-answers.json")
    gpt = read(reports / "practice-scores.json")
    ink = read(reports / "inkling-practice-scores.json")
    replies = [
        (home / f).read_bytes().splitlines() for f in ("inkling.jsonl", "inkling-rotated.jsonl")
    ]
    summaries = dict(gpt["scores"], inkling=scorer.evaluate(games, *replies))
    params = dict(
        sources=sources,
        scripts=scripts,
        counts=counts,
        package=digest(Path("src/nanollm/workshop/practice_archive.py")),
        questions=scorer.RECEIPT,
        key=digest(key),
        predictions=digest(reports / "practice-predictions.json.gz"),
        roster=list(practice_pairs.PLAYERS),
    )
    check = dict(
        **params,
        dataset=receipt["sha256"],
        options=2304,
        prompts=672,
        players=29,
        decisions=19488,
        logits=116928,
        summary_sha256=practice_scores.sha(practice_scores.encode(summaries)),
    )
    if (
        record != dict(**receipt, **params, card=digest(Path("cards/machine-practice.md")))
        or check != read(reports / "machine-practice-audit.json")
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or sources["practice-questions.json"] != scorer.RECEIPT
        or r["key_sha256"] != params["key"]
        or r["scorer"] != scripts["atompile.practice"]
        or set(summaries) != set(params["roster"])
        or gpt["record"] != sources["practice-players.json"]
        or gpt["replay"] != sources["practice-replay.json"]
        or ink["record"] != sources["inkling-practice.json"]
        or ink["replay"] != sources["inkling-practice-replay.json"]
        or any(
            doc["answers"] != sources["practice-answers.json"] or doc["packet"] != scorer.RECEIPT
            for doc in (ink, gpt)
        )
    ):
        raise ValueError("Changed Machine Practice prompts, decisions or grades")


def tooth_directions(folder, reports, record, receipt):
    labels = (
        "direction-changes",
        "angle-library",
        "angle-designs",
        "angle-validation",
        "angular-resolution",
        "reversible-teeth-plan",
        "reversible-teeth",
        "tooth-scan",
        "whole-pattern-dataset",
    )
    paths = {
        **{k + ".json": reports / (k + ".json") for k in labels},
        "angular-rules.json": Path("configs/angular-resolution.json"),
        "reversible-rules.json": Path("configs/reversible-teeth.json"),
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (
            "angle-library",
            "tooth-scan",
            "angle-validation",
            "reversible-teeth-list",
            "reversible-trials",
        )
    }
    scripts = rebuild_digests("""
        atompile.tooth_directions atompile.reversible_results atompile.reversible_teeth
        atompile.angle_results atompile.angular_resolution atompile.pattern_costs
        atompile.tooth_patterns atompile.pattern_tables nanollm.workshop.angle_search
        nanollm.workshop.angle_validation nanollm.workshop.reversible_search
        nanollm.workshop.reversible_trials nanollm.workshop.pattern_archive nanollm.rival.package
    """)
    counts = dict(
        rotors=dict(geometry=3),
        edits=dict(geometry=224),
        layouts=dict(size=40, mixed=21),
        excluded=dict(geometry=17619),
        questions=dict(search=25),
        solutions=dict(search=25),
        contacts=dict(search=4096),
        candidates=dict(search=27851),
        roles=dict(search=4),
        changes=dict(search=19),
        settings=dict(verification=25),
        signed=dict(previous=2048, interpolated=28672, refined=57344, quarter=36864),
    )
    details = dict(
        package=digest(Path("src/nanollm/workshop/direction_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    curve = read(paths["direction-changes.json"])
    local = read(paths["angle-library.json"])
    picks = read(paths["angle-designs.json"])
    measured = read(paths["angle-validation.json"])
    first = read(paths["angular-resolution.json"])
    decision = read(paths["reversible-teeth-plan.json"])
    final = read(paths["reversible-teeth.json"])
    proof = read(reports / "tooth-directions-audit.json")
    signed = dict(previous=4096, interpolated=57344, refined=344064, quarter=73728)
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/tooth-directions.md")))
        or proof
        != dict(
            **details,
            dataset=receipt["sha256"],
            local=500192,
            signed=signed,
            readings=979424,
            verified_choices=25,
        )
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or curve["library"] != sources["angle-library.json"]
        or curve["plans"] != sources["angle-designs.json"]
        or curve["software"]["nanollm.workshop.direction_archive"] != details["package"]
        or curve["runner"] != digest(Path("scripts/workshop/direction_changes.py"))
        or len(curve["changes"]) != 19
        or local["sha256"] != raw["angle-library.json.gz"]
        or local["plan"] != sources["angular-rules.json"]
        or local["readings"] != 500192
        or picks["library"] != sources["angle-library.json"]
        or local["prior"] != sources["tooth-scan.json"]
        or read(paths["tooth-scan.json"])["archive"] != raw["tooth-scan.json.gz"]
        or measured["choices"] != sources["angle-designs.json"]
        or measured["sha256"] != raw["angle-validation.json.gz"]
        or first["measurements"] != sources["angle-validation.json"]
        or first["choices"] != measured["choices"]
        or decision["candidates"]["sha256"] != raw["reversible-teeth-list.json.gz"]
        or decision["original"] != first["choices"]
        or decision["summary"]["count"] != 27851
        or decision["roles"] != final["roles"]
        or final["plan"] != sources["reversible-teeth-plan.json"]
        or final["spec"] != sources["reversible-rules.json"]
        or final["raw"]["sha256"] != raw["reversible-trials.json.gz"]
        or final["results"]["readings"] != signed["quarter"]
    ):
        raise ValueError("Different duty-cycle scores or full-gear measurements")


def rim_signals(folder, reports, record, receipt):
    rules = ("warm-rim", "shared-load", "rim-arcs", "sector-flex")
    docs = (
        "warm-rim-plan",
        "warm-rim-audit",
        "warm-rim",
        "shared-load-plan",
        "shared-load",
        "rim-arcs-plan",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k: digest(reports / k) for k in ("shared-load.json.gz", "warm-rim-samples.jsonl.gz")}
    scripts = rebuild_digests("""
        atompile.rim_signals atompile.rim_traces atompile.gear_states atompile.warm_rim
        atompile.shared_states atompile.rim_recovery atompile.rim_arcs atompile.shared_load
        atompile.free_states atompile.rim_responses nanollm.workshop.signal_rows
        nanollm.workshop.shared_load nanollm.workshop.response_points nanollm.workshop.warm_steps
        nanollm.workshop.warm_starts nanollm.workshop.warm_rim nanollm.workshop.elastic_archive
        nanollm.workshop.elastic_points nanollm.workshop.body_archive nanollm.rival.package
        nanollm.gears.turn_live
    """)
    h = read(paths["warm-rim.json"])
    t = read(paths["warm-rim-audit.json"])
    s = read(paths["shared-load.json"])
    proof = read(reports / "rim-signals-audit.json")
    states = s["loads"] - s["status"].get("stopped", 0) + s["releases"]
    rows = t["matched_files"] - t["endpoints"]
    n = proof["counts"]["samples"]["transient"]
    counts = dict(
        rotors=dict(geometry=4),
        starts=dict(transient=3, shared=3),
        plans=dict(settings=2),
        branches=dict(transient=rows),
        samples=dict(transient=n),
        cycles=dict(shared=15),
        loads=dict(shared=30),
    )
    if t["endpoints"]:
        counts["endpoints"] = dict(transient=t["endpoints"])
    if states:
        counts["states"] = dict(shared=states)
    details = dict(
        package=digest(Path("src/nanollm/workshop/signal_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    trials = {
        k: dict(
            correct=v["correct"],
            directions=v["directions"],
            preparations=v["starts"],
            both=v["both"],
        )
        for k, v in h["primary"].items()
    }
    heat = dict(
        endpoints=t["endpoints"],
        sites=t["endpoint_bytes"] // 72,
        observer=trials,
        steps=h["completed_steps"],
    )
    free = dict(
        states=states,
        unique=proof["shared"]["unique"],
        sites=proof["shared"]["sites"],
        assignments=s["unique"],
        loads=s["loads"],
        returns=s["returns"],
        passed=s["passed"],
    )
    links = dict(lighter="previous", reinforced="reinforced")
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/rim-signals.md")))
        or proof
        != dict(
            **details,
            dataset=receipt["sha256"],
            matches=links,
            transient=heat,
            shared=free,
            states=heat["endpoints"] + states,
            atom_records=heat["sites"] + free["sites"],
        )
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or t["endpoints"] != h["endpoints"]
        or t["endpoint_bytes"] != heat["sites"] * 72
        or len(h["cases"]) != 33
        or set(trials) != {"stock", "lighter", "reinforced"}
        or any(t["directions"] != 16 or t["preparations"] != 8 for t in trials.values())
        or s["loads"] != 30
        or s["unique"] != 12
        or not 0 <= free["unique"] <= states
        or not 9134 * states <= free["sites"] <= 9298 * states
        or not rows <= n <= 151 * rows
        or h["samples"] != raw["warm-rim-samples.jsonl.gz"]
        or s["raw"] != raw["shared-load.json.gz"]
        or h["plan"] != sources["warm-rim-plan.json"]
        or s["plan"] != sources["shared-load-plan.json"]
    ):
        raise ValueError("Different transient or shared force records")


def balanced_gears(folder, reports, record, receipt):
    rules = (
        "compliance",
        "five-chains",
        "balanced-rim",
        "force-choices",
        "paired-chains",
        "two-rims",
    )
    docs = (
        "five-chains",
        "five-chains-loads",
        "five-chains-audit",
        "five-chains-results",
        "balanced-rim-plan",
        "balanced-rim-loads",
        "balanced-rim-audit",
        "balanced-rim",
        "force-choices-plan",
        "force-choices-audit",
        "force-choices",
        "small-rim-plan",
        "paired-chains-plan",
        "paired-chains-audit",
        "paired-chains",
        "two-rims-plan",
        "two-rims-audit",
        "two-rims",
        "compact-drive-plan",
        "compact-drive-motion",
        "compact-drive",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "rules-five-loads.json": Path("configs/five-loads.json"),
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in (
            "balanced-rim-cuts.json.gz",
            "balanced-rim-loads.json.gz",
            "force-choices.json.gz",
            "paired-chains.json.gz",
            "two-rims.json.gz",
            "compact-drive.json.gz",
        )
    }
    scripts = rebuild_digests("""
        atompile.balanced_gears atompile.balanced_rim atompile.five_chains atompile.reinforce
        nanollm.workshop.balanced_launches nanollm.workshop.rim_measurements nanollm.workshop.compact_drive
        atompile.balanced_motion atompile.rim_results atompile.compact_drive atompile.small_rim atompile.five_loads
        atompile.force_choices atompile.two_rims atompile.gear_rims atompile.rebuild_geometry nanollm.gears.carve
        nanollm.workshop.body_cuts atompile.regrow_results atompile.rim_responses
        atompile.elastic_gears atompile.compliance atompile.gear_states atompile.sector_tables
        nanollm.workshop.elastic_archive nanollm.workshop.elastic_points nanollm.workshop.balanced_drawings
        nanollm.workshop.rim_drawings nanollm.workshop.small_rim nanollm.workshop.five_loads
        nanollm.workshop.body_archive nanollm.rival.package nanollm.gears.turn_live
    """)
    proof = read(reports / "balanced-gears-audit.json")
    findings = proof["findings"]
    x = read(paths["five-chains-loads.json"])
    y = read(paths["balanced-rim-loads.json"])
    z = read(paths["force-choices.json"])
    p = read(paths["paired-chains.json"])
    t = read(paths["two-rims.json"])
    tp = read(paths["two-rims-plan.json"])
    trials = dict(chains=30, compact=68, forces=35, pairs=30, transfer=46)
    states = dict(
        chains=sum(len(i["readings"]) for i in x["trials"].values()),
        compact=y["points"],
        forces=z["states"],
        pairs=p["states"],
        transfer=t["states"],
    )
    counts = dict(
        rotors=dict(geometry=3),
        edits=dict(geometry=32),
        trials=trials,
        readings=states,
        states=states,
        rules=dict(settings=6),
        plans=dict(selection=5),
        attempts=dict(compact=5741),
        drive=dict(compact=1),
        launches=dict(compact=768),
    )
    details = dict(
        package=digest(Path("src/nanollm/workshop/balanced_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    pairs = proof["paired"]
    plan = read(paths["compact-drive-plan.json"])
    motion = read(paths["compact-drive-motion.json"])
    joint = read(paths["compact-drive.json"])
    drive = dict(
        plan=sources["compact-drive-plan.json"],
        payload=motion["payload"],
        starts=motion["launches"],
        steps=motion["steps"],
        poses=proof["drive"]["poses"],
        winners=joint["winners"],
    )
    intersection = set(x["judgments"]) & set(y["judgments"])
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/balanced-gears.md")))
        or proof
        != dict(
            **details,
            dataset=receipt["sha256"],
            findings=findings,
            states=sum(states.values()),
            unique_states=proof["unique_states"],
            atom_records=sum(i["sites"] for i in findings.values()),
            unique_drawings=123,
            paired=pairs,
            drive=drive,
        )
        or read(folder / "manifest.json")["counts"] != counts
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or trials != {k: v["trials"] for k, v in findings.items()}
        or states != {k: v["states"] for k, v in findings.items()}
        or not 1 <= proof["unique_states"] <= sum(states.values())
        or t["plan"] != sources["two-rims-plan.json"]
        or tp["rules"] != sources["rules-two-rims.json"]
        or t["audit"] != sources["two-rims-audit.json"]
        or t["trials"] != raw["two-rims.json.gz"]
        or len(tp["drawings"]) != 23
        or len(tp["controls"]) != 17
        or len(t["labels"]) != 23
        or len(t["by_size"]) != 11
        or sum(t["leaders"]["all"][k]["forecast"]["n"] for k in ("963", "975")) != 19
        or plan["nominations"] != sources["balanced-rim-plan.json"]
        or plan["service"] != sources["rules-five-loads.json"]
        or plan["schedule"] != scripts["nanollm.workshop.compact_drive"]
        or motion["plan"] != drive["plan"]
        or joint["plan"] != drive["plan"]
        or drive["plan"] != "336420905e661ba8be9956e2945b0696353d383c3c0d8f79ef8c6f4ba4c065bc"
        or drive["starts"] != 768
        or motion["repeated"] != 768
        or not 0 <= drive["poses"] <= 48
        or joint["motion"] != sources["compact-drive-motion.json"]
        or joint["balance"] != sources["balanced-rim.json"]
        or set(joint["drawings"]) != set(plan["drawings"])
        or set(plan["drawings"]) != {"light", "stiff", "CD"}
        or pairs["matched"] != 28
        or len(pairs["matches"]) != 28
        or pairs["resolved"] != pairs["lower"] + pairs["tied"] + pairs["higher"]
        or any(
            q["carbon_sha256"] not in intersection
            or q["saved_mDa"] != 1249824
            or q["status"] != [r["judgments"][q["carbon_sha256"]]["status"] for r in (x, y)]
            for q in pairs["matches"].values()
        )
    ):
        raise ValueError("Different force or balance reports")


def trimmed_gears(folder, reports, record, receipt):
    rules = (
        "opposed-loads",
        "load-paths",
        "edge-trimming",
    )
    docs = (
        "opposed-loads-plan",
        "load-paths-plan",
        "load-paths",
        "edge-trimming-plan",
        "edge-trimming",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (
            "load-paths-search",
            "edge-trimming-search",
            "edge-trimming",
        )
    }
    scripts = rebuild_digests("""
        atompile.trimmed_gears atompile.load_tables atompile.edge_trimming atompile.edge_results
        atompile.path_results atompile.opposed_loads atompile.rim_limits atompile.rim_signals
        atompile.limit_states atompile.gear_states atompile.free_states atompile.shared_states
        nanollm.workshop.limit_rows nanollm.workshop.five_loads nanollm.workshop.body_cuts
        nanollm.workshop.signal_rows nanollm.workshop.signal_archive nanollm.workshop.elastic_archive
        nanollm.workshop.elastic_points nanollm.workshop.body_archive nanollm.rival.package nanollm.gears.turn_live
    """)
    proof = read(reports / "trimmed-gears-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/trim_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/trimmed-gears.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong trimmed-gears inputs or release identity")
    op, prior, before, plan, result = (read(paths[k + ".json"]) for k in docs)
    n = proof["states"]
    counts = dict(
        rotors=dict(geometry=19),
        plans=dict(settings=4),
        heritage=dict(free=1152),
        cuts=dict(weakest=1252, mean=1352),
        trials=dict(followup=12),
        loads=dict(followup=120),
        states=dict(followup=n),
    )
    if (
        proof["counts"] != counts
        or not 1 <= proof["unique"] <= n <= 252
        or not n * 9000 <= proof["atom_records"] <= n * 11274
        or any(
            d["rules"] != sources["rules-" + k + ".json"]
            for d, k in zip((op, prior, plan), rules, strict=True)
        )
        or prior["parent"] != sources["opposed-loads-plan.json"]
        or prior["search"] != raw["load-paths-search.json.gz"]
        or before["plan"] != sources["load-paths-plan.json"]
        or before["plan"] != plan["parent"]
        or plan["previous"] != sources["load-paths.json"]
        or plan["search"] != raw["edge-trimming-search.json.gz"]
        or result["plan"] != sources["edge-trimming-plan.json"]
        or result["previous"] != plan["previous"]
        or result["raw"] != raw["edge-trimming.json.gz"]
        or proof["paths"] != plan["paths"]
        or proof["trimmed"] != result["trimmed"]
        or len(plan["nominees"]) != 12
        or set(result["all_drawings"]["gears"]) != set(plan["roster"])
        or [plan["paths"][k]["removed_chains"] for k in ("weakest", "mean")] != [68, 71]
        or set(proof)
        != set(base) | {"dataset", "counts", "states", "unique", "atom_records", "paths", "trimmed"}
    ):
        raise ValueError("Changed trimming paths, measurements or comparisons")


def tooth_launches(folder, reports, record, receipt):
    rules = (
        "five-loads",
        "indexed-motion",
        "motion-search",
    )
    docs = (
        "pattern-inputs",
        "tooth-patterns",
        "tooth-motion",
        "mixed-results",
        "indexed-fields",
        "indexed-motion-pilot",
        "indexed-refinement",
        "reversible-teeth-plan",
        "motion-proposals",
        "motion-trials",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (
            "tooth-motion",
            "indexed-motion-pilot",
            "indexed-refinement",
            "motion-search",
            "motion-trials",
        )
    }
    scripts = rebuild_digests("""
        atompile.tooth_launches atompile.motion_search atompile.tooth_patterns atompile.motion_trials atompile.indexed_motion atompile.tooth_motion atompile.five_loads atompile.brake atompile.whole_pattern atompile.load_tables atompile.limit_states atompile.gear_states nanollm.workshop.motion_trials nanollm.workshop.motion_search nanollm.workshop.tooth_motion nanollm.workshop.tooth_patterns nanollm.workshop.mixed_teeth nanollm.workshop.small_rim_drive nanollm.workshop.body_cuts nanollm.workshop.five_loads nanollm.workshop.pattern_teacher nanollm.workshop.indexed_refinement nanollm.workshop.indexed_motion nanollm.workshop.indexed_fields nanollm.workshop.indexed_candidates nanollm.workshop.limit_rows nanollm.workshop.signal_rows nanollm.workshop.elastic_archive nanollm.workshop.body_archive
    """)
    proof = read(reports / "tooth-launches-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/indexed_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/tooth-launches.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong tooth-launches inputs or release identity")
    before, controls, latest = (
        read(paths[x + ".json"]) for x in ("tooth-motion", "motion-proposals", "motion-trials")
    )
    counts = dict(
        plans=dict(settings=13),
        rotors=dict(geometry=17),
        estimates=dict(pilot=5760),
        masks=dict(search=7664),
        launches=dict(earlier=2560, new=1536),
        paired=dict(earlier=1280, new=768),
    )
    if (
        proof["counts"] != counts
        or proof["launches"] != 4096
        or proof["atom_records"] != 154246
        or proof["estimates"] != 980992
        or proof["estimates"] != controls["estimates"]
        or before["recorded"] != 2560
        or before["repeated"] != 2560
        or latest["recorded"] != 1536
        or latest["repeated"] != 1536
        or latest["primary"] != proof["primary"]
        or latest["primary"]["passed_reference"] != 111
        or latest["roles"] != controls["roles"]
        or latest["primary"]["name"] != controls["roles"]["primary"]
        or latest["selection"] != sources["motion-proposals.json"]
        or latest["reference"] != sources["tooth-motion.json"]
        or latest["reference_pattern"] != "0" * 16
        or controls["trace"] != raw["motion-search.json.gz"]
        or latest["reporting"] != scripts["nanollm.workshop.motion_trials"]
        or set(proof)
        != set(base) | {"dataset", "counts", "launches", "atom_records", "estimates", "primary"}
    ):
        raise ValueError("Changed launches or estimates")


def load_feedback_games(folder, reports, record, receipt):
    from atompile import feedback_releases

    feedback_releases.dataset(folder, reports, record, receipt)


def exchange_loads(folder, reports, record, receipt):
    rules = ("flexible-exchange", "open-exchange", "sector-flex")
    reports_used = (
        "flexible-exchange-parents",
        "flexible-exchange-plan",
        "flexible-exchange",
        "exchange-parents",
        "exchange-choices",
        "exchange-fit",
        "exchange-test",
        "sector-flex",
        "rim-recovery",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in reports_used},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    scripts = rebuild_digests("""
        atompile.exchange_loads atompile.exchange_tables atompile.flexible_exchange
        atompile.exchange_choices atompile.exchange_panels atompile.exchange_strategy
        atompile.open_exchange atompile.rim_responses atompile.elastic_gears
        atompile.gear_states atompile.free_states atompile.gear_bodies atompile.sector_flex
        atompile.rim_recovery nanollm.workshop.exchange_loads nanollm.workshop.exchange_archive
        nanollm.workshop.response_points nanollm.workshop.elastic_points
        nanollm.workshop.flexible_exchange nanollm.workshop.body_archive
        nanollm.workshop.elastic_archive nanollm.rival.package nanollm.gears.turn_live
    """)
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in ("flexible-exchange", "exchange-parents", "exchange-logits")
    }
    proof = read(reports / "exchange-loads-audit.json")
    plan = read(paths["flexible-exchange-plan.json"])
    draws = read(paths["flexible-exchange-parents.json"])
    result = read(paths["flexible-exchange.json"])
    n = plan["distinct"]
    import gzip

    with gzip.open(reports / "flexible-exchange.json.gz") as file:
        packed = json.loads(file.read(12_000_001))
    if set(packed) != set(result["drawings"]):
        raise ValueError("Unexpected candidate records")
    earlier = read(reports / "sector-flex-audit.json")["states"]
    returns = read(reports / "rim-release-audit.json")["states"]
    seen = set()

    def states(readings, back):
        a = readings["zero"]["state_sha256"]
        b = [v["state_sha256"] for r in readings["arcs"].values() for v in r["rows"]]
        c = [v["record"]["state_sha256"] for v in back.values() if v["failure"] is None]
        loaded = [a, *b, *c]
        seen.update(loaded)
        return len(loaded)

    partial = 0
    size = atoms = 0
    for i, (case, group) in enumerate(zip(draws["parents"], plan["submitted"], strict=True)):
        sites = sum(case["counts"][:2])
        if group["id"] != case["id"] or set(group["changes"]) != {
            str(x) for x in group["moves"].values()
        }:
            raise ValueError("Changed legal votes")
        parent = case["id"] + ".parent"
        if states(earlier[parent]["record"]["measurement"], returns["direct." + parent]) != 17:
            raise ValueError("Incomplete reference")
        size += 17
        atoms += 17 * sites
        for k in group["changes"]:
            uid = f"{i}-{int(k):04d}"
            row = result["drawings"][uid]
            count = (
                0
                if row["status"] == "stopped"
                else 9 + sum(v["status"] != "stopped" for v in row["releases"].values())
            )
            info = packed[uid]["measurement"]
            if info["failure"] is not None:
                if count or len(info["partial"]) > 8:
                    raise ValueError("Unexpected child stop")
                partial += len(info["partial"])
                atoms += sites * len(info["partial"])
            elif states(info["measurement"], info["releases"]) != count:
                raise ValueError("Unexpected child endpoint list")
            size += count
            atoms += count * sites
    counts = dict(
        rotors=dict(geometry=3),
        games=dict(test=6),
        decisions=dict(test=6),
        coefficients=dict(train=1),
        nominations=dict(test=36),
        edits=dict(test=n),
        rules=dict(settings=1),
        trials=dict(direct=6 + n),
        readings=dict(direct=size),
        states=dict(direct=size),
    )
    details = dict(
        protocol=sources["rules-flexible-exchange.json"],
        package=digest(Path("src/nanollm/workshop/exchange_states.py")),
        sources=sources,
        scripts=scripts,
        raw=raw,
        counts=counts,
    )
    expected = dict(
        **details,
        dataset=receipt["sha256"],
        primary=result["primary"],
        states=size,
        unique_states=len(seen),
        partial=partial,
        atom_records=atoms,
    )
    if (
        record != dict(**receipt, **details, card=digest(Path("cards/exchange-loads.md")))
        or proof != expected
        or read(folder / "manifest.json")["counts"] != counts
        or len(draws["parents"]) != 6
        or n != len(result["drawings"])
        or not 6 <= n <= 36
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or result["inputs"]["plan"] != sources["flexible-exchange-plan.json"]
        or result["raw"] != raw["flexible-exchange.json.gz"]
        or result["choices"] != sources["exchange-choices.json"]
        or result["spring"] != sources["exchange-test.json"]
        or plan["models"] != sources["exchange-fit.json"]
        or plan["selection"] != sources["flexible-exchange-parents.json"]
    ):
        raise ValueError("Changed flexible exchange, physical decision or state counts")


def gear_recovery(folder, reports, record, receipt):
    rules = (
        "opposed-loads",
        "load-paths",
        "service-loads",
        "prepared-gears",
        "return-exchange",
    )
    docs = (
        "opposed-loads-plan",
        "load-paths-plan",
        "service-loads-plan",
        "service-loads",
        "return-exchange-plan",
        "exchange-choices",
        "return-exchange-choices",
        "return-exchange-screen",
        "prepared-gears",
        "return-exchange",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (
            "service-loads",
            "prepared-gears",
            "return-exchange-screen",
            "return-exchange",
        )
    }
    scripts = rebuild_digests("""
        atompile.gear_recovery atompile.load_tables atompile.prepared_gears atompile.conditioned_rim atompile.return_scores atompile.return_exchange atompile.flexible_exchange atompile.open_exchange atompile.exchange_choices atompile.exchange_strategy atompile.exchange_panels atompile.service_loads atompile.rim_thresholds atompile.rim_arcs atompile.path_results atompile.opposed_loads atompile.rim_limits atompile.rim_signals atompile.limit_states atompile.gear_states atompile.free_states atompile.shared_states nanollm.workshop.limit_rows nanollm.workshop.five_loads nanollm.workshop.body_cuts nanollm.workshop.signal_rows nanollm.workshop.patches nanollm.workshop.signal_archive nanollm.workshop.elastic_archive nanollm.workshop.elastic_points nanollm.workshop.body_archive nanollm.rival.package nanollm.gears.turn_live
    """)
    proof = read(reports / "gear-recovery-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/recovery_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/gear-recovery.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong gear-recovery inputs or release identity")
    op, hist, service, before, plan, original, picks, screen, prepared, final = (
        read(paths[k + ".json"]) for k in docs
    )
    selected = screen["finalists"]
    n = len(selected)
    if not 4 <= n <= 7:
        raise ValueError("Changed finalists")
    counts = dict(
        plans=dict(settings=9),
        rotors=dict(geometry=93),
        trades=dict(screen=88),
        trials=dict(untreated=12, prepared=12, screen=88, repaired=3 * n),
        loads=dict(untreated=96, prepared=96, screen=88, repaired=24 * n),
    )
    maximum = dict(untreated=204, prepared=204, screen=264, repaired=51 * n)
    states = proof["counts"]["states"]
    shots = sum(states.values())
    if (
        proof["counts"] != dict(**counts, states=states)
        or set(states) != set(maximum)
        or any(not 1 <= states[k] <= m for k, m in maximum.items())
        or not 1 <= proof["unique"] <= shots
        or shots != proof["states"]
        or not shots * 9800 <= proof["atom_records"] <= shots * 11274
        or any(
            z["rules"] != sources["rules-" + k + ".json"]
            for z, k in zip((op, hist, service), rules[:3], strict=True)
        )
        or any(
            z["raw"] != raw[k + ".json.gz"]
            for z, k in zip(
                (before, prepared, screen, final),
                ("service-loads", "prepared-gears", "return-exchange-screen", "return-exchange"),
                strict=True,
            )
        )
        or hist["parent"] != sources["opposed-loads-plan.json"]
        or service["controls"] != hist["parent"]
        or service["nominees"] != sources["load-paths-plan.json"]
        or before["plan"] != sources["service-loads-plan.json"]
        or prepared["prior"] != sources["service-loads.json"]
        or prepared["protocol"] != sources["rules-prepared-gears.json"]
        or plan["rules"] != sources["rules-return-exchange.json"]
        or picks["inventory"] != sources["return-exchange-plan.json"]
        or len(plan["children"]) != 88
        or plan["counts"] != [7310, 3584, 12828]
        or prepared["tests"] != 96
        or picks["control"] != sources["exchange-choices.json"]
        or picks["fit"] != original["fit"]
        or screen["players"] != sources["return-exchange-choices.json"]
        or final["screen"] != sources["return-exchange-screen.json"]
        or screen["players"] != final["players"]
        or selected != sorted(set(picks["unique"]) | set(screen["extra"].values()))
        or set(final["bodies"]) != set(map(str, selected))
        or final["tests"] != 24 * n
        or proof["selection"] != selected
        or proof["prepared"] != prepared["passed"]
        or proof["full"] != final["full"]
        or proof["primary"] != final["primary"]
        or set(proof)
        != set(base)
        | {
            "dataset",
            "counts",
            "states",
            "unique",
            "atom_records",
            "prepared",
            "selection",
            "full",
            "primary",
        }
    ):
        raise ValueError("Changed untreated, prepared or repaired measurements")


def repeated_loads(folder, reports, record, receipt):
    rules = (
        "prepared-gears",
        "load-sequences",
        "rim-patch",
        "steady-patch",
    )
    docs = (
        "opposed-loads-plan",
        "load-paths-plan",
        "service-loads-plan",
        "service-loads",
        "return-exchange-plan",
        "exchange-choices",
        "return-exchange-choices",
        "return-exchange-screen",
        "prepared-gears",
        "return-exchange",
        "load-sequences",
        "rim-patch-plan",
        "rim-patch",
        "steady-patch",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (
            "service-loads",
            "prepared-gears",
            "return-exchange-screen",
            "return-exchange",
            "load-sequences",
            "steady-patch",
        )
    }
    scripts = rebuild_digests("""
        atompile.repeated_loads atompile.load_sequences atompile.steady_patch atompile.rim_patch nanollm.workshop.recovery_archive atompile.gear_recovery atompile.load_tables atompile.prepared_gears atompile.conditioned_rim atompile.return_scores atompile.return_exchange atompile.flexible_exchange atompile.open_exchange atompile.exchange_choices atompile.exchange_strategy atompile.exchange_panels atompile.service_loads atompile.rim_thresholds atompile.rim_arcs atompile.path_results atompile.opposed_loads atompile.rim_limits atompile.rim_signals atompile.limit_states atompile.gear_states atompile.free_states atompile.shared_states nanollm.workshop.limit_rows nanollm.workshop.five_loads nanollm.workshop.body_cuts nanollm.workshop.signal_rows nanollm.workshop.patches nanollm.workshop.signal_archive nanollm.workshop.elastic_archive nanollm.workshop.elastic_points nanollm.workshop.body_archive nanollm.rival.package nanollm.gears.turn_live
    """)
    proof = read(reports / "repeated-loads-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/sequence_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/repeated-loads.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong repeated-loads inputs or release identity")
    history = read(reports / "load-sequences.json")
    exceptions = read(reports / "steady-patch.json")
    trials = proof["counts"]["states"]
    counts = dict(
        plans=dict(settings=18),
        rotors=dict(geometry=10),
        references=dict(previous=4, markers=1),
        trials=dict(steady=12, ascending=6, descending=6),
        cycles=dict(ascending=144, descending=144),
        loads=dict(steady=96),
        states=trials,
    )
    if (
        proof["counts"] != counts
        or set(trials) != {"steady", "ascending", "descending"}
        or not all(0 < x <= (204 if k == "steady" else 294) for k, x in trials.items())
        or not 0 < proof["unique"] <= proof["states"] == sum(trials.values())
        or not 9000 * proof["states"] <= proof["atom_records"] <= 12000 * proof["states"]
        or proof["tested"] != history["requests"]
        or proof["tested"] != 288
        or exceptions["tests"] != 96
        or exceptions["fresh"] != 92
        or proof["passes"] != {k: v["passes"] for k, v in history["results"].items()}
        or proof["full"] != exceptions["full"]
        or proof["stable"] != exceptions["steady"]
        or history["prepared"] != sources["prepared-gears.json"]
        or history["edited"] != sources["return-exchange.json"]
        or history["raw"] != raw["load-sequences.json.gz"]
        or exceptions["records"] != raw["steady-patch.json.gz"]
        or set(proof)
        != set(base)
        | {
            "dataset",
            "counts",
            "states",
            "atom_records",
            "unique",
            "tested",
            "passes",
            "full",
            "stable",
        }
    ):
        raise ValueError("Changed releases or repeated loading assignments")


def repair_cycles(folder, reports, record, receipt):
    rules = ("repair-sequences",)
    docs = (
        "steady-patch",
        "rim-patch-plan",
        "opposed-loads-plan",
        "return-exchange-plan",
        "service-loads-plan",
        "repair-sequences",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in ("steady-patch", "repair-sequences")
    }
    scripts = rebuild_digests("""
        atompile.repair_cycles atompile.repair_sequences nanollm.workshop.sequence_archive atompile.repeated_loads atompile.load_sequences atompile.steady_patch atompile.rim_patch nanollm.workshop.recovery_archive atompile.gear_recovery atompile.load_tables atompile.prepared_gears atompile.conditioned_rim atompile.return_scores atompile.return_exchange atompile.flexible_exchange atompile.open_exchange atompile.exchange_choices atompile.exchange_strategy atompile.exchange_panels atompile.service_loads atompile.rim_thresholds atompile.rim_arcs atompile.path_results atompile.opposed_loads atompile.rim_limits atompile.rim_signals atompile.limit_states atompile.gear_states atompile.free_states atompile.shared_states nanollm.workshop.limit_rows nanollm.workshop.five_loads nanollm.workshop.body_cuts nanollm.workshop.signal_rows nanollm.workshop.patches nanollm.workshop.signal_archive nanollm.workshop.elastic_archive nanollm.workshop.elastic_points nanollm.workshop.body_archive nanollm.rival.package nanollm.gears.turn_live
    """)
    proof = read(reports / "repair-cycles-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/cycle_states.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/repair-cycles.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong repair-cycles inputs or release identity")
    history = read(reports / "repair-sequences.json")
    prior = read(reports / "steady-patch.json")
    trials = proof["counts"]["states"]
    counts = dict(
        plans=dict(settings=7),
        rotors=dict(geometry=5),
        references=dict(previous=1),
        trials=dict(ascending=4, descending=4),
        cycles=dict(ascending=96, descending=96),
        states=trials,
    )
    if (
        proof["counts"] != counts
        or set(trials) != {"ascending", "descending"}
        or not all(0 < x <= 196 for x in trials.values())
        or not 0 < proof["unique"] <= proof["states"] == sum(trials.values())
        or proof["atom_records"] != 10894 * proof["states"]
        or proof["tested"] != history["requests"]
        or proof["tested"] != 192
        or prior["tests"] != 96
        or prior["steady"] != [16, 19, 20, 87]
        or proof["passes"]
        != {
            k: {mode: path["summary"]["passed"] for mode, path in v["paths"].items()}
            for k, v in history["results"].items()
        }
        or proof["full"] != history["full"]
        or proof["stable"] != history["stable"]
        or history["protocol"] != sources["rules-repair-sequences.json"]
        or history["raw"] != raw["repair-sequences.json.gz"]
        or prior["records"] != raw["steady-patch.json.gz"]
        or set(proof)
        != set(base)
        | {
            "dataset",
            "counts",
            "states",
            "atom_records",
            "unique",
            "tested",
            "passes",
            "full",
            "stable",
        }
    ):
        raise ValueError("Changed repairs or release sequence scores")


def gear_service(folder, reports, record, receipt):
    rules = (
        "five-loads",
        "service-motion",
        "crossed-gears",
    )
    docs = (
        "crossed-gears-plan",
        "service-loads",
        "rim-limits-dataset",
        "tooth-patterns",
        "motion-proposals",
        "tooth-motion",
        "motion-trials",
        "service-motion",
        "crossed-motion",
        "crossed-loads",
        "crossed-gears",
        "load-paths-plan",
        "opposed-loads-plan",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (
            "tooth-motion",
            "motion-trials",
            "service-motion",
            "crossed-motion",
            "crossed-loads",
        )
    }
    scripts = rebuild_digests("""
        atompile.gear_service atompile.crossed_scores atompile.crossed_gears atompile.service_motion atompile.tooth_motion atompile.motion_trials atompile.five_loads atompile.brake atompile.service_loads atompile.tooth_launches atompile.indexed_motion atompile.load_tables atompile.limit_states atompile.rim_limits atompile.rim_signals atompile.gear_states atompile.shared_states atompile.free_states nanollm.workshop.limit_rows nanollm.workshop.signal_rows nanollm.workshop.five_loads nanollm.workshop.body_cuts nanollm.workshop.crossed_teeth nanollm.workshop.mixed_teeth nanollm.workshop.small_rim nanollm.workshop.body_archive nanollm.workshop.signal_archive nanollm.workshop.elastic_archive nanollm.rival.package nanollm.gears.turn_live
    """)
    proof = read(reports / "gear-service-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/service_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/gear-service.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong gear-service inputs or release identity")
    test = read(reports / "crossed-gears.json")
    load = read(reports / "crossed-loads.json")
    motion = read(reports / "crossed-motion.json")
    earlier = read(reports / "service-motion.json")
    counts = dict(
        plans=dict(settings=16),
        rotors=dict(geometry=19),
        trials=dict(crossed=6),
        loads=dict(parents=96, crossed=48),
        launches=dict(parents=3072, crossed=1536, lower=512),
        paired=dict(parents=1536, crossed=768, lower=256),
        scores=dict(middle=54),
        states=dict(crossed=proof["states"]),
    )
    if (
        proof["counts"] != counts
        or proof["launches"] != 5120
        or proof["rotor_atoms"] != 193262
        or not 0 < proof["states"] <= 102
        or not 9362 * proof["states"] <= proof["atom_records"] <= 10660 * proof["states"]
        or proof["primary"] != test["primary"]
        or proof["transfers"] != test["transfers"]
        or proof["transfers"] != all(value > 0 for value in proof["primary"].values())
        or test["sources"]
        != {
            "reports/" + k + ".json": sources[k + ".json"]
            for k in ("motion-trials", "service-motion", "crossed-motion", "crossed-loads")
        }
        or test["plan"] != sources["crossed-gears-plan.json"]
        or load["plan"] != test["plan"]
        or motion["plan"] != test["plan"]
        or motion["archive"] != raw["crossed-motion.json.gz"]
        or earlier["archive"] != raw["service-motion.json.gz"]
        or load["raw"] != raw["crossed-loads.json.gz"]
        or set(proof)
        != set(base)
        | {
            "dataset",
            "counts",
            "primary",
            "transfers",
            "states",
            "atom_records",
            "rotor_atoms",
            "launches",
        }
    ):
        raise ValueError("Changed crossed experiments")


def open_exchange_games(folder, reports, record, receipt):
    from atompile import exchange_release

    exchange_release.dataset(folder, reports, record, receipt)


def atombench(folder, reports, record, receipt):
    credit = "Diamond_Machine_Parts.LICENSE"
    paths = {
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        credit: Path("third_party") / credit,
    }
    sources = {k: digest(p) for k, p in paths.items()}
    counts = dict(questions=dict(original=384, rotated=288, interiors=96, launch=128))
    inputs = {
        k: digest(Path(k))
        for k in (
            "examples/benchmark/questions.jsonl",
            "examples/benchmark/rotated.jsonl",
            "reports/practice-questions.json",
            "reports/new-wheels.json",
            "reports/new-wheels.json.gz",
            "reports/launch-repair-plan.json",
            "reports/launch-training.json",
            "reports/launch-training.json.gz",
        )
    }
    scripts = rebuild_digests("""
        atompile.benchmark_prompts atompile.practice_tables atompile.practice_scores atombench.edits atombench.files atombench.interiors atombench.launch atombench.practice atombench.transfer
    """)
    packets = dict(
        original=inputs["examples/benchmark/questions.jsonl"],
        rotated=inputs["examples/benchmark/rotated.jsonl"],
        interiors="a2c2530b8720a7cea06ae2883f94d3de162373507830ae801c320cce257c7d1e",
        launch="9e971311db6f73af353668d46aad9e20264c197402efef89528109020ca292f9",
    )
    sizes = dict(original=315895, rotated=244421, interiors=131782, launch=107136)
    base = dict(
        package=digest(Path("src/nanollm/workshop/benchmark_archive.py")),
        scripts=scripts,
        sources=sources,
        inputs=inputs,
        counts=counts,
        packets=packets,
    )
    manifest = read(folder / "manifest.json")
    expected = {"provenance/" + k for k in sources} | {
        f"data/questions/{k}/{k}.parquet" for k in counts["questions"]
    }
    if (
        record != dict(**receipt, **base, card=digest(Path("cards/atombench.md")))
        or read(reports / "atombench-audit.json")
        != dict(**base, dataset=receipt["sha256"], prompts=896, cases=608, bytes_by_split=sizes)
        or manifest["counts"] != counts
        or set(manifest["files"]) != expected
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or inputs["reports/practice-questions.json"]
        != "0cae5470beff5c361b679e22690029a0821515550eeaf90b87eb4cc10cff2985"
    ):
        raise ValueError("Changed prompt-only benchmark")


def trim_repairs(folder, reports, record, receipt):
    rules = ("five-loads", "service-motion", "trim-service", "trim-exchange")
    docs = (
        "service-loads",
        "service-loads-plan",
        "trim-service-plan",
        "trim-exchange-plan",
        "trim-exchange-choices",
        "trim-loads",
        "trim-exchange",
        "service-motion",
        "trim-drive",
        "trim-service",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in ("trim-loads", "trim-exchange", "trim-drive", "service-motion")
    }
    scripts = rebuild_digests("""
        atompile.trim_repairs atompile.trim_scores atompile.trim_transfer atompile.trim_exchange atompile.trim_service atompile.edge_trimming atompile.return_exchange atompile.open_exchange atompile.single_choices atompile.single_chains nanollm.workshop.service_archive atompile.gear_service atompile.crossed_scores atompile.crossed_gears atompile.service_motion atompile.tooth_motion atompile.motion_trials atompile.five_loads atompile.brake atompile.service_loads atompile.tooth_launches atompile.indexed_motion atompile.load_tables atompile.limit_states atompile.rim_limits atompile.rim_signals atompile.gear_states atompile.shared_states atompile.free_states nanollm.workshop.limit_rows nanollm.workshop.signal_rows nanollm.workshop.five_loads nanollm.workshop.body_cuts nanollm.workshop.crossed_teeth nanollm.workshop.mixed_teeth nanollm.workshop.small_rim nanollm.workshop.body_archive nanollm.workshop.signal_archive nanollm.workshop.elastic_archive nanollm.rival.package nanollm.gears.turn_live
    """)
    proof = read(reports / "trim-repairs-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/trim_repair_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/trim-repairs.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong trim-repairs inputs or release identity")
    test = read(reports / "trim-service.json")
    loads = read(reports / "trim-loads.json")
    repair = read(reports / "trim-exchange.json")
    motion = read(reports / "trim-drive.json")
    earlier = read(reports / "service-motion.json")
    n = len(test["selected"])
    counts = dict(
        plans=dict(settings=14),
        rotors=dict(geometry=21),
        trials=dict(trims=13, repairs=7),
        loads=dict(trims=104, repairs=56),
        options=dict(offers=247),
        decisions=dict(selected=10),
        compliance=dict(middle=20),
        launches=dict(trims=256 * n),
        paired=dict(trims=128 * n),
        scores=dict(middle=3 * n),
        states=proof["states"],
    )
    states = sum(proof["states"].values())
    if (
        proof["counts"] != counts
        or proof["launches"] != 256 * n
        or proof["rotor_atoms"] != 206974
        or not 2 <= n <= 13
        or not 0 < proof["states"]["trims"] <= 221
        or not 0 < proof["states"]["repairs"] <= 119
        or set(proof["states"]) != {"trims", "repairs"}
        or not 10091 * states <= proof["atom_records"] <= 10169 * states
        or proof["primary"] != loads["decision"]["passes"]
        or proof["selected"] != test["selected"]
        or proof["selected"] != loads["decision"]["drive"]
        or proof["repaired"] != repair["decision"]["repaired"]
        or repair["decision"]["distinct"] != 7
        or repair["picks"] != sources["trim-exchange-choices.json"]
        or repair["parent_report"] != sources["trim-loads.json"]
        or test["sources"]
        != {
            "reports/" + k + ".json": sources[k + ".json"]
            for k in ("service-motion", "trim-drive", "trim-loads")
        }
        or test["plan"] != sources["trim-service-plan.json"]
        or any(v["plan"] != test["plan"] for v in (loads, repair, motion))
        or motion["archive"] != raw["trim-drive.json.gz"]
        or earlier["archive"] != raw["service-motion.json.gz"]
        or loads["raw"] != raw["trim-loads.json.gz"]
        or repair["raw"] != raw["trim-exchange.json.gz"]
        or set(proof)
        != set(base)
        | {
            "dataset",
            "counts",
            "primary",
            "repaired",
            "selected",
            "states",
            "atom_records",
            "rotor_atoms",
            "launches",
        }
    ):
        raise ValueError("Changed trimmed drawings or repairs")


def start_repairs(folder, reports, record, receipt):
    rules = (
        "five-loads",
        "launch-repair",
    )
    docs = (
        "launch-repair-plan",
        "launch-training",
        "launch-tokens",
        "launch-fit",
        "launch-picks",
        "launch-transfer",
        "launch-repair",
        "launch-refinement",
        "launch-contact",
        "tooth-motion",
        "motion-trials",
        "motion-proposals",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (
            "launch-training",
            "launch-transfer",
            "launch-repair",
            "launch-scores",
            "launch-refinement",
            "launch-contact",
            "tooth-motion",
            "motion-trials",
        )
    }
    scripts = rebuild_digests("""
        atompile.start_repairs atompile.launch_contact atompile.launch_refinement atompile.launch_results atompile.launch_choices atompile.pattern_choices atompile.pattern_strategy atompile.launch_repair atompile.motion_search atompile.tooth_launches atompile.motion_trials atompile.tooth_motion atompile.five_loads atompile.brake atompile.load_tables atompile.limit_states atompile.gear_states nanollm.workshop.launch_contact nanollm.workshop.launch_refinement nanollm.workshop.launch_players nanollm.workshop.launch_audit nanollm.workshop.launch_fit nanollm.workshop.launch_prefix nanollm.workshop.launch_screen nanollm.workshop.motion_search nanollm.workshop.indexed_candidates nanollm.workshop.indexed_fields nanollm.workshop.motion_trials nanollm.workshop.tooth_motion nanollm.workshop.tooth_patterns nanollm.workshop.five_loads nanollm.workshop.small_rim_drive nanollm.workshop.body_cuts nanollm.workshop.indexed_archive nanollm.workshop.limit_rows nanollm.workshop.signal_rows nanollm.workshop.elastic_archive nanollm.workshop.body_archive
    """)
    proof = read(reports / "start-repairs-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/start_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/start-repairs.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong start-repairs inputs or release identity")
    trial, grade, fine, direct = (
        read(paths[k + ".json"])
        for k in ("launch-picks", "launch-repair", "launch-refinement", "launch-contact")
    )
    n, f = len(direct["drawings"]), fine["drawings"]
    counts = dict(
        requests=dict(train=512, test=128, example=16),
        trials=dict(train=25088, test=6272, example=784),
        decisions=dict(test=1920, example=240),
        starts=dict(settings=128),
        refinements=dict(proposed=2 * f),
        rotors=dict(geometry=n + 1),
        launches=dict(direct=256 * n),
        plans=dict(settings=11),
    )
    if (
        not 4 <= n <= 6
        or not 258 <= f <= 387
        or proof["counts"] != counts
        or proof["launches"] != 256 * n
        or proof["launches"] != direct["recorded"] + direct["reused"]
        or direct["recorded"] != direct["repeated"]
        or trial["picks"]["logits"] != 96768
        or trial["archive"] != raw["launch-scores.json.gz"]
        or grade["primary"] != proof["primary"]
        or fine["results"]["both"]["paired"] != proof["fine"]
        or grade["choices"] != sources["launch-picks.json"]
        or grade["details"] != raw["launch-repair.json.gz"]
        or fine["grade"] != sources["launch-repair.json"]
        or direct["refinement"] != sources["launch-refinement.json"]
        or direct["archive"] != raw["launch-contact.json.gz"]
        or direct["earlier"]["report"] != sources["motion-trials.json"]
        or fine["rows"] != raw["launch-refinement.json.gz"]
        or proof["cases"]
        != {key: case["observed"]["both"] for key, case in direct["trials"].items()}
        or set(proof)
        != set(base) | {"dataset", "counts", "launches", "atom_records", "primary", "fine", "cases"}
    ):
        raise ValueError("Different launch repairs or control groups")


def neighbor_repairs(folder, reports, record, receipt):
    rules = (
        "five-loads",
        "neighbor-repairs",
    )
    docs = (
        "launch-training",
        "launch-repair-plan",
        "launch-fit",
        "tooth-neighbors",
        "neighbor-drawings",
        "neighbor-initial",
        "neighbor-fit",
        "neighbor-choices",
        "neighbor-alternatives",
        "neighbor-results",
        "neighbor-steps",
        "neighbor-contacts",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (
            "neighbor-initial",
            "neighbor-choices",
            "neighbor-alternatives",
            "neighbor-results",
            "neighbor-steps",
            "neighbor-contacts",
            "motion-search",
            "launch-training",
        )
    }
    scripts = rebuild_digests("""
        atompile.neighbor_games atompile.neighbor_contacts atompile.neighbor_steps atompile.neighbor_results atompile.neighbor_actions atompile.neighbor_panels atompile.tooth_neighbors nanollm.workshop.neighbor_contacts nanollm.workshop.neighbor_steps nanollm.workshop.neighbor_players nanollm.workshop.neighbor_loss nanollm.workshop.neighbor_fit nanollm.workshop.neighbor_trials nanollm.workshop.start_archive atompile.start_repairs atompile.launch_contact atompile.launch_refinement atompile.launch_results atompile.launch_choices atompile.pattern_choices atompile.pattern_strategy atompile.launch_repair atompile.motion_search atompile.tooth_launches atompile.motion_trials atompile.tooth_motion atompile.five_loads atompile.brake atompile.load_tables atompile.limit_states atompile.gear_states nanollm.workshop.launch_contact nanollm.workshop.launch_refinement nanollm.workshop.launch_players nanollm.workshop.launch_audit nanollm.workshop.launch_fit nanollm.workshop.launch_prefix nanollm.workshop.launch_screen nanollm.workshop.motion_search nanollm.workshop.indexed_candidates nanollm.workshop.indexed_fields nanollm.workshop.motion_trials nanollm.workshop.tooth_motion nanollm.workshop.tooth_patterns nanollm.workshop.five_loads nanollm.workshop.small_rim_drive nanollm.workshop.body_cuts nanollm.workshop.indexed_archive nanollm.workshop.limit_rows nanollm.workshop.signal_rows nanollm.workshop.elastic_archive nanollm.workshop.body_archive
    """)
    proof = read(reports / "neighbor-repairs-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/neighbor_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt,
            **base,
            counts=proof["counts"],
            card=digest(Path("cards/neighbor-repairs.md")),
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong neighbor-repairs inputs or release identity")
    trial, grade, fine, direct = (
        read(paths[k + ".json"])
        for k in ("neighbor-choices", "neighbor-results", "neighbor-steps", "neighbor-contacts")
    )
    n, f = len(direct["drawings"]), fine["drawings"]
    counts = dict(
        requests=dict(test=512),
        trials=dict(test=25088),
        decisions=dict(observed=24576, swapped=24576),
        starts=dict(settings=128),
        interactions=dict(fit=336),
        excluded=dict(search=6656, balance=17619),
        refinements=dict(proposed=2 * f),
        rotors=dict(geometry=n + 1),
        launches=dict(direct=256 * n),
        plans=dict(settings=14),
    )
    methods = grade["cases"]["observed"]["methods"]
    primary = {k: methods[k]["gain"] for k in ("table", "neighbors", "corrected-league", "best")}
    if (
        not 8 <= n <= 16
        or not 1024 <= f <= 2048
        or proof["counts"] != counts
        or proof["launches"] != 256 * n
        or proof["launches"] != direct["recorded"]
        or direct["recorded"] != direct["repeated"]
        or trial["picks"]["logits"] != 1272 * 1024
        or trial["logits"] != raw["neighbor-choices.json.gz"]
        or primary != proof["primary"]
        or fine["results"]["both"] != proof["fine"]
        or grade["picks"] != sources["neighbor-choices.json"]
        or grade["archive"] != raw["neighbor-results.json.gz"]
        or fine["grade"] != sources["neighbor-results.json"]
        or direct["refinement"] != sources["neighbor-steps.json"]
        or direct["archive"] != raw["neighbor-contacts.json.gz"]
        or fine["rows"] != raw["neighbor-steps.json.gz"]
        or proof["direct"] != direct["results"]["both"]
        or set(proof)
        != set(base)
        | {"dataset", "counts", "launches", "atom_records", "primary", "fine", "direct"}
    ):
        raise ValueError("Different neighborhood, responses or launch grades")


def peak_contacts(folder, reports, record, receipt):
    specs = ("angle-tolerance", "peak-contacts")
    docs = ("angle-tolerance", "peak-control", "peak-contact-plan", "peak-contacts")
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in specs},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k + ".json.gz": digest(reports / (k + ".json.gz")) for k in specs}
    names = """atompile.held_peaks atompile.peak_contacts atompile.loaded_gears atompile.mesh_state atompile.gear_states
        nanollm.workshop.peak_contacts nanollm.workshop.loaded_pair nanollm.workshop.loaded_mesh nanollm.gears.stationary
        nanollm.workshop.mesh_archive nanollm.workshop.body_archive nanollm.workshop.rim_archive
        nanollm.rival.package nanollm.gears.turn_live"""
    proof = read(reports / "peak-contacts-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/peak_archive.py")),
        scripts=rebuild_digests(names),
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/peak-contacts.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or set(proof)
        != set(base) | {"dataset", "counts", "verified", "states", "atom_records", "reasons"}
    ):
        raise ValueError("Different fixed-hub package")
    original, control, plan, result = (read(paths[k + ".json"]) for k in docs)
    n = result["completed"]
    counts = dict(
        rotors=dict(geometry=3),
        contacts=dict(practice=256),
        states=dict(initial=256, relaxed=n),
        study=dict(practice=1),
    )
    checked = proof["verified"]
    start, end = (checked[k] for k in ("initial", "relaxed"))
    expected = 128 * (14645 + 15114)
    sizes = {"both-34-042": 14645, "ring-94": 15114}
    lost = sum(sizes[k[-1]] for k, flags in result["omissions"] if flags == ["stop"])
    if (
        control["rules"] != sources["rules-peak-contacts.json"]
        or plan["calibration"] != sources["peak-control.json"]
        or plan["source"] != sources["angle-tolerance.json"]
        or original["archive"] != raw["angle-tolerance.json.gz"]
        or result["plan"] != sources["peak-contact-plan.json"]
        or result["archive"] != raw["peak-contacts.json.gz"]
        or proof["counts"] != counts
        or proof["states"] != 256 + n
        or n != result["states"]
        or len(plan["peaks"]) != 128
        or result["traversals"] != 2
        or result["poses"] != 256
        or result["valid"] + len(result["omissions"]) != 256
        or start["count"] != 256
        or end["count"] != n
        or start["atoms"] != expected
        or end["atoms"] != expected - lost
        or proof["atom_records"] != 2 * expected - lost
        or set(checked) != {"initial", "relaxed"}
        or any(v["valid"] != result["valid"] or len(v["sha256"]) != 64 for v in checked.values())
        or proof["reasons"] != result["reasons"]
    ):
        raise ValueError("Incomplete trial coverage or atomic states")


def repair_paths(folder, reports, record, receipt):
    rules = (
        "five-loads",
        "three-repairs",
    )
    docs = (
        "launch-training",
        "tooth-neighbors",
        "neighbor-fit",
        "centered-fit",
        "three-repairs-plan",
        "three-repairs-starts-0",
        "three-repairs-starts-1",
        "three-repairs-starts-2",
        "three-repairs-starts-3",
        "three-repairs-choices-1",
        "three-repairs-choices-2",
        "three-repairs-choices-3",
        "three-repairs",
        "three-repairs-steps",
        "three-repairs-direct",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in rules},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k + ".json.gz": digest(reports / (k + ".json.gz"))
        for k in (
            "three-repairs-starts-0",
            "three-repairs-starts-1",
            "three-repairs-starts-2",
            "three-repairs-starts-3",
            "three-repairs-choices-1",
            "three-repairs-choices-2",
            "three-repairs-choices-3",
            "three-repairs",
            "three-repairs-steps",
            "three-repairs-direct",
            "motion-search",
            "launch-training",
        )
    }
    scripts = rebuild_digests("""
        atompile.repair_paths atompile.repair_order atompile.repair_centering atompile.repair_checks atompile.repair_rounds atompile.repair_series atompile.cut_candidates nanollm.workshop.repair_checks nanollm.workshop.repair_rounds nanollm.workshop.repair_series nanollm.workshop.neighbor_archive atompile.neighbor_games atompile.neighbor_contacts atompile.neighbor_steps atompile.neighbor_results atompile.neighbor_actions atompile.neighbor_panels atompile.tooth_neighbors nanollm.workshop.neighbor_contacts nanollm.workshop.neighbor_steps nanollm.workshop.neighbor_players nanollm.workshop.neighbor_loss nanollm.workshop.neighbor_fit nanollm.workshop.neighbor_trials nanollm.workshop.start_archive atompile.start_repairs atompile.launch_contact atompile.launch_refinement atompile.launch_results atompile.launch_choices atompile.pattern_choices atompile.pattern_strategy atompile.launch_repair atompile.motion_search atompile.tooth_launches atompile.motion_trials atompile.tooth_motion atompile.five_loads atompile.brake atompile.load_tables atompile.limit_states atompile.gear_states nanollm.workshop.launch_contact nanollm.workshop.launch_refinement nanollm.workshop.launch_players nanollm.workshop.launch_audit nanollm.workshop.launch_fit nanollm.workshop.launch_prefix nanollm.workshop.launch_screen nanollm.workshop.motion_search nanollm.workshop.indexed_candidates nanollm.workshop.indexed_fields nanollm.workshop.motion_trials nanollm.workshop.tooth_motion nanollm.workshop.tooth_patterns nanollm.workshop.five_loads nanollm.workshop.small_rim_drive nanollm.workshop.body_cuts nanollm.workshop.indexed_archive nanollm.workshop.limit_rows nanollm.workshop.signal_rows nanollm.workshop.elastic_archive nanollm.workshop.body_archive
    """)
    proof = read(reports / "repair-paths-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/path_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/repair-paths.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong repair-paths inputs or release identity")
    grade, fine, direct = (
        read(paths[k + ".json"])
        for k in ("three-repairs", "three-repairs-steps", "three-repairs-direct")
    )
    n = len(direct["drawings"])
    counts = dict(
        requests=dict(test=128),
        attempts=dict(test=3456),
        outcomes=dict(screen=1534),
        refinements=dict(proposed=3068),
        predictions=dict(first=2048, second=2112, third=2096),
        openings=dict(first=640, second=640, third=640),
        interactions=dict(fit=336),
        excluded=dict(rotations=69239, balance=17619),
        starts=dict(settings=128),
        rotors=dict(geometry=n + 1),
        launches=dict(direct=256 * n),
        plans=dict(settings=17),
    )

    def gains(panel):
        return {
            k: a["starts"] - panel["initial"] for k, a in panel["rounds"][-1]["policies"].items()
        }

    for i, link in enumerate(grade["observations"]):
        start = f"three-repairs-starts-{i}.json"
        status = read(paths[start])
        if link != sources[start] or status["archive"] != raw[start + ".gz"]:
            raise ValueError("Different start record")
        if i:
            ballot = f"three-repairs-choices-{i}.json"
            pick = read(paths[ballot])
            if (
                sources[ballot] != grade["choices"][i - 1]
                or pick["logits"] != raw[ballot + ".gz"]
                or pick["observed"] != grade["observations"][i - 1]
                or pick["fit"] != sources["centered-fit.json"]
                or pick["actual"] != (128, 132, 131)[i - 1]
                or pick["stats"]["logits"] != 864 * pick["actual"]
                or status["from_submission"] != sources[ballot]
            ):
                raise ValueError("Inconsistent chain of repair submissions")
    if (
        not 2 <= n <= 10
        or proof["counts"] != counts
        or proof["launches"] != 256 * n
        or proof["launches"] != direct["recorded"]
        or direct["recorded"] != direct["repeated"]
        or len(grade["observations"]) != 4
        or len(grade["choices"]) != 3
        or proof["attempts"] != grade["attempts"]
        or grade["attempts"] != 3456
        or grade["unique"] != 1534
        or gains(grade) != proof["primary"]
        or gains(fine["results"]["both"]) != proof["fine"]
        or grade["archive"] != raw["three-repairs.json.gz"]
        or grade["plan"] != sources["three-repairs-plan.json"]
        or fine["score"] != sources["three-repairs.json"]
        or direct["refinement"] != sources["three-repairs-steps.json"]
        or direct["archive"] != raw["three-repairs-direct.json.gz"]
        or fine["archive"] != raw["three-repairs-steps.json.gz"]
        or proof["direct"] != gains(direct["actual"]["results"]["both"])
        or set(proof)
        != set(base)
        | {"dataset", "counts", "launches", "atom_records", "primary", "fine", "direct", "attempts"}
    ):
        raise ValueError("Different repair paths or launch grades")


def prepared_contacts(folder, reports, record, receipt):
    specs = ("contact-preparation", "contact-bending")
    docs = (
        "separated-gears",
        "contact-preparation",
        "prepared-holds",
        "peak-contacts",
        "peak-contacts-dataset",
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in specs},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k + ".json.gz": digest(reports / (k + ".json.gz")) for k in docs[:3]}
    names = """atompile.prepared_contacts atompile.contact_preparation atompile.contact_bending
        nanollm.workshop.contact_preparation nanollm.workshop.contact_bending nanollm.workshop.peak_archive
        atompile.held_peaks atompile.peak_contacts atompile.loaded_gears atompile.mesh_state atompile.gear_states
        nanollm.workshop.peak_contacts nanollm.workshop.loaded_pair nanollm.workshop.loaded_mesh nanollm.gears.stationary
        nanollm.workshop.mesh_archive nanollm.workshop.body_archive nanollm.workshop.rim_archive
        nanollm.rival.package nanollm.gears.turn_live"""
    proof = read(reports / "prepared-contacts-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/prepared_archive.py")),
        scripts=rebuild_digests(names),
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt,
            **base,
            counts=proof["counts"],
            card=digest(Path("cards/prepared-contacts.md")),
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
        or set(proof)
        != set(base)
        | {
            "dataset",
            "counts",
            "verified",
            "states",
            "atom_records",
            "previous",
            "controls",
            "matched",
            "same",
            "triples",
        }
    ):
        raise ValueError("Different prepared package")
    isolated, first, last, peaks, previous = (read(paths[k + ".json"]) for k in docs)
    n = last["finished"]
    counts = dict(
        rotors=dict(geometry=3),
        comparisons=dict(practice=256),
        isolated=dict(control=4),
        states=dict(frozen=238, relaxed=n),
        study=dict(practice=1),
    )
    checked = proof["verified"]
    start, end = (checked[k] for k in ("frozen", "relaxed"))
    sizes = {"both-34-042": 14645, "ring-94": 15114}
    controls = 2 * sum(sizes.values())
    usable = sum(
        sizes[group.split("/")[1]]
        * (
            32
            - sum(
                any(reason.startswith("B_") for reason in row["reasons"])
                for row in subset["missing"]
            )
        )
        for group, subset in first["groups"].items()
    )
    matched = sum(g["matched"] for g in last["groups"].values())
    same = sum(g["same"] for g in last["groups"].values())
    if (
        previous["sha256"] != first["manifest"]
        or proof["previous"] != previous["sha256"]
        or peaks["poses"] != 256
        or previous["sources"]["peak-contacts.json"] != sources["peak-contacts.json"]
        or isolated["archive"] != raw["separated-gears.json.gz"]
        or isolated["issues"]
        or first["rules"] != sources["rules-contact-preparation.json"]
        or first["separated"] != sources["separated-gears.json"]
        or first["archive"] != raw["contact-preparation.json.gz"]
        or first["passes"] != 2
        or last["passes"] != 2
        or last["rules"] != first["rules"]
        or last["manifest"] != first["manifest"]
        or last["frozen"] != sources["contact-preparation.json"]
        or last["separated"] != first["separated"]
        or last["archive"] != raw["prepared-holds.json.gz"]
        or proof["counts"] != counts
        or proof["states"] != 242 + n
        or len(first["matched"]) != 256
        or proof["controls"] != dict(count=4, atoms=controls)
        or proof["matched"] != matched
        or proof["same"] != same
        or proof["triples"] != first["triples"]
        or start["valid"] != first["valid"]
        or end["valid"] != last["valid"]
        or start["count"] != 238
        or end["count"] != n
        or start["atoms"] != usable
        or end["atoms"] != 14645 * n
        or proof["atom_records"] != controls + usable + 14645 * n
        or set(checked) != {"frozen", "relaxed"}
        or any(len(v["sha256"]) != 64 for v in checked.values())
    ):
        raise ValueError("Incomplete preparation panel or missing forces")


def startup_readings(folder, reports, record, receipt):
    specs = ("start-angle", "torque-rise", "startup-feedback", "sparse-feedback")
    docs = (
        "service-motion",
        "trim-drive",
        "exchange-drive",
        "start-angle-plan",
        "startup-signal",
        *specs[2:],
    )
    paths = {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in specs},
        **{k + ".json": reports / (k + ".json") for k in docs},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k + ".json.gz": digest(reports / (k + ".json.gz")) for k in specs[2:]}
    scripts = rebuild_digests("""atompile.startup_readings atompile.startup_feedback atompile.sparse_feedback atompile.angle_tolerance
        atompile.tooth_motion atompile.start_angle atompile.torque_rise atompile.held_peaks atompile.loaded_gears
        atompile.gear_states atompile.load_tables nanollm.workshop.sparse_feedback nanollm.workshop.startup_feedback
        nanollm.workshop.torque_rise nanollm.transmission.governor nanollm.gears.parts nanollm.gears.beam
        nanollm.gears.dynamics nanollm.workshop.mesh_archive nanollm.workshop.body_archive
        nanollm.workshop.rim_archive nanollm.rival.package nanollm.gears.turn_live""")
    proof = read(reports / "startup-readings-audit.json")
    runs = dict(calibration=9, practice=3072)
    counts = dict(
        rotors=dict(geometry=5),
        plans=dict(settings=6),
        starts=dict(calibration=3, practice=192),
        reference=dict(practice=768),
        launches=runs,
        readings=runs,
    )
    base = dict(
        package=digest(Path("src/nanollm/workshop/reading_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
        counts=counts,
    )
    if (
        record != dict(**receipt, **base, card=digest(Path("cards/startup-readings.md")))
        or read(folder / "manifest.json")["counts"] != counts
        or any(proof[k] != v for k, v in base.items())
        or set(proof) != set(base) | {"dataset", "atoms", "measured", "keep"}
        or proof["dataset"] != receipt["sha256"]
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Inconsistent startup readings archive")
    fast, slow = (read(paths[k + ".json"]) for k in specs[2:])
    plan = read(paths["start-angle-plan.json"])
    calibration = read(paths["startup-signal.json"])
    a, b = (proof["measured"][k] for k in ("calibration", "practice"))
    if (
        not fast["attempts"] == fast["repeated"] == 960
        or not slow["attempts"] == slow["repeated"] == 2112
        or fast["protocol"] != sources["rules-startup-feedback.json"]
        or slow["protocol"] != sources["rules-sparse-feedback.json"]
        or fast["archive"] != raw["startup-feedback.json.gz"]
        or slow["archive"] != raw["sparse-feedback.json.gz"]
        or fast["signal"] != sources["startup-signal.json"]
        or slow["source"] != sources["startup-feedback.json"]
        or b["steps"] != fast["steps"] + slow["steps"]
        or b["launches"] != 3072
        or a["launches"] != 9
        or a["steps"]
        != sum(r["result"]["steps"] for t in calibration["groups"] for r in t["rows"].values())
        or set(proof["measured"]) != set(runs)
        or proof["atoms"] != 4518 + sum(v["follower_atoms"] for v in plan["drawings"].values())
        or proof["keep"]
        != {n: entry["complete_intervals_ps"] for n, entry in slow["grades"].items()}
    ):
        raise ValueError("Missing startup measurements or different control setup")
    for row in (a, b):
        if (
            set(row) != {"steps", "launches", "passed", "intervals", "decisions"}
            or not 0 <= row["passed"] <= row["launches"]
            or not 0 < row["decisions"] < row["intervals"] <= 169 * row["launches"]
        ):
            raise ValueError("Different decision or launch totals")


def preserve_repairs(folder, reports, record, receipt):
    files = [
        "centered-fit.json",
        "keep-every-pass-result.json",
        "keep-every-pass.json",
        "launch-training.json",
        "one-challenge-choices.json",
        "one-challenge-fit.json",
        "one-challenge.json",
        "protected-alternatives.json",
        "protected-choices.json",
        "protected-direct.json",
        "protected-drawings.json",
        "protected-fit.json",
        "protected-initial.json",
        "protected-starts.json",
        "protected-steps.json",
        "protected-training.json",
        "rules-five-loads.json",
        "rules-keep-every-pass.json",
        "rules-one-challenge.json",
        "rules-protected-starts.json",
        "three-repairs-plan.json",
        "tooth-neighbors.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "keep-every-pass.json.gz",
            "launch-training.json.gz",
            "motion-search.json.gz",
            "one-challenge-choices.json.gz",
            "protected-alternatives.json.gz",
            "protected-choices.json.gz",
            "protected-direct.json.gz",
            "protected-initial.json.gz",
            "protected-starts.json.gz",
            "protected-steps.json.gz",
            "protected-training.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atombench.launch
        atompile.brake
        atompile.cut_candidates
        atompile.five_loads
        atompile.gear_states
        atompile.launch_choices
        atompile.launch_contact
        atompile.launch_refinement
        atompile.launch_repair
        atompile.launch_results
        atompile.limit_states
        atompile.load_tables
        atompile.motion_search
        atompile.motion_trials
        atompile.neighbor_actions
        atompile.neighbor_contacts
        atompile.neighbor_games
        atompile.neighbor_panels
        atompile.neighbor_results
        atompile.neighbor_steps
        atompile.one_challenge
        atompile.pattern_choices
        atompile.pattern_strategy
        atompile.preserve_repairs
        atompile.preserve_replay
        atompile.protected_checks
        atompile.protected_choices
        atompile.protected_panels
        atompile.protected_results
        atompile.protected_starts
        atompile.repair_centering
        atompile.repair_checks
        atompile.repair_instruction
        atompile.repair_order
        atompile.repair_paths
        atompile.repair_rounds
        atompile.repair_series
        atompile.start_repairs
        atompile.tooth_launches
        atompile.tooth_motion
        atompile.tooth_neighbors
        nanollm.workshop.body_archive
        nanollm.workshop.body_cuts
        nanollm.workshop.elastic_archive
        nanollm.workshop.five_loads
        nanollm.workshop.indexed_archive
        nanollm.workshop.indexed_candidates
        nanollm.workshop.indexed_fields
        nanollm.workshop.launch_audit
        nanollm.workshop.launch_contact
        nanollm.workshop.launch_fit
        nanollm.workshop.launch_players
        nanollm.workshop.launch_prefix
        nanollm.workshop.launch_refinement
        nanollm.workshop.launch_screen
        nanollm.workshop.limit_rows
        nanollm.workshop.motion_search
        nanollm.workshop.motion_trials
        nanollm.workshop.neighbor_archive
        nanollm.workshop.neighbor_contacts
        nanollm.workshop.neighbor_fit
        nanollm.workshop.neighbor_loss
        nanollm.workshop.neighbor_players
        nanollm.workshop.neighbor_steps
        nanollm.workshop.neighbor_trials
        nanollm.workshop.path_archive
        nanollm.workshop.protected_checks
        nanollm.workshop.protected_trials
        nanollm.workshop.repair_checks
        nanollm.workshop.repair_rounds
        nanollm.workshop.repair_series
        nanollm.workshop.signal_rows
        nanollm.workshop.small_rim_drive
        nanollm.workshop.start_archive
        nanollm.workshop.tooth_motion
        nanollm.workshop.tooth_patterns
    """)
    proof = read(reports / "preserve-repairs-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/preserve_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt,
            **base,
            counts=proof["counts"],
            card=digest(Path("cards/preserve-repairs.md")),
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong preserve-repairs sources or run identity")

    from atompile import preserve_repairs as api

    d = {k: read(paths[v + ".json"]) for k, v in api.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in api.PLANS.items()}
    api.validate(d, pins)
    grade, fine, direct = d["result"], d["fine"], d["direct"]
    changed, fixed = d["rewritten"], d["challenge"]
    counts = api.sizes(len(direct["drawings"]), fine["drawings"])

    def wins(section):
        return {k: v["wins"] for k, v in section["common"]["methods"].items()}

    if (
        proof["counts"] != counts
        or proof["launches"] != direct["recorded"]
        or proof["atom_records"] <= 0
        or proof["possible"] != grade["best_protected_wins"]
        or proof["logits"] != 5849088
        or proof["wins"] != {k: v["wins"] for k, v in grade["methods"]["observed"].items()}
        or proof["explicit"] != {k: v["explicit"]["wins"] for k, v in changed["players"].items()}
        or proof["fixed"] != fixed["policies"]["fixed"]["wins"]
        or changed["grade"] != pins["result"]
        or fixed["primary"] != pins["result"]
        or wins(fine) != proof["strict"]
        or wins(direct["actual"]) != proof["direct"]
        or grade["plan"] != pins["plan"]
        or grade["training"] != pins["learning"]
        or grade["fit"] != pins["fit"]
        or grade["picks"] != pins["choices"]
        or fine["score"] != pins["result"]
        or direct["refinement"] != pins["fine"]
        or set(proof)
        != set(base)
        | {
            "dataset",
            "counts",
            "launches",
            "atom_records",
            "wins",
            "fixed",
            "explicit",
            "possible",
            "logits",
            "strict",
            "direct",
        }
    ):
        raise ValueError("Different protected-start grades")


def event_prompts(folder, reports, record, receipt):
    files = ["extension-questions.json"]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k: digest(reports / k) for k in []}
    scripts = rebuild_digests("""
        atombench.files
        atombench.launch
        atombench.transfer
        atompile.event_prompts
        atompile.guide
        atompile.practice
        atompile.practice_tables
        atompile.snapshot
        atompile.tables
    """)
    proof = read(reports / "event-prompts-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/event_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/event-prompts.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong event-prompts sources or run identity")

    from atompile import event_prompts as api

    if (
        sources["extension-questions.json"] != api.PIN
        or proof["counts"] != api.COUNTS
        or proof["prompts"] != 9024
        or proof["packets"] != 9
        or proof["bytes_by_split"] != {k: v.size for k, v in api.EVENTS.items()}
        or sum(proof["bytes_by_split"].values()) != 8810988
    ):
        raise ValueError("Different event packets or reply schemas")


def support_repairs(folder, reports, record, receipt):
    files = [
        "cut-recipe.json",
        "four-cuts-choices.json",
        "four-cuts-list.json",
        "paired-supports.json",
        "restored-paths-choices.json",
        "restored-paths-list.json",
        "restored-paths.json",
        "rules-paired-supports.json",
        "rules-restored-paths.json",
        "support-choices.json",
        "support-fit.json",
        "support-forces.json",
        "support-questions.json",
        "support-tokens.json",
        "support-training.json",
        "trim-service-plan.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "restored-paths-list.json.gz",
            "restored-paths.json.gz",
            "support-forces.json.gz",
            "support-logits.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.all_cuts
        atompile.balanced_cuts
        atompile.brake
        atompile.cut_deletions
        atompile.cut_load_test
        atompile.cut_recipe
        atompile.cut_replay
        atompile.eight_signs
        atompile.five_loads
        atompile.four_cuts
        atompile.gear_states
        atompile.indexed_motion
        atompile.limit_states
        atompile.load_tables
        atompile.motion_search
        atompile.motion_trials
        atompile.paired_supports
        atompile.restore_loads
        atompile.restore_players
        atompile.restored_paths
        atompile.service_loads
        atompile.sign_choices
        atompile.sign_models
        atompile.sign_results
        atompile.sign_review
        atompile.support_decisions
        atompile.support_forces
        atompile.support_policy
        atompile.support_repairs
        atompile.support_replay
        atompile.support_results
        atompile.tooth_launches
        atompile.tooth_motion
        atompile.tooth_patterns
        atompile.tooth_recipe
        atompile.whole_pattern
        nanollm.workshop.body_archive
        nanollm.workshop.body_cuts
        nanollm.workshop.cut_archive
        nanollm.workshop.elastic_archive
        nanollm.workshop.five_loads
        nanollm.workshop.four_cuts
        nanollm.workshop.indexed_archive
        nanollm.workshop.indexed_candidates
        nanollm.workshop.indexed_fields
        nanollm.workshop.indexed_motion
        nanollm.workshop.indexed_refinement
        nanollm.workshop.limit_rows
        nanollm.workshop.mixed_teeth
        nanollm.workshop.motion_search
        nanollm.workshop.motion_trials
        nanollm.workshop.pattern_teacher
        nanollm.workshop.signal_rows
        nanollm.workshop.small_rim_drive
        nanollm.workshop.tooth_motion
        nanollm.workshop.tooth_patterns
    """)
    proof = read(reports / "support-repairs-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/support_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/support-repairs.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong support-repairs sources or run identity")

    from atompile import support_replay as study

    d = {k: read(paths[v + ".json"]) for k, v in study.m.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.m.PLANS.items()}
    study.require(d, pins)
    if (
        d["library"]["raw"] != raw["restored-paths-list.json.gz"]
        or d["comparison"]["raw"] != raw["restored-paths.json.gz"]
        or d["picks"]["archive"] != raw["support-logits.json.gz"]
        or d["forces"]["raw"] != raw["support-forces.json.gz"]
    ):
        raise ValueError("Different raw Support Repairs sources")
    counts = proof["counts"]
    grades = study.overview(d)
    expected = study.m.sizes(
        grades["training"],
        grades["test"],
        counts["springs"]["train"],
        counts["springs"]["test"],
        len(d["comparison"]["jobs"]),
    )
    if (
        proof != dict(**base, dataset=receipt["sha256"], counts=expected, **grades)
        or sum(counts["springs"].values()) != grades["eligible"]
        or grades["programs"] != 34319
        or grades["signed"] != sum(counts["loads"].values())
        or grades["scores"] != counts["readouts"]["test"] * 20
    ):
        raise ValueError("Different Support Repairs study")


def bridge_search(folder, reports, record, receipt):
    files = [
        "bridge-choices.json",
        "bridge-fit.json",
        "bridge-game.json",
        "bridge-interactions.json",
        "bridge-players.json",
        "bridge-screen.json",
        "bridge-tokens.json",
        "cut-recipe.json",
        "restored-paths-list.json",
        "rules-bridge-game.json",
        "rules-two-bridges.json",
        "trim-service-plan.json",
        "two-bridges.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "bridge-logits.json.gz",
            "bridge-rankings.json.gz",
            "bridge-sample.json.gz",
            "restored-paths-list.json.gz",
            "two-bridges.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.all_cuts
        atompile.balanced_cuts
        atompile.brake
        atompile.bridge_choices
        atompile.bridge_drawings
        atompile.bridge_forces
        atompile.bridge_game
        atompile.bridge_replay
        atompile.bridge_screen
        atompile.bridge_search
        atompile.cut_deletions
        atompile.cut_load_test
        atompile.cut_recipe
        atompile.cut_replay
        atompile.eight_signs
        atompile.five_loads
        atompile.four_cuts
        atompile.gear_states
        atompile.indexed_motion
        atompile.limit_states
        atompile.load_tables
        atompile.motion_search
        atompile.motion_trials
        atompile.restored_paths
        atompile.service_loads
        atompile.sign_choices
        atompile.sign_models
        atompile.sign_results
        atompile.sign_review
        atompile.support_policy
        atompile.support_repairs
        atompile.tooth_launches
        atompile.tooth_motion
        atompile.tooth_patterns
        atompile.tooth_recipe
        atompile.two_bridges
        atompile.whole_pattern
        nanollm.workshop.body_archive
        nanollm.workshop.body_cuts
        nanollm.workshop.cut_archive
        nanollm.workshop.elastic_archive
        nanollm.workshop.five_loads
        nanollm.workshop.four_cuts
        nanollm.workshop.indexed_archive
        nanollm.workshop.indexed_candidates
        nanollm.workshop.indexed_fields
        nanollm.workshop.indexed_motion
        nanollm.workshop.indexed_refinement
        nanollm.workshop.limit_rows
        nanollm.workshop.mixed_teeth
        nanollm.workshop.motion_search
        nanollm.workshop.motion_trials
        nanollm.workshop.pattern_teacher
        nanollm.workshop.signal_rows
        nanollm.workshop.small_rim_drive
        nanollm.workshop.support_archive
        nanollm.workshop.tooth_motion
        nanollm.workshop.tooth_patterns
    """)
    proof = read(reports / "bridge-search-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/bridge_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/bridge-search.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong bridge-search sources or run identity")

    from atompile import bridge_replay as study

    d = {k: read(paths[v + ".json"]) for k, v in study.m.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.m.PLANS.items()}
    study.require(d, pins)
    if (
        raw["restored-paths-list.json.gz"] != d["library"]["raw"]
        or raw["bridge-logits.json.gz"] != d["logits"]["archive"]
        or raw["bridge-rankings.json.gz"] != d["picks"]["archive"]
        or raw["bridge-sample.json.gz"] != d["graded"]["archive"]
        or raw["two-bridges.json.gz"] != d["forces"]["raw"]
    ):
        raise ValueError("Different raw bridge search files")
    counts = study.dimensions(d)
    summary = study.overview(d)
    if (
        proof != dict(**base, dataset=receipt["sha256"], counts=counts, **summary)
        or summary["programs"] != 2424022
        or sum(counts["programs"].values()) != summary["programs"]
        or counts["loads"]["test"] != summary["directions"]
        or counts["readouts"]["pairs"] * 6 != summary["scores"]
        or counts["springs"]["test"] != summary["solves"]
    ):
        raise ValueError("Different bridge search counts")


def carbon_lineages(folder, reports, record, receipt):
    files = [
        "cut-recipe.json",
        "evolving-choices.json",
        "evolving-paths.json",
        "evolving-questions.json",
        "evolving-roots.json",
        "evolving-search.json",
        "four-cuts-list.json",
        "four-cuts.json",
        "miss-orders.json",
        "restored-paths-list.json",
        "rules-evolving-paths.json",
        "rules-two-bridges.json",
        "sign-examples.json",
        "sign-fit.json",
        "sign-predictions.json",
        "sign-tokens.json",
        "trim-exchange.json",
        "trim-service-plan.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in ["evolving-paths.json.gz", "evolving-search.json.gz", "sign-readouts.json.gz"]
    }
    scripts = rebuild_digests("""
        atompile.all_cuts
        atompile.balanced_cuts
        atompile.brake
        atompile.carbon_lineages
        atompile.cut_deletions
        atompile.cut_load_test
        atompile.cut_recipe
        atompile.cut_replay
        atompile.eight_signs
        atompile.evolved_loads
        atompile.evolved_players
        atompile.evolving_paths
        atompile.first_miss
        atompile.five_loads
        atompile.four_cuts
        atompile.gear_states
        atompile.indexed_motion
        atompile.limit_states
        atompile.lineage_replay
        atompile.load_tables
        atompile.miss_inputs
        atompile.miss_results
        atompile.miss_transfer
        atompile.motion_search
        atompile.motion_trials
        atompile.restored_paths
        atompile.service_loads
        atompile.sign_choices
        atompile.sign_models
        atompile.sign_results
        atompile.sign_review
        atompile.support_repairs
        atompile.tooth_launches
        atompile.tooth_motion
        atompile.tooth_patterns
        atompile.tooth_recipe
        atompile.two_bridges
        atompile.whole_pattern
        nanollm.workshop.body_archive
        nanollm.workshop.body_cuts
        nanollm.workshop.cut_archive
        nanollm.workshop.elastic_archive
        nanollm.workshop.five_loads
        nanollm.workshop.four_cuts
        nanollm.workshop.indexed_archive
        nanollm.workshop.indexed_candidates
        nanollm.workshop.indexed_fields
        nanollm.workshop.indexed_motion
        nanollm.workshop.indexed_refinement
        nanollm.workshop.limit_rows
        nanollm.workshop.mixed_teeth
        nanollm.workshop.motion_search
        nanollm.workshop.motion_trials
        nanollm.workshop.pattern_teacher
        nanollm.workshop.signal_rows
        nanollm.workshop.small_rim_drive
        nanollm.workshop.support_archive
        nanollm.workshop.tooth_motion
        nanollm.workshop.tooth_patterns
    """)
    proof = read(reports / "carbon-lineages-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/lineage_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/carbon-lineages.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong carbon-lineages sources or run identity")

    from atompile import lineage_replay as study

    d = {k: read(paths[v + ".json"]) for k, v in study.m.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.m.PLANS.items()}
    study.require(d, pins)
    if (
        raw["sign-readouts.json.gz"] != d["predictions"]["archive"]
        or raw["evolving-search.json.gz"] != d["search"]["archive"]
        or raw["evolving-paths.json.gz"] != d["forces"]["raw"]
    ):
        raise ValueError("Different Carbon Lineages sources")
    counts = study.dimensions(d)
    summary = study.overview(d)
    if (
        proof != dict(**base, dataset=receipt["sha256"], counts=counts, **summary)
        or counts["edits"]["geometry"] != summary["visits"]
        or not 199 <= summary["unique"] <= summary["visits"] <= 3072
        or summary["scores"] != counts["readouts"]["finalists"] * 16
        or summary["tickets"] != 28
        or summary["signed"] != counts["loads"]["test"]
    ):
        raise ValueError("Different Carbon Lineages counts")


def balanced_cuts(folder, reports, record, receipt):
    files = [
        "all-cuts-ranks.json",
        "all-cuts.json",
        "cut-recipe.json",
        "eight-signs.json",
        "four-cuts-choices.json",
        "four-cuts-list.json",
        "four-cuts.json",
        "return-exchange.json",
        "rules-all-cuts.json",
        "rules-eight-signs.json",
        "rules-four-cuts.json",
        "service-loads.json",
        "sign-examples.json",
        "sign-fit.json",
        "sign-predictions.json",
        "sign-tokens.json",
        "trim-exchange.json",
        "trim-loads.json",
        "trim-service-plan.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in ["all-cuts.json.gz", "four-cuts.json.gz", "sign-readouts.json.gz"]
    }
    scripts = rebuild_digests("""
        atompile.all_cuts
        atompile.balanced_cuts
        atompile.brake
        atompile.cut_deletions
        atompile.cut_load_test
        atompile.cut_recipe
        atompile.cut_replay
        atompile.eight_signs
        atompile.five_loads
        atompile.four_cuts
        atompile.gear_states
        atompile.indexed_motion
        atompile.limit_states
        atompile.load_tables
        atompile.motion_search
        atompile.motion_trials
        atompile.service_loads
        atompile.sign_choices
        atompile.sign_models
        atompile.sign_results
        atompile.sign_review
        atompile.tooth_launches
        atompile.tooth_motion
        atompile.tooth_patterns
        atompile.tooth_recipe
        atompile.whole_pattern
        nanollm.workshop.body_archive
        nanollm.workshop.body_cuts
        nanollm.workshop.elastic_archive
        nanollm.workshop.five_loads
        nanollm.workshop.four_cuts
        nanollm.workshop.indexed_archive
        nanollm.workshop.indexed_candidates
        nanollm.workshop.indexed_fields
        nanollm.workshop.indexed_motion
        nanollm.workshop.indexed_refinement
        nanollm.workshop.limit_rows
        nanollm.workshop.mixed_teeth
        nanollm.workshop.motion_search
        nanollm.workshop.motion_trials
        nanollm.workshop.pattern_teacher
        nanollm.workshop.signal_rows
        nanollm.workshop.small_rim_drive
        nanollm.workshop.tooth_motion
        nanollm.workshop.tooth_patterns
    """)
    proof = read(reports / "balanced-cuts-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/cut_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/balanced-cuts.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong balanced-cuts sources or run identity")

    from atompile import cut_replay as study

    d = {k: read(paths[v + ".json"]) for k, v in study.m.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.m.PLANS.items()}
    study.require(d, pins)
    a = d["forces"]
    b = d["result"]["decision"]
    if (
        a["raw"] != raw["all-cuts.json.gz"]
        or d["four-cuts"]["raw"] != raw["four-cuts.json.gz"]
        or d["predictions"]["archive"] != raw["sign-readouts.json.gz"]
    ):
        raise ValueError("Changed signed archives")
    expect = dict(
        dataset=receipt["sha256"],
        counts=study.m.SIZES,
        references=dict(
            drawings=len(d["recipe"]["references"]), follower_atoms=d["recipe"]["atoms"]
        ),
        wheels=a["decision"]["wheels"],
        tests=a["decision"]["signed_loads"],
        nominated=len(a["reused"]),
        fresh=len(a["new"]),
        states=a["states"] + a["prior_states"],
        primary=a["decision"]["primary"],
        lightest=a["decision"]["lightest"],
        scores=d["predictions"]["scores"],
        forecasts=len(b["players"]),
        inspectors=len(d["predictions"]["decisions"]["inspection"]),
        difference=b["primary"],
    )
    if (
        proof != dict(**base, **expect)
        or expect["wheels"] != 207
        or expect["tests"] != 1656
        or expect["scores"] != 238336
        or expect["forecasts"] != 17
        or expect["inspectors"] != 12
    ):
        raise ValueError("Different Balanced Cuts replay")


def gear_inspections(folder, reports, record, receipt):
    files = [
        "inspection-alternatives.json",
        "inspection-choices.json",
        "inspection-direct.json",
        "inspection-drawings.json",
        "inspection-fit.json",
        "inspection-initial.json",
        "inspection-steps.json",
        "inspection-tokens.json",
        "inspection-training.json",
        "one-inspection.json",
        "rules-five-loads.json",
        "rules-one-inspection.json",
        "tooth-recipe.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "inspection-alternatives.json.gz",
            "inspection-choices.json.gz",
            "inspection-direct.json.gz",
            "inspection-initial.json.gz",
            "inspection-steps.json.gz",
            "one-inspection.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atombench.launch
        atompile.brake
        atompile.cut_candidates
        atompile.five_loads
        atompile.gear_inspections
        atompile.gear_states
        atompile.inspection_checks
        atompile.inspection_choices
        atompile.inspection_fit
        atompile.inspection_history
        atompile.inspection_panels
        atompile.inspection_replay
        atompile.inspection_results
        atompile.inspection_rules
        atompile.inspection_training
        atompile.launch_choices
        atompile.launch_contact
        atompile.launch_refinement
        atompile.launch_repair
        atompile.launch_results
        atompile.limit_states
        atompile.load_tables
        atompile.motion_search
        atompile.motion_trials
        atompile.neighbor_actions
        atompile.neighbor_contacts
        atompile.neighbor_games
        atompile.neighbor_panels
        atompile.neighbor_results
        atompile.neighbor_steps
        atompile.one_challenge
        atompile.one_inspection
        atompile.pattern_choices
        atompile.pattern_strategy
        atompile.preserve_repairs
        atompile.preserve_replay
        atompile.protected_checks
        atompile.protected_choices
        atompile.protected_panels
        atompile.protected_results
        atompile.protected_starts
        atompile.repair_centering
        atompile.repair_checks
        atompile.repair_instruction
        atompile.repair_order
        atompile.repair_paths
        atompile.repair_rounds
        atompile.repair_series
        atompile.start_repairs
        atompile.tooth_launches
        atompile.tooth_motion
        atompile.tooth_neighbors
        atompile.tooth_recipe
        nanollm.workshop.body_archive
        nanollm.workshop.body_cuts
        nanollm.workshop.elastic_archive
        nanollm.workshop.five_loads
        nanollm.workshop.indexed_archive
        nanollm.workshop.indexed_candidates
        nanollm.workshop.indexed_fields
        nanollm.workshop.inspection_checks
        nanollm.workshop.inspection_trials
        nanollm.workshop.launch_audit
        nanollm.workshop.launch_contact
        nanollm.workshop.launch_fit
        nanollm.workshop.launch_players
        nanollm.workshop.launch_prefix
        nanollm.workshop.launch_refinement
        nanollm.workshop.launch_screen
        nanollm.workshop.limit_rows
        nanollm.workshop.mixed_teeth
        nanollm.workshop.motion_search
        nanollm.workshop.motion_trials
        nanollm.workshop.neighbor_archive
        nanollm.workshop.neighbor_contacts
        nanollm.workshop.neighbor_fit
        nanollm.workshop.neighbor_loss
        nanollm.workshop.neighbor_players
        nanollm.workshop.neighbor_steps
        nanollm.workshop.neighbor_trials
        nanollm.workshop.path_archive
        nanollm.workshop.preserve_archive
        nanollm.workshop.protected_checks
        nanollm.workshop.protected_trials
        nanollm.workshop.repair_checks
        nanollm.workshop.repair_rounds
        nanollm.workshop.repair_series
        nanollm.workshop.signal_rows
        nanollm.workshop.small_rim_drive
        nanollm.workshop.start_archive
        nanollm.workshop.tooth_motion
        nanollm.workshop.tooth_patterns
    """)
    proof = read(reports / "gear-inspections-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/inspection_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt,
            **base,
            counts=proof["counts"],
            card=digest(Path("cards/gear-inspections.md")),
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong gear-inspections sources or run identity")

    from atompile import inspection_replay as study

    plans = study.m.PLANS
    d = {k: read(paths[v + ".json"]) for k, v in plans.items()}
    pins = {k: sources[v + ".json"] for k, v in plans.items()}
    study.require(d, pins)
    direct = d["direct"]
    import gzip

    path = reports / "one-inspection.json.gz"
    if path.is_symlink() or digest(path) != d["result"]["archive"]:
        raise ValueError("Mismatched per-draft outcomes")
    with gzip.open(path, "rb") as stream:
        details = stream.read(study.m.grade.LIMIT + 1)
    if len(details) > study.m.grade.LIMIT:
        raise ValueError("Excess inspection evidence")
    expected = dict(
        dataset=receipt["sha256"],
        counts=study.m.sizes(direct["recorded"]),
        references=len(d["recipe"]["references"]),
        drafts=study.m.N,
        launches=d["initial"]["measurements"] + d["alternatives"]["measurements"],
        scores=study.c.TOTAL,
        checks=d["choices"]["inspections"],
        edits=d["choices"]["edits"],
        primary=d["result"]["primary"],
        details=study.g.stamp(json.loads(details)),
        fine=d["fine"]["recorded"],
        direct=direct["recorded"],
        passed=direct["results"]["launched"],
        disagreements=direct["results"]["disagreements"],
    )
    if (
        proof != dict(**base, **expected)
        or expected["launches"] != 12845056
        or expected["scores"] != 7208960
    ):
        raise ValueError("Different inspection replay")


def shaft_trials(folder, reports, record, receipt):
    files = ["common-drive-mounts.json", "common-drive.json", "rules-common-drive.json"]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k: digest(reports / k) for k in ["common-drive-mounts.json.gz", "common-drive.json.gz"]}
    scripts = rebuild_digests("""
        atompile.angle_tolerance
        atompile.brake
        atompile.common_drive
        atompile.drive_balance
        atompile.load_tables
        atompile.loaded_gears
        atompile.prepared_feedback
        atompile.shaft_spacing
        atompile.shaft_trials
        atompile.start_angle
        atompile.startup_readings
        atompile.tooth_launches
        nanollm.gears.beam
        nanollm.gears.dynamics
        nanollm.gears.parts
        nanollm.workshop.common_drive
        nanollm.workshop.elastic_archive
        nanollm.workshop.indexed_archive
        nanollm.workshop.prepared_feedback
        nanollm.workshop.reading_archive
    """)
    proof = read(reports / "shaft-trials-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/shaft_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/shaft-trials.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong shaft-trials sources or run identity")

    from atompile import shaft_trials as study

    d = {k: read(paths[v + ".json"]) for k, v in study.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.PLANS.items()}
    study.require(d, pins)
    for split in study.SPLIT:
        doc = d[split]
        if raw[study.PLANS[split] + ".json.gz"] != doc["archive"]:
            raise ValueError("Changed shaft trial archive")
        grade = proof["replay"][split]
        if (
            grade["steps"] != doc["steps"]
            or grade["attempts"] != doc["attempts"]
            or grade["matched"] != doc.get("matched", 0)
            or not 0 <= grade["measured_intervals"] <= study.SIZES["intervals"][split]
        ):
            raise ValueError("Different shaft trial replay counts")
    short = sum(r["passing"] for rows in d["calibration"]["rankings"].values() for r in rows)
    long = sum(
        sum(v["counts_by_step"].values())
        for group in ("robust", "step")
        for v in d["confirmation"]["scores"][group].values()
    )
    if (
        proof["replay"]["calibration"]["passed"] != short
        or proof["replay"]["confirmation"]["passed"] != long
        or proof["selection"] != d["calibration"]["selection"]
        or proof["atoms"] != 48397
        or proof["decision"] != d["confirmation"]["decision"]
        or proof["counts"] != study.SIZES
    ):
        raise ValueError("Shaft Trials decisions changed")


def light_machines(folder, reports, record, receipt):
    files = [
        "all-cuts.json",
        "common-drive-mounts.json",
        "common-drive.json",
        "cut-recipe.json",
        "evolving-paths.json",
        "light-drive-bridges-choice.json",
        "light-drive-bridges.json",
        "light-drive-cuts-choice.json",
        "light-drive-cuts.json",
        "light-drive-evolved-choice.json",
        "light-drive-evolved.json",
        "light-drive-paired-choice.json",
        "light-drive-paired.json",
        "light-drive-panels.json",
        "light-drive-restored-choice.json",
        "light-drive-restored.json",
        "light-drive.json",
        "restored-paths.json",
        "rules-common-drive.json",
        "rules-light-drive.json",
        "support-forces.json",
        "two-bridges.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "all-cuts.json.gz",
            "common-drive-mounts.json.gz",
            "common-drive.json.gz",
            "evolving-paths.json.gz",
            "light-drive-bridges.json.gz",
            "light-drive-cuts.json.gz",
            "light-drive-evolved.json.gz",
            "light-drive-paired.json.gz",
            "light-drive-restored.json.gz",
            "restored-paths.json.gz",
            "support-forces.json.gz",
            "two-bridges.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.angle_tolerance
        atompile.brake
        atompile.common_drive
        atompile.cut_recipe
        atompile.drive_balance
        atompile.edge_trimming
        atompile.eight_signs
        atompile.four_cuts
        atompile.light_drive
        atompile.light_machines
        atompile.light_replay
        atompile.load_tables
        atompile.loaded_gears
        atompile.miss_results
        atompile.prepared_feedback
        atompile.shaft_spacing
        atompile.shaft_trials
        atompile.start_angle
        atompile.startup_readings
        atompile.tooth_launches
        atompile.tooth_recipe
        nanollm.gears.beam
        nanollm.gears.dynamics
        nanollm.gears.parts
        nanollm.workshop.common_drive
        nanollm.workshop.cut_archive
        nanollm.workshop.elastic_archive
        nanollm.workshop.four_cuts
        nanollm.workshop.indexed_archive
        nanollm.workshop.light_drive
        nanollm.workshop.prepared_feedback
        nanollm.workshop.reading_archive
        nanollm.workshop.shaft_archive
    """)
    proof = read(reports / "light-machines-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/light_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/light-machines.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong light-machines sources or run identity")

    from atompile import light_machines as study

    d = {k: read(paths[v + ".json"]) for k, v in study.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.PLANS.items()}
    study.require(d, pins)
    for k in ("calibration", "confirmation"):
        if raw[study.PLANS[k] + ".json.gz"] != d[k]["archive"]:
            raise ValueError("Different nominal controls")
    for k in study.PANELS:
        for tag, field in (("_run", "archive"), ("_loads", "raw")):
            if raw[study.PLANS[k + tag] + ".json.gz"] != d[k + tag][field]:
                raise ValueError("Different mechanical source measurements")
    final = d["result"]["decision"]
    signed = sum(v["passed"] for k in study.PANELS for v in d[k + "_pick"]["order"])
    if (
        proof["counts"] != study.SIZES
        or proof["candidates"] != study.N
        or proof["static_passes"] != signed
        or not 83 <= proof["distinct"] <= study.N
        or proof["attempts"] != 448
        or proof["matched"] != 224
        or set(proof["starts"]) != set(study.NAMES)
        or sum(g["measured"] for g in proof["starts"].values()) != proof["measured"]
        or any(proof[k] != final[k] for k in ("qualified", "winners", "best_floor_pN_nm"))
    ):
        raise ValueError("Changed light machine comparison")
    for k, row in proof["starts"].items():
        if k in study.PANELS:
            score = final["results"][k]["motion"]
            if row["payload"] != d[k + "_run"]["payload"]:
                raise ValueError("Different motion signals")
        else:
            score = d["result"]["controls"][k]["score"]
        if (
            row["passing"] != score["passing"]
            or row["disagreed"] != len(score["disagreements"])
            or not 0 <= row["measured"] <= 192
        ):
            raise ValueError("Changed trial counts")


def torque_levels(folder, reports, record, receipt):
    files = [
        "cut-recipe.json",
        "four-cuts-choices.json",
        "four-cuts-list.json",
        "four-cuts.json",
        "load-steps.json",
        "released-shape.json",
        "rules-eight-signs.json",
        "rules-released-shape.json",
        "rules-second-rest.json",
        "rules-tested-torque.json",
        "rules-torque-bids.json",
        "second-rest.json",
        "sign-examples.json",
        "sign-fit.json",
        "sign-tokens.json",
        "tested-torque.json",
        "torque-bids-choices.json",
        "torque-bids-questions.json",
        "torque-bids.json",
        "trim-service-plan.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "four-cuts.json.gz",
            "load-steps.json.gz",
            "released-shape.json.gz",
            "second-rest.json.gz",
            "tested-torque.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.all_cuts
        atompile.balanced_cuts
        atompile.brake
        atompile.cut_deletions
        atompile.cut_load_test
        atompile.cut_recipe
        atompile.cut_replay
        atompile.eight_signs
        atompile.event_prompts
        atompile.five_loads
        atompile.four_cuts
        atompile.gear_states
        atompile.indexed_motion
        atompile.limit_states
        atompile.load_steps
        atompile.load_tables
        atompile.motion_search
        atompile.motion_trials
        atompile.released_shape
        atompile.second_rest
        atompile.service_loads
        atompile.sign_choices
        atompile.sign_models
        atompile.sign_results
        atompile.sign_review
        atompile.tested_torque
        atompile.tooth_launches
        atompile.tooth_motion
        atompile.tooth_patterns
        atompile.tooth_recipe
        atompile.torque_bids
        atompile.torque_levels
        atompile.torque_replay
        atompile.whole_pattern
        nanollm.workshop.body_archive
        nanollm.workshop.body_cuts
        nanollm.workshop.cut_archive
        nanollm.workshop.elastic_archive
        nanollm.workshop.five_loads
        nanollm.workshop.four_cuts
        nanollm.workshop.indexed_archive
        nanollm.workshop.indexed_candidates
        nanollm.workshop.indexed_fields
        nanollm.workshop.indexed_motion
        nanollm.workshop.indexed_refinement
        nanollm.workshop.limit_rows
        nanollm.workshop.mixed_teeth
        nanollm.workshop.motion_search
        nanollm.workshop.motion_trials
        nanollm.workshop.pattern_teacher
        nanollm.workshop.signal_rows
        nanollm.workshop.small_rim_drive
        nanollm.workshop.tooth_motion
        nanollm.workshop.tooth_patterns
    """)
    proof = read(reports / "torque-levels-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/torque_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/torque-levels.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong torque-levels sources or run identity")

    from atompile import torque_replay as study

    d = {k: read(paths[v + ".json"]) for k, v in study.m.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.m.PLANS.items()}
    study.require(d, pins)
    if any(
        raw[name + ".json.gz"] != d[key]["raw"]
        for key, name in (
            ("four", "four-cuts"),
            ("steps", "load-steps"),
            ("released", "released-shape"),
            ("second", "second-rest"),
            ("forces", "tested-torque"),
        )
    ):
        raise ValueError("Different Torque Levels trajectories")
    summary = study.overview(d)
    counts = study.m.SIZES
    if (
        proof != dict(**base, dataset=receipt["sha256"], counts=counts, **summary)
        or summary["drawings"] != 4
        or summary["origins"] != 5
        or summary["scores"] != counts["readouts"]["test"] * 16
        or summary["offers"] != counts["bids"]["test"]
        or summary["signed"] != counts["loads"]["test"]
        or summary["checked"] != counts["paths"]["history"]
        or summary["advantage_pN_nm"] != 0
    ):
        raise ValueError("Different Torque Levels counts or payments")


def split_gears(folder, reports, record, receipt):
    files = [
        "all-cuts.json",
        "cut-recipe.json",
        "evolving-paths.json",
        "four-cuts-list.json",
        "light-drive-evolved-choice.json",
        "light-drive-evolved.json",
        "restored-paths-list.json",
        "rules-evolving-paths.json",
        "rules-split-drive.json",
        "rules-split-paths.json",
        "rules-split-window.json",
        "split-drive.json",
        "split-menus.json",
        "split-paths.json",
        "split-search.json",
        "split-window.json",
        "trim-service-plan.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "all-cuts.json.gz",
            "evolving-paths.json.gz",
            "light-drive-evolved.json.gz",
            "split-drive.json.gz",
            "split-paths.json.gz",
            "split-search.json.gz",
            "split-window.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.all_cuts
        atompile.angle_tolerance
        atompile.balanced_cuts
        atompile.brake
        atompile.carbon_lineages
        atompile.common_drive
        atompile.cut_deletions
        atompile.cut_load_test
        atompile.cut_recipe
        atompile.cut_replay
        atompile.drive_balance
        atompile.edge_trimming
        atompile.eight_signs
        atompile.evolved_loads
        atompile.evolved_players
        atompile.evolving_paths
        atompile.first_miss
        atompile.five_loads
        atompile.four_cuts
        atompile.gear_states
        atompile.indexed_motion
        atompile.light_drive
        atompile.light_machines
        atompile.light_replay
        atompile.limit_states
        atompile.lineage_replay
        atompile.load_tables
        atompile.loaded_gears
        atompile.miss_inputs
        atompile.miss_results
        atompile.miss_transfer
        atompile.motion_search
        atompile.motion_trials
        atompile.prepared_feedback
        atompile.restored_paths
        atompile.service_loads
        atompile.shaft_spacing
        atompile.shaft_trials
        atompile.sign_choices
        atompile.sign_models
        atompile.sign_results
        atompile.sign_review
        atompile.split_drive
        atompile.split_gears
        atompile.split_loads
        atompile.split_paths
        atompile.split_replay
        atompile.split_window
        atompile.start_angle
        atompile.startup_readings
        atompile.support_repairs
        atompile.tooth_launches
        atompile.tooth_motion
        atompile.tooth_patterns
        atompile.tooth_recipe
        atompile.two_bridges
        atompile.whole_pattern
        nanollm.gears.beam
        nanollm.gears.dynamics
        nanollm.gears.parts
        nanollm.workshop.body_archive
        nanollm.workshop.body_cuts
        nanollm.workshop.common_drive
        nanollm.workshop.cut_archive
        nanollm.workshop.elastic_archive
        nanollm.workshop.five_loads
        nanollm.workshop.four_cuts
        nanollm.workshop.indexed_archive
        nanollm.workshop.indexed_candidates
        nanollm.workshop.indexed_fields
        nanollm.workshop.indexed_motion
        nanollm.workshop.indexed_refinement
        nanollm.workshop.light_archive
        nanollm.workshop.light_drive
        nanollm.workshop.limit_rows
        nanollm.workshop.lineage_archive
        nanollm.workshop.mixed_teeth
        nanollm.workshop.motion_search
        nanollm.workshop.motion_trials
        nanollm.workshop.pattern_teacher
        nanollm.workshop.prepared_feedback
        nanollm.workshop.reading_archive
        nanollm.workshop.shaft_archive
        nanollm.workshop.signal_rows
        nanollm.workshop.small_rim_drive
        nanollm.workshop.support_archive
        nanollm.workshop.tooth_motion
        nanollm.workshop.tooth_patterns
    """)
    proof = read(reports / "split-gears-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/split_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/split-gears.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong split-gears sources or run identity")

    from atompile import split_replay as study

    d = {k: read(paths[v + ".json"]) for k, v in study.m.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.m.PLANS.items()}
    study.require(d, pins)
    counts = study.dimensions(d)
    for k in ("cuts", "parents", "search", "forces", "window", "earlier", "drive"):
        if raw[study.m.PLANS[k] + ".json.gz"] != d[k].get("archive", d[k].get("raw")):
            raise ValueError("Different Split Gears history")
    panel = d["search"]
    verdict = d["forces"]["decision"]
    launches = counts["trials"]["confirmation"]
    measured_steps = sum(n["steps"] for n in d["drive"]["results"].values())
    if (
        measured_steps != d["drive"]["steps"]
        or launches != d["drive"]["recorded"] + d["drive"]["reused"]
        or proof
        != dict(
            **base,
            dataset=receipt["sha256"],
            counts=counts,
            launches=launches,
            paired=launches // 2,
            intervals=3 * launches,
            visits=panel["trials"],
            unique=panel["unique"],
            solved=panel["solved"],
            finalists=len(panel["jobs"]),
            signed=sum(counts["loads"].values()),
            all_eight=verdict["all_eight"],
            nominee=verdict["selected"],
            joint=d["drive"]["success"],
            qualified=d["window"]["decision"]["qualified"],
        )
        or verdict["selected"] != d["drive"]["panel"]["selected"]
    ):
        raise ValueError("Different Split Gears launch, load or geometry counts")


def brake_tolerance(folder, reports, record, receipt):
    files = [
        "cold-loads.json",
        "cold-ring.json",
        "cut-finals.json",
        "cut-loads.json",
        "motion-trials.json",
        "rules-cold-loads.json",
        "rules-cut-loads.json",
        "rules-five-loads.json",
        "tooth-motion.json",
        "tooth-recipe.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "cold-loads.json.gz",
            "cold-ring.json.gz",
            "cut-finals.json.gz",
            "cut-loads.json.gz",
            "motion-trials.json.gz",
            "tooth-motion.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.brake_design
        atompile.brake_replay
        atompile.brake_tolerance
        atompile.cold_loads
        atompile.cut_loads
        atompile.five_brakes
        atompile.five_loads
        atompile.load_tables
        atompile.tooth_recipe
        nanollm.rival.package
        nanollm.workshop.body_archive
        nanollm.workshop.brake_archive
        nanollm.workshop.cut_loads
        nanollm.workshop.indexed_archive
        nanollm.workshop.inspection_archive
        nanollm.workshop.limit_rows
    """)
    proof = read(reports / "brake-tolerance-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/tolerance_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/brake-tolerance.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong brake-tolerance sources or run identity")

    from atompile import brake_tolerance as study

    d = {k: read(paths[v + ".json"]) for k, v in study.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.PLANS.items()}
    study.require(d, pins)
    for k in study.RAW:
        if raw[study.PLANS[k] + ".json.gz"] != d[k]["archive"]:
            raise ValueError("Changed raw brake measurements")
    launches = sum(d[k]["recorded"] + d[k]["reused"] for k in ("primary", "second"))
    if launches != 10240 or proof != dict(
        **base,
        dataset=receipt["sha256"],
        counts=study.COUNT,
        launches=launches,
        wheels=len(study.NAMES),
        steps=3467520000,
        split=195,
        failures=dict(settled=908, support=797, clearance=688, throughput=6),
        status=dict(completed=launches, passed=8559, over_budget=0),
        results=study.summary(d),
    ):
        raise ValueError("Changed load masks or contact measurements")


def event_results(folder, reports, record, receipt):
    files = [
        "direct-events.json",
        "direct-gpt-oss.json",
        "direct-inkling.json",
        "direct-prompts.json",
        "extension-questions.json",
        "rules-direct-events.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k: digest(reports / k) for k in ["direct-gpt-oss.json.gz", "direct-inkling.json.gz"]}
    scripts = rebuild_digests("""
        atombench.files
        atombench.launch
        atombench.transfer
        atompile.direct_events
        atompile.direct_grades
        atompile.direct_players
        atompile.event_prompts
        atompile.event_results
        atompile.guide
        atompile.practice
        atompile.practice_tables
        atompile.snapshot
        atompile.tables
        nanollm.workshop.event_archive
    """)
    proof = read(reports / "event-results-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/result_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/event-results.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong event-results sources or run identity")

    from atompile import event_results as api

    summary = read(reports / "direct-events.json")
    if (
        proof["counts"] != api.COUNTS
        or proof["packets"] != 126
        or proof["replies"] != 126336
        or proof["ensembles"] != 27072
        or proof["primary"] != summary["primary"]
        or summary["protocol"] != sources["rules-direct-events.json"]
        or sources["extension-questions.json"] != api.questions.PIN
        or sources["direct-prompts.json"] != api.grades.archive.TOKENS
        or summary["predictions"]
        != {k: sources["direct-" + k + ".json"] for k in api.policy.MODELS}
        or any(v != read(reports / k[:-3])["archive"] for k, v in raw.items())
        or len(raw) != 2
        or len(summary["events"]) != 9
        or any(len(entry["players"]) != 14 for entry in summary["events"].values())
    ):
        raise ValueError("Changed benchmark replies or launch comparison")


def split_tolerance(folder, reports, record, receipt):
    files = [
        "light-drive-evolved.json",
        "rules-split-mount.json",
        "split-drive.json",
        "split-mount.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in ["light-drive-evolved.json.gz", "split-drive.json.gz", "split-mount.json.gz"]
    }
    scripts = rebuild_digests("""
        atompile.angle_tolerance
        atompile.brake
        atompile.common_drive
        atompile.drive_balance
        atompile.light_drive
        atompile.load_tables
        atompile.loaded_gears
        atompile.prepared_feedback
        atompile.shaft_spacing
        atompile.shaft_trials
        atompile.split_drive
        atompile.split_mount
        atompile.split_tolerance
        atompile.start_angle
        atompile.startup_readings
        atompile.tooth_launches
        nanollm.gears.beam
        nanollm.gears.dynamics
        nanollm.gears.parts
        nanollm.workshop.common_drive
        nanollm.workshop.elastic_archive
        nanollm.workshop.indexed_archive
        nanollm.workshop.light_archive
        nanollm.workshop.limit_rows
        nanollm.workshop.prepared_feedback
        nanollm.workshop.reading_archive
        nanollm.workshop.shaft_archive
    """)
    proof = read(reports / "split-tolerance-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/mount_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/split-tolerance.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong split-tolerance sources or run identity")

    from atompile import split_tolerance as study

    d = {k: read(paths[v + ".json"]) for k, v in study.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.PLANS.items()}
    panel = study.require(d, pins)
    for k in study.RAW:
        if raw[study.PLANS[k] + ".json.gz"] != d[k]["archive"]:
            raise ValueError("Changed raw startup or continuation record")
    kept = {k: len(v["complete"]) for k, v in panel["scores"].items()}
    grades = [v["results"][a] for v in panel["scores"].values() for a in study.mount.PROFILES]
    if proof != dict(
        **base,
        dataset=receipt["sha256"],
        counts=study.COUNT,
        launches=512,
        poses=96,
        measured_intervals=1536,
        kept=kept,
        decision=panel["decision"],
        passed=sum(v["passing"] for v in grades),
        disagreed=sum(len(v["disagreements"]) for v in grades),
    ):
        raise ValueError("Changed steps, start keys or shaft decision")


def contact_checks(folder, reports, record, receipt):
    files = [
        "brake-steps.json",
        "cold-loads.json",
        "cold-ring.json",
        "cut-finals.json",
        "cut-loads.json",
        "motion-trials.json",
        "opposite-teeth-plan.json",
        "opposite-teeth.json",
        "rules-brake-steps.json",
        "rules-cold-loads.json",
        "rules-cut-loads.json",
        "rules-five-loads.json",
        "rules-opposite-teeth.json",
        "rules-shared-gains.json",
        "shared-gains-plan.json",
        "shared-gains.json",
        "tooth-motion.json",
        "tooth-recipe.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "brake-steps.json.gz",
            "cold-loads.json.gz",
            "cold-ring.json.gz",
            "cut-finals.json.gz",
            "cut-loads.json.gz",
            "motion-trials.json.gz",
            "opposite-teeth.json.gz",
            "shared-gains.json.gz",
            "tooth-motion.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.brake_design
        atompile.brake_replay
        atompile.brake_steps
        atompile.brake_tolerance
        atompile.cold_loads
        atompile.contact_checks
        atompile.cut_loads
        atompile.five_brakes
        atompile.five_loads
        atompile.load_tables
        atompile.opposite_teeth
        atompile.shared_gains
        atompile.tooth_recipe
        nanollm.rival.package
        nanollm.workshop.body_archive
        nanollm.workshop.brake_archive
        nanollm.workshop.cut_loads
        nanollm.workshop.indexed_archive
        nanollm.workshop.inspection_archive
        nanollm.workshop.limit_rows
        nanollm.workshop.opposite_teeth
        nanollm.workshop.tolerance_archive
    """)
    proof = read(reports / "contact-checks-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/contact_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/contact-checks.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong contact-checks sources or run identity")

    from atompile import contact_checks as study

    d = {k: read(paths[v + ".json"]) for k, v in study.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.PLANS.items()}
    study.require(d, pins)
    for k in (*study.bt.RAW, "opposite", "steps"):
        if raw[study.PLANS[k] + ".json.gz"] != d[k]["archive"]:
            raise ValueError("Changed raw contact record")
    shared = "shared-gains.json.gz"
    saved = study.d.read(reports / shared, raw[shared], 16_000_000, packed=True)
    if study.gains.p.game.stamp(saved) != d["shared"]["payload"]:
        raise ValueError("Changed shared gains payload")
    patterns = proof["patterns_by_group"]
    if (
        patterns["disputed"] != d["steps"]["patterns"]
        or {k: sum(v.values()) for k, v in patterns.items()} != study.COUNT["matched"]
        or set(proof["passed"]) != set(study.PARTS)
        or any(
            type(v) is not int or not 0 <= v <= study.COUNT["launches"][k]
            for k, v in proof["passed"].items()
        )
        or sum(proof["passed"].values())
        != sum(z.count("1") * n for seq in patterns.values() for z, n in seq.items())
        or any(
            proof["passed"][k] != sum(z.count("1") * n for z, n in patterns[k].items())
            for k in ("shared", "opposite")
        )
        or proof["passed"]["reference"] != 195 + 2 * 795
    ):
        raise ValueError("Changed time-step groups or coverage masks")
    if proof != dict(
        **base,
        dataset=receipt["sha256"],
        counts=study.COUNT,
        wheels=279,
        launches=11181,
        new=9201,
        passed=proof["passed"],
        patterns_by_group=patterns,
        nearest_by_tooth=d["opposite"]["nearest_by_tooth"],
        results=study.overview(d),
    ):
        raise ValueError("Changed registered outcomes or contact frames")


def five_brakes(folder, reports, record, receipt):
    files = [
        "brake-controls.json",
        "brake-drawings.json",
        "brake-finals.json",
        "brake-fit.json",
        "brake-players.json",
        "brake-refined.json",
        "brake-results.json",
        "brake-rims.json",
        "brake-selection.json",
        "brake-tasks.json",
        "brake-test.json",
        "brake-tokens.json",
        "brake-training.json",
        "cold-ring-screen.json",
        "cut-finals.json",
        "cut-loads.json",
        "rules-brake-players.json",
        "rules-cut-loads.json",
        "rules-five-brake-design.json",
        "rules-five-loads.json",
        "tooth-motion.json",
        "tooth-recipe.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "brake-finals.json.gz",
            "brake-players.json.gz",
            "brake-refined.json.gz",
            "brake-rims.json.gz",
            "brake-test.json.gz",
            "brake-training.json.gz",
            "cut-loads.json.gz",
            "tooth-motion.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.brake_choices
        atompile.brake_design
        atompile.brake_finals
        atompile.brake_players
        atompile.brake_replay
        atompile.brake_results
        atompile.brake_scores
        atompile.brake_tasks
        atompile.brake_transfer
        atompile.cut_loads
        atompile.cut_prompt
        atompile.five_brakes
        atompile.five_loads
        atompile.load_tables
        atompile.tooth_recipe
        nanollm.rival.package
        nanollm.workshop.body_archive
        nanollm.workshop.indexed_archive
        nanollm.workshop.inspection_archive
        nanollm.workshop.limit_rows
    """)
    proof = read(reports / "five-brakes-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/brake_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/five-brakes.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong five-brakes sources or run identity")

    from atompile import brake_replay as study

    d = {k: read(paths[v + ".json"]) for k, v in study.m.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.m.PLANS.items()}
    study.require(d, pins)
    if any(
        raw[study.m.PLANS[key] + ".json.gz"] != d[key]["archive"]
        for key in ("history", "original", "train", "votes", "test", "repeat", "fine", "direct")
    ):
        raise ValueError("Different Five Brakes data")
    counts = study.m.sizes(len(d["selection"]["measure"]), len(d["direct"]["names"]))
    total = study.summary(d)
    if (
        proof != dict(**base, dataset=receipt["sha256"], counts=counts, **total)
        or total["questions"] != 2520
        or total["drawings"] != 39529
        or total["launches"] != 25298560
        or total["scores"] != 1532160
        or total["contacts"] != counts["launches"]["final"]
        or total["ballots"] != 17400
        or total["contacts"] not in (1280, 2560)
    ):
        raise ValueError("Different Five Brakes replay")


def second_gears(folder, reports, record, receipt):
    files = [
        "cut-recipe.json",
        "four-cuts-list.json",
        "restored-paths-list.json",
        "rules-evolving-paths.json",
        "rules-second-split.json",
        "rules-split-drive.json",
        "second-ballot-controls.json",
        "second-ballot-prompts.json",
        "second-ballot.json",
        "second-drive.json",
        "second-split-menus.json",
        "second-split-search.json",
        "second-split.json",
        "split-drive.json",
        "split-paths.json",
        "trim-service-plan.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "second-drive.json.gz",
            "second-split-search.json.gz",
            "second-split.json.gz",
            "split-drive.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.all_cuts
        atompile.angle_tolerance
        atompile.balanced_cuts
        atompile.brake
        atompile.carbon_lineages
        atompile.common_drive
        atompile.cut_deletions
        atompile.cut_load_test
        atompile.cut_recipe
        atompile.cut_replay
        atompile.drive_balance
        atompile.edge_trimming
        atompile.eight_signs
        atompile.evolved_loads
        atompile.evolved_players
        atompile.evolving_paths
        atompile.first_miss
        atompile.five_loads
        atompile.four_cuts
        atompile.gear_states
        atompile.indexed_motion
        atompile.light_drive
        atompile.light_machines
        atompile.light_replay
        atompile.limit_states
        atompile.lineage_replay
        atompile.load_tables
        atompile.loaded_gears
        atompile.miss_inputs
        atompile.miss_results
        atompile.miss_transfer
        atompile.motion_search
        atompile.motion_trials
        atompile.prepared_feedback
        atompile.restored_paths
        atompile.second_ballot
        atompile.second_drive
        atompile.second_gears
        atompile.second_loads
        atompile.second_replay
        atompile.second_split
        atompile.service_loads
        atompile.shaft_spacing
        atompile.shaft_trials
        atompile.sign_choices
        atompile.sign_models
        atompile.sign_results
        atompile.sign_review
        atompile.split_drive
        atompile.split_gears
        atompile.split_replay
        atompile.start_angle
        atompile.startup_readings
        atompile.support_repairs
        atompile.tooth_launches
        atompile.tooth_motion
        atompile.tooth_patterns
        atompile.tooth_recipe
        atompile.two_bridges
        atompile.whole_pattern
        nanollm.gears.beam
        nanollm.gears.dynamics
        nanollm.gears.parts
        nanollm.workshop.body_archive
        nanollm.workshop.body_cuts
        nanollm.workshop.common_drive
        nanollm.workshop.cut_archive
        nanollm.workshop.elastic_archive
        nanollm.workshop.five_loads
        nanollm.workshop.four_cuts
        nanollm.workshop.indexed_archive
        nanollm.workshop.indexed_candidates
        nanollm.workshop.indexed_fields
        nanollm.workshop.indexed_motion
        nanollm.workshop.indexed_refinement
        nanollm.workshop.light_archive
        nanollm.workshop.light_drive
        nanollm.workshop.limit_rows
        nanollm.workshop.lineage_archive
        nanollm.workshop.mixed_teeth
        nanollm.workshop.motion_search
        nanollm.workshop.motion_trials
        nanollm.workshop.pattern_teacher
        nanollm.workshop.prepared_feedback
        nanollm.workshop.reading_archive
        nanollm.workshop.shaft_archive
        nanollm.workshop.signal_rows
        nanollm.workshop.small_rim_drive
        nanollm.workshop.support_archive
        nanollm.workshop.tooth_motion
        nanollm.workshop.tooth_patterns
    """)
    proof = read(reports / "second-gears-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/second_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/second-gears.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong second-gears sources or run identity")

    from atompile import second_replay as study

    d = {k: read(paths[v + ".json"]) for k, v in study.m.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.m.PLANS.items()}
    study.require(d, pins)
    study.election(d)
    study.ballots(d["questions"], pins["questions"], d["votes"], d["controls"])
    counts = study.dimensions(d)
    for k in ("search", "forces", "earlier", "drive"):
        if raw[study.m.PLANS[k] + ".json.gz"] != d[k].get("archive", d[k].get("raw")):
            raise ValueError("Different Second Gears history")
    panel = d["search"]
    decision = d["forces"]["decision"]
    if (
        proof
        != dict(
            **base,
            dataset=receipt["sha256"],
            counts=counts,
            launches=128,
            paired=64,
            intervals=384,
            visits=panel["trials"],
            solved=panel["solved"],
            finalists=d["votes"]["cases"],
            signed=counts["loads"]["middle"],
            all_eight=decision["all_eight"],
            nominee=decision["selected"],
            joint=d["drive"]["success"],
            league=decision["primary"],
        )
        or decision["selected"] != d["drive"]["panel"]["selected"]
    ):
        raise ValueError("Different Second Gears choices or motion results")


def fine_brakes(folder, reports, record, receipt):
    files = [
        "brake-controls.json",
        "brake-drawings.json",
        "brake-finals.json",
        "brake-fit.json",
        "brake-players.json",
        "brake-refined.json",
        "brake-results.json",
        "brake-rims.json",
        "brake-selection.json",
        "brake-tasks.json",
        "brake-test.json",
        "brake-tokens.json",
        "brake-training.json",
        "cold-ring-screen.json",
        "cut-finals.json",
        "cut-loads.json",
        "drive-modes.json",
        "fine-cuts-choices.json",
        "fine-cuts.json",
        "rim-survey-plan.json",
        "rim-survey.json",
        "rules-brake-players.json",
        "rules-cut-loads.json",
        "rules-drive-modes.json",
        "rules-fine-cuts.json",
        "rules-five-brake-design.json",
        "rules-five-loads.json",
        "rules-rim-survey.json",
        "survey-contact.json",
        "tooth-motion.json",
        "tooth-recipe.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "brake-finals.json.gz",
            "brake-refined.json.gz",
            "brake-rims.json.gz",
            "brake-test.json.gz",
            "cut-loads.json.gz",
            "fine-cuts.json.gz",
            "rim-survey.json.gz",
            "survey-contact.json.gz",
            "tooth-motion.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.brake_choices
        atompile.brake_design
        atompile.brake_finals
        atompile.brake_players
        atompile.brake_replay
        atompile.brake_results
        atompile.brake_scores
        atompile.brake_tasks
        atompile.brake_transfer
        atompile.cut_loads
        atompile.cut_prompt
        atompile.drive_modes
        atompile.eight_finals
        atompile.fine_brake_replay
        atompile.fine_brakes
        atompile.fine_cuts
        atompile.five_brakes
        atompile.five_loads
        atompile.load_tables
        atompile.rim_survey
        atompile.survey_contact
        atompile.tooth_recipe
        nanollm.rival.package
        nanollm.workshop.body_archive
        nanollm.workshop.brake_archive
        nanollm.workshop.indexed_archive
        nanollm.workshop.inspection_archive
        nanollm.workshop.limit_rows
    """)
    proof = read(reports / "fine-brakes-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/fine_brake_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/fine-brakes.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong fine-brakes sources or run identity")

    from atompile import fine_brake_replay as study

    d = {k: read(paths[v + ".json"]) for k, v in study.m.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.m.PLANS.items()}
    study.require(d, pins)
    for k in (
        "history",
        "original",
        "test",
        "repeat",
        "fine",
        "direct",
        "random",
        "survey",
        "finals",
    ):
        if raw[study.m.PLANS[k] + ".json.gz"] != d[k]["archive"]:
            raise ValueError("Changed Fine Brakes measurements")
    totals = study.summary(d)
    if (
        proof != dict(**base, dataset=receipt["sha256"], counts=study.m.sizes(), **totals)
        or totals["designs"] != sum(study.m.COUNTS.values())
        or totals["launches"] != totals["designs"] * 1920
        or totals["direct"] != 5 * 1280
        or totals["overlap"] != 2
        or totals["outside"] != 4
        or totals["transitions"]["uniform"]["direct"] != 81
    ):
        raise ValueError("Different Fine Brakes results")


def gap_repairs(folder, reports, record, receipt):
    files = [
        "cut-recipe.json",
        "four-cuts-list.json",
        "refill-ballot-controls.json",
        "refill-ballot-prompts.json",
        "refill-ballot.json",
        "restored-paths-list.json",
        "rules-evolving-paths.json",
        "rules-split-drive.json",
        "rules-two-atoms.json",
        "second-split-search.json",
        "second-split.json",
        "split-paths.json",
        "trim-service-plan.json",
        "two-atoms-menus.json",
        "two-atoms-search.json",
        "two-atoms.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in ["second-split-search.json.gz", "two-atoms-search.json.gz", "two-atoms.json.gz"]
    }
    scripts = rebuild_digests("""
        atompile.all_cuts
        atompile.angle_tolerance
        atompile.balanced_cuts
        atompile.brake
        atompile.carbon_lineages
        atompile.common_drive
        atompile.cut_deletions
        atompile.cut_load_test
        atompile.cut_recipe
        atompile.cut_replay
        atompile.drive_balance
        atompile.edge_trimming
        atompile.eight_signs
        atompile.evolved_loads
        atompile.evolved_players
        atompile.evolving_paths
        atompile.first_miss
        atompile.five_loads
        atompile.four_cuts
        atompile.gap_repairs
        atompile.gap_replay
        atompile.gear_states
        atompile.indexed_motion
        atompile.light_drive
        atompile.light_machines
        atompile.light_replay
        atompile.limit_states
        atompile.lineage_replay
        atompile.load_tables
        atompile.loaded_gears
        atompile.miss_inputs
        atompile.miss_results
        atompile.miss_transfer
        atompile.motion_search
        atompile.motion_trials
        atompile.prepared_feedback
        atompile.refill_ballot
        atompile.refill_drive
        atompile.refill_loads
        atompile.restored_paths
        atompile.second_ballot
        atompile.second_drive
        atompile.second_gears
        atompile.second_loads
        atompile.second_replay
        atompile.second_split
        atompile.service_loads
        atompile.shaft_spacing
        atompile.shaft_trials
        atompile.sign_choices
        atompile.sign_models
        atompile.sign_results
        atompile.sign_review
        atompile.split_drive
        atompile.split_gears
        atompile.split_replay
        atompile.start_angle
        atompile.startup_readings
        atompile.support_repairs
        atompile.tooth_launches
        atompile.tooth_motion
        atompile.tooth_patterns
        atompile.tooth_recipe
        atompile.two_atoms
        atompile.two_bridges
        atompile.whole_pattern
        nanollm.gears.beam
        nanollm.gears.dynamics
        nanollm.gears.parts
        nanollm.workshop.body_archive
        nanollm.workshop.body_cuts
        nanollm.workshop.common_drive
        nanollm.workshop.cut_archive
        nanollm.workshop.elastic_archive
        nanollm.workshop.five_loads
        nanollm.workshop.four_cuts
        nanollm.workshop.indexed_archive
        nanollm.workshop.indexed_candidates
        nanollm.workshop.indexed_fields
        nanollm.workshop.indexed_motion
        nanollm.workshop.indexed_refinement
        nanollm.workshop.light_archive
        nanollm.workshop.light_drive
        nanollm.workshop.limit_rows
        nanollm.workshop.lineage_archive
        nanollm.workshop.mixed_teeth
        nanollm.workshop.motion_search
        nanollm.workshop.motion_trials
        nanollm.workshop.pattern_teacher
        nanollm.workshop.prepared_feedback
        nanollm.workshop.reading_archive
        nanollm.workshop.second_archive
        nanollm.workshop.shaft_archive
        nanollm.workshop.signal_rows
        nanollm.workshop.small_rim_drive
        nanollm.workshop.support_archive
        nanollm.workshop.tooth_motion
        nanollm.workshop.tooth_patterns
    """)
    proof = read(reports / "gap-repairs-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/gap_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/gap-repairs.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong gap-repairs sources or run identity")

    from atompile import gap_replay as study

    running = "refill-drive.json" in paths
    layout = {**study.m.PLANS, **(study.m.DRIVE if running else {})}
    d = {k: read(paths[v + ".json"]) for k, v in layout.items()}
    pins = {k: sources[v + ".json"] for k, v in layout.items()}
    study.require(d, pins)
    study.election(d)
    study.ballots(d["questions"], pins["questions"], d["votes"], d["controls"])
    counts = study.dimensions(d)
    for k in ("previous", "search", "forces", *(("earlier", "drive") if running else ())):
        if raw[layout[k] + ".json.gz"] != d[k].get("archive", d[k].get("raw")):
            raise ValueError("Different Gap Repairs history")
    panel = d["search"]
    decision = d["forces"]["decision"]
    if (
        proof
        != dict(
            **base,
            dataset=receipt["sha256"],
            counts=counts,
            launches=128 * running,
            paired=64 * running,
            intervals=384 * running,
            visits=panel["trials"],
            solved=panel["solved"],
            finalists=d["votes"]["cases"],
            signed=counts["loads"]["middle"],
            all_eight=decision["all_eight"],
            nominee=decision["selected"],
            joint=d["drive"]["success"] if running else None,
            restoration=decision["primary"],
            tested=decision["distinct"],
        )
        or running != bool(decision["all_eight"])
        or (running and decision["selected"] != d["drive"]["panel"]["selected"])
        or decision["totals"]["restore"]["tested"] != 31
    ):
        raise ValueError("Different repair outcomes or incomplete gap tests")


def cut_permutations(folder, reports, record, receipt):
    files = [
        "brake-controls.json",
        "brake-drawings.json",
        "brake-fit.json",
        "brake-tasks.json",
        "brake-tokens.json",
        "brake-training.json",
        "reward-questions.json",
        "rules-brake-players.json",
        "rules-cut-loads.json",
        "rules-five-brake-design.json",
        "rules-five-loads.json",
        "rules-reward-steps.json",
        "rules-shuffled-cuts.json",
        "rules-three-neighbors.json",
        "shuffled-choices.json",
        "shuffled-cuts.json",
        "shuffled-fit.json",
        "shuffled-gears.json",
        "shuffled-inputs.json",
        "shuffled-scores.json",
        "three-neighbors-plan.json",
        "tooth-recipe.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in ["brake-training.json.gz", "shuffled-choices.json.gz", "shuffled-gears.json.gz"]
    }
    scripts = rebuild_digests("""
        atompile.brake_choices
        atompile.brake_design
        atompile.brake_finals
        atompile.brake_players
        atompile.brake_replay
        atompile.brake_results
        atompile.brake_scores
        atompile.brake_tasks
        atompile.brake_transfer
        atompile.cut_loads
        atompile.cut_permutations
        atompile.cut_prompt
        atompile.eight_fields
        atompile.five_brakes
        atompile.five_loads
        atompile.load_tables
        atompile.marker_scores
        atompile.paired_queries
        atompile.permutation_replay
        atompile.reward_steps
        atompile.shuffled_choices
        atompile.shuffled_cuts
        atompile.shuffled_scores
        atompile.tooth_recipe
        nanollm.rival.package
        nanollm.workshop.body_archive
        nanollm.workshop.brake_archive
        nanollm.workshop.indexed_archive
        nanollm.workshop.inspection_archive
        nanollm.workshop.limit_rows
    """)
    proof = read(reports / "cut-permutations-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/permutation_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt,
            **base,
            counts=proof["counts"],
            card=digest(Path("cards/cut-permutations.md")),
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong cut-permutations sources or run identity")

    from atompile import permutation_replay as study

    d = {k: read(paths[v + ".json"]) for k, v in study.m.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.m.PLANS.items()}
    study.require(d, pins)
    for k in ("training", "fields", "answers"):
        if raw[study.m.PLANS[k] + ".json.gz"] != d[k]["raw" if k == "answers" else "archive"]:
            raise ValueError("Changed permutation inputs")
    score = d["results"]["primary"]
    total = dict(
        questions=2400,
        tests=480,
        training=1920,
        prompts=5280,
        games=614400,
        readouts=1704960,
        ballots=20160,
        launches=4915200,
        gap=score["mean"],
        benefit=score["benefit"],
        draws=score["sha256"],
    )
    if proof != dict(**base, dataset=receipt["sha256"], counts=study.m.sizes(), **total):
        raise ValueError("Different Cut Permutations replay")


def triple_starts(folder, reports, record, receipt):
    files = [
        "brake-fit.json",
        "opposite-teeth.json",
        "rules-five-loads.json",
        "rules-three-neighbors.json",
        "rules-tooth-grades.json",
        "three-neighbors-plan.json",
        "three-neighbors.json",
        "tooth-forecasts.json",
        "tooth-grades.json",
        "tooth-prompts.json",
        "tooth-recipe.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in ["opposite-teeth.json.gz", "three-neighbors.json.gz", "tooth-forecasts.json.gz"]
    }
    scripts = rebuild_digests("""
        atompile.brake_design
        atompile.brake_replay
        atompile.brake_steps
        atompile.brake_tolerance
        atompile.cold_loads
        atompile.contact_checks
        atompile.cut_loads
        atompile.five_brakes
        atompile.five_loads
        atompile.load_tables
        atompile.opposite_teeth
        atompile.paired_queries
        atompile.shared_gains
        atompile.three_neighbors
        atompile.tooth_forecasts
        atompile.tooth_grades
        atompile.tooth_recipe
        atompile.triple_starts
        nanollm.rival.package
        nanollm.workshop.body_archive
        nanollm.workshop.brake_archive
        nanollm.workshop.contact_archive
        nanollm.workshop.cut_loads
        nanollm.workshop.indexed_archive
        nanollm.workshop.inspection_archive
        nanollm.workshop.limit_rows
        nanollm.workshop.opposite_teeth
        nanollm.workshop.tolerance_archive
    """)
    proof = read(reports / "triple-starts-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/triple_start_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/triple-starts.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong triple-starts sources or run identity")

    from atompile import triple_starts as study

    docs = {k: read(paths[v + ".json"]) for k, v in study.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.PLANS.items()}
    study.require(docs, pins)
    if (
        raw["three-neighbors.json.gz"] != docs["trials"]["archive"]
        or raw["opposite-teeth.json.gz"] != docs["earlier"]["archive"]
        or raw["tooth-forecasts.json.gz"] != docs["choices"]["raw"]
    ):
        raise ValueError("Changed forecast or launch archive")
    if proof != dict(**base, dataset=receipt["sha256"], counts=study.COUNT, **study.overview(docs)):
        raise ValueError("Different triple forecast results")


def tooth_subsets(folder, reports, record, receipt):
    files = [
        "brake-refined.json",
        "eight-results.json",
        "flexible-finals-plan.json",
        "restore-symmetry-plan.json",
        "restore-symmetry.json",
        "rules-cut-loads.json",
        "rules-five-brake-design.json",
        "rules-five-loads.json",
        "rules-restore-symmetry.json",
        "tooth-recipe.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k: digest(reports / k) for k in ["restore-symmetry.json.gz"]}
    scripts = rebuild_digests("""
        atompile.brake_choices
        atompile.brake_design
        atompile.brake_finals
        atompile.brake_players
        atompile.brake_replay
        atompile.brake_results
        atompile.brake_scores
        atompile.brake_tasks
        atompile.brake_transfer
        atompile.cut_loads
        atompile.cut_prompt
        atompile.eight_fields
        atompile.eight_results
        atompile.fine_brakes
        atompile.five_brakes
        atompile.five_loads
        atompile.flexible_finals
        atompile.load_tables
        atompile.restore_symmetry
        atompile.rim_survey
        atompile.tooth_recipe
        atompile.tooth_subsets
        nanollm.rival.package
        nanollm.workshop.body_archive
        nanollm.workshop.brake_archive
        nanollm.workshop.indexed_archive
        nanollm.workshop.inspection_archive
        nanollm.workshop.limit_rows
    """)
    proof = read(reports / "tooth-subsets-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/tooth_subset_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/tooth-subsets.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong tooth-subsets sources or run identity")

    from atompile import tooth_subsets as study

    docs = {k: read(paths[v + ".json"]) for k, v in study.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.PLANS.items()}
    plan = study.require(docs, pins)
    result = docs["result"]
    totals = study.summary(docs)
    if (
        raw != {"restore-symmetry.json.gz": result["archive"]}
        or proof != dict(**base, dataset=receipt["sha256"], counts=study.sizes(), **totals)
        or totals["orientations"] != len(plan["words"])
        or totals["orientations"] != 69
        or totals["launches"] != 88320
        or totals["measured_per_order"] != 53760
        or totals["orders"] != 726
        or totals["paths"]["orders"] != 720
        or not 0 <= totals["matched"] <= totals["count_test"] < 64
        or totals["decision"] != bool(totals["matched"])
        or result["results"]["scores"][study.s.REF]["robust"] != 78
        or result["results"]["scores"][plan["groups"]["league"]["final"]]["robust"] != 80
    ):
        raise ValueError("Changed Tooth Subsets results or schedules")


def rim_replays(folder, reports, record, receipt):
    files = [
        "brake-drawings.json",
        "brake-fit.json",
        "brake-tasks.json",
        "cut-loads.json",
        "eight-coarse.json",
        "eight-drawings.json",
        "eight-fields.json",
        "eight-finals.json",
        "eight-moves.json",
        "eight-results.json",
        "rules-brake-players.json",
        "rules-cut-loads.json",
        "rules-eight-moves.json",
        "rules-five-brake-design.json",
        "rules-five-loads.json",
        "tooth-motion.json",
        "tooth-recipe.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {
        k: digest(reports / k)
        for k in [
            "cut-loads.json.gz",
            "eight-coarse.json.gz",
            "eight-fields.json.gz",
            "eight-finals.json.gz",
            "eight-moves.json.gz",
            "tooth-motion.json.gz",
        ]
    }
    scripts = rebuild_digests("""
        atompile.brake_choices
        atompile.brake_design
        atompile.brake_finals
        atompile.brake_players
        atompile.brake_replay
        atompile.brake_results
        atompile.brake_scores
        atompile.brake_tasks
        atompile.brake_transfer
        atompile.cut_loads
        atompile.cut_prompt
        atompile.eight_choices
        atompile.eight_fields
        atompile.eight_finals
        atompile.eight_moves
        atompile.eight_results
        atompile.five_brakes
        atompile.five_loads
        atompile.load_tables
        atompile.rim_replays
        atompile.tooth_recipe
        nanollm.rival.package
        nanollm.workshop.body_archive
        nanollm.workshop.brake_archive
        nanollm.workshop.indexed_archive
        nanollm.workshop.inspection_archive
        nanollm.workshop.limit_rows
    """)
    proof = read(reports / "rim-replays-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/rim_replay_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/rim-replays.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong rim-replays sources or run identity")

    from atompile import rim_replays as study

    documents = {k: read(paths[v + ".json"]) for k, v in study.PLANS.items()}
    ids = {k: sources[v + ".json"] for k, v in study.PLANS.items()}
    study.require(documents, ids)
    for k in study.RAW:
        label = "raw" if k == "answers" else "archive"
        if raw[study.PLANS[k] + ".json.gz"] != documents[k][label]:
            raise ValueError("Different replay source")
    trial = documents["results"]
    if (
        trial["success"]
        != study.grade.decision(trial["contrasts"]["local"], trial["contrasts"]["initial"])
        or any(
            trial["calls"][m]["launches"] != documents[m]["summary"]["launches"]
            for m in study.STAGES
        )
        or documents["contact"]["recorded"] != 1280 * len(trial["direct"])
        or documents["contact"]["repeated"] != documents["contact"]["recorded"]
        or documents["contact"]["reused"] != 1280
    ):
        raise ValueError("Different engineering or gameplay budget")
    if proof != dict(
        **base, dataset=receipt["sha256"], counts=study.sizes(documents), **study.summary(documents)
    ):
        raise ValueError("Different scores or counts")


def held_shapes(folder, reports, record, receipt):
    files = [
        "brake-refined.json",
        "eight-results.json",
        "flexible-finals-plan.json",
        "flexible-finals.json",
        "loaded-mesh-dataset.json",
        "mesh-audit.json",
        "mesh-contact.json",
        "mesh-plan.json",
        "rules-flexible-finals.json",
        "rules-loaded-mesh.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k: digest(reports / k) for k in ["flexible-finals.json.gz", "mesh-contact.json.gz"]}
    scripts = rebuild_digests("""
        atompile.brake_transfer
        atompile.eight_results
        atompile.flexible_finals
        atompile.gear_states
        atompile.held_shapes
        atompile.loaded_gears
        atompile.mesh_results
        atompile.mesh_state
        nanollm.gears.turn_live
        nanollm.rival.package
        nanollm.workshop.body_archive
        nanollm.workshop.flexible_finals
        nanollm.workshop.flexible_forces
        nanollm.workshop.loaded_mesh
        nanollm.workshop.loaded_pair
        nanollm.workshop.mesh_archive
        nanollm.workshop.mesh_trials
        nanollm.workshop.mixed_teeth
        nanollm.workshop.rim_archive
        nanollm.workshop.tooth_loading
        nanollm.workshop.tooth_patterns
        nanollm.workshop.tooth_scan
    """)
    proof = read(reports / "held-shapes-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/held_shapes_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/held-shapes.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong held-shapes sources or run identity")

    from atompile import held_shapes as study

    q = study.q
    plan = read(paths[q.PLAN.name])
    report = read(paths[q.REPORT.name])
    loaded = read(paths["loaded-mesh-dataset.json"])
    nominal = read(paths["mesh-contact.json"])
    prior = read(paths["mesh-audit.json"])
    calibrated = read(paths["rules-loaded-mesh.json"])
    two = read(paths["brake-refined.json"])
    eight = read(paths["eight-results.json"])
    if (
        plan["roles"] != q.nominations(two["nominations"], eight["nominations"])
        or plan["two"] != sources["brake-refined.json"]
        or plan["eight"] != sources["eight-results.json"]
        or report["inputs"]["plan"] != sources[q.PLAN.name]
        or report["inputs"]["protocol"] != q.PIN
        or plan["protocol"] != q.PIN
        or sources["rules-flexible-finals.json"] != q.PIN
        or raw["mesh-contact.json.gz"] != nominal["archive"]
        or raw[q.RAW.name] != report["archive"]
        or prior["state_hash"] != nominal["states_sha256"]
        or loaded["sha256"] != study.PRIOR
    ):
        raise ValueError("Incorrect nominations or force controls")
    cfg = q.settings()
    _, ref = q.historical(cfg)
    new = q.d.read(reports / q.RAW.name, report["archive"], q.LIMIT, packed=True)
    result = q.summarize(plan, new, ref, calibrated)
    checked = report["measured"]["states"]
    if (
        q.d.stamp(new) != report["payload"]
        or any(report[k] != v for k, v in result.items())
        or checked != report["audited"]
        or checked != report["rechecked"]
        or report["replayed"] != len(new)
        or checked * q.SITES != report["measured"]["atom_records"]
    ):
        raise ValueError("Mismatched signed measurement or endpoint total")
    required = study.counts(len(plan["drawings"]), checked)
    if proof != dict(
        **base,
        dataset=receipt["sha256"],
        counts=required,
        **result,
        checked=checked,
        new_atom_records=checked * q.SITES,
        linked_reference=study.PRIOR,
    ):
        raise ValueError("Different signed poses or torque grades")


def shaft_windows(folder, reports, record, receipt):
    files = [
        "finer-mount.json",
        "light-drive-evolved.json",
        "mount-window.json",
        "rules-finer-mount.json",
        "rules-mount-window.json",
        "rules-split-mount.json",
        "split-drive.json",
        "split-mount.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k: digest(reports / k) for k in ["finer-mount.json.gz", "mount-window.json.gz"]}
    scripts = rebuild_digests("""
        atompile.angle_tolerance
        atompile.brake
        atompile.brake_design
        atompile.common_drive
        atompile.drive_balance
        atompile.finer_mount
        atompile.light_drive
        atompile.load_tables
        atompile.loaded_gears
        atompile.mount_window
        atompile.prepared_feedback
        atompile.shaft_spacing
        atompile.shaft_trials
        atompile.shaft_windows
        atompile.split_drive
        atompile.split_mount
        atompile.split_tolerance
        atompile.start_angle
        atompile.startup_readings
        atompile.tooth_launches
        nanollm.gears.beam
        nanollm.gears.dynamics
        nanollm.gears.parts
        nanollm.workshop.common_drive
        nanollm.workshop.elastic_archive
        nanollm.workshop.finer_mount
        nanollm.workshop.indexed_archive
        nanollm.workshop.light_archive
        nanollm.workshop.limit_rows
        nanollm.workshop.mount_archive
        nanollm.workshop.mount_window
        nanollm.workshop.prepared_feedback
        nanollm.workshop.reading_archive
        nanollm.workshop.shaft_archive
    """)
    proof = read(reports / "shaft-windows-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/window_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/shaft-windows.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong shaft-windows sources or run identity")

    from atompile import shaft_windows as study

    docs = {k: read(paths[v + ".json"]) for k, v in study.PLANS.items()}
    pins = {k: sources[v + ".json"] for k, v in study.PLANS.items()}
    study.require(docs, pins)
    totals = study.summary(docs)
    if (
        raw != {study.PLANS[k] + ".json.gz": docs[k]["archive"] for k in study.RAW}
        or proof != dict(**base, dataset=receipt["sha256"], counts=study.COUNT, **totals)
        or totals["launches"] != 1344
        or totals["moved"] != 768
        or totals["reference"] != 576
        or any(sum(p.values()) != 224 for p in totals["patterns"].values())
        or any(not 0 <= n <= 32 for table in totals["complete"].values() for n in table.values())
    ):
        raise ValueError("Different shaft spacing measurements or windows")


def released_shapes(folder, reports, record, receipt):
    files = [
        "close-carbons.json",
        "flexible-finals-plan.json",
        "flexible-finals.json",
        "held-shapes-dataset.json",
        "released-rims.json",
        "rules-close-carbons.json",
        "rules-released-rims.json",
    ]
    paths = {
        name: (Path("configs") / name[6:] if name.startswith("rules-") else reports / name)
        for name in files
    }
    paths.update(
        {
            "catalog.json": Path("sources/catalog.json"),
            "objects.csv": Path("sources/objects.csv"),
            "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        }
    )
    sources = {k: digest(p) for k, p in paths.items()}
    raw = {k: digest(reports / k) for k in ["close-carbons.json.gz", "released-rims.json.gz"]}
    scripts = rebuild_digests("""
        atompile.close_carbons
        atompile.gear_states
        atompile.held_shapes
        atompile.loaded_gears
        atompile.mesh_state
        atompile.released_rims
        atompile.released_shapes
        nanollm.gears.stationary
        nanollm.gears.turn_live
        nanollm.rival.package
        nanollm.workshop.body_archive
        nanollm.workshop.close_carbons
        nanollm.workshop.held_shapes_archive
        nanollm.workshop.loaded_mesh
        nanollm.workshop.loaded_pair
        nanollm.workshop.mesh_archive
        nanollm.workshop.released_rims
        nanollm.workshop.rim_archive
        nanollm.workshop.sector_forces
    """)
    proof = read(reports / "released-shapes-audit.json")
    base = dict(
        package=digest(Path("src/nanollm/workshop/released_archive.py")),
        scripts=scripts,
        sources=sources,
        raw=raw,
    )
    if (
        record
        != dict(
            **receipt, **base, counts=proof["counts"], card=digest(Path("cards/released-shapes.md"))
        )
        or read(folder / "manifest.json")["counts"] != proof["counts"]
        or proof["dataset"] != receipt["sha256"]
        or any(proof[key] != v for key, v in base.items())
        or any(digest(folder / "provenance" / k) != v for k, v in sources.items())
    ):
        raise ValueError("Wrong released-shapes sources or run identity")

    from atompile import released_shapes as study

    c, r = study.c, study.r
    close = read(paths[c.REPORT.name])
    release = read(paths[r.REPORT.name])
    linked = read(paths["held-shapes-dataset.json"])
    initial = read(paths["flexible-finals.json"])
    posted = read(paths["rules-released-rims.json"])
    if (
        linked["sha256"] != study.PRIOR
        or close["held_shapes"] != study.PRIOR
        or close["loaded_mesh"] != study.h.PRIOR
        or close["protocol"] != c.PIN
        or release["protocol"] != r.PIN
        or sources["rules-close-carbons.json"] != c.PIN
        or sources["rules-released-rims.json"] != r.PIN
        or raw[c.RAW.name] != close["archive_sha256"]
        or raw[r.RAW.name] != release["archive_sha256"]
        or posted["sources"][str(c.REPORT)] != sources[c.REPORT.name]
        or initial["inputs"]["plan"] != sources[study.h.q.PLAN.name]
        or initial["requests"] != close["poses"]
    ):
        raise ValueError("Changed isolated or loaded measurements")
    first = study.d.stamp({k: v["isolated"]["state_sha256"] for k, v in close["rotors"].items()})
    recovered = study.signatures(first, close, release)
    if (
        proof
        != dict(
            **base,
            dataset=receipt["sha256"],
            counts=study.counts(recovered["released"]),
            **recovered,
        )
        or len(release["results"]) != 18
        or recovered["usable"] != 194
    ):
        raise ValueError("Inconsistent release archive")


def index(root, reports):
    v1 = reports / "snapshots.json"
    base = read(v1)["snapshots"]
    machines = base["machines"]["sha256"]
    robust = read(reports / "robust.json")
    records = {
        "robust": dict(robust, sha256=robust["supplement"]),
        "robust-cycles": read(reports / "robust-cycles.json")["package"],
        "contact-training": read(reports / "contact-training.json"),
        "moving-contacts": read(reports / "moving-package.json"),
        "matched": read(reports / "matched.json"),
        "cycle-inputs": read(reports / "cycle-inputs.json"),
        "cycle-play": read(reports / "cycle-play.json"),
        "screens": read(reports / "screens.json"),
        "governor": read(reports / "governor.json"),
        "preserve-repairs": read(reports / "preserve-repairs-dataset.json"),
        "event-prompts": read(reports / "event-prompts-dataset.json"),
        "support-repairs": read(reports / "support-repairs-dataset.json"),
        "bridge-search": read(reports / "bridge-search-dataset.json"),
        "carbon-lineages": read(reports / "carbon-lineages-dataset.json"),
        "balanced-cuts": read(reports / "balanced-cuts-dataset.json"),
        "gear-inspections": read(reports / "gear-inspections-dataset.json"),
        "shaft-trials": read(reports / "shaft-trials-dataset.json"),
        "light-machines": read(reports / "light-machines-dataset.json"),
        "torque-levels": read(reports / "torque-levels-dataset.json"),
        "split-gears": read(reports / "split-gears-dataset.json"),
        "brake-tolerance": read(reports / "brake-tolerance-dataset.json"),
        "event-results": read(reports / "event-results-dataset.json"),
        "split-tolerance": read(reports / "split-tolerance-dataset.json"),
        "contact-checks": read(reports / "contact-checks-dataset.json"),
        "five-brakes": read(reports / "five-brakes-dataset.json"),
        "second-gears": read(reports / "second-gears-dataset.json"),
        "fine-brakes": read(reports / "fine-brakes-dataset.json"),
        "gap-repairs": read(reports / "gap-repairs-dataset.json"),
        "cut-permutations": read(reports / "cut-permutations-dataset.json"),
        "triple-starts": read(reports / "triple-starts-dataset.json"),
        "tooth-subsets": read(reports / "tooth-subsets-dataset.json"),
        "rim-replays": read(reports / "rim-replays-dataset.json"),
        "held-shapes": read(reports / "held-shapes-dataset.json"),
        "shaft-windows": read(reports / "shaft-windows-dataset.json"),
        "released-shapes": read(reports / "released-shapes-dataset.json"),
        "startup-readings": read(reports / "startup-readings-dataset.json"),
        "prepared-contacts": read(reports / "prepared-contacts-dataset.json"),
        "repair-paths": read(reports / "repair-paths-dataset.json"),
        "peak-contacts": read(reports / "peak-contacts-dataset.json"),
        "neighbor-repairs": read(reports / "neighbor-repairs-dataset.json"),
        "start-repairs": read(reports / "start-repairs-dataset.json"),
        "trim-repairs": read(reports / "trim-repairs-dataset.json"),
        "atombench": read(reports / "atombench-dataset.json"),
        "open-exchange": read(reports / "open-exchange-dataset.json"),
        "gear-service": read(reports / "gear-service-dataset.json"),
        "repair-cycles": read(reports / "repair-cycles-dataset.json"),
        "repeated-loads": read(reports / "repeated-loads-dataset.json"),
        "gear-recovery": read(reports / "gear-recovery-dataset.json"),
        "exchange-loads": read(reports / "exchange-loads-dataset.json"),
        "load-feedback": read(reports / "load-feedback-dataset.json"),
        "tooth-launches": read(reports / "tooth-launches-dataset.json"),
        "trimmed-gears": read(reports / "trimmed-gears-dataset.json"),
        "balanced-gears": read(reports / "balanced-gears-dataset.json"),
        "rim-signals": read(reports / "rim-signals-dataset.json"),
        "tooth-directions": read(reports / "tooth-directions-dataset.json"),
        "machine-practice": read(reports / "machine-practice-dataset.json"),
        "gear-rims": read(reports / "gear-rims-dataset.json"),
        "loaded-mesh": read(reports / "loaded-mesh-dataset.json"),
        "rim-limits": read(reports / "rim-limits-dataset.json"),
        "rim-angles": read(reports / "rim-angles-dataset.json"),
        "rim-histories": read(reports / "rim-histories-dataset.json"),
        "pair-trial": read(reports / "pair-trial-dataset.json"),
        "fixed-rim": read(reports / "fixed-rim-dataset.json"),
        "one-tooth": read(reports / "one-tooth-dataset.json"),
        "tooth-combinations": read(reports / "tooth-combinations-dataset.json"),
        "rim-responses": read(reports / "rim-responses-dataset.json"),
        "whole-pattern": read(reports / "whole-pattern-dataset.json"),
        "edit-ranking": read(reports / "edit-ranking-dataset.json"),
        "elastic-gears": read(reports / "elastic-gears-dataset.json"),
        "sectors": read(reports / "sectors-dataset.json"),
        "gear-bodies": read(reports / "gear-bodies-dataset.json"),
        "rebuild": read(reports / "rebuild-dataset.json"),
        "mounting-repeats": read(reports / "mounting-repeats-dataset.json"),
        "shims": read(reports / "shims-dataset.json"),
        "two-drives": read(reports / "two-drives-dataset.json"),
        "motor-league": read(reports / "motor-league-dataset.json"),
        "bevel-open-loop": read(reports / "bevel-open-loop-dataset.json"),
        "designer-control": read(reports / "designer-control-dataset.json"),
        "repair-episodes": read(reports / "repair-episodes-dataset.json")["dataset"],
        "fixed-torque": read(reports / "fixed-torque-dataset.json"),
        "gear-balance": read(reports / "gear-balance-dataset.json"),
        "mounting-changes": read(reports / "mounting-changes-dataset.json"),
        "bevel-pitch": read(reports / "bevel-pitch-dataset.json"),
        "fixed-gears": read(reports / "fixed-gears-dataset.json"),
        "static-load": read(reports / "static-load-dataset.json"),
        "bevel-restart": read(reports / "bevel-restart-dataset.json"),
        "edit-credit": read(reports / "edit-credit-dataset.json")["dataset"],
        "rivals": read(reports / "rivals-dataset.json")["dataset"],
        "repairs": read(reports / "repairs-dataset.json")["dataset"],
        "bevel-forces": read(reports / "bevel-forces-dataset.json"),
        "bevel-launch": read(reports / "bevel-launch-dataset.json"),
        "joint-design": read(reports / "joint-dataset.json"),
        "cold-starts": read(reports / "cold-starts-dataset.json"),
        "bevel-control": read(reports / "bevel-control-dataset.json"),
        "bevel-flex": read(reports / "bevel-flex-dataset.json"),
        "edited-fields": read(reports / "edited-fields.json"),
        "bevel": read(reports / "bevel-dataset.json"),
        "full-turns": read(reports / "full-turns.json"),
    }
    out = {}
    for k, record in records.items():
        out[k] = integrity.verify(root / k, sha256=record["sha256"])
        if out[k]["bytes"] != record["bytes"]:
            raise ValueError("Wrong experiment size")
    full_dataset(root / "full-turns", reports, machines, records["full-turns"], out["full-turns"])
    bevel_dataset(root / "bevel", reports, records["bevel"], out["bevel"])
    edited_dataset(root / "edited-fields", reports, records["edited-fields"], out["edited-fields"])
    flex_dataset(root / "bevel-flex", reports, records["bevel-flex"], out["bevel-flex"])
    control_dataset(root / "bevel-control", reports, records["bevel-control"], out["bevel-control"])
    cold_dataset(root / "cold-starts", reports, records["cold-starts"], out["cold-starts"])
    joint_dataset(root / "joint-design", reports, records["joint-design"], out["joint-design"])
    launch_dataset(root / "bevel-launch", reports, records["bevel-launch"], out["bevel-launch"])
    force_dataset(root / "bevel-forces", reports, records["bevel-forces"], out["bevel-forces"])
    restart_dataset(root / "bevel-restart", reports, records["bevel-restart"], out["bevel-restart"])
    static_dataset(root / "static-load", reports, records["static-load"], out["static-load"])
    fixed_dataset(root / "fixed-gears", reports, records["fixed-gears"], out["fixed-gears"])
    pitch_dataset(root / "bevel-pitch", reports, records["bevel-pitch"], out["bevel-pitch"])
    mounting_dataset(
        root / "mounting-changes", reports, records["mounting-changes"], out["mounting-changes"]
    )
    balance_dataset(root / "gear-balance", reports, records["gear-balance"], out["gear-balance"])
    fixed_torque_dataset(
        root / "fixed-torque", reports, records["fixed-torque"], out["fixed-torque"]
    )
    designer_dataset(
        root / "designer-control", reports, records["designer-control"], out["designer-control"]
    )
    open_dataset(
        root / "bevel-open-loop", reports, records["bevel-open-loop"], out["bevel-open-loop"]
    )
    motor_dataset(root / "motor-league", reports, records["motor-league"], out["motor-league"])
    two_drives(root / "two-drives", reports, records["two-drives"], out["two-drives"])
    shims_games(root / "shims", reports, records["shims"], out["shims"])
    mounting_repeats(
        root / "mounting-repeats", reports, records["mounting-repeats"], out["mounting-repeats"]
    )
    rebuild_games(root / "rebuild", reports, records["rebuild"], out["rebuild"])
    gear_bodies(root / "gear-bodies", reports, records["gear-bodies"], out["gear-bodies"])
    sector_games(root / "sectors", reports, records["sectors"], out["sectors"])
    elastic_gears(root / "elastic-gears", reports, records["elastic-gears"], out["elastic-gears"])
    ranking_games(root / "edit-ranking", reports, records["edit-ranking"], out["edit-ranking"])
    whole_pattern_games(
        root / "whole-pattern", reports, records["whole-pattern"], out["whole-pattern"]
    )
    rim_responses(root / "rim-responses", reports, records["rim-responses"], out["rim-responses"])
    tooth_combinations_games(
        root / "tooth-combinations",
        reports,
        records["tooth-combinations"],
        out["tooth-combinations"],
    )
    one_tooth_games(root / "one-tooth", reports, records["one-tooth"], out["one-tooth"])
    fixed_rim(root / "fixed-rim", reports, records["fixed-rim"], out["fixed-rim"])
    pair_trial_games(root / "pair-trial", reports, records["pair-trial"], out["pair-trial"])
    rim_histories(root / "rim-histories", reports, records["rim-histories"], out["rim-histories"])
    rim_angles(root / "rim-angles", reports, records["rim-angles"], out["rim-angles"])
    rim_limits(root / "rim-limits", reports, records["rim-limits"], out["rim-limits"])
    loaded_mesh(root / "loaded-mesh", reports, records["loaded-mesh"], out["loaded-mesh"])
    gear_rims(root / "gear-rims", reports, records["gear-rims"], out["gear-rims"])
    machine_practice(
        root / "machine-practice", reports, records["machine-practice"], out["machine-practice"]
    )
    tooth_directions(
        root / "tooth-directions", reports, records["tooth-directions"], out["tooth-directions"]
    )
    rim_signals(root / "rim-signals", reports, records["rim-signals"], out["rim-signals"])
    balanced_gears(
        root / "balanced-gears", reports, records["balanced-gears"], out["balanced-gears"]
    )
    trimmed_gears(root / "trimmed-gears", reports, records["trimmed-gears"], out["trimmed-gears"])
    tooth_launches(
        root / "tooth-launches", reports, records["tooth-launches"], out["tooth-launches"]
    )
    load_feedback_games(
        root / "load-feedback", reports, records["load-feedback"], out["load-feedback"]
    )
    exchange_loads(
        root / "exchange-loads", reports, records["exchange-loads"], out["exchange-loads"]
    )
    gear_recovery(root / "gear-recovery", reports, records["gear-recovery"], out["gear-recovery"])
    repeated_loads(
        root / "repeated-loads", reports, records["repeated-loads"], out["repeated-loads"]
    )
    repair_cycles(root / "repair-cycles", reports, records["repair-cycles"], out["repair-cycles"])
    gear_service(root / "gear-service", reports, records["gear-service"], out["gear-service"])
    open_exchange_games(
        root / "open-exchange", reports, records["open-exchange"], out["open-exchange"]
    )
    atombench(root / "atombench", reports, records["atombench"], out["atombench"])
    trim_repairs(root / "trim-repairs", reports, records["trim-repairs"], out["trim-repairs"])
    start_repairs(root / "start-repairs", reports, records["start-repairs"], out["start-repairs"])
    neighbor_repairs(
        root / "neighbor-repairs", reports, records["neighbor-repairs"], out["neighbor-repairs"]
    )
    peak_contacts(root / "peak-contacts", reports, records["peak-contacts"], out["peak-contacts"])
    repair_paths(root / "repair-paths", reports, records["repair-paths"], out["repair-paths"])
    prepared_contacts(
        root / "prepared-contacts", reports, records["prepared-contacts"], out["prepared-contacts"]
    )
    startup_readings(
        root / "startup-readings", reports, records["startup-readings"], out["startup-readings"]
    )
    preserve_repairs(
        root / "preserve-repairs", reports, records["preserve-repairs"], out["preserve-repairs"]
    )
    event_prompts(root / "event-prompts", reports, records["event-prompts"], out["event-prompts"])
    support_repairs(
        root / "support-repairs", reports, records["support-repairs"], out["support-repairs"]
    )
    bridge_search(root / "bridge-search", reports, records["bridge-search"], out["bridge-search"])
    carbon_lineages(
        root / "carbon-lineages", reports, records["carbon-lineages"], out["carbon-lineages"]
    )
    balanced_cuts(root / "balanced-cuts", reports, records["balanced-cuts"], out["balanced-cuts"])
    gear_inspections(
        root / "gear-inspections", reports, records["gear-inspections"], out["gear-inspections"]
    )
    shaft_trials(root / "shaft-trials", reports, records["shaft-trials"], out["shaft-trials"])
    light_machines(
        root / "light-machines", reports, records["light-machines"], out["light-machines"]
    )
    torque_levels(root / "torque-levels", reports, records["torque-levels"], out["torque-levels"])
    split_gears(root / "split-gears", reports, records["split-gears"], out["split-gears"])
    brake_tolerance(
        root / "brake-tolerance", reports, records["brake-tolerance"], out["brake-tolerance"]
    )
    event_results(root / "event-results", reports, records["event-results"], out["event-results"])
    split_tolerance(
        root / "split-tolerance", reports, records["split-tolerance"], out["split-tolerance"]
    )
    contact_checks(
        root / "contact-checks", reports, records["contact-checks"], out["contact-checks"]
    )
    five_brakes(root / "five-brakes", reports, records["five-brakes"], out["five-brakes"])
    second_gears(root / "second-gears", reports, records["second-gears"], out["second-gears"])
    fine_brakes(root / "fine-brakes", reports, records["fine-brakes"], out["fine-brakes"])
    gap_repairs(root / "gap-repairs", reports, records["gap-repairs"], out["gap-repairs"])
    cut_permutations(
        root / "cut-permutations", reports, records["cut-permutations"], out["cut-permutations"]
    )
    triple_starts(root / "triple-starts", reports, records["triple-starts"], out["triple-starts"])
    tooth_subsets(root / "tooth-subsets", reports, records["tooth-subsets"], out["tooth-subsets"])
    rim_replays(root / "rim-replays", reports, records["rim-replays"], out["rim-replays"])
    held_shapes(root / "held-shapes", reports, records["held-shapes"], out["held-shapes"])
    shaft_windows(root / "shaft-windows", reports, records["shaft-windows"], out["shaft-windows"])
    released_shapes(
        root / "released-shapes", reports, records["released-shapes"], out["released-shapes"]
    )
    observed = read(root / "cycle-inputs/provenance/observations.json")
    if (
        records["cycle-inputs"] != {**out["cycle-inputs"], **observed}
        or observed["parent"] != machines
        or observed["proposals"] != read(reports / "league-moves.json")["plan"]["weights"]
        or read(root / "cycle-inputs/provenance/linear.json")
        != read(reports / "portfolio-choices.json")["weights"]
    ):
        raise ValueError("Different base states, proposals or training predictor")
    episodes = root / "cycle-play/provenance"
    audit = read(reports / "cycle-play-audit.json")
    physics = read(episodes / "physics.json")
    proposals = read(episodes / "proposals.json")
    if (
        records["cycle-play"]["parent"] != machines
        or audit["sha256"] != out["cycle-play"]["sha256"]
        or audit["motion_context"] != physics["plan"]["context"]
        or audit["short"] != physics["features"]
        or audit["requests"] != proposals["order"]
        or (audit["episodes"], audit["motions"], audit["grades"], audit["matches"])
        != (4800, 27724, 96000, 120000)
        or read(reports / "league-physics.json") != physics
        or read(reports / "league-moves.json") != proposals
        or read(episodes / "summary.json") != records["cycle-play"]["summary"]
        or read(episodes / "conditions.json")["machines"] != machines
    ):
        raise ValueError("Different Cycle Play proposals, rewards or audit")
    screen = records["screens"]
    contact = read(reports / "contact-fields.json")
    estimates = read(reports / "fast-turns.json")
    provenance = root / "screens/provenance"
    if (
        screen["parent"] != base["atompile"]["sha256"]
        or screen["parent"] != contact["parent"]
        or screen["parent"] != estimates["source"]
        or screen["builder"] != digest(Path("scripts/package_screens.py"))
        or screen["tables"] != {"contacts": contact["sha256"], "estimates": estimates["sha256"]}
        or (screen["positions"], screen["poses"], sum(screen["states"].values()))
        != (7590, 8307000, 151800)
        or read(provenance / "contacts.json") != contact
        or read(provenance / "estimates.json") != estimates
        or digest(provenance / "contacts.json") != estimates["fields"]
        or digest(root / "screens/data/contacts/grid/contact-fields.parquet") != contact["sha256"]
        or digest(root / "screens/data/estimates/grid/fast-turns.parquet") != estimates["sha256"]
    ):
        raise ValueError("Different contact or motion observations")
    drive = records["governor"]
    check = read(reports / "governor-audit.json")
    path = root / "governor/provenance"
    events = read(path / "events.json")
    if (
        drive["source"] != base["atompile"]["sha256"]
        or drive["reader"] != digest(Path("src/nanollm/transmission/governor_data.py"))
        or drive["command"] != digest(Path("scripts/governor_package.py"))
        or drive["events"] != digest(path / "events.json")
        or events != read(reports / "governor-events.json")
        or events["events"] != digest(path / "events.csv")
        or events["events"] != digest(reports / "governor-events.csv")
        or events["method"] != digest(Path("scripts/governor_events.py"))
        or events["source"] != digest(path / "outcomes.json")
        or events["source"] != digest(reports / "starting-speed.json")
        or digest(path / "plan.json") != digest(Path("configs/starting-speed.json"))
        or (drive["sites"], drive["bonds"]) != (414596, 694156)
        or (drive["episodes"], drive["actions"], drive["samples"], drive["steps"])
        != (144, 691200, 691344, 103680000)
        or check
        != dict(
            **out["governor"],
            episodes=drive["episodes"],
            transitions=drive["actions"],
            readings=drive["samples"],
            steps=drive["steps"],
            script=digest(Path("scripts/check_governor.py")),
            passed={"0.005": 36, "0.01": 36},
        )
    ):
        raise ValueError("Different controlled launches, timing or independent grades")
    controls = read(root / "robust-cycles/provenance/protocol.json")
    if (
        robust["machines"] != machines
        or read(root / "robust/provenance/labels.json")["parent"] != machines
        or controls["machines"] != machines
        or controls["source"] != robust["supplement"]
        or read(root / "contact-training/provenance/contact-selection.json")["carbon"]
        != base["carbon"]["sha256"]
        or read(root / "moving-contacts/provenance/study.json")["snapshot"]
        != base["atompile"]["sha256"]
        or read(root / "matched/provenance/selection.json")["config"]["parent"]
        != base["atompile"]["sha256"]
        or read(reports / "matched-audit.json")["sha256"] != out["matched"]["sha256"]
        or read(reports / "matched-physics.json")["sha256"] != out["matched"]["sha256"]
        or read(reports / "matched-physics.json")["parent"] != base["atompile"]["sha256"]
        or read(reports / "moving-audit.json")["sha256"] != out["moving-contacts"]["sha256"]
        or read(reports / "contact-training-audit.json")["manifest"]
        != out["contact-training"]["sha256"]
    ):
        raise ValueError("Different parent or supplement")
    for name in integrity.HEADS:
        out[name] = adapter(root / name, name, reports, machines, robust["supplement"])
    if (
        read(root / "cycle-head/settings.json")["simulator"]
        != read(reports / "robust-cycles.json")["plan"]["context"]
    ):
        raise ValueError("Cycle teacher build differs from the training records")
    return dict(
        format=integrity.EXPERIMENTS,
        v1_index=digest(v1),
        snapshots=out,
        files=sum(v["files"] for v in out.values()),
        bytes=sum(v["bytes"] for v in out.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--also",
        action="append",
        default=[],
        type=Path,
        metavar="ROOT",
        help="Additional roots with other complete experiments",
    )
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(r.resolve()) for r in (a.root, *a.also)):
        p.error("Keep the index outside the data")
    root = storage.folders(a.root, a.also)
    result = index(root, a.reports)
    atomic_json(a.out, result)
    check = integrity.verify_all(root, index=a.out)
    print(check["files"], "files", check["bytes"], "bytes", digest(a.out))
