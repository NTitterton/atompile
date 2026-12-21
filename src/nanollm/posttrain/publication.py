"""Prepare a private, portable PEFT snapshot and compare every tensor to the selection."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest

from .backbone import checkpoint, metadata
from .encode import ACTIONS
from .holdout import choose
from .text import Encoding

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
HEAD = "lm_head"


def load(path):
    return json.loads(path.read_bytes())


def parent_files(parent, source):
    for key in ("config.json", "tokenizer.json", "LICENSE", "USAGE_POLICY"):
        data = (parent / key).read_bytes()
        item = source["files"][key]
        algo, expected = item["checksum"].split(":")
        if algo == "blob":
            actual = hashlib.sha1(
                f"blob {len(data)}\0".encode() + data, usedforsecurity=False
            ).hexdigest()
        elif algo == "sha256":
            actual = hashlib.sha256(data).hexdigest()
        else:
            raise ValueError("Unknown parent checksum")
        if len(data) != item["bytes"] or actual != expected:
            raise ValueError(f"Wrong {key} for base revision")


def dimensions(config, depth):
    result = {}
    width = config["hidden_size"]
    n = config["num_hidden_layers"]
    q = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    if not 1 <= depth <= n:
        raise ValueError("Unexpected attention depth")
    for layer in range(n - depth, n):
        for key, shape in (
            ("q", (q, width)),
            ("k", (kv, width)),
            ("v", (kv, width)),
            ("o", (width, q)),
        ):
            result[f"model.layers.{layer}.self_attn.{key}_proj"] = shape
    result[HEAD] = (config["vocab_size"], width)
    return result


def audit_factors(path, source, base, info):
    """Compare the sparse training representation to PEFT's full vocabulary output factor."""
    cfg = load(path / CONFIG)
    spec = info["attention"]
    shapes = dimensions(base, spec["depth"])
    expected = {re.escape(name) for name in shapes}
    targets = cfg["target_modules"]
    if (
        not isinstance(targets, str)
        or not targets.startswith("(?:")
        or not targets.endswith(")")
        or len(targets[3:-1].split("|")) != len(expected)
        or set(targets[3:-1].split("|")) != expected
        or cfg["peft_type"] != "LORA"
        or cfg["task_type"] != "CAUSAL_LM"
        or cfg["r"] != spec["rank"]
        or cfg["lora_alpha"] != spec["alpha"]
        or cfg["rank_pattern"] != cfg["alpha_pattern"]
        or set(cfg["rank_pattern"]) != {HEAD}
        or cfg["bias"] != "none"
        or cfg.get("fan_in_fan_out")
        or cfg.get("use_rslora")
        or not cfg.get("inference_mode")
        or cfg.get("lora_dropout") != 0
    ):
        raise ValueError("Inconsistent PEFT configuration")
    ids = torch.tensor(info["token_ids"], dtype=torch.long)
    if (
        ids.ndim != 1
        or not len(ids)
        or ids.unique().numel() != len(ids)
        or ids.min() < 0
        or ids.max() >= base["vocab_size"]
    ):
        raise ValueError("Invalid action vocabulary")
    reference = load_file(source, device="cpu")
    packed = load_file(path / WEIGHTS, device="cpu")
    largest = 0.0
    trained = stored = 0
    for key, (outputs, inputs) in shapes.items():
        rank = cfg["rank_pattern"].get(key, cfg["r"])
        if not isinstance(rank, int) or rank < 1:
            raise ValueError("Invalid adapter rank")
        for side, shape in (("A", (rank, inputs)), ("B", (outputs, rank))):
            name = f"base_model.model.{key}.lora_{side}.weight"
            declared = key + "." + side
            if name not in packed or declared not in reference:
                raise ValueError("Missing layer or factor")
            got = packed.pop(name)
            raw = reference.pop(declared)
            if got.shape != shape or got.dtype != raw.dtype or not torch.isfinite(got).all():
                raise ValueError("Unexpected adapter dimensions or data")
            stored += got.numel()
            if declared == "lm_head.B":
                if torch.count_nonzero(got.index_fill(0, ids, 0)):
                    raise ValueError("Unexpected learned vocabulary entries")
                got = got[ids]
            if got.shape != raw.shape or not torch.isfinite(raw).all():
                raise ValueError("Changed selected adapter")
            # Reimport divides the folded head factor by a normalization scalar
            # and reexport multiplies it back. Permit only that rounding error.
            if declared == "lm_head.A":
                limit = 2 * torch.finfo(raw.dtype).eps
                if not torch.allclose(got, raw, rtol=limit, atol=0):
                    raise ValueError("Output factor differs from the selected epoch")
            elif not torch.equal(got, raw):
                raise ValueError("Factor differs from the selected epoch")
            trained += raw.numel()
            largest = max(largest, float((got - raw).abs().max()))
    if packed or reference:
        raise ValueError("Unrecognized adapter weights")
    return dict(
        factors=len(shapes) * 2,
        attention_matrices=len(shapes) - 1,
        action_rows=len(ids),
        vocabulary=base["vocab_size"],
        stored_values=stored,
        trainable_values=trained,
        maximum_absolute_difference=largest,
    )


def lineage(run, choice, report, assembly):
    if (
        load(run / "locked.json") != choice
        or report["choice" if assembly else "selection"] != choice
    ):
        raise ValueError("Test does not correspond to the validation decision")
    local = choice.get("format") in {"local-force-v1", "drive-revision-v1"}
    phases = run / "gpt-oss" if local else run
    origin = "source" if local else ("origin" if assembly else "projection_sft")
    history = {}
    stats = {}
    for phase in ("sft", "rl"):
        folder = phases / phase
        curve = load(folder / "curve.json")
        training = load(folder / "result.json")
        if (
            choice["training"][phase] != digest(folder / "result.json")
            or training["phase"] != phase
            or training["model"] != choice["model"]
            or training["recipe"] != digest(folder / "recipe.json")
            or training["history_sha256"] != digest(folder / "curve.json")
            or [r["epoch"] for r in curve] != list(range(training["epochs"] + 1))
            or training["best"] != max(curve, key=lambda r: r["validation"]["score"])
            or training["best"]["sha256"] != digest(folder / "best.safetensors")
        ):
            raise ValueError("Training receipts disagree")
        history[phase] = curve
        stats[phase] = {
            k: training[k]
            for k in (
                "parameters",
                "epochs",
                "updates",
                "train_seconds",
                "tokens",
                "duels",
                "cloud_usd",
                "peak_allocated_gb",
                "history_sha256",
                "recipe",
            )
        }
        wanted = digest(phases / "sft/best.safetensors") if phase == "rl" else choice[origin]
        if load(folder / "recipe.json")["origin"] != wanted:
            raise ValueError("Training origin differs from the selected checkpoint")
        for row in curve:
            if row["sha256"] != digest(folder / f"epoch-{row['epoch']}.safetensors"):
                raise ValueError("Changed epoch weights")
    best, options = choose(history["sft"], history["rl"])
    if options != choice["alternatives"] or best != choice["recommended"]:
        raise ValueError("Checkpoint selection changed")
    entry = options[best]
    path = phases / entry["phase"] / f"epoch-{entry['epoch']}.safetensors"
    if digest(path) != entry["sha256"]:
        raise ValueError("Wrong epoch weights")
    return path, stats


def proposal_example(assembly, codec, info):
    if info.get("choice", {}).get("format") == "drive-revision-v1":
        from nanollm.replay import Recorded
        from nanollm.revision.design import request
        from nanollm.revision.episode import State
        from nanollm.search.design import as_example

        spec = load(Path("configs/beam.json"))["brief"]
        example = as_example("drive", spec)
        parent = Recorded.open(Path("examples/recordings/drive.json"), "drive", spec)
        code = parent.predict(example.prompt, example.actions)["moves"][0]
        history = State(example, (code,), True)
        prompt = history.text()
        brief = request(spec, history.codes, True)
        groups = [list(history.legal)]
        names = ["revision"]
    elif info.get("choice", {}).get("format") == "local-force-v1":
        from nanollm import contact_probe, local_axes
        from nanollm.directions.move import describe

        frame = Path("examples/contacts/h15558-2-damped.xyz")
        labels, xyz, local, prompt = describe(frame, 28, contact_probe.METHOD)
        brief = dict(
            elements=labels,
            positions_angstrom=xyz.tolist(),
            center=28,
            method=contact_probe.METHOD,
            frame_sha256=digest(frame),
            local_to_file=local.basis.T.tolist(),
            directions=local.moves.tolist(),
        )
        groups = [list(local_axes.ACTIONS)]
        names = ["direction"]
    elif assembly:
        from nanollm.synthesis import questions, space
        from nanollm.synthesis.design import validate

        brief = load(Path("examples/briefs/assembly.json"))
        req = validate(brief)
        domain = space.Domain()
        ref = domain.measure((req, space.CENTER, {}, 2, 0.02))
        prompt = questions.prompt(req, ref)
        menus = domain.choices(req.window.pair)
        if [list(m) for m in menus] != info["choices"][req.window.pair]:
            raise ValueError("Different action menus")
        groups = [[f"{j}{k:02d}" for k in menu] for j, menu in enumerate(menus)]
        names = info["fields"]
    else:
        from nanollm.search.design import as_example

        brief = load(Path("configs/beam.json"))["brief"]
        example = as_example("drive", brief)
        prompt = example.prompt
        groups = [list(example.actions)]
        names = ["placement"]
    return dict(
        input=brief,
        prompt=prompt,
        rendered=codec.render(prompt),
        input_ids=codec.prompt(prompt),
        fields=names,
        menus=groups,
        allowed_token_ids=[[codec.single(v) for v in group] for group in groups],
    )


def _report_path(run, assembly, choice):
    if "archive" in choice and "plan" in choice.get("tables", {}):
        from nanollm.library.powered import REPORT

        return REPORT
    return run / "test" / ("results.json" if assembly else "result.json")


def audit(artifact, run, assembly):
    meta = "assembly.json" if assembly else "designer.json"
    info = load(artifact / meta)
    choice = info["choice"]
    model = info["model"]
    if model != "gpt-oss" or model != choice["model"]:
        raise ValueError("Unexpected parent model")
    source = metadata(model)
    parent = checkpoint(model, weights=False)
    parent_files(parent, source)
    config = load(artifact / CONFIG)
    codec = Encoding(model)
    if (
        config["base_model_name_or_path"] != source["model"]
        or config["revision"] != source["revision"]
        or info["revision"] != source["revision"]
        or choice["revision"] != source["revision"]
        or info["token_ids"] != [codec.single(k) for k in ACTIONS]
        or info["prompt_template"] != codec.render("{{prompt}}")
        or set(info["files"]) != {WEIGHTS, CONFIG}
        or any(digest(artifact / k) != v for k, v in info["files"].items())
    ):
        raise ValueError("Wrong base, tokenizer or adapter files")
    report_path = _report_path(run, assembly, choice)
    report = load(report_path)
    expected = dict(info["files"])
    local = choice.get("format") == "local-force-v1"
    revision = choice.get("format") == "drive-revision-v1"
    library = "archive" in choice
    motor = library and "plan" in choice.get("tables", {})
    if library:
        from nanollm.library.design import metadata as library_metadata

        if not assembly:
            raise ValueError("The program menu requires an assembly adapter")
        if motor:
            from nanollm.library.motor_release import validate_seal

            validate_seal(run, report)
        elif report["protocol"] != digest(run / "test/protocol.json"):
            raise ValueError("Wrong complete-program protocol")
        library_metadata(artifact, model=True)
        expected.update(
            {
                "assembly.json": digest(artifact / meta),
                "library.json": digest(artifact / "library.json"),
            }
        )
    elif revision:
        labels = {
            f"{key}-{i}.json" for key in ("supervised", "self_play", "blind") for i in range(1, 5)
        }
        if (
            assembly
            or report["summary"]["recommended"] != choice["recommended"]
            or report["inputs"]["lock"] != digest(run / "locked.json")
            or report["inputs"]["questions"] != digest(run / "questions/test.json")
            or report["scored"] != digest(report_path.parent / "scored.json")
            or set(report["files"]) != labels | {"parent.json", "editors.json"}
            or any(digest(report_path.parent / k) != v for k, v in report["files"].items())
        ):
            raise ValueError("Changed revision test or predictions")
    elif local:
        if assembly or set(report["results"]) != {
            "local",
            "cartesian",
            "contacts_local",
            "contacts_file",
        }:
            raise ValueError("Inconsistent local-force task")
        for frame, models in report["results"].items():
            names = {"pretrained", "placement"}
            if frame.endswith("local"):
                names.update(("supervised", "self_play"))
            if set(models) != names or any(
                digest(report_path.parent / frame / (name + ".json")) != v["predictions"]
                for name, v in models.items()
            ):
                raise ValueError("Changed force predictions")
    elif assembly:
        expected[meta] = digest(artifact / meta)
        if report["recipe"] != digest(report_path.parent / "recipe.json"):
            raise ValueError("Different test recipe")
    else:
        for name, stats in report["results"].items():
            if name not in {
                "projection_sft",
                "projection_rl",
                "supervised",
                "self_play",
                "pretrained",
            } or (digest(report_path.parent / (name + ".json")) != stats["predictions_sha256"]):
                raise ValueError("Changed held-out predictions")
    if report["adapter"] != expected:
        raise ValueError("Adapter and evaluation disagree")
    selected, stats = lineage(run, choice, report, assembly)
    checks = audit_factors(artifact, selected, load(parent / "config.json"), info)
    if {s["parameters"] for s in stats.values()} != {checks["trainable_values"]}:
        raise ValueError("Unexpected trainable parameter count")
    record = dict(
        task=(
            "motor"
            if motor
            else "library"
            if library
            else "revision"
            if revision
            else "force"
            if local
            else "assembly"
            if assembly
            else "placement"
        ),
        base=source["model"],
        revision=source["revision"],
        choice=choice,
        training=stats,
        comparison=checks,
        test_sha256=digest(report_path),
        selected_sha256=digest(selected),
        tokenizer_sha256=digest(parent / "tokenizer.json"),
    )
    return record, report, proposal_example(assembly, codec, info)


def score(number):
    if not math.isfinite(number):
        raise ValueError("Non-finite score")
    return f"{number:.4f}"


def table(report, assembly):
    if assembly:
        names = (
            "center",
            "uniform",
            "initial",
            "supervised",
            "self_play",
            "supervised_uncut",
            "self_play_uncut",
        )
        header = "Method | Utility | Individual passes | All four pass"
    else:
        names = ("pretrained", "projection_sft", "projection_rl", "supervised", "self_play")
        header = "Method | Combined | Gear | Motion | Bearing | Science"
    if set(report["results"]) != set(names):
        raise ValueError("Incomplete test comparisons")
    rows = [header, " | ".join(["---"] + ["---:"] * header.count("|"))]
    for name in names:
        item = report["results"][name]
        values = [name.replace("_", " "), score(item["score"])]
        if assembly:
            if item["count"] != report["requests"] or item["conditions"] != item["count"] * 4:
                raise ValueError("Missing stress condition or request")
            values.extend(
                f"{item[key]}/{item[total]}"
                for key, total in (("pass_count", "conditions"), ("all_pass", "count"))
            )
        else:
            values.extend(
                score(item["components"][k]) for k in ("gear", "drive", "bearing", "science")
            )
        rows.append(" | ".join(values))
    return "\n".join(f"| {row} |" for row in rows)


def card(record, report, info):
    template = Path("cards/designer.md").read_text()
    choice = record["choice"]
    pick = choice["recommended"]
    options = choice["alternatives"]
    assembly = record["task"] in {"assembly", "library", "motor"}
    stats = record["training"]
    lines = [
        f"| {label} | {s['epochs']} | {s['updates']:,} | {s['tokens']:,} | {s['duels']:,} |"
        for stage, label in (("sft", "Supervised"), ("rl", "Self-play"))
        for s in [stats[stage]]
    ]
    if record["task"] in {"library", "motor"}:
        from nanollm.library import motor_release, publication

        content = motor_release.content if record["task"] == "motor" else publication.content
        joint_example = publication.joint_example
        title, scope, command, training, measure, results = content(report)
        anchor = "## Training and validation"
        template = template.replace(anchor, joint_example() + "\n" + anchor)
    elif record["task"] == "revision":
        title = "nanoLLM · Feedback on moving gear installations"
        scope = (
            "Propose one unused three-digit mounting code after one to four attempts. The caller "
            "measures each attempt on a fixed 36-case stress grid and keeps the highest measured "
            "robust utility. A placement policy or an operator must supply the opening move."
        )
        command = (
            "nanollm revise configs/beam.json my-revision --opening 302 "
            "--adapter artifacts/snapshots/v1/nanollm-revision"
        )
        training = (
            "This adapter continues the selected placement model. It learns the highest scoring "
            "unused code on 19,200 simulated histories from five mesh families. The league uses "
            "9,600 fixed states sampled with the supervised policy and compares improvements "
            "over the same incumbent. Validation ranks one new proposal relative to the "
            "incumbent on 1,536 frozen histories. All four lengths have equal weight."
        )
        measure = (
            "These 576 new requests draw grids from three previously studied test meshes. "
            "Each editing arm sees its own earlier proposals. The blind arm uses the selected "
            "weights and hides their measurements. The full screen evaluates all 75 choices. "
            "A pass requires all 36 short stresses. Full cycles are a separate test."
        )
        results = [
            "| Policy | Calls | Mean best utility | Passes | Requests |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for label, item in report["summary"]["policies"].items():
            results.append(
                f"| {label.replace('_', ' ')} | {item['calls']} | {item['mean_utility']:.5f} "
                f"| {item['feasible']} | {item['requests']} |"
            )
    elif record["task"] == "force":
        title = "nanoLLM · Local force directions"
        scope = (
            "Choose a signed unit direction in the frame of the central atom's nearest neighbors. "
            "The six letters A through F correspond to +x, −x, +y, −y, +z and −z. "
            "Use the matching row of the directions array in the example to recover the move in file coordinates. "
            "The model predicts neither a force magnitude nor a step length."
        )
        command = "nanollm step examples/contacts/h15558-2-damped.xyz my-step --center 28 --adapter artifacts/snapshots/v1/nanollm-force"
        training = (
            "This separate continuation starts at the selected placement weights. It uses "
            "16,384 supervised sites and 4,096 distinct self-play sites. The target uses a "
            "first axis pointing to the nearest site and a second along the projection "
            "of the next independent offset. The prompt supplies eight or fewer neighbors "
            "in units of 0.001 Å. Each duel compares the dot product of the chosen unit vector "
            "with the normalized reference force. Validation selects by mean alignment."
        )
        measure = (
            "These test rows use the same 2,048 sites held out by reduced composition. Alignment "
            "is a signed cosine with the reference force, so higher is better. The local and "
            "Cartesian menus have different axes. The Cartesian parent filter favors sites with "
            "a dominant file component. Class imbalance can give high accuracy for always "
            "moving away from the nearest site. The contact probes in the full report are a separate diagnostic."
        )
        results = [
            "| Frame | Policy | Accuracy | Alignment | Positive projection |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for frame in ("local", "cartesian"):
            for name, item in report["results"][frame].items():
                v = item["summary"]
                results.append(
                    f"| {frame} | {name.replace('_', ' ')} | {v['accuracy']:.3f} | {v['alignment']:.3f} | {v['downhill']:.3f} |"
                )
    elif assembly:
        title = "nanoLLM · Gear assembly"
        scope = (
            "Choose a repeated atom removal and hydrogen termination program for each of two "
            "diamond gears, then select shaft separation, axial offset and angular registration. "
            "Five categorical distributions share a single forward pass. "
            "The joint proposal is their product."
        )
        command = "nanollm synthesize examples/briefs/assembly.json my-pair --adapter artifacts/snapshots/v1/nanollm-assembly"
        training = (
            "This stage starts at the selected placement adapter. It learns from 6,912 tasks "
            "made by scoring 32 proposals in each of 1,152 windows for six objectives per window. "
            "Self-play samples new programs and compares them in the moving simulator. "
            "The labels from the teacher search are finite-budget choices, with no guarantee of optimality."
        )
        measure = (
            f"The test has {report['requests']:,} requests at held-out loads and pitch times. "
            "Each proposal faces nominal operation, misalignment, overload and cold reversal. "
            "Higher utility is better. All-four pass counts requests meeting every condition. "
            "The test includes the reversed S16–S8 pairing, which was absent from this stage's "
            "training. See the per-pair scores before drawing a conclusion about transfer. "
            "The initial control uses the previous adapter. Uncut controls keep the proposed mount but restore the original teeth."
        )
    else:
        title = "nanoLLM · Placement and atomic structure"
        scope = (
            "Rank discrete gear placements and bearing designs under operating constraints, or answer "
            "structured questions about atomic neighborhoods and calculated properties. "
            "The selected three-digit move maps to a placement in the supplied menu. Science answers use letter tokens."
        )
        command = "nanollm design drive configs/beam.json my-drive --adapter artifacts/snapshots/v1/nanollm --budget 1"
        training = (
            "A matched output-layer comparison with Inkling-2-Mini-Base selected the parent. "
            "Attention training uses 51,209 examples and self-play uses 13,008 separate requests, "
            "with sampled rivals and supervised rehearsal. These frozen tasks use a small subset "
            "of the broader AtomPile collection. Machine groups stay together across splits."
        )
        measure = (
            f"The test contains {report['count']:,} prompts. Machine components average utility "
            "within each group, then average groups and rescale from [−1, 1] to [0, 1]. "
            "Science is mean accuracy across task types. The combined score gives gear and motion "
            "25% each, bearing 30% and science 20%. Higher is better. Projection rows adapt only the output head."
        )
    metrics = record["comparison"]
    fields = dict(
        TITLE=title,
        BASE=record["base"],
        REV=record["revision"],
        SCOPE=scope,
        COMMAND=command,
        TRAINING=training,
        MEASURE=measure,
        PARAMETERS=f"{metrics['trainable_values']:,}",
        DEPTH=info["attention"]["depth"],
        VOCAB=f"{metrics['vocabulary']:,}",
        ROWS=f"{metrics['action_rows']:,}",
        STAGES="\n".join(lines),
        PICK=pick.replace("_", " "),
        EPOCH=options[pick]["epoch"],
        SFT=score(options["supervised"]["validation"]),
        RL=score(options["self_play"]["validation"]),
        RESULTS="\n".join(results)
        if record["task"] in {"force", "revision", "library", "motor"}
        else table(report, assembly),
        METADATA="assembly.json" if assembly else "designer.json",
    )
    if set(re.findall(r"{{([A-Z_]+)}}", template)) != set(fields):
        raise ValueError("Unmatched model card fields")
    return re.sub(r"{{([A-Z_]+)}}", lambda match: str(fields[match[1]]), template)


def snapshot_files(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Links are not portable")
        if path.is_file() and path != root / "manifest.json":
            files[path.relative_to(root).as_posix()] = dict(
                bytes=path.stat().st_size, sha256=digest(path)
            )
    return files


def validate_forward(record, info, example, forward):
    from .interoperability import fingerprint

    if (
        forward["version"] != "adapter-forward-v1"
        or forward["weights"] != info["files"]
        or forward["selected"] != record["choice"]["recommended"]
        or forward["revision"] != record["revision"]
        or forward["example_sha256"] != fingerprint(example)
        or forward["prompt_tokens"] != len(example["input_ids"])
        or forward["vocabulary"] != record["comparison"]["vocabulary"]
        or len(forward["fields"]) != len(example["fields"])
    ):
        raise ValueError("Forward check does not match the exported example")
    for result, key, menu in zip(
        forward["fields"], example["fields"], example["menus"], strict=True
    ):
        if (
            result["field"] != key
            or result["choices"] != len(menu)
            or not 0 <= result["total_variation"] <= 1
            or any(not set(result[reader]["moves"]) <= set(menu) for reader in ("peft", "native"))
            or result["same_top_one"]
            != (result["peft"]["moves"][0] == result["native"]["moves"][0])
        ):
            raise ValueError("Forward check uses different choices")
    if forward["same_greedy_action"] != all(x["same_top_one"] for x in forward["fields"]):
        raise ValueError("Inconsistent reader verdict")


def verify(root, *, reader=True):
    manifest = load(root / "manifest.json")
    files = snapshot_files(root)
    if manifest != {"format": "nanollm-lora-v1", "files": files}:
        raise ValueError("Snapshot changed")
    record = load(root / "audit.json")
    data = load(root / "example.json")
    config = load(root / CONFIG)
    meta = (
        "assembly.json" if record["task"] in {"assembly", "library", "motor"} else "designer.json"
    )
    if record["task"] == "motor":
        from nanollm.library.motor_release import check as check_motor

        check_motor(root, load(root / "test.json"), data)
    if record["task"] == "library":
        from nanollm.library.publication import check as check_library

        check_library(root, load(root / "test.json"), data)
    info = load(root / meta)
    if "forward_sha256" in record:
        if digest(root / "forward.json") != record["forward_sha256"]:
            raise ValueError("Changed model readout")
        forward = load(root / "forward.json")
        validate_forward(record, info, data, forward)
        if record["task"] in {"library", "motor"}:
            from .interoperability import check_joint

            if "joint" not in forward:
                raise ValueError("Missing joint model comparison")
            check_joint(load(root / "programs.json"), forward["joint"])
    if (
        digest(root / "test.json") != record["test_sha256"]
        or load(root / "training/locked.json") != record["choice"]
        or info["choice"] != record["choice"]
        or config["base_model_name_or_path"] != record["base"]
        or config["revision"] != record["revision"]
        or set(info["files"]) != {CONFIG, WEIGHTS}
        or any(digest(root / k) != v for k, v in info["files"].items())
        or len(data["fields"]) != (5 if meta == "assembly.json" else 1)
        or len(data["fields"]) != len(data["menus"])
        or not data["input_ids"]
        or not all(
            group and len(group) == len(ids) == len(set(ids)) and set(ids) <= set(info["token_ids"])
            for group, ids in zip(data["menus"], data["allowed_token_ids"], strict=True)
        )
    ):
        raise ValueError("Inconsistent snapshot metadata")
    stages = ("sft", "rl")
    if record["task"] == "commission":
        from nanollm.transmission.commission_release import check as check_commission

        check_commission(root, record)
        stages = ()
    for stage in stages:
        origin = root / "training" / stage
        if (
            digest(origin / "result.json") != record["choice"]["training"][stage]
            or digest(origin / "recipe.json") != record["training"][stage]["recipe"]
            or digest(origin / "curve.json") != record["training"][stage]["history_sha256"]
        ):
            raise ValueError("Training receipt differs")
    if any(
        b"/Users/" in p.read_bytes() or b'"/home/' in p.read_bytes() for p in root.rglob("*.json")
    ):
        raise ValueError("Private paths in release")
    if reader:
        from huggingface_hub import ModelCard
        from peft import PeftConfig

        loaded = PeftConfig.from_pretrained(str(root.resolve()), local_files_only=True)
        front = ModelCard.load(root / "README.md").data
        if (
            front.base_model != record["base"]
            or front.library_name != "peft"
            or loaded.base_model_name_or_path != record["base"]
            or loaded.revision != record["revision"]
            or loaded.target_modules != config["target_modules"]
            or loaded.rank_pattern != config["rank_pattern"]
        ):
            raise ValueError("Could not round-trip the Hub metadata and PEFT settings")
    return dict(
        bytes=sum(x["bytes"] for x in files.values()),
        files=len(files),
        task=record["task"],
        sha256=digest(root / "manifest.json"),
    )


def matched_files(folder, comparison, choice):
    """Keep the trial receipts with the placement model and check both control seeds."""
    from .continuation import select_origin

    name, origin = select_origin(comparison, folder)
    rl = folder / "rl" / name / "result.json"
    control = load(rl)
    seed = choice["projection_seed"]
    selected = [x for x in control["seeds"] if x["seed"] == seed]
    if (
        choice["comparison"] != digest(comparison)
        or choice["model"] != name
        or choice["projection_sft"] != digest(origin)
        or origin.parent.name != str(seed)
        or control["phase"] != "rl"
        or control["recipe"]["origin_sha256"] != digest(origin.parent.parent / "result.json")
        or len(selected) != 1
        or selected[0]["sha256"] != choice["projection_rl"]
        or choice["projection_rl"] != digest(rl.parent / str(seed) / "best.safetensors")
    ):
        raise ValueError("Wrong trial data or seed for this continuation")
    return {
        "trial/comparison.json": comparison,
        "trial/projection-rl.json": rl,
        **{
            f"trial/{model}.json": folder / "sft" / model / "result.json"
            for model in load(comparison)["models"]
        },
    }


def package(
    artifact,
    run,
    dest,
    *,
    assembly=False,
    forward=None,
    trial=None,
    comparison=Path("reports/comparison.json"),
):
    if dest.exists():
        raise FileExistsError("Use a new model snapshot directory")
    parent = checkpoint("gpt-oss", weights=False)
    record, report, sample = audit(artifact, run, assembly)
    meta = "assembly.json" if assembly else "designer.json"
    mappings = {name: artifact / name for name in (WEIGHTS, CONFIG, meta)}
    if record["task"] in {"library", "motor"}:
        mappings["library.json"] = artifact / "library.json"
    if trial:
        if record["task"] != "placement":
            raise ValueError("Attach matched results to the placement model only")
        mappings.update(matched_files(trial, comparison, record["choice"]))
    if forward:
        record["forward_sha256"] = digest(forward)
        mappings["forward.json"] = forward
    mappings["test.json"] = _report_path(run, assembly, record["choice"])
    mappings["training/locked.json"] = run / "locked.json"
    phases = run / "gpt-oss" if record["task"] in {"force", "revision"} else run
    for stage in ("sft", "rl"):
        for name in ("result.json", "recipe.json", "curve.json"):
            mappings[f"training/{stage}/{name}"] = phases / stage / name
    for name in ("LICENSE", "USAGE_POLICY"):
        mappings["provenance/base/" + name] = parent / name
    notice = "Diamond_Machine_Parts.LICENSE"
    mappings["provenance/" + notice] = Path("third_party") / notice
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        work = Path(scratch) / "model"
        for name, path in mappings.items():
            target = work / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(path, target)
        body = card(record, report, load(artifact / meta))
        if trial:
            body += (
                "\n## Matched trial\n\n"
                "The [comparison](trial/comparison.json) uses the same supervised tasks and three seeds "
                "per model. See the [GPT-OSS](trial/gpt-oss.json), [Inkling](trial/inkling.json) and "
                "[projection league](trial/projection-rl.json) summaries. The league was a separate "
                "control. Attention training began from the chosen supervised projection.\n"
            )
        if forward:
            measured = load(forward)
            decision = "agree" if measured["same_greedy_action"] else "differ"
            changed = max(f["total_variation"] for f in measured["fields"])
            insert = (
                f"On the supplied example the two readers **{decision}** on the greedy proposal. "
                f"The maximum total variation distance within a menu was {changed:.6g}. "
                "See the [paired predictions](forward.json) for each field.\n\n"
            )
            if "joint" in measured:
                joint = measured["joint"]
                insert = (
                    f"On this menu the native policy chose program {joint['native']['index']} and PEFT "
                    f"chose program {joint['peft']['index']} (indices start at zero). The total variation "
                    f"between their distributions over all 16 programs was {joint['total_variation']:.6g}. "
                    f"The maximum within any one field was {changed:.6g}. See [the paired predictions](forward.json).\n\n"
                )
            body = body.replace("## Training and validation", insert + "## Training and validation")
        (work / "README.md").write_text(body)
        if record["task"] in {"library", "motor"}:
            from nanollm.library.publication import programs

            atomic_json(work / "programs.json", programs(load(work / "library.json"), sample))
        atomic_json(work / "example.json", sample)
        atomic_json(work / "audit.json", record)
        atomic_json(
            work / "manifest.json", dict(format="nanollm-lora-v1", files=snapshot_files(work))
        )
        summary = verify(work)
        work.rename(dest)
    return summary
