"""Private commissioning adapter with traceable selection and simulation evidence."""

import shutil
import tempfile
from pathlib import Path

from atompile import commission as data
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import publication as pub

from . import commission as study
from . import commission_choices as policy
from . import commission_fit as fit

ROOT = Path("artifacts/snapshots/v1/nanollm-commission")
FORWARD = Path("reports/reader-commission.json")
EXAMPLE = Path("examples/commission/motor.json")
BASE = Path("provenance/base")
TRAIN = Path("training")


def card(record, report, forward):
    names = dict(
        control="No adjustment",
        fixed="Best fixed setting on training",
        parent="Placement",
        supervised="Best through supervision",
        self_play="Best league update",
        recommended="Selected",
    )
    table = []
    for label, title in names.items():
        a = report["by_mode"]["warm"]["policies"][label]
        table.append(f"| {title} | {a['passes']} | {a['mean_credit']:.4f} |")
    group = forward["fields"][0]
    lo, hi = report["primary"]["interval"]
    fields = dict(
        BASE=record["base"],
        REV=record["revision"],
        TABLE="\n".join(table),
        SELECTED=record["choice"]["recommended"],
        NATIVE=group["native"]["moves"][0],
        PEFT=group["peft"]["moves"][0],
        SEALED=forward["sealed_action"],
        DELTA=f"{report['primary']['difference']:+.4f}",
        INTERVAL=f"[{lo:+.4f}, {hi:+.4f}]",
    )
    body = Path("cards/commission.md").read_text()
    for k, v in fields.items():
        if "{{" + k + "}}" not in body:
            raise ValueError("Missing model card field")
        body = body.replace("{{" + k + "}}", v)
    if "{{" in body:
        raise ValueError("Unrendered model card")
    return body


def check(folder, record):
    p = pub.load(folder / TRAIN / "commission.json")
    info = pub.load(folder / "designer.json")
    choice = info["choice"]
    proof = pub.load(folder / TRAIN / "fit.json")
    seal = pub.load(folder / TRAIN / "sealed.json")
    test = pub.load(folder / "test.json")
    forward = pub.load(folder / "forward.json")
    selected = choice["recommended"]
    snapshot = folder / TRAIN / "selected.safetensors"
    case = pub.load(folder / "motor.json")
    base = pub.load(folder / BASE / "config.json")
    case0 = study.windows(p, "test")[0]
    if (
        digest(folder / TRAIN / "commission.json") != study.LOCK
        or p != test["plan"]
        or {k: case0[k] for k in ("span", "axial", "load", "start", "scale")} != case
        or not (choice["fit"] == digest(folder / TRAIN / "fit.json") == seal["fit"] == test["fit"])
        or choice["parent"] != proof["parent"]
        or choice["plan"] != study.LOCK
        or choice["policies"] != seal["choice"]
        or proof["choice"] != test["choice"]
        or test["choice"] != seal["choice"]
        or selected != test["choice"]["recommended"]
        or seal["designer"] != digest(folder / "designer.json")
        or seal["designer"] != test["designer"]
        or choice["alternatives"]
        != {
            h["name"]: dict(sha256=h["checkpoint"], validation=h["utility"])
            for h in proof["history"]
        }
        or choice["alternatives"][selected]["sha256"] != digest(snapshot)
        or digest(snapshot) != record["selected_sha256"]
        or record["training"] != test["fitting"]
        or record["training"]["duels"] != 12288
        or tuple(pub.load(folder / "example.json")["menus"][0]) != study.CODES
        or forward["sealed_action"] != seal["predictions"]["recommended"][0]
        or forward["replayed_action"] != forward["fields"][0]["native"]["moves"][0]
        or forward["agrees_with_seal"] != (forward["replayed_action"] == forward["sealed_action"])
        or forward["program"] != study.program(p, case, forward["replayed_action"])
        or len(proof["cache"]["comparison"]) != 20
        or not all(0 <= x < 0.01 for x in proof["cache"]["comparison"])
    ):
        raise ValueError("Commissioning selection, example or reader changed")
    if pub.audit_factors(folder, snapshot, base, info) != record["comparison"]:
        raise ValueError("Selected factors differ from export")


def bundle(folder, dataset, meta, parent):
    """Bind the selected model to the exact question and motion tables in this snapshot."""
    result = pub.verify(folder)
    info = pub.load(folder / "designer.json")
    proof = pub.load(folder / TRAIN / "fit.json")
    selection = pub.load(folder / TRAIN / "sealed.json")
    report = pub.load(folder / "test.json")
    base = dataset / "provenance/commission"
    files = meta["files"]
    manifest = pub.load(base / "manifest.json")
    checked = {
        "fit.json": folder / TRAIN / "fit.json",
        "sealed.json": folder / TRAIN / "sealed.json",
        "designer.json": folder / "designer.json",
        "report.json": folder / "test.json",
    }
    if (
        info["choice"]["source"] != parent["selected_sha256"]
        or info["choice"]["revision"] != parent["revision"]
        or info["choice"]["parent"] != digest(dataset.parent / "nanollm/designer.json")
        or any(
            digest(p) != manifest["provenance"][k]
            or digest(p) != files[f"provenance/commission/{k}"]["sha256"]
            for k, p in checked.items()
        )
        or proof["recipe"] != manifest["provenance"]["recipe.json"]
        or proof["duels"] != manifest["provenance"]["duels.json"]
        or proof["inputs"] != selection["inputs"]
    ):
        raise ValueError("Calibration used a different dataset or placement parent")
    import pyarrow.parquet as pq

    for table, split, n, name in data.paths():
        key = f"data/{table}/{split}/{name}"
        if (
            files[key]["rows"] != n
            or files[key]["sha256"] != manifest["tables"][name]["sha256"]
            or files[key]["sha256"] != digest(dataset / key)
        ):
            raise ValueError("Unmatched commissioning tables")
        if table == "commission_prompts":
            questions = (
                pq.ParquetFile(dataset / key).read(columns=["prompt"]).column("prompt").to_pylist()
            )
            role = "supervision" if split == "train" else split
            if (
                study.fingerprint(questions) != proof["inputs"]["prompts"][role]
                or split == "test"
                and pub.load(folder / "example.json")["prompt"] != questions[0]
            ):
                raise ValueError("Different encoded questions")
    result.update(
        selected=info["choice"]["recommended"],
        training=report["fitting"],
        exposure=proof["cache"]["roles"],
        test_scores={k: v["mean_credit"] for k, v in report["by_mode"]["warm"]["policies"].items()},
    )
    return result


def package(dest=ROOT):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    model = policy.MODEL
    p = fit.source()
    info = pub.load(model / "designer.json")
    source = pub.metadata("gpt-oss")
    parent = pub.checkpoint("gpt-oss", weights=False)
    pub.parent_files(parent, source)
    codec = pub.Encoding("gpt-oss")
    sample = pub.load(model / "example.json")
    report = data.check(data.ROOT, external=data.REPORT)
    chosen = info["choice"]
    epoch = chosen["recommended"]
    heads = study.ROOT / "weights" / (epoch + ".safetensors")
    policy.locked(
        study.ROOT, study.read(study.ROOT / "recipe.json"), digest(study.ROOT / "recipe.json")
    )
    if (
        any(
            p[k] != info[k]
            for k in ("revision", "model", "attention", "token_ids", "prompt_template")
        )
        or chosen["source"] != p["choice"]["alternatives"][p["choice"]["recommended"]]["sha256"]
        or sample["input_ids"] != codec.prompt(sample["prompt"])
        or sample["allowed_token_ids"] != [[codec.single(c) for c in study.CODES]]
    ):
        raise ValueError("Incorrect vocabulary or lineage")
    base = pub.load(parent / "config.json")
    result = dict(
        task="commission",
        base=source["model"],
        revision=source["revision"],
        choice=chosen,
        training=report["fitting"],
        selected_sha256=digest(heads),
        test_sha256=digest(data.REPORT),
        forward_sha256=digest(FORWARD),
        tokenizer_sha256=digest(parent / "tokenizer.json"),
        comparison=pub.audit_factors(model, heads, base, info),
    )
    mappings = {
        Path(k): model / k for k in (pub.CONFIG, pub.WEIGHTS, "designer.json", "example.json")
    }
    mappings.update(
        {
            Path("forward.json"): FORWARD,
            Path("test.json"): data.REPORT,
            Path("motor.json"): EXAMPLE,
            TRAIN / "selected.safetensors": heads,
            TRAIN / "commission.json": study.PLAN,
            TRAIN / "fit.json": study.ROOT / "fit.json",
            TRAIN / "sealed.json": study.ROOT / "sealed.json",
            Path("provenance/Diamond_Machine_Parts.LICENSE"): Path(
                "third_party/Diamond_Machine_Parts.LICENSE"
            ),
        }
    )
    for name in ("LICENSE", "USAGE_POLICY", "config.json"):
        mappings[BASE / name] = parent / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        work = Path(temp) / "adapter"
        for name, path in mappings.items():
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        atomic_json(work / TRAIN / "locked.json", chosen)
        atomic_json(work / "audit.json", result)
        (work / "README.md").write_text(card(result, report, pub.load(FORWARD)))
        atomic_json(
            work / "manifest.json", dict(format="nanollm-lora-v1", files=pub.snapshot_files(work))
        )
        receipt = pub.verify(work)
        work.rename(dest)
    return receipt
