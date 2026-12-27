"""Export and independently check the two selected GPT-OSS repair adapters."""

from __future__ import annotations

import json
import math
from pathlib import Path

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.gears.mount_report import compare_lock
from nanollm.posttrain import decoder, text

from . import adapter, assess, compare, head, peft_check, study, supervised, traces

NAME = "repair"
STAGE = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/repair-export.json")
CHECK = Path("reports/repair-peft.json")
CARD = Path("cards/repair.md")


def load(path):
    return json.loads(path.read_bytes())


def paths(root):
    return {
        "README.md": CARD,
        "settings.json": study.CONFIG,
        "selection.json": assess.SEAL,
        "results.json": compare.REPORT,
        "supervised.json": root / "supervised/supervised.json",
        "league.json": root / "league/league.json",
    }


def verify_training(origin, imitation, league):
    config = study.settings()
    cfg = config["supervise"]
    if (
        imitation["protocol"] != study.PIN
        or imitation["parameters"] != adapter.PARAMETERS
        or imitation["rehearsal"] is not False
        or [x["epoch"] for x in imitation["epochs"]] != list(range(cfg["epochs"] + 1))
        or imitation["selected"] != supervised.best(imitation["epochs"])
        or imitation["selected"]["sha256"] != origin["sft"]
        or any(x["validation"]["examples"] != 1152 for x in imitation["epochs"])
        or any(x["train"]["examples"] != 2304 for x in imitation["epochs"][1:])
        or imitation["updates"] != 360
        or league["protocol"] != study.PIN
        or [v["index"] for v in league["rounds"]] != list(range(config["league"]["rounds"]))
        or league["launches"] != 5760
        or league["adapter"] != origin["league"]
        or origin["base"] != config["revision"]
    ):
        raise ValueError("Unexpected training, selection or replay checkpoint")


def check_bundle(root, sha):
    receipt = integrity.verify(root, sha256=sha)
    if receipt.get("experiment") != integrity.REPAIR or digest(root / "settings.json") != study.PIN:
        raise ValueError("Not the GPT-OSS repair experiment")
    report = load(root / "results.json")
    selection = assess.locked(root / "selection.json", report["selection"])
    origin = selection["models"]
    if (
        report["protocol"] != study.PIN
        or report["models"] != origin
        or digest(root / "supervised.json") != origin["supervised"]
        or digest(root / "league.json") != origin["updates"]
    ):
        raise ValueError("Mismatched adapter results or training records")
    verify_training(origin, load(root / "supervised.json"), load(root / "league.json"))
    example = load(root / "example.json")
    if set(example) != set(assess.names()):
        raise ValueError("Incomplete three-way demonstration")
    for name, row in example.items():
        session = traces.audit(row)
        if (
            row["agent"] != name
            or row["index"] != 0
            or session.best[0].program != selection["builds"][0][name]
        ):
            raise ValueError("Different deployment or example")
    info = load(root / "architecture.json")
    factors = adapter.read(root, info, origin)
    return receipt, info, factors


def build(root, dest, sha):
    traces.verify_settings()
    book = assess.locked(assess.SEAL, sha)
    origin, _ = assess.preparation(root, load=False)
    if book["models"] != origin or digest(assess.SEAL) != load(compare.REPORT)["selection"]:
        raise ValueError("Expect the pinned training and deployment choices")
    replay, _ = assess.select(root / "evaluation", origin)
    if replay != book:
        raise ValueError("Deployment replay failed")
    final = study.settings()["league"]["rounds"] - 1
    selected = dict(
        sft=supervised.chosen(root / "supervised"),
        league=root / "league" / f"round-{final:03}" / "adapter.safetensors",
    )
    codec = text.Encoding("gpt-oss")
    info = adapter.write(dest, selected, head.vocabulary(codec))
    atomic_json(dest / "architecture.json", info)
    for name, src in paths(root).items():
        (dest / name).write_bytes(src.read_bytes())
    first = next(assess.batches())
    example = {
        row["agent"]: row
        for row in traces.gpt(root / "evaluation", first, origin)
        if row["index"] == 0
    }
    for row in example.values():
        for reply in row["replies"]:
            if len(codec.prompt(reply["prompt"])) != reply["prediction"]["tokens"]:
                raise ValueError("Changed input tokenization")
    atomic_json(dest / "example.json", example)
    files = {
        k: dict(sha256=digest(dest / k), bytes=(dest / k).stat().st_size)
        for k in sorted(integrity.head_files(integrity.REPAIR))
    }
    manifest = dest / "manifest.json"
    atomic_json(manifest, dict(experiment=integrity.REPAIR, files=files))
    receipt, _, _ = check_bundle(dest, digest(manifest))
    return dict(
        model=receipt,
        settings=study.PIN,
        selection=sha,
        results=digest(compare.REPORT),
        card=digest(CARD),
        models=origin,
        sources=study.identity([adapter, decoder, traces, head, supervised, assess, compare]),
        export=digest(Path(__file__)),
    )


def interoperability(root, sha, path, *, verify, checker=check_bundle):
    import peft

    receipt, info, factors = checker(root, sha)
    results = {
        key: peft_check.compare(root / info["paths"][key], v, info) for key, v in factors.items()
    }
    note = dict(
        model=receipt,
        peft=peft.__version__,
        script=digest(Path(peft_check.__file__)),
        parameters=adapter.PARAMETERS,
        zero_rows=adapter.VOCAB - head.WORDS,
        max_error=max(v["max_error"] for values in results.values() for v in values.values()),
        probes=results,
    )
    if verify:
        expected = load(path)
        # FP32 summation order may differ across hosts. The tensor copy test in
        # check_bundle is exact. compare enforces its own projection tolerances.
        for name, group in results.items():
            for key, probe in group.items():
                old = expected["probes"][name][key]["max_error"]
                if old < 0 or not math.isclose(old, probe["max_error"], abs_tol=2e-6, rel_tol=1e-5):
                    raise ValueError("Different PEFT response")
                expected["probes"][name][key]["max_error"] = probe["max_error"]
        if not math.isclose(expected["max_error"], note["max_error"], abs_tol=2e-6, rel_tol=1e-5):
            raise ValueError("Different peak error")
        expected["max_error"] = note["max_error"]
        compare_lock(expected, note)
    else:
        if path.exists():
            raise FileExistsError("Choose a new PEFT check path")
        atomic_json(path, note)
    return note
