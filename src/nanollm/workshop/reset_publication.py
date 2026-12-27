"""Publish the final adapter after the two-round training intervention."""

from __future__ import annotations

from pathlib import Path

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import decoder, text

from . import adapter, episodes, head, publication, reset_test, study, traces

NAME = "repair-reset"
STAGE = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/repair-reset-export.json")
CHECK = Path("reports/repair-reset-peft.json")
CARD = Path("cards/repair-reset.md")
PATHS = {"reset": "."}


def verify_training(report, origin):
    original = episodes.original()
    cfg = episodes.settings()["training"]
    history = report["rounds"]
    ref = origin["reference"]
    if (
        report["protocol"] != episodes.PIN
        or report["branch"] != episodes.recipe(original)
        or origin["protocol"] != episodes.PIN
        or origin["slots"] != reset_test.SLOTS
        or ref["updates"] != episodes.settings()["inputs"]["repair-league"]
        or ref["supervised"] != episodes.settings()["inputs"]["repair-supervised"]
        or ref["league"] != original["adapter"]
        or ref["base"] != study.settings()["revision"]
        or history[: cfg["shared"]] != original["rounds"][: cfg["shared"]]
        or [v["index"] for v in history] != list(range(cfg["rounds"]))
        or report["adapter"] != origin["reset"]
        or report["launches"] != cfg["budget"]
        or report["new_launches"] != cfg["new_launches"]
        or len(report["final"]) != cfg["lanes"]
    ):
        raise ValueError("The two training conditions do not share the committed prefix and budget")


def audit_session(raw):
    i, name = raw["index"], raw["agent"]
    mapping = {v: k for k, v in reset_test.SLOTS.items()}
    if name not in mapping or i not in reset_test.sessions():
        raise ValueError("Expected a second-half deployment")
    return traces.audit(dict(raw, agent=mapping[name]), eligible=reset_test.sessions())


def check_bundle(folder, sha):
    receipt = integrity.verify(folder, sha256=sha)
    if (
        receipt.get("experiment") != integrity.RESET
        or digest(folder / "settings.json") != study.PIN
        or digest(folder / "reset.json") != episodes.PIN
    ):
        raise ValueError("Expected the reset policy")
    report = publication.load(folder / "results.json")
    selection = reset_test.locked(folder / "selection.json", report["selection"])
    origin = selection["models"]
    if (
        report["models"] != origin
        or report["protocol"] != episodes.PIN
        or report["indices"] != selection["indices"]
        or digest(folder / "league.json") != origin["updates"]
    ):
        raise ValueError("Different self-play trajectory")
    verify_training(publication.load(folder / "league.json"), origin)
    example = publication.load(folder / "example.json")
    if set(example) != set(PATHS):
        raise ValueError("Missing reset example")
    row = example["reset"]
    session = audit_session(row)
    if (
        row["agent"] != "reset"
        or row["index"] != reset_test.sessions().start
        or session.best[0].program != selection["builds"][0]["reset"]
    ):
        raise ValueError("Different reset deployment")
    info = publication.load(folder / "architecture.json")
    return receipt, info, adapter.read(folder, info, origin, layout=PATHS)


def build(root, dest, sha, *, training=study.ROOT):
    traces.verify_settings()
    book = reset_test.locked(reset_test.SEAL, sha)
    origin, _ = reset_test.prepare(training, root / "league", load=False)
    observed, _ = reset_test.selection(root / "evaluation", origin)
    if book != observed or publication.load(reset_test.REPORT)["selection"] != sha:
        raise ValueError("Expected the committed reset deployment")
    codec = text.Encoding("gpt-oss")
    final = episodes.settings()["training"]["rounds"] - 1
    weights = root / "league" / f"round-{final:03}" / "adapter.safetensors"
    info = adapter.write(dest, {"reset": weights}, head.vocabulary(codec), layout=PATHS)
    atomic_json(dest / "architecture.json", info)
    for name, p in {
        "README.md": CARD,
        "settings.json": study.CONFIG,
        "reset.json": episodes.CONFIG,
        "selection.json": reset_test.SEAL,
        "league.json": root / "league" / "league.json",
        "results.json": reset_test.REPORT,
    }.items():
        (dest / name).write_bytes(p.read_bytes())
    group = next(reset_test.batches())
    rows = traces.gpt(root / "evaluation", group, origin, eligible=reset_test.sessions())
    example = {
        name: dict(row, agent=name)
        for row in rows
        if row["index"] == group[0] and (name := reset_test.SLOTS[row["agent"]]) == "reset"
    }
    for reply in example["reset"]["replies"]:
        if len(codec.prompt(reply["prompt"])) != reply["prediction"]["tokens"]:
            raise ValueError("Changed tokenization")
    atomic_json(dest / "example.json", example)
    manifest = dest / "manifest.json"
    files = {
        k: dict(sha256=digest(dest / k), bytes=(dest / k).stat().st_size)
        for k in sorted(integrity.head_files(integrity.RESET))
    }
    atomic_json(manifest, dict(experiment=integrity.RESET, files=files))
    receipt, _, _ = check_bundle(dest, digest(manifest))
    return dict(
        model=receipt,
        settings=episodes.PIN,
        selection=sha,
        results=digest(reset_test.REPORT),
        card=digest(CARD),
        models=origin,
        sources=study.identity([adapter, decoder, traces, head, episodes, reset_test]),
        export=digest(Path(__file__)),
    )
