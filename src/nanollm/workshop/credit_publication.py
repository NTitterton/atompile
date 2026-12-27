"""Export the three alternative paths from command measurements to a repair policy."""

from __future__ import annotations

from pathlib import Path

from safetensors.torch import load_file

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import decoder, text

from . import (
    adapter,
    assess,
    credit,
    credit_test,
    filtered,
    head,
    preferences,
    publication,
    study,
    traces,
)

NAME = "repair-credit"
STAGE = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/repair-credit-export.json")
CHECK = Path("reports/repair-credit-peft.json")
CARD = Path("cards/repair-credit.md")
PATHS = dict(gain=".", random="random", preference="preference")


def architecture(ids):
    return dict(adapter.architecture(ids), paths=PATHS)


def export(dest, paths, ids):
    if set(paths) != set(PATHS):
        raise ValueError("Need the three command policies")
    info = architecture(ids)
    for name, sub in PATHS.items():
        path = paths[name]
        stored = adapter.Stored(load_file(path), ids)
        decoder.Decoder.export(stored, dest / sub)
        (dest / "compact").mkdir(exist_ok=True)
        (dest / "compact" / (name + ".safetensors")).write_bytes(path.read_bytes())
    atomic_json(dest / "architecture.json", info)
    return info


def restore(folder, hashes):
    info = publication.load(folder / "architecture.json")
    if info != architecture(info["grammar"]["token_ids"]) or set(hashes) != set(PATHS):
        raise ValueError("Different command supervision variants")
    factors = {}
    for name, sub in PATHS.items():
        path = folder / "compact" / (name + ".safetensors")
        if digest(path) != hashes[name]:
            raise ValueError("Wrong mechanical policy for deployment")
        factors[name] = adapter.check_weights(load_file(path))
        adapter.validate_peft(folder / sub, factors[name], info)
    return info, factors


def verify_training(folder, origin):
    config = credit.settings()
    spec = study.settings()
    train = config["train"]
    common = None
    for name in credit.NAMES:
        path = folder / "training" / (name + ".json")
        fits = publication.load(path)
        history = fits["epochs"]
        recipe = fits["protocol"]
        if (
            digest(path) != origin["training"][name]
            or recipe["protocol"] != credit.PIN
            or fits["adapter"] != origin["weights"][name]
            or [v["epoch"] for v in history] != list(range(len(history)))
            or history[-1]["sha256"] != fits["adapter"]
        ):
            raise ValueError("Different training or deployed factors")
        if name == "preference":

            def steps(epoch):
                return [(update["round"], update["pairs"]) for update in epoch["updates"]]

            expected = steps(history[1])
            if (
                len(history) != config["preference"]["epochs"] + 1
                or history[0]["sha256"] != origin["weights"]["gain"]
                or recipe["anchor"] != history[0]["sha256"]
                or recipe["original"] != origin["reference"]
                or not expected
                or [i for i, _ in expected] != sorted({i for i, _ in expected})
                or any(
                    not 0 <= i < spec["league"]["rounds"]
                    or not 1 <= count <= spec["league"]["lanes"]
                    for i, count in expected
                )
                or history[0]["updates"]
                or any(steps(row) != expected for row in history[1:])
                or fits["updates"] != len(expected) * (len(history) - 1)
            ):
                raise ValueError("Different preference reference or batch schedule")
        else:
            if common is None:
                common = history[0]
            if (
                history[0] != common
                or recipe["arm"] != name
                or recipe["masks"] != filtered.MASK_DIGEST
                or recipe["reference"] != config["inputs"]["repair-supervised"]
                or len(history) != spec["supervise"]["epochs"] + 1
                or fits["updates"] != 360
                or any(e["validation"]["examples"] != 1152 for e in history)
                or any(
                    (e["train"]["examples"], e["train"]["participating"])
                    != (train["rows"], train["keep"])
                    for e in history[1:]
                )
            ):
                raise ValueError("Different supervision, initialization or examples")


def check_bundle(folder, sha):
    receipt = integrity.verify(folder, sha256=sha)
    if (
        receipt.get("experiment") != integrity.CREDIT
        or digest(folder / "settings.json") != study.PIN
        or digest(folder / "credit.json") != credit.PIN
    ):
        raise ValueError("Expected the command supervision experiment")
    report = publication.load(folder / "results.json")
    locked = credit_test.locked(folder / "selection.json", report["selection"])
    origin = locked["models"]
    if report["models"] != origin or report["protocol"] != credit.PIN:
        raise ValueError("Different command policies used for evaluation")
    verify_training(folder, origin)
    example = publication.load(folder / "example.json")
    if set(example) != set(PATHS):
        raise ValueError("Missing example")
    for slot, name in credit_test.SLOTS.items():
        row = example[name]
        session = traces.audit(dict(row, agent=slot))
        if (
            row["agent"] != name
            or row["index"] != 0
            or session.best[0].program != locked["builds"][0][name]
        ):
            raise ValueError("Different example deployment")
    info, factors = restore(folder, origin["weights"])
    return receipt, info, factors


def build(root, dest, sha, *, training=study.ROOT):
    traces.verify_settings()
    locked = credit_test.locked(credit_test.SEAL, sha)
    origin, _ = credit_test.prepare(training, root, load=False)
    selected, _ = credit_test.selection(root / "evaluation", origin)
    if (
        locked != selected
        or locked["models"] != origin
        or publication.load(credit_test.REPORT)["selection"] != sha
    ):
        raise ValueError("Expected exactly the committed choices")
    pairs = preferences.table(training, origin["reference"])
    paths = {k: filtered.chosen(training, root, k) for k in credit.NAMES[:2]}
    paths["preference"] = preferences.chosen(training, root, origin["reference"], pairs)
    codec = text.Encoding("gpt-oss")
    export(dest, paths, head.vocabulary(codec))
    files = {
        "README.md": CARD,
        "settings.json": study.CONFIG,
        "credit.json": credit.CONFIG,
        "selection.json": credit_test.SEAL,
        "results.json": credit_test.REPORT,
    }
    for name, path in paths.items():
        files[f"training/{name}.json"] = path.parent / "fit.json"
    for name, src in files.items():
        (dest / name).parent.mkdir(exist_ok=True)
        (dest / name).write_bytes(src.read_bytes())
    examples = {}
    for raw in traces.gpt(root / "evaluation", next(assess.batches()), origin):
        if raw["index"] != 0:
            continue
        name = credit_test.SLOTS[raw["agent"]]
        if any(len(codec.prompt(v["prompt"])) != v["prediction"]["tokens"] for v in raw["replies"]):
            raise ValueError("Different prompt IDs")
        examples[name] = dict(raw, agent=name)
    atomic_json(dest / "example.json", examples)
    manifest = dest / "manifest.json"
    table = {
        k: dict(sha256=digest(dest / k), bytes=(dest / k).stat().st_size)
        for k in sorted(integrity.head_files(integrity.CREDIT))
    }
    atomic_json(manifest, dict(experiment=integrity.CREDIT, files=table))
    receipt, _, _ = check_bundle(dest, digest(manifest))
    return dict(
        model=receipt,
        settings=credit.PIN,
        selection=sha,
        results=digest(credit_test.REPORT),
        card=digest(CARD),
        models=origin,
        pairs=fingerprint(pairs),
        masks=digest(credit.MASKS),
        sources=study.identity(
            [adapter, decoder, traces, head, filtered, preferences, credit_test]
        ),
        export=digest(Path(__file__)),
    )
