"""Add an exact example and provenance to the verified experimental adapter."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

from atompile.atlas import referenced
from atompile.curriculum import examples
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.posttrain.text import Encoding


def run(a):
    report = a.reports / f"{a.study}-study.json"
    replay = a.reports / f"{a.study}-replay.json"
    study = json.loads(report.read_bytes())
    check = json.loads(replay.read_bytes())
    lock = a.run / "selection.json"
    choices = a.run / "test-decisions.json.gz"
    export = study["export"]
    target = a.adapter
    if (
        digest(report) != check["source"]
        or digest(lock) != study["selection"]
        or digest(choices) != study["decisions"]["sha256"]
        or export != check["exports"]
        or check.get("disagreements")
        or any(check["totals"][k] for k in ("choices", "top5", "legal"))
        or study["cfg"] != json.loads(lock.read_bytes())["inputs"]["recipe"]["cfg"]
        or check["peft"]["choices"]
    ):
        raise ValueError("Use the original verified experiment")
    if set(export["files"]) != {"adapter_config.json", "adapter_model.safetensors"} or any(
        digest(target / name) != pin for name, pin in export["files"].items()
    ):
        raise ValueError("Different adapter")
    data = Snapshot(a.machines, sha256=study["cfg"]["machines"])
    ds = referenced(data.root, data.files, "data/design/test/drive.parquet")
    r = next(examples([ds]))
    key = f"{export['arm']}.{export['seed']}.selected"
    records = json.loads(gzip.decompress(choices.read_bytes()))[key]
    matches = [v for v in records if v["id"] == r.id]
    if len(matches) != 1 or matches[0]["code"] not in r.actions or r.task != "drive":
        raise ValueError("Missing held-out example")
    codec = Encoding("gpt-oss")
    if codec.revision != json.loads((target / "adapter_config.json").read_bytes())["revision"]:
        raise ValueError("Changed base model")
    sample = dict(
        prompt=r.prompt,
        rendered=codec.render(r.prompt),
        input_ids=codec.prompt(r.prompt),
        menu=r.actions,
        allowed_token_ids=[codec.single(code) for code in r.actions],
        reference=matches[0],
    )
    extras = {
        "README.md": Path(f"cards/{a.study}-head.md"),
        "report.json": report,
        "replay.json": replay,
        "selection.json": lock,
        "settings.json": Path(f"configs/{a.study}-study.json"),
    }
    expected = set(extras) | {"example.json", "manifest.json"} | set(export["files"])
    if (
        not target.is_dir()
        or target.is_symlink()
        or any(
            p.name not in expected or not p.is_file() or p.is_symlink() for p in target.iterdir()
        )
    ):
        raise ValueError("Unexpected file in adapter folder")
    settings = study["cfg"]["protocol"] if a.study == "cycle" else study["cfg"]
    if json.loads(extras["settings.json"].read_bytes()) != settings:
        raise ValueError("Different settings")
    for name, path in extras.items():
        shutil.copyfile(path, target / name)
    atomic_json(target / "example.json", sample)
    receipt = {
        k: dict(bytes=(target / k).stat().st_size, sha256=digest(target / k))
        for k in sorted(expected - {"manifest.json"})
    }
    atomic_json(target / "manifest.json", dict(experiment=study["version"], files=receipt))
    print(digest(target / "manifest.json"), matches[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--study", choices=("placement", "cycle"), default="placement")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--run", type=Path)
    a = p.parse_args()
    a.run = a.run or Path(f"runs/{a.study}-study")
    a.adapter = a.adapter or Path(f"artifacts/experiments/{a.study}-head")
    if any(a.adapter.resolve().is_relative_to(p.resolve()) for p in (a.run, a.machines, a.reports)):
        p.error("Choose a separate adapter folder")
    run(a)
