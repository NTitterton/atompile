"""Train-only exports compare commands on the same exact installation."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import cli, repair_set
from atompile.fetch import atomic_json, digest


def fixture():
    config = json.loads(Path("configs/rivals.json").read_bytes())
    cfg = config["training"]
    cfg.update(seeds=[42, 43], rounds=4, arms=["local", "direct"])
    config["design"]["start"] = config["design"]["start"][:1]
    data = {
        "format": "rivals-data-v1",
        "fields": ["fault", "driver", "follower", "span", "axial", "clock"],
        "axes": [[0, 5], [0], [0, 59], [0, 1], [0, 3], [0, 15]],
        "split": {"42": "train", "43": "validation"},
    }
    parent = dict(driver=0, follower=0, span=82.35, axial=0.0, clock=1)
    items, labels = {}, {}
    for arm, grades in [("local", [0.50, 0.25, 0.50, 0.75]), ("direct", [0.25, 0.50, 0.50, 0.625])]:
        for i, value in enumerate(grades):
            key = f"42.{arm}.{i:03}.0"
            p = arm == "direct"
            action = "005000059001003015" if p else "005000059000000000"
            items[key] = dict(
                id=key,
                seed=42,
                arm=arm,
                step=i,
                lane=0,
                diagnosis=5,
                choice=1,
                parent=parent,
                input=f"Simulate {i}.",
                output=action,
                installation=dict(start=i),
            )
            after = dict(parent, follower=59)
            if p:
                after.update(span=82.225, axial=-0.75, clock=0)
            labels[key] = dict(
                id=key,
                candidate=1,
                command=action,
                commanded=after,
                score=value,
                parent_score=0.375 if i == 3 else 0.50,
                winner_score=0.99,
            )
    return items, labels, data, config


def snapshot(root):
    decisions, targets, data, config = fixture()
    files, counts = {}, {}

    def add(path, **kw):
        files[path.relative_to(root).as_posix()] = dict(
            bytes=path.stat().st_size, sha256=digest(path), **kw
        )

    source = root / "provenance"
    source.mkdir(parents=True)
    atomic_json(source / "rivals.json", config)
    data["game"] = digest(source / "rivals.json")
    atomic_json(source / "layout.json", data)
    for k in ("catalog.json", "Diamond_Machine_Parts.LICENSE"):
        (source / k).write_text("test")
    for p in source.iterdir():
        add(p)
    for table, examples in [
        ("decisions", list(decisions.values())),
        ("targets", list(targets.values())[::-1]),
    ]:
        n = len(examples)
        counts[table] = {"train": n, "validation": 1}
        # Intentionally omit the validation shards from disk.
        files[f"data/{table}/validation/never.parquet"] = dict(
            config=table, split="validation", rows=1, bytes=1, sha256="a" * 64
        )
        p = root / "data" / table / "train" / "one.parquet"
        p.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(examples), p)
        add(p, config=table, split="train", rows=n)
    atomic_json(root / "manifest.json", dict(files=files, counts=counts))
    return digest(root / "manifest.json")


def test_strict_gains_and_rejections(tmp_path):
    rows = dict(repair_set.pairs(*fixture()))
    assert len(rows) == 4
    assert rows["Simulate 0."]["best"] == "005000000000000000"
    assert rows["Simulate 0."]["worst"] == "005000059001003015"
    assert rows["Simulate 3."]["best"] == "005000059000000000"
    coarse = repair_set.write(tmp_path, rows.items(), 0.25)
    assert coarse["counts"] == dict(
        prompts=4, decisions=8, supervised=1, preferences=1, hold_preferred=0, hold_rejected=1
    )


def test_cli_data_separation_and_partial_download(tmp_path):
    root, dest = tmp_path / "source", tmp_path / "out"
    pin = snapshot(root)
    cli.run(cli.parser().parse_args(["repair-set", str(root), str(dest), "--sha256", pin]))
    with pytest.raises(FileExistsError):
        repair_set.build(root, dest, sha256=pin)
    with pytest.raises(ValueError):
        repair_set.build(root, root / "child", sha256=pin)

    def read(name):
        return [json.loads(line) for line in (dest / name).read_text().splitlines()]

    sft = read("supervised.jsonl")
    pairs = read("preferences.jsonl")
    audit = read("measurements.jsonl")
    assert len(sft) == 1 and len(pairs) == 3 and len(audit) == 4
    assert sft[0]["prompt"] == [{"role": "user", "content": "Simulate 3."}]
    assert sft[0]["completion"] == [{"role": "assistant", "content": "005000059000000000"}]
    assert {r["id"] for r in pairs} == {r["id"] for r in audit if r["preference"]}
    assert all(set(r) == {"prompt", "id", "chosen", "rejected"} for r in pairs)
    assert sum(v["chosen"][0]["content"] == "005000000000000000" for v in pairs) == 2
    assert (dest / "Diamond_Machine_Parts.LICENSE").is_file()
    bad = root / "data/targets/train/one.parquet"
    bad.write_bytes(bad.read_bytes()[:-1])
    with pytest.raises(ValueError):
        repair_set.build(root, tmp_path / "bad", sha256=pin)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("error", ["split", "shift", "prompt", "grade", "control", "missing"])
def test_refuse_incomparable_outcomes(error):
    d, t, layout, cfg = fixture()
    who = next(iter(d))
    if error == "split":
        layout["split"]["43"] = "train"
    if error == "shift":
        t[who]["commanded"]["span"] += 0.1
    if error == "prompt":
        d[who]["installation"]["start"] = 3
    if error == "grade":
        t[who]["score"] = float("nan")
    if error == "control":
        t[who]["parent_score"] = 0.1
    if error == "missing":
        del t[who]
    with pytest.raises(ValueError):
        list(repair_set.pairs(d, t, layout, cfg))
