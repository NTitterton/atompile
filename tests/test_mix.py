import hashlib
import json
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import cli, mix, sft
from atompile.fetch import atomic_json, digest
from atompile.release import Package


def entry(text, task="force", source="A", answer="A"):
    return sft.conversation(
        hashlib.sha256(text.encode()).hexdigest(), task, "group", source, text, answer
    )


def edition(root, groups, *, partition=10, split="train"):
    package = Package(root)
    tmp = root.parent / "table.parquet"
    counts = {}
    for family, rows in groups.items():
        counts[family] = {
            "tasks": Counter(row["task"] for row in rows),
            "sources": Counter(row["source"] for row in rows),
        }
        for i in range(0, len(rows), partition):
            pq.write_table(pa.Table.from_pylist(rows[i : i + partition], schema=sft.SCHEMA), tmp)
            package.table(family, split, tmp, key=f"{i:04d}.parquet")
    side = root.parent / "notice"
    atomic_json(side, dict(version="atompile-sft-v1", groups=counts, parent="4" * 64))
    for name in ("edition.json", "catalog.json", "Diamond_Machine_Parts.LICENSE"):
        package.add(side, "provenance/" + name)
    atomic_json(root / "manifest.json", dict(files=package.files, counts=package.totals))
    return root


def read(root):
    return [json.loads(row) for row in (root / "train.jsonl").read_bytes().splitlines()]


def test_balance_seed_capacity_and_repartition(tmp_path, capsys):
    raw = [entry(f"Force {i} Å?", source=s) for i, s in enumerate("AB" * 30 + "C")]
    raw.extend(entry(str(i), "energy") for i in range(4))
    root = edition(tmp_path / "sft", {"science": raw})
    first = tmp_path / "first"
    pin = digest(root / "manifest.json")
    cli.run(
        cli.parser().parse_args(["mix", str(root), str(first), "--per-task", "11", "--sha256", pin])
    )
    info = json.loads(capsys.readouterr().out)
    assert info["selected"] == 15 and info["available"] == 65
    assert info["sha256"] == digest(first / "train.jsonl")
    rows = read(first)
    assert len({r["id"] for r in rows}) == 15
    assert Counter(r["source"] for r in rows if r["task"] == "force") == {"A": 5, "B": 5, "C": 1}
    assert all(r["assembly_key"] is None and r["family"] == "science" for r in rows)
    by_id = {r["id"]: r for r in raw}
    for row in rows:
        assert all(row[k] == v for k, v in by_id[row["id"]].items())
    other = edition(tmp_path / "reordered", {"science": raw[::-1]}, partition=4)
    assert mix.build(other, tmp_path / "same", per_task=11)["sha256"] == info["sha256"]
    assert mix.build(other, tmp_path / "new", per_task=11, seed=1)["sha256"] != info["sha256"]
    larger = tmp_path / "large"
    mix.build(other, larger, per_task=14)
    assert {r["id"] for r in rows} < {r["id"] for r in read(larger)}


def assemblies():
    variants = {k: [] for k in ("machines", "library", "powered")}
    menu = [f"{k:03d} 100 204 303 400" for k in range(16)]
    for i in range(13):
        base = f"Choose the best assembly at load {i}."
        for family, question in [
            ("machines", base),
            ("library", base + "\nThe driver maintains the requested speed..."),
            ("powered", base + "\nThe speed above is a target."),
        ]:
            if family != "machines":
                question += "\nChoose one complete program from this list.\n" + "\n".join(menu)
            answer = menu[1 if family == "powered" else 0]
            variants[family].append(entry(question, "assembly", "moore", answer))
    return variants


def test_same_installation_three_versions(tmp_path):
    groups = assemblies()
    groups["library"].reverse()
    result = mix.build(edition(tmp_path / "sft", groups), tmp_path / "data", per_task=5)
    assert result["selected"] == 15
    assert result["assembly_requests"] == result["different_motor_targets"] == 5
    counts = Counter(r["assembly_key"] for r in read(tmp_path / "data"))
    assert set(counts.values()) == {3} and None not in counts
    groups["powered"].pop()
    with pytest.raises(ValueError, match="different requests"):
        mix.build(edition(tmp_path / "broken", groups), tmp_path / "fail", per_task=5)
    assert not (tmp_path / "fail").exists()


@pytest.mark.parametrize("damage", ["duplicate", "bytes", "test", "pin", "menu"])
def test_untrusted_input(tmp_path, damage):
    groups = assemblies()
    if damage == "duplicate":
        groups["machines"].append(groups["machines"][0])
    if damage == "menu":
        groups["library"][0]["completion"][0]["content"] = "000 100 204 300 400"
    root = edition(tmp_path / "sft", groups, split="test" if damage == "test" else "train")
    if damage == "bytes":
        next(root.rglob("*.parquet")).write_bytes(b"changed")
    with pytest.raises(ValueError):
        mix.build(
            root, tmp_path / "copy", per_task=15, sha256="a" * 64 if damage == "pin" else None
        )
    assert not (tmp_path / "copy").exists()


def test_reject_invalid_target_and_cap(tmp_path):
    root = edition(tmp_path / "sft", {"science": [entry("Example")]})
    with pytest.raises(ValueError, match="outside"):
        mix.build(root, root / "new", per_task=1)
    with pytest.raises(FileExistsError):
        mix.build(root, tmp_path, per_task=1)
    for limit in [0, -1, True, 2.5]:
        with pytest.raises(ValueError, match="positive"):
            mix.build(root, tmp_path / "bad", per_task=limit)
