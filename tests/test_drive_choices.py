"""Choose between measured cuts or mountings without consulting any held-out outcomes."""

import copy
import json
import shutil
from dataclasses import asdict

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import cli
from atompile import drive_choices as choices
from atompile.fetch import atomic_json, digest
from nanollm.rival import game
from nanollm.workshop import two_archive as data
from nanollm.workshop import two_drives as study


@pytest.fixture(scope="module")
def fixture():
    # Run the real scheduler with synthetic pass counts, no benchmark measurements.
    parents = list(study.entrants("opening")[:4])
    groups = study.screen(parents)
    survivors = {k: g[:8] for k, g in groups.items()}
    panels, members = [], []
    for i, (stage, n) in enumerate(choices.CASES.items()):
        if i:
            groups = study.adjust(survivors, i - 1)
        tx = data.Tables()
        tx.schedule(stage, groups)
        members.extend(tx.table("members", "train").to_pylist())
        for j, installation in enumerate(game.draw(11, i, count=n)):
            for design, cid in tx.idx.items():
                passed = cid % 9
                panels.append(
                    dict(
                        id=f"{stage}.{j:04}",
                        stage=stage,
                        candidate=cid,
                        installation=asdict(installation),
                        build=dict(zip(choices.FIELDS, design.vector, strict=True)),
                        labels=tx.labels[cid],
                        passed=passed,
                        speed_passed=min(4, passed),
                        torque_passed=max(0, passed - 4),
                        score=(passed + 8 * (passed == 8)) / 16,
                        work_tiebreak=0.0,
                    )
                )
    return dict(panels=panels, members=members)


class Record:
    def __init__(self, source):
        self.data = source
        self.opened = []

    def batches(self, name, split):
        assert split == "train" and name in ("members", "panels")
        self.opened.append(name)
        schema = getattr(data, name.upper())
        yield from pa.Table.from_pylist(self.data[name], schema=schema).to_batches(
            max_chunksize=197
        )


def test_382_matched_choices(fixture):
    db = Record(fixture)
    cfg = game.settings()
    examples = dict(choices.examples(db, cfg))
    assert db.opened == ["panels", "members"]
    assert sum(len(r["decisions"]) for r in examples.values()) == 286 + 8 * 3 * 4
    assert any(len(v["scores"]) == 2 for v in examples.values())
    assert len({r["id"] for r in examples.values()}) == len(examples)
    for q, r in examples.items():
        assert "screen." not in q and "round0" not in q and "passed" not in q
        offered = q.split("\nOptions\n")[1].splitlines()
        assert sorted(offered) == sorted(r["scores"])
        assert r["scores"][r["best"]] == max(r["scores"].values())
        assert r["scores"][r["worst"]] == min(r["scores"].values())
        assert len(r["installations"]) == choices.CASES[r["stage"]]
        hold = json.loads(r["hold"])
        for key, starts in r["starts"].items():
            design = json.loads(key)
            if r["stage"] == "screen":
                assert all(design[k] == hold[k] for k in ("span", "axial", "clock"))
            else:
                assert all(design[k] == hold[k] for k in ("s8_mask", "h16_mask"))
            n = len(starts)
            objective = (
                sum(a + b for a, b, _ in starts) / 8 + sum(a + b == 8 for a, b, _ in starts)
            ) / (2 * n)
            assert r["scores"][key] == objective
    reverse = Record({k: list(reversed(v)) for k, v in fixture.items()})
    assert examples == dict(choices.examples(reverse, cfg))


@pytest.mark.parametrize(
    "damage", ["slot", "draw", "alias", "score", "count", "split", "repeated", "clock", "missing"]
)
def test_reject_unmatched_decisions(fixture, damage):
    values = {k: list(v) for k, v in fixture.items()}
    p = values["panels"]
    m = values["members"]
    p[0] = copy.deepcopy(p[0])
    m[0] = copy.deepcopy(m[0])
    if damage == "slot":
        m.pop()
    if damage == "draw":
        p[0]["installation"]["start"] = (p[0]["installation"]["start"] + 1) % 8
    if damage == "alias":
        m[0]["candidate"] = 9999
    if damage == "score":
        p[0]["score"] = 0.9
    if damage == "count":
        p[0]["speed_passed"] = 5
    if damage == "split":
        p[0]["stage"] = "test"
    if damage == "repeated":
        p.append(p[0])
    if damage == "clock":
        p[0]["build"]["clock"] = 24
    if damage == "missing":
        p.pop()
    with pytest.raises(ValueError):
        list(choices.examples(Record(values), game.settings()))


def test_roles_and_shared_mounting():
    arm = dict(stage="screen", slot=0, lane=4, source="test")
    a = (0, 963, 81.0, 0, 0)
    b = (64, *a[1:])
    choices.compare([arm] * 3, [a, a, b])
    for wrong in (a, (0, 64, 81.0, 0, 0), (64, 963, 81.0, 0, 2)):
        with pytest.raises(ValueError, match="one rotor"):
            choices.compare([arm] * 3, [a, a, wrong])
    with pytest.raises(ValueError, match="both rotor"):
        choices.compare([dict(arm, stage="round0")] * 2, [a, b])
    with pytest.raises(ValueError, match="source machines"):
        choices.compare([arm, dict(arm, lane=3)], [a, b])


def test_export_from_two_tables(tmp_path, monkeypatch, fixture):
    source = tmp_path / "two-drives"
    files, counts = {}, {}
    for name, items in fixture.items():
        file = source / f"data/{name}/train/a.parquet"
        file.parent.mkdir(exist_ok=True, parents=True)
        pq.write_table(pa.Table.from_pylist(items, schema=getattr(data, name.upper())), file)
        files[file.relative_to(source).as_posix()] = dict(
            config=name,
            split="train",
            rows=len(items),
            bytes=file.stat().st_size,
            sha256=digest(file),
        )
        counts[name] = dict(train=len(items))
    (source / "provenance").mkdir()
    for name in ("rivals.json", "catalog.json", "Diamond_Machine_Parts.LICENSE"):
        file = source / "provenance" / name
        shutil.copyfile(data.inputs()[name], file)
        files["provenance/" + name] = dict(bytes=file.stat().st_size, sha256=digest(file))
    manifest = source / "manifest.json"
    atomic_json(manifest, dict(files=files, counts=counts))
    ref = dict(manifest=digest(manifest), revision="a" * 40)
    monkeypatch.setattr(choices.guide, "read", lambda: dict(editions={"two-drives": ref}))
    dest = tmp_path / "choices"
    args = cli.parser().parse_args(["drive-set", str(source), str(dest)])
    cli.run(args)
    with pytest.raises(FileExistsError):
        cli.run(args)

    def lines(key):
        return [json.loads(row) for row in (dest / (key + ".jsonl")).read_text().splitlines()]

    decisions = {r["id"]: r for r in lines("measurements")}
    assert len(decisions) > 200
    sft, preferences = lines("supervised"), lines("preferences")
    assert len(preferences) >= len(sft) > 0
    for e in sft:
        d = decisions[e["id"]]
        winner = e["completion"][0]["content"]
        assert d["scores"][winner] > d["scores"][d["hold"]]
    for e in preferences:
        d = decisions[e["id"]]
        assert d["scores"][e["chosen"][0]["content"]] > d["scores"][e["rejected"][0]["content"]]
    receipt = json.loads((dest / "selection.json").read_text())
    assert receipt["parent"] == ref["manifest"]
    assert receipt["counts"]["preferences"] == len(preferences)
    assert all(digest(dest / f) == v for f, v in receipt["files"].items())
    assert not list(source.rglob("test"))
    monkeypatch.setattr(choices.guide, "read", lambda: dict(editions={}))
    with pytest.raises(ValueError, match="supply"):
        choices.build(source, tmp_path / "missing")
    with pytest.raises(ValueError, match="Different snapshot"):
        choices.build(source, tmp_path / "changed", sha256="f" * 64)
    assert not choices.build(source, tmp_path / "full", minimum=1, sha256=digest(manifest))[
        "counts"
    ]["preferences"]
