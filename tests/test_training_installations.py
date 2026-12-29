"""Joining repeated installations should never leak examples or multiply a launch."""

import json
import math
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import cli
from atompile import installations as g
from nanollm.rival.game import Installation
from nanollm.workshop import rebuild_inputs, shim_archive


def site(i=1):
    return Installation(i, 0.0, 0.0, 0.0, 0.0, 0.0)


def label(passes):
    return dict(passed=[1] * passes + [0] * (8 - passes), work=0.25)


def games():
    a = [label(8), label(3), label(5)] * 2
    row = shim_archive.game_row("train", 4, site(), a)
    fine = shim_archive.game_row("resolution", 4, site(), [label(1)] * 6)
    retry = [a[j] for j in (4, 0, 3)] + [label(4)] * 4
    return [
        (g.SHIMS, "train", row["id"], row),
        (g.SHIMS, "resolution", row["id"], fine),
        (g.REPEATS, "train", row["id"], deepcopy(row)),
        (g.REPEATS, "train", row["id"], deepcopy(fine)),
        (g.REPEATS, "train", row["id"], dict(fine, stage="long", id="long.0004")),
        (
            g.REBUILD,
            "train",
            row["id"],
            rebuild_inputs.game_row("train", 4, site(), retry[0], retry),
        ),
    ]


def test_key():
    x = asdict(site())
    k = g.site_key(x)
    assert k == "6f6a76794dc23f78bb5935c75c0210f9f69a346ba54bb0d2b9b47a58a819aa72"
    assert g.fold(k) == 1
    assert g.site_key(dict(reversed(list(x.items())))) == k
    assert g.site_key(dict(x, span=-0.0, pitch=0)) == k
    assert len({g.site_key(dict(x, **{axis: 1e-12})) for axis in g.shim_game.AXES[1:]} | {k}) == 6
    assert g.site_key(asdict(site(2))) != k
    for invalid in (
        dict(x, load=float("nan")),
        dict(x, start=True),
        dict(x, axial=1.001),
        dict(x, value=1.0),
    ):
        with pytest.raises(ValueError):
            g.site_key(invalid)


def test_duplicate_aliases_repeats_and_copies():
    rows, info = g.merge(games())
    assert (info["sites"], info["site_machine_pairs"], info["settings"]) == (1, 7, 13)
    assert (info["actions"], info["reused"], info["aliases"]) == (37, 8, 16)
    assert info["starts"] == 104
    assert len({r["fold"] for r in rows}) == 1
    assert {r["shims_id"] for r in rows} == {"train.0004"}
    assert sum(len(r["origins"]) for r in rows) == info["actions"]
    assert info["aliases"] + info["reused"] + len(rows) == info["actions"]
    for r in rows:
        if len(r["origins"]) == 1:
            assert r["weight"] == pytest.approx(1 / 7)
        else:
            assert r["weight"] == pytest.approx(1 / 21)
    first = rows[0]
    assert [x["move"] for x in first["origins"]] == list("ADADAB")
    assert rows[1]["origins"][-1]["move"] == "start"
    assert rows[1]["passed"] == [1, 1, 1, 0, 0, 0, 0, 0]
    assert rows[3]["passed"] != first["passed"]
    assert rows[3]["maximum_step_fs"] == rows[6]["maximum_step_fs"] == 5.0
    assert rows[3]["pitches"] == 16 and rows[6]["pitches"] == 48
    assert math.fsum(x["weight"] for x in rows) == pytest.approx(1.0)


def test_distinct_sites_with_same_menu():
    raw = games()
    extra = deepcopy(raw[0][-1])
    extra.update(id="train.0005", installation=asdict(site(2)))
    rows, info = g.merge([*raw, (g.SHIMS, "train", "train.0005", extra)])
    assert info["sites"] == 2 and info["settings"] == 16
    sums = Counter()
    for r in rows:
        sums[r["site_key"]] += r["weight"]
    assert len(sums) == 2 and all(math.isclose(v, 1.0) for v in sums.values())


@pytest.mark.parametrize(
    "key,value",
    [
        ("work", [0.25, 0.27] + [0.25] * 4),
        ("passed", [[1] * 7 + [2]] * 6),
        ("score", [0.2] * 6),
        ("candidate", [0, 1, 2, 1, 1, 2]),
        ("candidate", [0, 1]),
        ("installation", asdict(site(2))),
    ],
)
def test_shared_simulation_disagreement(key, value):
    raw = games()
    raw[2][-1][key] = value
    with pytest.raises(ValueError):
        g.merge(raw)


def test_repeated_identity():
    raw = games()
    with pytest.raises(ValueError, match="Duplicated game"):
        g.merge([raw[0], raw[0]])
    with pytest.raises(ValueError, match="do not agree"):
        g.merge([raw[0], (g.SHIMS, "train", "train.3333", raw[0][-1])])
    with pytest.raises(ValueError, match="Missing training"):
        g.merge([])


def test_export_metadata_and_no_overwrite(tmp_path, monkeypatch):
    db = {g.SHIMS: SimpleNamespace(sha256="c" * 64)}
    monkeypatch.setattr(g, "sources", lambda _: games()[:1])
    data, info = g.collect(db)
    path = tmp_path / "clean" / "installations.parquet"
    g.export(data, path)
    out = pq.ParquetFile(path).read(use_threads=False)
    assert json.loads(out.schema.metadata[b"atompile"]) == info
    assert info["manifests"] == {g.SHIMS: "c" * 64}
    assert out.to_pylist() == data.to_pylist()
    assert not {"feedback", "prompt", "decision", "logits", "stage"}.intersection(out.column_names)
    assert "test_sites" not in info
    with pytest.raises(FileExistsError):
        g.export(data, path)
    target = tmp_path / "link"
    target.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        g.export(data, target)
    with pytest.raises(ValueError):
        g.collect({})


def test_holdout_projection(monkeypatch):
    empty = SimpleNamespace(sha256="a" * 64)
    monkeypatch.setattr(g, "sources", lambda _: games()[:1])
    monkeypatch.setattr(g.shim_results, "SIZES", dict(test=2, refine=1))
    sites = [2, 3, 2]

    class Db:
        sha256 = empty.sha256

        def batches(self, table, split, *, columns):
            assert (table, split) == ("games", "test")
            assert columns == ["id", "stage", "installation"]
            records = []
            for id_, j in zip(("test.0000", "test.0001", "refine.0000"), sites, strict=True):
                records.append(dict(id=id_, stage=id_.split(".")[0], installation=asdict(site(j))))
            yield from pa.Table.from_pylist(records).to_batches(max_chunksize=1)

    db = {g.SHIMS: Db()}
    _, info = g.collect(db, check_tests=True)
    assert info["test_sites"] == {g.SHIMS: 2}
    sites[:] = [1, 2, 1]
    # Reading the training games alone is independent of any holdout.
    assert "test_sites" not in g.collect(db)[1]
    with pytest.raises(ValueError, match="Test installation"):
        g.collect(db, check_tests=True)
    sites[:] = [2, 3, 3]
    with pytest.raises(ValueError, match="Repeat"):
        g.holdouts(db[g.SHIMS], g.SHIMS)
    sites[:] = [2, 2, 2]
    with pytest.raises(ValueError, match="duplicated"):
        g.holdouts(db[g.SHIMS], g.SHIMS)


def test_download_guard_is_global_and_train_only(monkeypatch, tmp_path):
    wanted = g.selection(repeats=True, rebuild=True)
    assert sum(len(v) for v in wanted.values()) == 4
    assert all(s != "test" for items in wanted.values() for _, s in items)
    assert (
        sum(len(v) for v in g.selection(repeats=True, rebuild=True, check_tests=True).values()) == 6
    )
    records = {}
    for name, tables in wanted.items():
        records[name] = dict(
            manifest_bytes=100,
            other_bytes=100,
            manifest="b" * 64,
            tables=[dict(config=k, split=s, parts=[[1, 300000]]) for k, s in tables],
        )
    seen = {}
    monkeypatch.setattr(g.guide, "read", lambda: dict(editions=records))
    monkeypatch.setattr(g.tables, "obtain", lambda name, tables, **kw: seen.update({name: tables}))
    monkeypatch.setattr(g, "Snapshot", lambda path, sha256: SimpleNamespace(sha256=sha256))
    monkeypatch.setattr(g, "sources", lambda _: games())
    with pytest.raises(ValueError, match="1200600"):
        g.read(tmp_path, repeats=True, rebuild=True, download=True, limit_mb=1)
    assert not seen
    result, _ = g.read(tmp_path, repeats=True, rebuild=True, download=True, limit_mb=2)
    assert seen == wanted and result.num_rows == 13
    del records[g.REBUILD]
    with pytest.raises(ValueError, match="installed table guide"):
        g.read(tmp_path, rebuild=True)


def test_cli_reports_training_only(tmp_path, monkeypatch, capsys):
    def fake(root, **kw):
        assert not kw["check_tests"] and root == tmp_path
        assert kw["repeats"] and not kw["rebuild"]
        return None, {"starts": 8}

    monkeypatch.setattr(g, "read", fake)
    cli.run(
        cli.parser().parse_args(["installations", "--repeats", "--json", "--root", str(tmp_path)])
    )
    assert json.loads(capsys.readouterr().out) == dict(starts=8)


def test_published_groups():
    wanted = g.selection(check_tests=True)
    root = Path("artifacts/tables")
    if any(
        not (root / k / "data" / a / b).exists() for k, pairs in wanted.items() for a, b in pairs
    ):
        pytest.skip("Retrieve the three Shims game tables")
    table, stats = g.read(root, check_tests=True)
    assert stats["starts"] == 79272 and stats["site_machine_pairs"] == 9147
    assert stats["test_sites"] == {"shims": 256}
    assert stats["sites_by_fold"] == [273, 318, 326, 301, 318]
    assert len(table) == 9909
    assert sum(len(items) for items in table["origins"].to_pylist()) == 9984
