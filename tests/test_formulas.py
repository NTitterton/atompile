"""Audit reduced composition accounting and the interpretation of chemical transfer."""

import csv
import importlib
import json
from pathlib import Path

import pyarrow as pa
import pytest

from atompile.fetch import digest
from atompile.lookup import reduced
from atompile.tasks import split_for


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return tuple(
        importlib.import_module(n) for n in ("formulas", "formula_counts", "science_transfer")
    )


def batch(key, is_audit=False, role=None):
    return pa.record_batch(
        dict(
            group=[key, key],
            composition_split=[role or split_for(key)] * 2,
            first=[True, False],
            in_audit=[is_audit] * 2,
            n_atoms=[4, 4],
            has_forces=[False, True],
        )
    )


def test_same_formula_distinct_labels_and_exclusion(modules):
    f, _, _ = modules
    rows = {p: {} for p in f.PARTS}
    c = reduced("C4")
    f.physical(batch(c), False, rows)
    f.physical(batch(c), False, rows)
    f.physical(batch(c, True), True, rows)
    f.questions(pa.record_batch({"group": [c], "split": ["train"]}), "train", rows["train"], 4)
    assert rows["train"][c] == [4, 2, 16, 2, 1, 0, 0]
    assert rows["audit"][c] == [2, 1, 8, 1, 0, 0, 0]
    with pytest.raises(ValueError, match="audit"):
        f.physical(batch(c, True), False, rows)
    with pytest.raises(ValueError, match="partition"):
        f.physical(batch(c, role="test"), False, rows)
    with pytest.raises(ValueError, match="absent"):
        f.questions(pa.record_batch({"group": [c], "split": ["test"]}), "test", rows["test"], 4)


def test_effective_groups_and_half(modules):
    f, _, _ = modules
    x = f.concentration(["A", "B", "C", "D"], [0, 1, 2, 3])
    assert x["groups"] == 3 and x["groups_for_half"] == 1
    assert x["sum_of_squares"] == 14 and x["singletons"] == 1
    assert x["effective_groups"] == round(36 / 14, 5) and x["largest"] == "D"
    assert f.concentration(["A", "B", "C"], [1, 1, 1])["groups_for_half"] == 2
    assert f.concentration(["A", "B"], [0, 0]) == dict(groups=0, total=0)
    with pytest.raises(ValueError):
        f.concentration(["X"], [-1])


def test_counts_and_verified_query(modules, tmp_path):
    f, query, _ = modules
    rows = {p: {} for p in f.PARTS}
    for formula in ("C4", "C2H2", "H2C", "CH3", "CH4", "H2O"):
        k = reduced(formula)
        f.physical(batch(k), False, rows)
    f.physical(batch(reduced("C"), True), True, rows)
    report = f.analyze(rows)
    assert report["train"]["formulas"]["frames"]["groups"] == 4
    assert report["test"]["systems"]["frames"]["in_train_frames"] == dict(groups=1, rows=2)
    assert report["validation"]["systems"]["frames"]["in_train_frames"]["rows"] == 0
    pin = f.export(rows, tmp_path)
    path = tmp_path / f.FILENAME
    carbon = query.find(path, pin, ["C6H6", "CH3", "CH", "C", "CH"])
    assert len(carbon) == 16
    assert carbon[0]["frames"] == carbon[8]["frames"] == 2
    assert carbon[15]["split"] == "audit" and carbon[15]["frames"] == 2
    all_hc = query.find(path, pin, ["CH6"], True)
    assert all_hc[0]["frames"] == 6 and all_hc[0]["formulas"] == 3
    assert all_hc[2]["frames"] == 2
    assert not any(r["frames"] for r in query.find(path, pin, ["Cl"]))
    with pytest.raises(ValueError, match="verified formula"):
        query.find(path, "0" * 64, ["C"])


def test_visible_tasks_and_systems(modules):
    f, _, s = modules
    hc = f.system(reduced("CH3"))
    assert hc == f.system(reduced("C3H4")) != f.system(reduced("CHN"))
    freq = {(hc, "force"): 1}
    row = dict(group=reduced("CH3"), task="force")
    assert s.category(freq, {hc}, row) == "same_task"
    assert s.category(freq, {hc}, dict(row, task="angle")) == "other_task"
    assert s.category(freq, {hc}, dict(row, group=reduced("BN"))) == "new_system"
    test = dict(id="a", group=reduced("C"), task="force")
    with pytest.raises(ValueError, match="shared"):
        s.build([test], freq, set(), {test["group"]})


def test_released_breakdown_agrees_with_other_reports():
    paths = Path("reports")
    stats = json.loads((paths / "formulas.json").read_text())
    transfer = json.loads((paths / "science-transfer.json").read_text())
    science = json.loads((paths / "science-sources.json").read_text())
    physical = json.loads((paths / "geometry-index.json").read_text())
    assert stats["snapshot"] == transfer["snapshot"]
    splits = stats["splits"]
    for key in ["frames", "distinct"]:
        assert sum(p["formulas"][key]["total"] for p in splits.values()) == physical["totals"][key]
    assert sum(p["formulas"]["aligned"]["total"] for p in splits.values()) == 2955770
    for key, model in [("placement", "placement_fitting"), ("local_force", "force_fitting")]:
        assert splits["train"]["formulas"][key]["groups"] == science[model]["compositions"]
        assert splits["train"]["formulas"][key]["total"] == science[model]["questions"]
    exposure = transfer["exposure"]
    train = splits["train"]["systems"]["placement"]
    test = splits["test"]["systems"]["placement"]
    assert train["groups"] == transfer["training_systems"]
    assert test["groups"] == transfer["test"]["systems"]
    assert (
        test["in_train_same_field"]["rows"] == test["total"] - exposure["new_system"]["questions"]
    )
    assert transfer["csv_sha256"] == digest(paths / "science-transfer.csv")
    with (paths / "science-transfer.csv").open() as fh:
        data = list(csv.DictReader(fh))
    assert len(data) == len({(r["task"], r["exposure"]) for r in data}) == 24
    for k in ("questions", "pretrained", "supervised", "self_play"):
        assert sum(int(r[k]) for r in data) == transfer["test"][k]
