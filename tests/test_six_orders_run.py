"""Exercise scoring without a language model. Use public practice data as controls."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from atompile import six_orders as api
from atompile.fetch import digest
from nanollm.workshop import six_orders as worker


def test_control_predictions():
    cfg = api.config()
    rows = api.questions()
    items = api.s.load(api.before.KEY, cfg["sources"][str(api.before.KEY)])
    answers = {r["id"]: api.s.best(r)[0] for r in items}
    logits = [
        [1.0 if (j + row["order"]) % 6 == answers[row["id"]] else 0.0 for j in api.ORDERS]
        for row in rows
    ]
    result, details = api.read_player(items, rows, "base", logits)
    for k, v in result["events"].items():
        assert v["same_option"] == api.s.COUNT[k]
        assert v["constant_letter"] == 0 and v["top_ties"] == 0
        assert v["by_order"] == [v["pooled"]] * 6
        assert v["versus_original"]["ties"] == v["cases"]
        assert len(details[k]) == v["cases"]
    assert result["forecast"]["pooled"]["accuracy"] == 1
    assert len(worker.part(rows, 0)) == 768


def test_same_letter_forecast():
    cfg = api.config()
    rows = api.questions()
    items = api.s.load(api.before.KEY, cfg["sources"][str(api.before.KEY)])
    logits = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * len(rows)
    result, _ = api.read_player(items, rows, "base", logits)
    forecast = result["forecast"]
    assert [r["pass_recall"] for r in forecast["individual"]] == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert result["events"]["forecast"]["top_ties"] == 96
    assert forecast["pooled"]["balanced_accuracy"] == 0.5
    assert forecast["pooled"]["brier"] == pytest.approx(
        (72 * (5 / 6) ** 2 + 24 * (1 / 6) ** 2) / 96
    )


def test_two_passes(tmp_path):
    plan = dict(plans=[dict(orders=list(g)) for g in api.GROUPS])
    args = SimpleNamespace(output=tmp_path)
    runs = [[], []]
    for k in (0, 1):
        folder = worker.directory(args, k)
        folder.mkdir()
        order = list(range(3))
        for j in order[::-1] if k else order:
            scores = {p: [[float(j)] * 6] * 768 for p in api.first.POLICIES}
            run = dict(
                traversal=k,
                group=j,
                inputs=api.first.sha(api.first.encode(plan["plans"][j])),
                scores=api.first.sha(api.first.encode(scores)),
                prefix=dict(sha256="0" * 64),
                seconds=0.25,
            )
            runs[k].append(run)
            worker.file(folder, j).write_bytes(api.first.encode(dict(run=run, scores=scores)))
    _, data, received = worker.collect(args, plan)
    assert received == runs
    for field, value in (
        ("prefix", dict(sha256="1" * 64)),
        ("inputs", "2" * 64),
        ("seconds", 0),
        ("scores", "3" * 64),
        ("traversal", 0),
        ("group", 0),
    ):
        changed = deepcopy(runs)
        changed[1][0][field] = value
        with pytest.raises(ValueError):
            api.check_runs(changed, plan, data)
    data["scores"]["base"][0] = [1.0] * 6
    with pytest.raises(ValueError):
        api.check_runs(runs, plan, data)
    (tmp_path / "extra").touch()
    with pytest.raises(ValueError):
        worker.collect(args, plan)


def test_saved_inputs():
    if not api.PLAN.exists():
        pytest.skip("Awaiting verified tokenizer inputs")
    meta = api.guide(api.config())
    assert meta["worker"] == digest(worker.Path(worker.__file__))
    assert sum(p["tokens"]["tokens"] for p in meta["plans"]) == 725940


def test_saved_predictions():
    if not api.REPORT.exists():
        pytest.skip("Awaiting measurements")
    rows, data = api.load(digest(api.REPORT))
    assert len(data["ids"]) == len(rows) == 2304
    assert len(data["scores"]) == 28
    proof = api.s.parse(api.REPORT.read_bytes())
    assert proof["controls"] == 112896 and proof["logits"] == 387072
    for name, panel in data["scores"].items():
        votes = api.pooled(panel)
        assert api.first.sha(api.submitted(name, votes, rows)) == proof["submissions"][name]


def test_saved_results():
    if not api.OUT.exists():
        pytest.skip("Awaiting the score record")
    result = api.grade(digest(api.REPORT))
    assert api.OUT.read_bytes() == api.first.encode(result) + b"\n"
    assert (
        result["primary"]["pooled"]
        == result["players"]["base"]["forecast"]["pooled"]["balanced_accuracy"]
    )
