"""Matched budget, stopping condition, prompt selection and loss replay."""

from copy import deepcopy
from hashlib import sha256

import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import outer_training as t  # noqa: E402

o, p, d = t.o, t.p, t.d


def digest(x):
    return sha256(repr(x).encode()).hexdigest()


def stub(view):
    plan = dict(
        protocol=o.PIN,
        view=view,
        condition=dict(proceed=True),
        prompts=digest("token"),
        questions=digest("test"),
        parameters_per_player=t.fit.PARAMETERS,
    )
    blocks = {
        str(seed): {
            stage: dict(adapters={k: digest((view, seed, stage, k)) for k in p.ROLES})
            for stage in p.STAGES
        }
        for seed in p.SEEDS
    }
    return dict(
        plan=plan,
        version=o.VERSION,
        steps=5040,
        rows=80640,
        adapters=18,
        error=1e-14,
        gradient_error=1e-13,
        run=dict(job=dict(neutral=digest(view)), seeds=blocks),
    )


def test_two_distinct_fits():
    entries = {v: stub(v) for v in o.VIEWS}
    doc = t.pair(entries)
    assert doc["steps"] == 10080 and doc["rows"] == 161280 and doc["adapters"] == 36
    with pytest.raises(ValueError):
        t.pair({"masked": entries["masked"]})
    for field, value in [
        ("steps", 5041),
        ("rows", 80648),
        ("adapters", 19),
        ("error", float("nan")),
        ("gradient_error", 0.0001),
    ]:
        bad = deepcopy(entries)
        bad["visible"][field] = value
        with pytest.raises(ValueError):
            t.pair(bad)
    for field, value in [
        ("protocol", ""),
        ("view", "visible"),
        ("prompts", "x"),
        ("condition", dict(proceed=False)),
    ]:
        bad = deepcopy(entries)
        bad["masked"]["plan"][field] = value
        with pytest.raises(ValueError):
            t.pair(bad)
    for key in ["seeds", "job"]:
        bad = deepcopy(entries)
        bad["visible"]["run"][key] = entries["masked"]["run"][key]
        with pytest.raises(ValueError):
            t.pair(bad)


def test_rule_precedes_model_access(monkeypatch, tmp_path):
    monkeypatch.setattr(o, "gate", lambda pin: dict(proceed=False))
    with pytest.raises(ValueError, match="Suspend"):
        t.manifest("visible", None, None, None, tmp_path)
    assert not any(tmp_path.iterdir())


def test_workdirs(tmp_path):
    left, right = t.workdirs(tmp_path, "masked")
    assert left != right and left.parent == right.parent == tmp_path / "masked"
    with pytest.raises(ValueError):
        t.workdirs(tmp_path, "other")
    (tmp_path / "visible").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        t.workdirs(tmp_path, "visible")


def test_ticket_and_misassigned_groups():
    if not o.TOKENS.exists():
        pytest.skip("Pending full prompt record")
    entry = d.read(o.TOKENS, o.digest(o.TOKENS))

    def read(ticket):
        return t.validate_ticket(ticket, "masked", entry["questions"], entry["tokenizer"])

    assert read(entry) == entry["groups"]["masked"]
    for field, value in [("part", 3), ("view", "masked"), ("mode", "train"), ("protocol", p.PIN)]:
        bad = deepcopy(entry)
        bad["groups"]["visible"]["test"]["0"][field] = value
        with pytest.raises(ValueError):
            read(bad)
    bad = deepcopy(entry)
    bad["changes"]["train-0"][1] = 190
    with pytest.raises(ValueError):
        read(bad)


def test_public_fit():
    if not o.FIT.exists():
        pytest.skip("Requires both training runs")
    receipt = d.read(o.FIT, o.digest(o.FIT))
    assert t.pair(receipt["views"]) == receipt
    assert receipt["condition"] == o.gate(receipt["condition"]["fine"])
    for view, item in receipt["views"].items():
        assert item["plan"]["view"] == view and item["plan"]["source"] == t.source()
        for checks in item["checks"].values():
            assert set(checks) == set(p.STAGES) | {"reference"}
            assert sum(checks[k]["steps"] for k in p.STAGES) == 1680
