"""A complete control group and the three separately ranked finalist pools."""

from copy import deepcopy

import pytest

from atompile import second_ballot as g
from atompile.fetch import digest

e = g.e


def artificial():
    # All scores in this fixture are from the earlier controls. Only the group labels
    # and carbon keys are artificial. They allow a CPU rehearsal before the new search.
    prior, schedules = g.m.locked(g.q.SCHEDULE)
    rows = []
    groups = {}
    initial = {}
    for j, (parent, n) in enumerate(e.groups()):
        key = e.key(parent, n)
        names = []
        for i in range(e.KEEP):
            idx = j * e.KEEP + i
            carbon = f"{idx:012x}" + "0" * 52
            name = "second-" + carbon[:12]
            case = dict(
                name=name,
                margin=-i,
                carbon_sha256=carbon,
                loss=n,
                visit=[int(i > 0), i],
                mass_mDa=e.formula(n)[3],
                ancestor=carbon,
                k_A2=[200] * 4,
            )
            if not i:
                initial[key] = case
            names.append(name)
            rows.append(dict(**case, inputs=prior["evaluation"][idx]["inputs"]))
        groups[key] = names
    pred = g.m.checked(g.p.PRED, schedules["inputs"][str(g.p.PRED)])
    prior_data = g.c.unpack(g.c.read_archive(pred["archive"]))
    _, indices, controls = g.q.deck(rows, prior["evaluation"])
    panel = dict(
        search="practice",
        cases=rows,
        index=indices,
        control=controls,
        groups=groups,
        initial=initial,
        sources={},
    )
    tape = g.t.pack({k: v[:256] for k, v in prior_data.items()})
    return panel, tape, pred["decisions"]


def fixture(panel, tape, doc, pin):
    ref = g.controls.history(doc)
    _, ids, archive, carried, _ = ref
    groups = dict(
        version="sign-groups-1",
        study=g.STUDY,
        code=g.controls.source(),
        historical=g.c.stamp(archive["0"]),
        mixed=g.t.stamp(tape),
        controls=ids,
        shared=["c" * 64 for _ in ids],
        prefix=carried,
    )
    runs = [
        dict(
            prefix=dict(plan=g.t.context(pin, doc), sha256="f" * 64, seconds=1),
            order=g.c.order(rev),
            raw=g.t.stamp(tape),
            seconds=carried["seconds"] + 3,
            groups=groups,
        )
        for rev in (False, True)
    ]
    proof = g.controls.bind(g.STUDY, pin, doc, tape, tape, runs, ref)
    receipt = dict(g.receipt(pin, doc, tape, runs), controls=g.t.stamp(proof))
    assert receipt["cases"] == len(panel["cases"])
    return receipt, proof


def test_controls(tmp_path):
    panel, tape, expected = artificial()
    doc = dict(panel=panel, revision="r", tokenizer="t", microbatch=4, final_batch=16, tokens={})
    pin = "0" * 64
    result, proof = fixture(panel, tape, doc, pin)
    assert g.validate(pin, doc, result, proof)["changed"] == 0
    assert proof["original_group"] == 116736 and proof["retained"] == 58368
    assert 3 <= len(result["jobs"]) <= 18
    assert result["checked"] == 19456 and result["scores"] == 77824
    assert set(result["tickets"]) == {"minus-7", "minus-10", "minus-14"}
    for field in ("probabilities", "inspection"):
        for k, v in expected[field].items():
            assert result["forecasts"][field][k] == v[:48]
    for name, item in (("votes.json", result), ("controls.json", proof)):
        p = tmp_path / name
        g.t.record(p, item, False)
        g.t.record(p, item, True)
        assert digest(p) == g.t.stamp(item)
    altered = deepcopy(result)
    altered["controls"] = "d" * 64
    with pytest.raises(ValueError):
        g.validate(pin, doc, altered, proof)
    with pytest.raises(ValueError):
        g.validate(pin, doc, result, dict(proof, retained=0))


def test_nominations():
    panel, _, _ = artificial()
    table = [[0.2] * 8 for _ in panel["cases"]]
    table[0] = [1.0] * 7 + [0.0]
    table[1] = [0.5] * 8
    table[2] = [0.5] * 7 + [1.0]
    table[3] = table[2]
    data = dict(
        probabilities={k: table for k in g.m.FORECASTS},
        signs=list(g.p.LABELS),
        names=[r["name"] for r in panel["cases"]],
    )
    result = g.nominations(panel, data)
    assert len(result["jobs"]) == 4
    first = "minus-7"
    assert result["tickets"][first]["spring"] == data["names"][0]
    assert result["tickets"][first]["base"] == data["names"][2]
    assert result["orders"][first]["base"][:3] == [data["names"][j] for j in (2, 3, 1)]
    assert result["orders"][first]["base"][-1] == data["names"][0]
    assert result["tickets"]["minus-10"]["league"] == data["names"][16]
    for reason in ("same", "reverse", "loss", "id", "initial"):
        trial = deepcopy(panel)
        if reason == "same":
            trial["groups"][first][1] = data["names"][0]
        if reason == "reverse":
            trial["groups"][first].reverse()
        if reason == "loss":
            trial["cases"][1]["loss"] = 14
        if reason == "id":
            trial["cases"][1]["carbon_sha256"] = "c" * 64
        if reason == "initial":
            trial["initial"][first]["visit"] = [1, 0]
        with pytest.raises(ValueError):
            g.nominations(trial, data)
    h = "e" * 64
    trial = deepcopy(panel)
    trial["initial"][first] = dict(
        panel["initial"][first], carbon_sha256=h, name="second-" + h[:12], margin=-100
    )
    assert len(g.nominations(trial, data)["jobs"]) == 5


def test_registered_finalists():
    if not e.SEARCH.is_file():
        pytest.skip("Awaiting the public spring search")
    doc = e.locked(digest(e.SEARCH))
    panel, batch = g.inputs(digest(e.SEARCH))
    assert len(panel["cases"]) <= 48 and len(batch) == 64 and len(panel["control"]) >= 16
    for row in panel["cases"]:
        job = doc["jobs"][row["name"]]
        assert row["mass_mDa"] == row["inputs"]["mass_mDa"] == e.formula(job["loss"])[-1]
        assert row["inputs"]["estimate_udeg"] == [
            round(job["angles_mdeg"][k] * 1000) for k in g.p.LABELS
        ]
        assert "targets" not in row and "removed" not in row


def test_registered_tokens():
    if not e.QUESTIONS.is_file():
        pytest.skip("Awaiting the prompt receipt")
    a = g.board(digest(e.QUESTIONS))
    assert a["tokens"]["rows"] == 256 and a["tokens"]["tokens"] == 65280


def test_filed_tickets():
    if not e.CHOICES.is_file():
        pytest.skip("Awaiting the new scores")
    panel, vote = g.locked(digest(e.QUESTIONS), digest(e.CHOICES))
    assert vote["scores"] == 77824 and vote["checked"] == 1216 * len(panel["control"])
    assert vote["controls"] == digest(g.CONTROL)
    assert set(vote["jobs"]) == {v for t in vote["tickets"].values() for v in t.values()}
    for k, t in vote["tickets"].items():
        assert set(t) == set(g.METHODS)
        assert t["initial"] == panel["initial"][k]["name"]
        assert t["spring"] == panel["groups"][k][0]
