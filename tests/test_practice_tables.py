"""Use one practice split at a time, with no report files or trained weights."""

import pyarrow as pa
import pytest

from atompile import practice_tables as m


class Partial:
    def __init__(self, name, split, rows, **args):
        self.expected = (name, split, args)
        self.rows = rows

    def batches(self, name, split, **args):
        assert (name, split, args) == self.expected
        yield from pa.Table.from_pylist(self.rows).to_batches(max_chunksize=31)


@pytest.mark.parametrize("view", m.scorer.ORDERS)
def test_prompts_only(view):
    rows = [q for q in m.packet.questions() if q["view"] == view]
    db = Partial("questions", view, rows)
    assert m.questions(db, view) == rows
    assert list(m.ids(view)) == [(q["event"], q["id"]) for q in rows]
    rows[0] = dict(rows[0], prompt="altered")
    with pytest.raises(ValueError, match="prompt"):
        m.questions(db, view)


def test_none_counts_only_when_every_option_fails():
    q = dict(
        id="output.000",
        event="output",
        rule=1,
        choices=[
            dict(none=False, qualified=False, action="gear", mass_mDa=123456, rank=None)
            for i in range(6)
        ],
    )
    q["choices"][3] = dict(none=True, qualified=False, rank=None, action="none")
    assert m.answer(q)["original"] == ["D"]
    assert m.answer(q)["rotated"] == ["A"]
    assert m.option(q, 3)["mass_Da"] is None
    assert m.option(q, 0)["mass_Da"] == 123.456
    for i in (0, 1):
        q["choices"][i].update(qualified=True, rank=[-1000], floor_pN_nm=1000)
    assert m.answer(q)["original"] == ["A", "B"]
    assert m.answer(q)["rotated"] == ["D", "E"]
    assert m.option(q, 0)["floor_pN_nm"] == 1000
    assert not m.option(q, 3)["optimal"]


def test_forecast_is_not_rotated():
    item = dict(
        id="forecast.000",
        event="forecast",
        rule=0,
        truth=2,
        choices=[dict(action=[i]) for i in range(6)],
    )
    assert m.answer(item)["rotated"] == []
    assert m.option(item, 2)["rotated"] is None
    assert m.option(item, 2)["optimal"]
    assert m.option(item, 2)["qualified"] is None


def test_one_policy_shard_per_view():
    assert len(set(m.PLAYERS)) == 29
    for view in m.N:
        assert [m.window(p, view) for p in m.PLAYERS] == [
            dict(offset=i * m.N[view], take=m.N[view]) for i in range(29)
        ]
    with pytest.raises(ValueError):
        m.window("best")
    with pytest.raises(ValueError):
        m.window("inkling", "test")


@pytest.mark.parametrize("view", m.scorer.ORDERS)
def test_submission_uses_displayed_letter(view):
    rows = [
        m.decision("base", view, t, uid, [0.0, 2.0, 2.0, 1.0, 0.0, 0.0]) for t, uid in m.ids(view)
    ]
    db = Partial("decisions", view, rows, **m.window("base", view))
    data = m.replies(db, "base", view).splitlines()
    assert m.scorer.parse(data[0]) == dict(id="output.000", answer="B")
    items = [dict(id=uid, event=t) for t, uid in m.ids("original")]
    chosen, issues = m.scorer.submission(data, items, view)
    assert not issues
    assert chosen["output.000"][0] == (1 if view == "original" else 4)
    if view == "original":
        assert chosen["forecast.000"][1] == m.scorer.probability(rows[0]["logits"])
    rows[2]["original_letter"] = "C"
    with pytest.raises(ValueError, match="Changed player"):
        m.replies(db, "base", view)


def test_reject_missing_manifest():
    with pytest.raises(ValueError, match="manifest"):
        m.evidence(sha256="bad")
