"""Small, synthetic edit and motion examples. No model or simulator needed."""

import numpy as np
import pytest

from atompile import rim_replays as m


def test_question_suppresses_answers_and_tracks_earlier_changes():
    start = m.e.material(["3110313201020020"] * 120)[0]
    assert m.query(start) == "X11031320102002Y"
    assert m.query(start, ["00"]) == "0X103132010200Y0"
    assert m.query(start, ["00"], independent=True) == "3X103132010200Y0"
    for answers in (["00"] * 8, "11", ["45"], ["1"], [0]):
        with pytest.raises(ValueError):
            m.query(start, answers)
    altered = dict(start, sites=start["sites"][::-1])
    with pytest.raises(ValueError):
        m.query(altered)


def test_no_extra_published_launch_or_missing_condition():
    h = m.counts(1260, 367, 1)
    assert (h["scores"]["terminal"], h["turns"]["paths"], h["logits"]["model"]) == (
        1080,
        7680,
        43200,
    )
    assert h["fields"] == {"coarse": 1260, "fine": 734}
    assert m.counts(120, 120, 0)["launches"] == {"reference": 1280}
    for shape in ((400, 110, 2), (7801, 221, 0), (150, 151, 1), (1480, 553, True), (1300, 360, 3)):
        with pytest.raises(ValueError):
            m.counts(*shape)
    assert m.groups([], [], {}, None) == []
    with pytest.raises(ValueError, match="Unexpected"):
        m.groups([{}], [], {}, None)


def measurement():
    mask = 129 | (1 << 126)
    values = np.asarray([[5000, 100, 92], [123456, 120, 110], [12, 0, 0]], np.int64)
    return m.gear.scores.Result((mask,) * 5, values, "d" * 64)


def test_keep_both_fine_records_even_for_shared_wheels():
    w = m.d.REFERENCE
    example = {w: {step: measurement() for step in m.f.PANELS["fine"]}}
    records = list(m.field_rows("fine", example))
    assert [r["step"] for r in records] == ["5fs", "1.25fs"]
    restored = m.recover_fields("fine", records, [w])
    assert records == list(m.field_rows("fine", restored))
    assert records[0]["starts"] == [0, 7, 126]
    for other in (records[::-1], records[:1], records + [records[0]]):
        with pytest.raises(ValueError):
            m.recover_fields("fine", other, [w])
    records[0]["credit"] += 1
    with pytest.raises(ValueError, match="Scores"):
        m.recover_fields("fine", records, [w])


def test_turns_and_final_rewards_keep_all_wheels_even_if_rejected():
    initial = m.e.locked(m.FIXED["draw"])
    codes = {k: [["00"] * 120 for _ in range(8)] for k in m.ARMS}
    for k in ("league", "simultaneous"):
        codes[k][1][0] = "23"
    frames = m.e.paths(initial, codes)
    answers = dict(actions=codes, frames=frames)
    denied = frames["league"][8][0]
    past = {m.e.cycle(m.d.REFERENCE)}
    layout, words = m.f.layout("coarse", answers, initial, past, {int(denied, 4)})
    scores = {w: {"20fs": measurement()} for w in words}
    seq = list(m.turns(initial, answers, scores, layout))
    assert len(seq) == m.e.GAMES

    def sample(k):
        return [r for r in seq if r["index"] == 0 and r["player"] == k]

    x, y = sample("league"), sample("simultaneous")
    assert x[-1]["after"] == y[-1]["after"] == denied
    assert not x[-1]["balanced"] and not x[-1]["coarse_passes"]
    assert x[0]["visible"] == y[0]["visible"] and x[1]["visible"] != y[1]["visible"]
    assert x[0]["model_group"] == y[0]["model_group"] == "0-shared"
    assert x[1]["model_group"] == "1-league" and y[1]["model_group"] == "1-simultaneous"
    assert sample("constant")[-1]["historical"]
    assert sum(z["change"] for z in x) == -m.f.quality("coarse", scores[initial[0]])["credit"]
    assert sample("local")[1]["model_group"] is None
    assert [v["step"] for v in x] == list(range(1, 9))
    fake = {
        "nominations": {"league": None, "local": {"wheel": m.d.REFERENCE}},
        "individual": {"fine": {k: [m.f.quality("fine", None)] * 120 for k in m.e.JOINT}},
    }
    end = list(m.terminals(initial, answers, fake, layout))
    assert len(end) == 1080 and end[0]["drawing"] == initial[0]
    assert sum(v["nominated"] for v in end) == 120
    assert sum(not v["balanced"] for v in end) == 2


def test_logits_reject_partial_or_reordered_traces():
    with pytest.raises(ValueError):
        next(m.logits({}))
    with pytest.raises(ValueError, match="Truncated"):
        m.unpack([])
    with pytest.raises(ValueError, match="differs"):
        m.unpack([dict(model_group="0-shared", index=1, network="base", logits=[0.0] * 32)])


def test_one_wheel_and_unseen_measurement(monkeypatch):
    w = m.d.REFERENCE

    def rows(db, table, mode):
        assert table == "fields"
        return m.field_rows(mode, {w: {step: measurement() for step in m.f.PANELS[mode]}})

    monkeypatch.setattr(m.joined, "rows", rows)
    left = m.quality(None, w)
    right = m.quality(None, w, "fine")
    assert left["robust"] == 3 and left["score"] == right["score"]
    assert 2 * left["credit"] == right["credit"] > 0
    with pytest.raises(KeyError):
        m.readings(None, "3" * 16)
    with pytest.raises(ValueError):
        m.quality(None, w, "direct")
