"""Keep the survey rules, control outcomes and newly integrated comparisons separate."""

import pytest

from nanollm.workshop import survey_contact as op

g = op.g
Z = g.d.REFERENCE
X = "3" + "0" * 15
A = "11" + "0" * 14
B = "12" + "0" * 14
C = "13" + "0" * 14
D = "3" + "0" * 14 + "3"


def layout(full, matched):
    return dict(
        nominations=dict(full=full, matched=matched),
        prior=dict(learned=A, search=B),
        tables={w: dict(qualified=True, mask="f" * 32, coarse=78) for w in (X, A, B, C, D)},
    )


@pytest.mark.parametrize(
    "full,matched,names", [(A, None, []), (A, B, []), (A, C, [C]), (C, C, [C]), (D, X, [X, D])]
)
def test_reuse(full, matched, names):
    doc = layout(full, matched)
    assert g.roster(doc) == names
    assert len(g.keys(names)) == len(names) * 160
    order = g.keys(names)
    assert len(set(order)) == len(order)


@pytest.mark.parametrize("full,matched", [(Z, None), (X, None), (A, Z), (A, ""), ("1" * 16, None)])
def test_wrong_cut_counts(full, matched):
    with pytest.raises(ValueError):
        g.roster(layout(full, matched))


def test_qualified_required():
    doc = layout(A, X)
    doc["tables"][X]["qualified"] = False
    with pytest.raises(ValueError):
        g.roster(doc)
    with pytest.raises(ValueError):
        g.roster(dict(doc, nominations=dict(full=A)))
    with pytest.raises(ValueError):
        g.grade(None, {}, {}, layout(A, B))
    with pytest.raises(ValueError):
        g.grade(None, {A: None, B: None}, {}, layout(C, D))


def test_archived_bands_check_nominations(tmp_path):
    _, prior = op.f.reference()
    control = prior[Z]
    left, right = [v for w, v in prior.items() if w != Z][:2]
    for full, matched in ((A, B), (B, None), (C, C), (C, D)):
        doc = layout(full, matched)
        history = {A: left, B: right}
        extra = {w: right for w in g.roster(doc)}
        result = g.grade(control, history, extra, doc)
        reused = sorted({full, matched} & {A, B})
        assert result["reused_names"] == reused
        assert result["control_profile"]["robust"] == 81
        assert result["joint"]["full"] is False
        assert (result["joint"]["matched"] is None) == (matched is None)
        if full == matched:
            assert result["evaluation"]["full"] == result["evaluation"]["matched"]
    assert op.collect(tmp_path, dict(names=[])) == []
    assert g.join({}, [], {}) == {}
    out = tmp_path / "empty.json.gz"
    op.m.common.save(out, [], g.LIMIT)
    assert op.m.common.read(out, g.LIMIT) == []


def test_recorded_prior_and_survey():
    if not g.OUT.exists():
        pytest.skip("Awaiting survey nominations and the earlier direct record")
    report = g.d.read(g.OUT, op.digest(g.OUT))
    recovered = op.archive("check", report["finalists"], None, None, report["prior"])
    assert recovered == report
    assert report["recorded"] == report["repeated"] == 1280 * len(report["names"])
    assert report["reused"] == 1280 * (1 + len(report["reused_names"]))
