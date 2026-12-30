"""Exercise all archive splits on synthetic outcomes, independently of the public grades."""

import json

import pytest
from test_practice_replay import trial

from nanollm.workshop import practice_archive as a

m, p, s = a.api, a.packet, a.s


def test_real_prompts_and_predictions_without_labels(tmp_path):
    pkg = a.Package(tmp_path / a.NAME, link_large=False)
    a.write(pkg, a.blind(*a.submissions()))
    assert set(pkg.totals) == {"questions", "decisions"}
    assert len(pkg.files) == 60
    meta = dict(files=pkg.files, counts=pkg.totals)
    (pkg.path / "manifest.json").write_text(json.dumps(meta))
    db = m.Snapshot(pkg.path)
    assert a.check_blind(db) == dict(prompts=672, players=29, decisions=19488, logits=116928)
    with pytest.raises(ValueError, match="inventory"):
        m.evidence(pkg.path, sha256=db.sha256)


def test_publication_and_replay(tmp_path, monkeypatch):
    rows = p.questions()
    items = [trial(q, i) for i, q in enumerate(rows[:384])]
    key = tmp_path / "synthetic-key.json"
    key.write_bytes(p.encode(dict(version=s.VERSION, receipt=s.RECEIPT, items=items)) + b"\n")
    card = tmp_path / "practice.md"
    card.write_text("# Testing\n{{S8}} {{H16}}\n{{COUNTS}}\n")
    monkeypatch.setattr(a, "CARD", card)
    monkeypatch.setattr(a.compare, "KEY", key)
    monkeypatch.setattr(a, "sources", lambda: {"practice-questions.json": p.INPUTS})
    v = [0.0, 2.0, 1.0, 3.0, 0.0, -2.0]
    scores = {k: [v for row in rows] for k in m.PLAYERS}
    monkeypatch.setattr(a, "submissions", lambda: (rows, scores))
    data = dict(scores=scores, ids=[[q["view"], q["id"]] for q in rows])
    grade, answers, files = a.compare.evaluate(items, rows, data, "base")
    single = a.compare.collect(items, [answers])
    gpt = dict(scores=dict.fromkeys(p.POLICIES, grade))
    extra = dict(
        gpt_oss=single,
        inkling=single,
        inkling_minus_gpt=a.compare.changes(items, [answers], [answers]),
    )
    monkeypatch.setattr(a, "outcomes", lambda: (items, gpt, extra))
    dest = tmp_path / "machine-practice"
    report = a.prepare(dest)
    proof = a.check(dest, report["sha256"])
    assert proof["options"] == 2304
    assert proof["counts"] == m.COUNTS
    assert a.check(dest, report["sha256"], True) == proof
    db = m.evidence(dest, sha256=report["sha256"])
    assert m.evaluate(db, *(x.splitlines() for x in files)) == grade
    assert m.evaluate(db, *files) == m.evaluate(db, files[0].decode(), files[1]) == grade
    only = m.evaluate(db, files[0])
    assert only["original"] == grade["original"] and "rotated" not in only
    # Move the label files away. A blind entrant and an offline reply still work.
    for k in ("answers", "options"):
        (dest / "data" / k).rename(tmp_path / k)
    assert m.questions(db) == rows[:384]
    assert m.replies(db, "inkling", "rotated") == files[1]
    with pytest.raises(ValueError, match="regular"):
        m.key(db)


def test_refuse_new_order():
    rows = p.questions()
    with pytest.raises(ValueError, match="players"):
        list(a.blind(rows, {}))
    with pytest.raises(ValueError, match="order"):
        list(a.labeled(list(reversed(rows[:384]))))


def test_published(release_snapshot):
    if not a.RECEIPT.is_file():
        pytest.skip("Needs the published practice table release")
    report = s.parse(a.RECEIPT.read_bytes())
    folder = release_snapshot(a.NAME)
    assert a.check(folder, report["sha256"]) == s.parse(a.PROOF.read_bytes())
