"""Read the physical launch records again from Parquet, without the simulator."""

import json

import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import indexed_archive as p

m = p.m


def test_profiles_and_provenance():
    assert len(set(p.MODS)) == len(p.MODS)
    assert set(m.PLANS.values()) == set(p.DOCS) | {"rules-" + n for n in p.RULES}
    assert sum(sum(x.values()) for x in m.COUNTS.values()) == 19598
    assert p.g.table([{"steps": 537600}], p.LAUNCH).to_pylist()[0]["steps"] == 537600
    if not p.s.OUT.is_file():
        pytest.skip("Need the search predictions")
    d, h, rows = p.plans(partial=True)
    assert len(rows) == 12
    assert len(m.drawings(d, "earlier")) == 10
    assert "mask963" not in d["index"]["control"]
    with pytest.raises(ValueError, match="selection"):
        m.check(d, dict(h, original=h["choices"]))
    d["rules"]["reserve"]["gap"] += 0.01
    with pytest.raises(ValueError, match="selection"):
        m.check(d, h)


def test_read_back(tmp_path):
    if not p.s.OUT.is_file():
        pytest.skip("Need the original direct panel and search masks")
    partial = not p.t.SUMMARY.exists()
    d, tables = p.make(partial=partial)
    pkg = p.Package(tmp_path / "trial")
    for name, label, t in tables:
        p.package.store(pkg, name, label, label, t)
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "test", "paired", {})
    db = Snapshot(pkg.path)
    stock = m.inventory(db, d)
    assert len(stock) == 17 and sum(len(v["atomic_numbers"]) for v in stock.values()) == 154246
    ledger = m.ledger(db)
    pool, roles = m.selection(d, ledger)
    assert len(pool) == 48 and len(roles) == 6
    assert m.predictions(pool, [roles["primary"]])[roles["primary"]]["paired"].sum() == 119
    est = m.calibration(db, d, pool)
    raw = list(m.attempts(db, "earlier"))
    groups = m.ungroup(d, "earlier", raw)
    scores = m.verified(d, "earlier", groups)
    assert max(r["steps"] for r in raw) > 65535
    assert raw == list(m.start_rows(groups, scores))
    assert list(m.paired(db, "earlier")) == list(m.decisions(d, "earlier", scores, scores))
    assert m.trial.matched(scores[m.trial.REFERENCE]).sum() == 111
    m.audit_pilot(d, est, groups)
    d["short"]["results"]["paired"]["speed"]["combined"]["total"] += 1
    with pytest.raises(ValueError, match="pairs"):
        m.audit_pilot(d, est, groups)
    with pytest.raises(ValueError, match="starting pair"):
        m.ungroup(d, "earlier", raw[1:])
    groups[-1]["records"][-1]["result"]["steps"] -= 1
    with pytest.raises(ValueError, match="observations"):
        m.verified(d, "earlier", groups)
    with pytest.raises(ValueError):
        m.selection(d, ledger[:-1])
    if partial:
        with pytest.raises(ValueError):
            m.evidence(pkg.path, sha256=db.sha256)
    else:
        checked = m.evidence(pkg.path, sha256=db.sha256)
        assert m.replay(checked)["primary"] == d["fresh"]["primary"]


def test_published_counts():
    if not p.PROOF.exists():
        pytest.skip("Need the final Tooth Launches digest")
    probe = json.loads(p.PROOF.read_bytes())
    assert probe["counts"] == m.COUNTS
    assert probe["launches"] == 4096 and probe["estimates"] == 980992
    assert probe["primary"] == json.loads(p.t.SUMMARY.read_bytes())["primary"]
    assert probe["atom_records"] == 154246
    assert all(probe[k] == v for k, v in p.details().items())
