"""Check Preserve from the same small Parquet files a user could read individually."""

import hashlib
import json

import numpy as np
import pytest

from atombench import transfer
from atompile.snapshot import Snapshot
from nanollm.workshop import preserve_archive as p

a = p.m


def test_sources():
    assert set(a.PLANS.values()) == set(p.DOCS) | {"rules-" + k for k in p.RULES}
    assert len(p.MODS) == len(set(p.MODS))
    assert len(p.RAW) == 11 and len(p.sources()) == len(a.PLANS) + 3
    assert sum(a.network.dims(k) for k in a.SCORES) == 864
    assert a.network.WIDTH * a.network.CHUNKS == 2048
    assert a.CASES == ("observed", "shifted", "explicit", "fixed")
    assert a.number(0) == a.earlier.number(a.earlier.N - 1) + 1
    assert p.CHOICE.field("id").type.bit_width >= 16 and a.number(a.N - 1) < 32767


def partial_inputs():
    d, h = {}, {}
    for k in ("rules", "history", "plan", "training", "development", "fit", "initial", "learning"):
        path = p.sources()[a.PLANS[k] + ".json"]
        d[k] = json.loads(path.read_bytes())
        h[k] = p.digest(path)
    return d, h


def test_training_and_questions(tmp_path):
    d, h = partial_inputs()
    pkg = p.Package(tmp_path / "training")
    for k, split, table in (*p.starts(d, h), *p.train(h)):
        p.package.store(pkg, k, split, split, table)
    card = tmp_path / "intro.md"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "Questions", "questions", {})
    data = Snapshot(pkg.path)
    assert "trials" not in data.counts and "predictions" not in data.counts
    raw = transfer.lines(list(a.questions(data)))
    assert len(raw) == 1789952
    assert (
        hashlib.sha256(raw).hexdigest()
        == "f5c7954240cdf5dd22352cfd670a074c53717761d79d308387a661ff1ab0d051"
    )
    assert a.ask(data, 0)["id"] == "preserve.0000"
    p.repeat.drawing_set(data, d)
    table, rule = a.fit(data, d)
    assert sum(table.successes) == 591
    rows = list(a.observations(data))
    assert sum(v["initial"] for v in rows) == 216224
    before = [[a.s.Outcome(a.s.mask(np.array(v["passed"])), 0, "b" * 64)] for v in rows]
    actual = p.repeat.estimates(d["plan"], before, table, rule)
    expected, _ = a.network.estimates(d["plan"], before, table)
    for arm, scores in expected.items():
        for label, val in scores.items():
            assert (actual[arm][label] == val).all()
    d["learning"]["payload"] = "1" * 64
    with pytest.raises(ValueError):
        a.fit(data, d)


@pytest.mark.skipif(not p.PROOF.exists(), reason="Wait for the complete Preserve dataset")
def test_release_counts():
    d, h, _ = p.plans()
    proof = json.loads(p.PROOF.read_bytes())
    assert proof["counts"] == p.counts(d)
    assert proof["possible"] == d["result"]["best_protected_wins"]
    assert proof["logits"] == 5849088 and proof["launches"] == d["direct"]["recorded"]
    assert proof["fixed"] == d["challenge"]["policies"]["fixed"]["wins"]
    for k in a.p.METHODS:
        assert proof["wins"][k] == d["result"]["methods"]["observed"][k]["wins"]
    for k in a.p.RECHECK:
        assert proof["strict"][k] == d["fine"]["common"]["methods"][k]["wins"]
        assert proof["direct"][k] == d["direct"]["actual"]["common"]["methods"][k]["wins"]
    for k in a.p.PLAYERS:
        assert proof["explicit"][k] == d["rewritten"]["players"][k]["explicit"]["wins"]
