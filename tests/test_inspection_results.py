"""Check paired units and all edit budgets on a small game with known outcomes."""

import json

import numpy as np
import pytest

from atompile import inspection_results as r
from atompile.fetch import digest


def sample(monkeypatch):
    monkeypatch.setattr(r.p, "EVAL", 3)
    words = ["0" * 16, "1" * 16, "2" * 16]
    seen = np.zeros((3, 128), dtype=np.uint8)
    seen[:, :2] = [1, 2]
    edited = np.repeat(seen[:, None], 48, axis=1)
    edited[0, :, 0] = 0
    edited[1, :3, 1] = 0
    edited[2, 1, 2] = 1
    votes = {}
    for mode in r.p.CASES:
        actors = {k: np.ones(3, dtype=np.int64) for k in r.c.ROSTERS["designer"]}
        probes = {k: np.ones((3, 48), dtype=np.int64) for k in r.c.ROSTERS["tester"]}
        probes["league"] = np.zeros((3, 48), dtype=np.int64)
        if mode == "shifted":
            probes["league"][0, 0] = 1
        votes[mode] = dict(designer=actors, tester=probes)
    return words, seen, votes, edited


def test_recount_by_whole_gear(monkeypatch):
    words, seen, votes, edited = sample(monkeypatch)
    grades, detail = r.grade(words, seen, votes, edited)
    assert grades["panel"]["uniform"] == pytest.approx(51 / 288)
    assert grades["panel"]["oracle"]["count"] == 51
    assert grades["panel"]["strict"]["count"] == 1
    assert grades["primary"]["difference"] == 45 / 144
    assert grades["primary"]["drafts"] == dict(a=1, tie=1, b=1)
    assert grades["primary"]["neither"] == 93
    assert grades["primary"]["a_only"] == 48
    assert grades["primary"]["b_only"] == 3
    assert grades["primary"]["bootstrap"]["bounds"] == [-3 / 48, 1.0]
    assert grades["observed"]["designers"]["league"]["strict"] == 1
    assert grades["observed"]["designers"]["league"]["lost"] == 2
    assert grades["observed"]["detected_in_play"]["league"]["league"] == 1
    assert grades["observed"]["testers"]["league"]["thin_hits"] == 48
    assert grades["shifted"]["testers"]["league"]["count"] == 47
    assert grades["changed_by_shift"]["tester"]["league"] == 1
    monkeypatch.setattr(r.c, "bound", lambda f, pin: {"decisions": r.c.record(votes, seen)})
    grades["picks"] = "fixture"
    portable = json.loads(r.c.write(detail))
    assert r.reconstruct(grades, portable) == grades["primary"]
    portable["observed"]["hits"]["league"] = portable["observed"]["hits"]["ridge"]
    with pytest.raises(ValueError):
        r.reconstruct(grades, portable)


def test_mask_survives_exact_bit_packing():
    ref = np.zeros((2, 48), dtype=bool)
    ref[:, (0, 7, 8, 47)] = True
    data = r.write_hits(ref)
    assert r.c.unpacked(data, np.uint8, (2, 6))[0].tolist() == [129, 1, 0, 0, 0, 128]
    assert np.array_equal(ref, r.read_hits(data, 2))
    with pytest.raises(ValueError):
        r.read_hits(data, 3)


def test_illegal_probe_and_partial_grade(monkeypatch):
    words, seen, votes, edited = sample(monkeypatch)
    with pytest.raises(ValueError, match="alternatives"):
        r.grade(words, seen, votes, edited[:, :47])
    votes["observed"]["tester"]["league"][0, 1] = 2
    with pytest.raises(ValueError, match="working"):
        r.grade(words, seen, votes, edited)


def test_result_if_available():
    if not r.FILE.is_file():
        pytest.skip("Await edited outcomes")
    doc = json.loads(r.FILE.read_bytes())
    assert doc["picks"] == digest(r.p.PICKS)
    assert doc["alternatives"] == digest(r.p.ALTS)
    assert doc["panel"]["proposals"] == 98304
    assert doc["primary"]["n"] == 98304
    assert doc["primary"]["left"] == "league" and doc["primary"]["right"] == "ridge"
    detail = json.loads(r.read_detail(doc["archive"]))
    assert r.reconstruct(doc, detail) == doc["primary"]
