"""Retain both mixed runs. Only the declared controls may be grouped separately."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import sign_controls as s
from atompile.fetch import digest

t = s.t


@pytest.fixture(scope="module")
def ballot():
    pin = "81abfb24bb50d124612e9f21e4172191e7bd7491d583ec47c76f285a101f84ff"
    doc = t.board(pin)
    reference = s.history(doc)
    mixed, sha = s.pilot(pin, doc)
    return pin, doc, reference, mixed, sha


def test_original_blind_pilot(ballot):
    pin, doc, (old, ids, known, prefix, _), mixed, sha = ballot
    assert ids == list(range(23))
    assert len(old) == 196
    assert prefix["sha256"] != sha
    assert s.mapping(doc["panel"], old) == ids
    result = s.compare(mixed, ids, known)
    assert result["changed"] == 4015 and result["total"] == 27968
    assert result["players"]["base"]["wheels"] == 4
    assert result["players"]["base"]["differences"] == 26
    assert s.GROUP == 96
    assert t.stamp(mixed) == "dca007d074dbb003615196f451338f43b18ed4166e9fd70ea6dccc9d048616c2"
    with pytest.raises(ValueError):
        s.mapping(dict(doc["panel"], control=ids[::-1]), old)
    with pytest.raises(ValueError):
        s.compare(mixed, ids[:-1] + [96], known)
    with pytest.raises(ValueError):
        s.pilot("f" * 64, doc)
    with pytest.raises(ValueError):
        t.restore(
            doc["panel"]["cases"],
            {"evaluation": old},
            t.unpack(mixed),
            doc["panel"]["index"],
            ids,
            s.c.unpack(known),
        )


def test_synthetic_integrity(ballot):
    pin, doc, ref, raw, sha = ballot
    _, ids, archive, prior, _ = ref
    data = deepcopy(t.unpack(raw))
    previous = s.c.unpack(archive)
    for key, val in data.items():
        val[-92:] = previous[key][:92]
    clean = t.pack(data)
    groups = dict(
        version="sign-groups-1",
        study="miss",
        code=s.source(),
        historical=s.c.stamp(archive["0"]),
        mixed=t.stamp(raw),
        controls=ids,
        shared=["c" * 64 for _ in ids],
        prefix=prior,
    )
    prefix = dict(plan=t.context(pin, doc), sha256=sha, seconds=1)
    notes = [
        dict(
            raw=t.stamp(clean),
            prefix=prefix,
            order=t.c.order(rev),
            groups=groups,
            seconds=prior["seconds"] + 3,
        )
        for rev in (False, True)
    ]

    def replay(*, tape=clean, traversals=notes, mixed=raw):
        return s.bind("miss", pin, doc, mixed, tape, traversals, ref)

    report = replay()
    assert report["original_group"] == 116736 and report["retained"] == 49856
    assert report["mixed"] == raw
    assert report["comparison"]["changed"] == 4015
    assert report["pilot"] == s.PILOT_PIN
    decisions = report["effect"]
    assert len(decisions) == 25
    assert sum(v["first"] for v in decisions.values()) == 0
    assert sum(v["changed"] for v in decisions.values()) == 8
    with pytest.raises(ValueError, match="historical score"):
        replay(tape=raw)
    data["base"][163, 0] = np.nextafter(data["base"][163, 0], np.float32(0))
    with pytest.raises(ValueError, match="new score"):
        replay(tape=t.pack(data))
    with pytest.raises(ValueError, match="pilot"):
        replay(mixed=clean)
    for key, val in (
        ("shared", ["e" * 64] * 23),
        ("controls", ids[::-1]),
        ("code", {}),
        ("historical", "a" * 64),
        ("prefix", dict(prior, sha256="e" * 64)),
    ):
        tampered = [notes[0], dict(notes[1], groups=dict(groups, **{key: val}))]
        with pytest.raises(ValueError):
            replay(traversals=tampered)
    bad = [notes[0], dict(notes[1], prefix=dict(prefix, sha256="e" * 64))]
    with pytest.raises(ValueError):
        replay(traversals=bad)


@pytest.mark.parametrize("study", tuple(s.STUDIES))
def test_audited_public_panel(study):
    proof = s.report(study)
    if not proof.exists():
        pytest.skip("Awaiting exact traversal")
    source = t.q.BOARD if study == "miss" else s.evolved.e.QUESTIONS
    result = s.check(study, digest(source), digest(s.CHOICES[study]), digest(proof))
    assert result["total"] >= 7296
    if study == "miss":
        assert result["changed"] == 4015
