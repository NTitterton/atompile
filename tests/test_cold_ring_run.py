"""Exercise the schedule in memory. No contact solver or private state required."""

import json

import pytest

from atompile.fetch import digest
from nanollm.workshop import cold_ring as run

h, s = run.h, run.s


def test_path_guard(tmp_path):
    with pytest.raises(ValueError):
        run.folder(tmp_path, "measure", "screen", "unexpected")
    with pytest.raises(ValueError):
        run.measure("measure", "a" * 64, tmp_path, tmp_path, 1, 0)
    child = tmp_path / "measure"
    child.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        run.folder(tmp_path, "measure", "screen", "equal")
    with pytest.raises(ValueError):
        run.batch(tmp_path, {}, "measure", "screen", "cold", 0, ["1" * 16], None)


def seed_groups(n):
    used = set()
    words = []
    j = 1
    while len(used) < n:
        word = s.name(j * 1627)
        j += 1
        key = h.cycle(word)
        if key not in used:
            used.add(key)
            words.append([word, 4, j, 0])
    return words


def test_replay_with_mock_measurements(tmp_path):
    ranked = seed_groups(h.INITIAL)
    doc = dict(
        arms={a: dict(rows=ranked) for a in h.f.ARMS},
        leaders=["1" * 16, "2" * 16],
        donor="1212010132331220",
    )
    past = {h.cycle(w) for w in (h.f.PREVIOUS, doc["donor"], *doc["leaders"])}
    blocked = set()
    assert not past.intersection({h.cycle(row[0]) for row in ranked})
    study = (doc, past, blocked, dict(test=True), None)
    for phase in ("measure", "repeat"):
        data = {a: {} for a in h.f.ARMS}
        for kind in h.c.WIDTH:

            def synthetic(words, kind=kind):
                def observation(w, j):
                    trace = h.g.stamp([w, kind, j])
                    return s.Outcome(int(trace[:32], 16), 0, trace).pack()

                return [
                    [w, *[observation(w, j) for j in range(1 if kind == "screen" else 2)]]
                    for w in words
                ]

            for arm in h.f.ARMS:
                run.part(tmp_path, phase, study, kind, arm, data, synthetic)
    assert len(run.encode(data)) < h.LIMIT
    sr = h.compare(doc, past, blocked, data)
    assert sr["launches"] == sr["repeats"] == 1081344
    assert sr["drawings"] <= 6144
    assert all(sr["proposals"][k] in sr["arms"][k]["shortlist"] for k in h.f.ARMS)
    offered = {w[0] for w in data["cold"]["screen"]}
    assert all(w in offered or h.cycle(w) in past for w in h.cross(h.f.PREVIOUS, doc["donor"]))
    assert not any(a[1] == "inherit" for batch in data["equal"]["lineage"] for a in batch)
    data["cold"]["lineage"][0][0][2] = "0" * 16
    with pytest.raises(ValueError, match="adaptive trials"):
        h.compare(doc, past, blocked, data)
    data["cold"]["lineage"][0][0][2] = h.f.PREVIOUS
    data["equal"]["screen"][0][1][-1] = "0" * 64
    with pytest.raises(ValueError, match="Shared drawing"):
        h.compare(doc, past, blocked, data)
    path = tmp_path / "repeat" / "screen" / "equal" / "000.json"
    record = json.loads(path.read_bytes())
    record["rows"][0][1][-1] = "f" * 64
    path.write_bytes(run.encode(record))
    words = h.initial(doc, "equal")[: h.N]
    with pytest.raises(ValueError, match="reversed launches"):
        run.batch(tmp_path, study[3], "repeat", "screen", "equal", 0, words, None)


def test_actual_candidates():
    if not h.PLAN.exists():
        pytest.skip("Awaiting initial lists")
    plan, past, blocked, _, _ = run.identity(digest(h.PLAN))
    assert plan["common"] <= 2048
    expected = {k: [] for k in h.f.ARMS}
    for k in h.f.ARMS:
        expected[k] = h.initial(plan, k)
        assert len({h.cycle(w) for w in expected[k]}) == h.INITIAL
        assert all(h.cycle(w) not in past and s.number(w) not in blocked for w in expected[k])


def test_public_trials():
    if not h.SELECTION.exists():
        pytest.skip("Awaiting two complete launch screens")
    result = run.archive("check", digest(h.PLAN), None, None)
    assert result["launches"] == 1081344 and 1 <= len(result["unique"]) <= 2
