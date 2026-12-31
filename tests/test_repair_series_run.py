"""Prospective separation, repeated launch records and round ordering."""

import itertools

import pytest

from nanollm.workshop import repair_series as t

s = t.x


def test_registration_and_storage(tmp_path):
    cfg = s.settings()
    assert cfg["new"] == 128 and cfg["edits"] == 3
    assert cfg["starts"] == 128 and cfg["choices"] == 48
    with pytest.raises(ValueError):
        t.directory(tmp_path, 0, "draw")
    (tmp_path / "round-1").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        t.directory(tmp_path, 1, "measure")
    for words in [["a", "a"], ["b", "a"]]:
        with pytest.raises(ValueError):
            t.blocks(words)
    for i in (0, 1, 127, 128, 129, 1152):
        names = [s.s.name(j) for j in range(i)]
        assert [w for group in t.blocks(names).values() for w in group] == names
    with pytest.raises(ValueError):
        t.resume("x", 4)
    with pytest.raises(ValueError):
        t.fresh(None)


def test_paired_reads(tmp_path):
    names = [s.s.name(i) for i in range(131)]
    record = {"turn": 3}
    rows = [[w, s.s.Outcome(21, 1, "e" * 64).pack()] for w in names]
    for phase in t.g.PHASES:
        folder = t.directory(tmp_path, 3, phase)
        folder.mkdir(parents=True)
        for j, (label, group) in enumerate(t.blocks(names).items()):
            path = folder / label
            readings = rows[j * 128 :][: len(group)]
            path.write_bytes(t.encode(dict(run=record, block=label, rows=readings)))
    assert t.collect(tmp_path, 3, (names, record, None)) == rows
    readings[-1][1] = s.s.Outcome(22, 0, "a" * 64).pack()
    path.write_bytes(t.encode(dict(run=record, block=label, rows=readings)))
    with pytest.raises(ValueError):
        t.collect(tmp_path, 3, (names, record, None))


def test_new_panel():
    if not s.PLAN.exists():
        pytest.skip("Draw and publish the groups first")
    state = t.fresh(t.pin(s.PLAN))
    words = [r.current for r in state.paths["fixed"]]
    assert len(words) == 128 and len(state.banned.classes) == 69239
    assert len(state.banned.unbalanced) == 17619
    assert all(state.banned.valid(q) for w in words for q in t.g.edits(w))
    for a, b in itertools.combinations(words, 2):
        assert all(
            sum(x != y for x, y in zip(a[i:] + a[:i], b, strict=True)) >= 7 for i in range(16)
        )
    with pytest.raises(ValueError):
        t.information(state, 0, "0" * 64)
    with pytest.raises(ValueError):
        t.transaction(state, 2)


@pytest.mark.parametrize("j", s.STAGES)
def test_measurement_records(j):
    if not s.nominal(j).exists():
        pytest.skip("Measure the next turn first")
    state = t.resume(t.pin(s.PLAN), j, t.pin(s.nominal(j)))
    assert len(state.reports) == j and len(state.seen) >= s.N
    for k in s.POLICIES:
        assert len(state.paths[k]) == s.N
        for route in state.paths[k]:
            assert len(route.tried) == j
            assert route.current in state.seen
            assert (
                state.seen[route.current].passed.bit_count()
                >= state.seen[route.draft].passed.bit_count()
            )
            assert all(v is None or v in state.seen and state.banned.valid(v) for v in route.tried)
    if j == 0:
        assert len(state.seen) == s.N and not state.rankings
    else:
        assert all(r.draft in state.rankings for r in state.paths["original"])


def test_path_replay_and_tamper_rejection(tmp_path, monkeypatch):
    """A whole game in an isolated directory with dummy scores and pass masks."""
    import gzip

    import numpy as np

    names = s.nominal

    def destination(j, ballot=False, raw=False):
        return tmp_path / names(j, ballot, raw).name

    monkeypatch.setattr(s, "nominal", destination)
    monkeypatch.setattr(s, "PLAN", tmp_path / "plan.json")
    monkeypatch.setattr(t.search, "header", lambda: dict(simulator="example"))
    removed = s.Exclusions(frozenset(), frozenset())
    panel = s.draw(removed)
    monkeypatch.setattr(t, "manifest", lambda: (panel, removed))
    t.prepare(False)
    plan = t.pin(s.PLAN)
    state = t.fresh(plan)
    commit = plan
    for j in s.STAGES:
        job = t.information(state, j, commit)
        data = [[w, s.s.Outcome(2 ** (j + 1) - 1, 0, "a" * 64).pack()] for w in job[0]]
        t.save(state, j, job, data)
        if j == 3:
            break
        i = j + 1
        note, texts = t.transaction(state, i)
        # Identical designer scores and deterministic simulated improvement.
        assert len(texts) == s.N
        z = {
            k: np.zeros(
                (len(texts), t.order.m.old.raw.width(k.partition("-")[2] if k != "base" else k))
            ).tolist()
            for k in t.order.SCORES
        }
        submitted, _ = t.ballot(state, i, z)
        context = dict(
            prompts=t.g.stamp(t.order.padded(texts)),
            words=t.g.stamp(note["words"]),
            observed=state.link,
        )
        run = dict(**note, source={}, raw=t.g.stamp(z), prefix=dict(sha256="d" * 64, plan=context))
        raw = destination(i, True, True)
        raw.write_bytes(gzip.compress(t.encode(z), mtime=0))
        path = destination(i, True)
        record = dict(**note, **submitted, runs=[run, run], logits=t.pin(raw))
        path.write_bytes(t.encode(record))
        commit = t.pin(path)
    repeated = t.resume(plan, 3, state.link)
    assert all(len(group) == s.N for group in repeated.paths.values())
    assert repeated.paths == state.paths and t.g.stamp(repeated.reports) == t.g.stamp(state.reports)
    assert all(state.seen[r.current].passed.bit_count() == 4 for r in repeated.paths["original"])
    # Even assigning a fresh checksum to an altered decision must fail.
    record["choices"]["original"][1]["action"] = -1
    path.write_bytes(t.encode(record))
    with pytest.raises(ValueError):
        t.submitted(t.resume(plan, 2), 3, t.pin(path))
    with pytest.raises(ValueError):
        t.resume(plan, 2, "a" * 64)
