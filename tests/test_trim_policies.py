"""A compact prediction must agree at token, hidden-state and raw-score level."""

from copy import deepcopy

import pytest

from nanollm.workshop import trim_policies as a


@pytest.fixture(scope="module")
def reference():
    if not a.t.PLAN.exists():
        pytest.skip("Need the new inventories")
    return a.reference(a.t.digest(a.t.PLAN))


def example(ref):
    h = a.t.read(a.enc.TOKENS)["train"]["header"]
    n = len(ref[3].labels)
    return dict(
        native_sha256="6" * 64,
        ids=[h + [i] * 6 + [8, 9, 10] for i in range(n)],
        torch="test",
        cuda="test",
        raw={k: [[0.0] * size for _ in range(n)] for k, size in a.q.READS.items()},
    )


def test_logits(reference):
    data = example(reference)
    with pytest.raises(ValueError, match="token sequence"):
        a.confirm_tokens(data["ids"])
    rec = a.summarize(reference, data)
    assert rec["inputs"] == 84 * 136 and len(rec["choices"]) == 2
    for i, k in enumerate(a.t.api.PARENTS):
        work = rec["choices"][k]
        prior = rec["policies"]["decisions"]["designers"]["prior"][i]
        assert work["moves"]["guided-league"] == work["moves"]["guided-direct"] == prior
        assert len(work["forecast_mdeg"]) == len(reference[2][i]["pairs"])
        assert set(work["moves"]) == set(a.t.api.METHODS)
    data["ids"][0][-1] += 1
    with pytest.raises(ValueError):
        a.summarize(reference, data)
    data = example(reference)
    data["raw"]["sectors"][0][0] = 0.1
    with pytest.raises(ValueError, match="Rounding"):
        a.summarize(reference, data)


def test_repeated(reference, tmp_path):
    data = example(reference)
    one, two = tmp_path / "one", tmp_path / "two"

    def save(folder, phase, values):
        folder.mkdir(exist_ok=True)
        (folder / "run.json").write_bytes(
            a.t.encode(dict(phase=phase, source=reference[0], values=values))
        )

    save(one, "first", data)
    save(two, "repeat", data)
    assert a.collect(reference, one, two) == a.summarize(reference, data)
    with pytest.raises(ValueError, match="distinct"):
        a.collect(reference, one, one)
    for field in ("raw", "native_sha256", "ids"):
        other = deepcopy(data)
        if field == "raw":
            other["raw"]["base"][0][1] = 0.125
        elif field == "ids":
            other["ids"][0][128] += 2
        else:
            other[field] = "3" * 64
        save(two, "repeat", other)
        with pytest.raises(ValueError, match="Repeat"):
            a.collect(reference, one, two)


def test_physical():
    if not a.t.PICKS.exists():
        pytest.skip("Need full native votes")
    plan, trace = a.locked(a.t.digest(a.t.PICKS))
    for key, row in trace["choices"].items():
        children = plan["cases"][key]["children"]
        assert row["unique"] == sorted(set(row["moves"].values()))
        for name, move in row["moves"].items():
            assert row["drawings"][name] == children[move]["carbon_sha256"]
    with pytest.raises(ValueError, match="exact"):
        a.locked("0" * 64)
