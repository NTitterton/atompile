"""Use the same physical interpretation in a single answer and a full batch."""

import numpy as np
import pytest

from nanollm.workshop import tooth_repairer as r


@pytest.fixture(scope="module")
def case():
    # Two phases, sixteen first-choice cuts different from the physical digit 0.
    terms = np.zeros((8, 16, 256), dtype=np.int64)
    terms[:, :, :] = (r.q.c.LETTERS[:, 0] != 2) * 100
    return r.q.Feedback.measure("3" * 16, terms, 2)


@pytest.mark.parametrize("mode", r.task.MODES)
def test_one(case, mode):
    seed = r.g.SEEDS[0]
    name = r.a.label(seed, "league")
    opponent = r.a.label(seed, "tester")
    raw = {k: np.zeros(r.choices.width(k), dtype=np.float32) for k in r.choices.PLAYERS}
    raw["base"][:2] = [25, 34]
    raw[name][:2] = raw["base"][:2]
    raw[name][63] = 11
    raw[opponent][7] = 1
    rows = {key: value.tolist() for key, value in raw.items()}
    one = r.describe(r.q.TEST[0], case, mode, "league", seed, rows)
    assert one["decision"]["tester"]["load_pN_nm"] == -788
    assert one["decision"]["action"] == 48 and one["decision"]["tooth"] == 15
    assert one["decision"]["word"] == "2" * 15 + "3"
    assert one["prompt"] == r.q.prompt(r.q.TEST[0], case, "ranked")
    block = {m + "/" + k: z[None] for m in r.task.MODES for k, z in raw.items()}
    choices, _ = r.players.decoder.decode(block, [case], r.b.t.excluded(), [0])
    assert choices["actions"][mode + "/" + name] == [one["decision"]["action"]]
    assert choices["designs"][mode + "/" + name] == [one["decision"]["word"]]


def test_base(case):
    raw = {"base": [0.0] * 72}
    keep = r.describe(r.q.TEST[0], case, "plain", "base", None, raw)["decision"]
    assert keep["action"] == 0 and keep["tooth"] is None
    assert keep["original"] == keep["word"]
    with pytest.raises(ValueError):
        r.describe(r.q.TEST[0], case, "plain", "base", 1, raw)
    with pytest.raises(ValueError):
        r.describe(r.q.TEST[0], case, "unknown", "base", None, raw)


def test_committed_answers():
    p = r.players
    if not p.PICKS.exists():
        pytest.skip("Awaiting committed decisions")
    note, _, probes = p.locked(p.digest(p.PICKS), p.digest(p.b.OBS))
    raw = p.load()
    for mode in r.task.MODES:
        for key in r.a.ARMS[:3]:
            for seed in r.g.SEEDS:
                for i in (0, 479):
                    out = r.recorded(note, raw, probes, mode, key, seed, i)
                    assert out["mode"] == mode and out["index"] == i
