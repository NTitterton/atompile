"""Independent arithmetic for ranks, ties, regret and paired resamples."""

import numpy as np
import pytest

from atompile import brake_results as g

p, d = g.p, g.d


def trial():
    table = np.zeros((2, 16, 16), np.int64)
    table[0, 2, :] = 4_000_000
    table[0, 1, 0] = 8_000_000
    table[1, 1, :] = 8_000_000
    table[1, 2, :] = 8_000_000
    cover = np.full((2, 16), 128, np.int64)
    cover[0, 2] = 64
    cover[0, 1] = 8
    players = {
        k: ["01", "01"] for k in (*p.STAGES, "zero", "base", "position", "constant", "local")
    }
    players["zero"] = ["00", "00"]
    players["league"] = ["02", "02"]
    opening = {k: [0, 1] for k in p.STAGES}
    return ["XY" + "0" * 14, "XY" + "1" * 14], table, cover, players, opening


def test_ranks_ties_and_regret():
    data = g.report(*trial())
    actors = data["actors"]
    assert data["oracle"] == ["02", "01"]
    assert data["gain"] == [56_000_000, 0]
    assert data["coverage"] == [56, 0]
    assert actors["league"]["best"] == 2
    assert actors["league"]["sole_best"] == actors["league"]["tied_best"] == 1
    assert actors["supervised"]["rank"] == 1.5
    assert actors["league"]["mean"] == 0.75
    assert actors["league"]["starts"] == 96
    assert actors["zero"]["shortfall"] == 0.75
    assert data["uniform"]["mean"] == pytest.approx((0.5 + 0.0625 + 2) / 32)
    assert data["uniform"]["best"] == 3 / 16
    assert data["deltas"]["supervised"]["identical"] == 0
    assert data["deltas"]["supervised"]["mean"] == 56 / 256
    challenge = data["inspectors"]["league"]
    assert challenge["uniform"] == 1 / 64
    assert challenge["worst"] == 0.25
    assert challenge["policies"]["league"]["optimal"] == 2
    assert challenge["policies"]["league"]["positive"] == 1
    assert challenge["policies"]["league"]["regret"] == 0.25
    assert data["inspectors"]["supervised"]["policies"]["league"]["regret"] == 0


def test_exact_quantiles():
    v = np.arange(20000, dtype=np.int64) - 1000
    for q in (25, 975):
        assert g.at(v, q) / 1000 == pytest.approx(np.percentile(v, q / 10))
    with pytest.raises(ValueError):
        g.at(v[::-1], 25)


def test_retain_four_per_site_pair():
    drafts = [d.pattern(str(i) * 16, k) for k in d.PAIRS for i in range(4)]
    contrast = np.repeat(np.arange(120, dtype=np.int64) - 60, 4) * 1_000_000
    observed = g.resample(drafts, contrast)
    assert observed["draws"] == 20000 and observed["below"] == 20000
    assert observed["range"] == [-0.5 / 128] * 2
    varied = np.arange(len(drafts), dtype=np.int64) - 240
    a = g.resample(drafts, varied)
    b = g.resample(drafts, -varied)
    assert a["above"] == b["below"]
    assert a["range"] == [-x for x in reversed(b["range"])]
    assert sum(a[k] for k in ("above", "below", "zero")) == 20000
    with pytest.raises(ValueError):
        g.resample(drafts[:-1] + [drafts[0]], varied)


def test_bounds():
    drafts, table, counts, votes, challenges = trial()
    with pytest.raises(ValueError):
        g.report(drafts, table, counts, votes, dict(challenges, league=[True, 0]))
    with pytest.raises(ValueError):
        g.report(drafts, table, counts, dict(votes, league=["33"]), challenges)
    with pytest.raises(ValueError):
        g.report(drafts, table, np.zeros_like(counts), votes, challenges)
    with pytest.raises(ValueError):
        g.report(drafts, table[:, :, :15], counts, votes, challenges)
    with pytest.raises(ValueError):
        g.report(drafts, table, counts, dict(votes, oracle=["00"] * 2), challenges)


def test_repeated_family():
    drafts = [d.pattern(d.REFERENCE, pair) for pair in d.PAIRS]
    row = g.t.score.Result((0,) * 5, np.empty((0, 3), np.int64), "a" * 64)
    rows = dict.fromkeys(d.names(drafts, "repeat"), row)
    _, _, _, votes, challenges = trial()
    doc = dict(
        votes={"repeat": {k: v * 60 for k, v in votes.items()}},
        challenges={"repeat": {k: v * 60 for k, v in challenges.items()}},
        selected={"word": d.REFERENCE},
    )
    result = g.panel("repeat", drafts, rows, doc)
    assert "sensitivity" not in result and result["questions"] == 120
    assert result["actors"]["league"]["best"] == 120
    assert result["actors"]["supervised"]["tied_best"] == 120
    assert result["nomination"]["shared"]["successful"] == 0


def test_public_scores():
    if not p.RESULTS.exists():
        pytest.skip("Pending signed choices and both evaluation screens")
    report = d.read(p.RESULTS, g.digest(p.RESULTS))
    assert (
        report["votes"] == g.digest(p.PRED)
        and report["test"] == g.digest(d.TEST)
        and report["rims"] == g.digest(d.REGULAR)
    )
    assert report["panels"]["test"]["questions"] == 480
    assert report["panels"]["repeat"]["questions"] == 120
    score = report["primary"]
    assert score["win"] + score["tie"] + score["loss"] == 480
    assert score["mean"] == score["credit"] / (480 * 128_000_000)
    assert sum(report["panels"]["test"]["gain"]) == score["credit"]
