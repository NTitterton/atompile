from copy import deepcopy
from types import SimpleNamespace

import pytest

from nanollm.rival import game, league
from nanollm.workshop import shims as s


def test_shims_counts():
    panels = s.sites()
    assert len(set(panels["train"] + panels["test"])) == 1792
    assert panels["refine"] == panels["test"][:32]
    assert panels["endurance"] == panels["test"][:48]
    assert [s.schedule(k)["launches"] for k in s.PANELS] == [73176, 12264, 1536, 2304]
    assert s.schedule("train")["unique_designs"] == 342
    with pytest.raises(ValueError):
        s.mode("test1")


def test_shims_actual_spacing():
    for panel in ("train", "test"):
        for site in s.sites()[panel]:
            menu = s.choices(site)
            case = site.trials()[0]
            assert len(menu) == 6
            assert menu[:3] == s.originals()
            for a, b in zip(menu[:3], menu[3:], strict=True):
                assert a.masks == b.masks == (0, 963)
                assert a.clock == b.clock
                assert abs(b.span + case["span_delta"] - a.span) <= 0.025 + 1e-12
                assert abs(b.axial + case["axial_delta"] - a.axial) <= 0.1 + 1e-12
                assert 20 * (b.span - a.span) == pytest.approx(round(20 * (b.span - a.span)))
                assert 5 * (b.axial - a.axial) == pytest.approx(round(5 * (b.axial - a.axial)))


def test_shims_even_ties():
    t = SimpleNamespace(trials=lambda: [dict(span_delta=0.025, axial_delta=-0.1)])
    assert s.correction(t) == (0, 0)


@pytest.mark.parametrize(
    "key,delta",
    [("train", "aa"), ("test", None), ("test", "abc"), ("refine", None), ("endurance", None)],
)
def test_require_seal(tmp_path, key, delta):
    with pytest.raises(ValueError):
        s.run(tmp_path, key, sha256=delta)


def fake_pair(which):
    def launch(i):
        return dict(steps=3, admissible=i == which, credit=int(i == which) * 0.5)

    return dict(speed=[launch(i) for i in range(4)], torque=[launch(i + 4) for i in range(4)])


def test_collapse_matches(monkeypatch):
    monkeypatch.setattr(s.rows, "verify", lambda b, site, spec, p: s.rows.score(p))
    site = game.Installation(0, 0, 0, 0, 0, 0)
    assert s.choices(site) == s.originals() * 2
    mock = [fake_pair(i) for i in (0, 6, 7)]
    labels = s.read_site(site, s.mode("train"), mock)
    assert labels[:3] == labels[3:]
    assert labels[1]["passed"] == [0, 0, 0, 0, 0, 0, 1, 0]
    with pytest.raises(ValueError):
        s.read_site(site, s.mode("train"), mock * 2)


def test_shims_replay(monkeypatch, tmp_path):
    monkeypatch.setattr(
        s.study,
        "measure",
        lambda pool, builds, site, spec: [fake_pair(i) for i in range(len(builds))],
    )
    monkeypatch.setattr(s.rows, "verify", lambda b, site, spec, p: s.rows.score(p))
    # These two synthetic entries fit in a small temporary filesystem.
    result = s.run(tmp_path, "train", pool=True, stop=2, reserve=1)
    assert result == s.run(tmp_path, "train", stop=2)
    with pytest.raises(ValueError):
        s.run(tmp_path, "train", stop=3)
    path = tmp_path / "train" / "site-0000.json.gz"
    orig = league.restore(path)
    damaged = deepcopy(orig)
    damaged["request"]["site"] = 2
    path.unlink()
    league.store(path, damaged)
    with pytest.raises(ValueError, match="Unexpected request"):
        s.run(tmp_path, "train", stop=2)
    path.unlink()
    orig["data"].pop()
    league.store(path, orig)
    with pytest.raises(ValueError, match="distinct"):
        s.run(tmp_path, "train", stop=2)
