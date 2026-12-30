"""Full replay of the window and an independent rebuild of the finished parts."""

import pytest

from scripts.workshop import trim_service as g


def test_sources():
    info = g.read(g.RULE)
    assert g.digest(g.RULE) == g.PIN
    assert all(g.digest(g.Path(k)) == v for k, v in info["sources"].items())
    settings, _, rows, prior = g.inputs(False)
    assert rows["weakest-31"]["mass_mDa"] == 122612813
    assert rows["mean-30"]["mass_mDa"] == 122698906
    assert rows["both-39"]["mass_mDa"] == 121972113
    assert prior["at1000"]["mean-30"] == dict(returned=4, successes=4, passed=False)
    assert len(prior["parents"]) == 12
    if g.f.parts.REFERENCE.is_file():
        rows["both-32"]["caps"] += 1
        with pytest.raises(ValueError, match="caps"):
            g.gears.assemble(rows, settings, g.service.exterior)


def test_same_outer_atoms_and_fixtures():
    if not g.f.parts.REFERENCE.is_file():
        pytest.skip("Need fixed reference")
    r = g.prepare()
    d = r.record
    assert set(d["drawings"]) == set(g.score.NAMES)
    assert d["common_teeth"]["atoms"] == 4768
    assert (
        d["common_teeth"]["sha256"]
        == "b69d32a39e4321d31640de674b138184c33e70822caab25035f0bcea894080e2"
    )
    assert d["common_teeth"]["minimum_clearance_A"] > 10.2
    for k, v in d["profiles"].items():
        body = d["drawings"][k]
        assert v["mass_mDa"] == body["mass_mDa"]
        assert len(v["estimates"]) == 8 and set(v["stiffness_A2"]) == {"04", "15", "26", "37"}
        assert body["center_change_A"] <= 0.05
        assert body["follower_atoms"] == len(r.meshes[k].follower.atoms)
    if g.PLAN.exists():
        assert g.encode(d) == g.PLAN.read_bytes()
