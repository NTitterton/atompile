import copy
from collections import Counter

import pytest

from nanollm.library import physical
from nanollm.synthesis import space


def setting():
    return physical.read(physical.PLAN), physical.read(physical.PREVIOUS)


def test_partition_sizes_and_grouping():
    cfg, prior = setting()
    groups = {name: physical.requests(cfg, prior, name) for name in physical.ROLES}
    groups["test"] = physical.operating_tests(cfg, prior)
    assert [len(g) for g in groups.values()] == [72, 1152, 768, 72, 128]
    assert set(groups["screen"]) <= set(groups["supervision"])
    seen = set()
    for role, reqs in groups.items():
        windows = {r.window for r in reqs}
        assert len(windows) == len(reqs)
        if role != "screen":
            assert not seen & windows
            seen.update(windows)
        for i, req in enumerate(reqs):
            conditions = physical.stresses(cfg, req, role, i)
            assert len(conditions) == (4 if role in ("test", "validation") else 3)
            assert all(c["start"] % 2 == int(role == "test") for c in conditions[1:])
    cases = Counter((r.window.pair, r.load, r.pitch) for r in groups["test"])
    assert len(cases) == 32 and set(cases.values()) == {4}
    assert len(physical.variants(groups["screen"][0], "screen", prior)) == 6
    cfg["test"]["loads"][0] = prior["loads"]["test"][0]
    with pytest.raises(ValueError, match="Repeated"):
        physical.operating_tests(cfg, prior)


def test_whole_design_projection_and_reverse():
    w = space.Window("S8-S16", 80, 3, 900, 50)
    a = dict(edits=[1, 4], span=79.625, axial=-4, registration=11)
    assert physical.project(w, a) == [1, 4, 2, 0, 11]
    assert physical.project(w, None) == list(space.CENTER)
    other = physical.reverse([None, a])
    assert other[1] == dict(edits=[4, 1], span=79.625, axial=4, registration=3)
    assert physical.project(space.Window("S16-S8", 80, 3, 900, 50), other[1]) == [4, 1, 2, 4, 3]
    assert a["registration"] == 11
    with pytest.raises(ValueError):
        physical.programs(w, {w.pair: [None, a, copy.deepcopy(a)]})


def test_greedy_coverage_complementarity():
    result = physical.select([[0, 0.8, 0.75, 0], [0, 0.1, 0.1, 0.7]], 3)
    assert result["indices"] == [0, 1, 3]
    assert result["mean_best"] == pytest.approx([0, 0.45, 0.75])
    assert physical.select([[1.0, 0.6, 0.6]], 3)["indices"] == [0, 1, 2]
    with pytest.raises(ValueError):
        physical.select([[1.0, float("nan")]], 2)


@pytest.mark.skipif(
    not (physical.ASSEMBLY / "manifest.json").exists(), reason="Requires the assembly release"
)
def test_all_nominations_are_legal():
    cfg, prior = setting()
    pool = physical.nominations(cfg, prior)
    domain = space.Domain()
    for req in physical.requests(cfg, prior, "screen"):
        programs = physical.programs(req.window, pool)
        assert len(programs) == 65
        for program in programs:
            domain.build(req.window, program)
    pool["S16-S8"] = physical.reverse(pool["S8-S16"])
    for req in physical.operating_tests(cfg, prior):
        for program in physical.programs(req.window, pool):
            domain.build(req.window, program)
