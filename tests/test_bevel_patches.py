"""Check shell selection and the sign of an entire fragment translation."""

from pathlib import Path

import numpy as np
import pytest

from nanollm.bevel import forcecheck, geometry, patches


@pytest.fixture(scope="module")
def plan():
    import importlib.util

    name = Path("scripts/bevel_patches.py")
    module = importlib.util.spec_from_file_location("bp_driver", name)
    driver = importlib.util.module_from_spec(module)
    module.loader.exec_module(driver)
    return driver, driver.settings()


def test_neutral_patches(plan):
    _, cfg = plan
    counts = {"tooth": [25, 62, 108, 193, 264, 376], "core": [17, 64, 117, 225, 319, 474]}
    for key, expected in counts.items():
        prev = set()
        for depth, n in enumerate(expected, 1):
            t = patches.boundary(cfg[key]["seeds"], depth)
            assert prev < set(t["source"])
            assert len(t["numbers"]) == n
            assert sum(t["numbers"]) % 2 == 0
            assert len({j for _, j in t["caps"]}) == len(t["caps"])
            assert not set(t["source"]) & {j for _, j in t["caps"]}
            prev = set(t["source"])


@pytest.mark.parametrize("name", ["tooth", "core"])
def test_optional_cold_transform(name, plan):
    driver, cfg = plan
    if not (forcecheck.DATA / "manifest.json").is_file():
        pytest.skip("Download the optional Bevel Flex data")
    src = forcecheck.inputs()
    frame = next(
        r for r in patches.relaxed.frames(src, offset=1144) if r.info["state_id"] == cfg["state"]
    )
    doc = patches.patch(cfg, name, 3, frame.positions)
    numbers, x, v, moved = driver.records(doc)
    step = cfg["spacing_angstrom"]
    y = driver.coordinates(x, v, moved, step)
    t = doc["topology"]
    i, j = (t["source"].index(k) for k in cfg[name]["axis"])
    assert i not in moved and j in moved
    assert np.linalg.norm(y[i] - y[j]) == pytest.approx(doc["distance_angstrom"] + step)
    if name == "tooth":
        assert {
            geometry.assembly().chunks[t["source"][i]] for i in moved if i < len(t["source"])
        } == {3}
        assert numbers[moved].sum() % 2 == 0
        a, b = np.asarray(t["edges"]).T
        np.testing.assert_allclose(y[a] - y[b], x[a] - x[b], atol=1e-12)
    else:
        assert moved == [j]
    with pytest.raises(ValueError):
        driver.records(dict(doc, move=moved * 2))
