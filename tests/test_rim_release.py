"""All 416 load removals must use a checked, physically identified start."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def sim(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import release_rim

    return release_rim


def test_release_identity(sim):
    sim.fixed()
    plan = json.loads(sim.PLAN.read_bytes())
    assert plan["specification"] == sim.PIN
    assert plan["source"] == sim.digest(Path(sim.__file__))
    assert plan["analysis"] == sim.digest(Path(sim.returns.__file__))
    for mode, n in zip(sim.returns.PATHS, (320, 96), strict=True):
        a, b = sim.lookup(mode)
        assert len(a["states"]) == len(b["responses"])
        seen = set()
        for uid, s in a["states"].items():
            q = plan["records"][mode + "." + uid]
            root = s["record"]
            if root["failure"]:
                assert q["failure"] == root["failure"]
                continue
            zero, loaded = sim.returns.access(root, mode)
            assert q["zero"] == zero["state_sha256"]
            assert q["states"] == {k: row["state_sha256"] for k, row in loaded.items()}
            seen.update(q["states"].values())
        assert len(seen) == n


def test_failures_are_observations(sim, tmp_path, monkeypatch):
    def failed(*args):
        raise ValueError(sim.lab.FAILURES[0])

    monkeypatch.setattr(sim.p.original, "reading", failed)
    endpoint = tmp_path / "unloaded.bin"

    def attempt():
        return sim.solve(None, None, None, None, None, endpoint)

    assert attempt()["failure"] == sim.lab.FAILURES[0]
    endpoint.write_bytes(b"state")
    with pytest.raises(ValueError):
        attempt()


def test_check_set(sim, tmp_path):
    groups = [("direct", "drawing")]
    folder = tmp_path / "direct.drawing"
    folder.mkdir()
    file = folder / "receipt.json"
    file.write_bytes(b"1234")
    sim.seal(tmp_path, "INPUTS.json", {}, False)
    for name in ("PASS.json", "REPEATED.json"):
        sim.seal(tmp_path, name, {"direct.drawing": sim.digest(file)}, False)
    assert sim.checked(tmp_path, {}, groups)["entries"] == 1
    file.write_bytes(b"5678")
    with pytest.raises(ValueError):
        sim.checked(tmp_path, {}, groups)
