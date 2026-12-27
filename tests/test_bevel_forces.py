"""Force comparison invariants independent of the optional neural calculator."""

import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.bevel import forcecheck as fc
from nanollm.bevel import geometry, relaxed


def test_resultants_include_the_matching_tube():
    chunks = geometry.assembly().chunks
    assert np.array_equal(fc.output(), (chunks == 0) | (chunks == 3))
    f = np.zeros((2, len(chunks), 3), dtype="f4")
    i, j, k, m = [np.flatnonzero(chunks == a)[0] for a in range(4)]
    f[0, i, 0] = 1
    f[0, j, 0] = -1
    f[0, k, 0] = 3
    f[0, m, 0] = -3
    f[1] = -f[0]
    np.testing.assert_allclose(fc.resultant(f), fc.NN * np.array([[-2, 0, 0], [2, 0, 0]]))
    assert fc.imbalance(f) == 0
    assert np.linalg.norm(fc.resultant(f.mean(0))) == 0
    assert np.linalg.norm(fc.resultant(f), axis=1).mean() > 0
    f[1, k, 1] = np.inf
    with pytest.raises(ValueError):
        fc.resultant(f)


def test_receipt_and_damaged_prediction(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_forces as runner

    info = dict(state_id="test", array_sha256="origin")
    e = np.arange(4, dtype="f8")
    f = np.zeros((4, relaxed.N, 3), dtype="f4")
    f[0, 0, 0] = 2.5
    q = np.zeros(f.shape[:-1], dtype="f4")
    path = tmp_path / "state.npz"
    runner.save(path, info, "run", e, f, q)
    assert fc.load(path, info, "run")[1][0, 0, 0] == 2.5
    for meta, run in [
        (dict(info, state_id="other"), "run"),
        (info, "new"),
        (dict(info, array_sha256="changed"), "run"),
    ]:
        with pytest.raises(ValueError):
            fc.load(path, meta, run)
    with np.load(path, allow_pickle=False) as raw:
        data = dict(raw)
    data["force"][0, 0, 1] = 0.1
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Mismatched"):
        fc.load(path, info, "run")
    with pytest.raises(ValueError):
        runner.save(path, info, "run", e, f[:2], q)
    with pytest.raises(ValueError):
        runner.save(path, info, "run", e, f, q.astype("f8"))
    f[0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        runner.save(path, info, "run", e, f, q)


def test_check_excludes_control_and_rejects_large_displacement(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_forces as runner

    cfg = fc.settings()["checks"]
    report = dict(
        state=dict(state_id=cfg["cold_id"]),
        source=dict(protocol=fc.PIN),
        measurements={k: 0 for k in cfg if k.startswith("max_")},
        failed=[],
    )
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(report))
    assert runner.check_report(path) == report["source"]
    report["measurements"]["max_slope_ev_a"] = 1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        runner.check_report(path)
    del report["measurements"]["max_slope_ev_a"]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        runner.check_report(path)
