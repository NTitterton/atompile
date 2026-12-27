"""A motion export keeps true samples, cap identity and every recorded failure."""

import base64
import json
import re
from pathlib import Path

import numpy as np
import pytest

from nanollm.rival import bench, command, game, session


@pytest.fixture
def view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import replay

    return replay


def test_keeps_disjoint_peaks_and_ends(view):
    samples = np.zeros((64001, 10))
    samples[:, 0] = np.arange(len(samples)) * 0.005
    samples[:, 8] = 1.2
    samples[51, 9] = 61
    samples[58, 8] = 0.45
    samples[77, 4] = -0.406
    samples[36701, 9] = 9
    data = view.sample(samples)
    trace = np.frombuffer(base64.b64decode(data["path"]), "<f4").reshape(-1, 6)
    assert 160 <= data["count"] == len(trace) <= 801
    assert trace[0, 0] == 0 and trace[-1, 0] == 320 and np.all(np.diff(trace[:, 0]) > 0)
    assert 9 in trace[:, 5]
    np.testing.assert_allclose(trace[data["peaks"]], samples[[51, 58, 77]][:, view.CHANNELS])
    samples[1, 0] = 0
    with pytest.raises(ValueError):
        view.sample(samples)


def test_rotated_local_sites_and_caps(view):
    b, stress = bench.request(command.read(Path("examples/briefs/repair.json")))
    mesh, _ = game.placement(game.Build(0, 59, b.span, b.axial, b.clock), stress)
    for side, code, rotor, count in ((0, 0, mesh.driver, 0), (1, 59, mesh.follower, 320)):
        raw = view.body(mesh, side, code)
        sites = np.frombuffer(base64.b64decode(raw["points"]), "<i2").reshape(-1, 4)
        assert raw["count"] == len(sites)
        assert raw["caps"] == count == (sites[:, 3] == 2).sum()
        assert np.max(abs(sites[:, :3] / 100 - rotor.atoms.xyz)) <= 0.00500000001
        np.testing.assert_array_equal(
            np.where(sites[:, 3] == 2, 1, sites[:, 3]), rotor.atoms.numbers
        )


def test_unseated_must_match_reason(view, monkeypatch):
    b, stress = bench.request(command.read(Path("examples/briefs/repair.json")))
    mesh, mount = game.placement(b, stress)

    def refuse(*args, **kw):
        raise ValueError("Unresolved initial load")

    monkeypatch.setattr(view.tandem, "run", refuse)
    original = dict(status="unseated", reason="Unresolved initial load")
    assert view.physical(mesh, mount, stress.trials()[1], original, session.MODE) is None
    original["reason"] = "No initial collision-free mesh"
    with pytest.raises(ValueError, match="Unresolved"):
        view.physical(mesh, mount, stress.trials()[1], original, session.MODE)


def test_attribution_and_html_safety(view, tmp_path):
    manual = {"model": {"kind": "manual"}}
    assert view.attribution(manual, None, None) == manual["model"]
    with pytest.raises(ValueError, match="live"):
        view.attribution(manual, None, "3" * 64)
    file = tmp_path / "view.html"
    original = {"notice": "</script><script>1</script>"}
    view.write(original, file)
    text = file.read_text()
    assert original["notice"] not in text
    assert json.loads(re.search(r'id="raw">(.*?)</script>', text).group(1)) == original
    assert "fetch(" not in text
    with pytest.raises(FileExistsError):
        view.write(original, file)


def test_accepts_only_supported_recorded_actions(view):
    for name in command.POLICIES:
        source = dict(kind="replayed_actions", policy=name)
        assert view.attribution({"model": source}, None, None) == source
    with pytest.raises(ValueError, match="command source"):
        view.attribution({"model": dict(kind="replayed_actions", policy="unknown")}, None, None)
    with pytest.raises(ValueError, match="manifest"):
        pin = "z" * 64
        view.attribution({"model": dict(kind="live", policy="gain", model=pin)}, None, pin)


def test_fixed_cut_preserves_first_mount_and_installation(view):
    from types import SimpleNamespace

    request = command.read(Path("examples/briefs/repair.json"))
    _, stress = bench.request(request)
    opening = game.Build(28, 60, 80.5, 5.4, 7)
    source = SimpleNamespace(first=opening, installation=stress)
    trials = []

    def measure(b, s, mode):
        assert b == game.Build(0, 59, opening.span, opening.axial, opening.clock)
        assert s is stress
        trials.append(mode)
        return [dict(credit=0.125, utility=0.25, admissible=True)] * 4

    results = view.fixed_cut(source, measure)
    assert trials == [session.MODE, session.TEST]
    assert len(results) == 2
    assert results[0]["summary"]["passed"] == 4
    assert results[1]["build"] == [0, 59, 80.5, 5.4, 7]
    assert source.first == opening


def measured(role):
    return json.loads(Path("reports/fixed-duty.json").read_bytes())[role]


def test_replay_across_sum_versions(view):
    from nanollm.rival import portable

    for name in ("uniform", "selected"):
        case = measured(name)
        data, result = case["session"], case["result"]
        untouched = json.dumps(case)
        h, _ = view.check(data, result, None)
        assert json.dumps(case) == untouched
        for row in [*data["candidates"], result["refinement"]]:
            row["summary"] = portable._report(row["measurements"], portable._compensated)
        result["summary"] = data["candidates"][data["choice"]]["summary"]
        assert json.dumps(case) != untouched
        assert view.check(data, result, None)[0].record() == h.record()
        # Resuming a Python 3.12 record on the Python 3.11 reader must not rerun prior motion.
        b, s = h.first, h.installation
        assert bench.experiment(None, b, s, [], previous=data).record() == h.record()


def test_mixed_sums_rejected(view):
    from nanollm.rival import portable

    case = measured("uniform")
    data, result = case["session"], case["result"]
    row = data["candidates"][0]
    alternate = portable._report(row["measurements"], portable._compensated)
    assert row["summary"] != alternate
    row["summary"] = alternate
    with pytest.raises(ValueError, match="summation"):
        view.check(data, result, None)


@pytest.mark.parametrize(
    "override", ["grade", "mean", "training", "selected", "candidate", "steps", "changed"]
)
def test_portable_still_checks_all_values(view, override):
    sample = measured("selected")
    data, info = sample["session"], sample["result"]
    fine = info["refinement"]
    if override == "grade":
        stats = data["candidates"][2]["summary"]
        stats["grade"] = np.nextafter(stats["grade"], np.inf)
    elif override == "mean":
        stats = fine["summary"]
        # Move from the uncorrected value in the direction opposite to compensation.
        stats["mean_credit"] = np.nextafter(stats["mean_credit"], -np.inf)
    elif override == "training":
        stats = info["summary"]
        stats["training"] = np.nextafter(stats["training"], -np.inf)
    elif override == "selected":
        info["selected"] = 0
    elif override == "candidate":
        fine["candidate"] = 0
    elif override == "steps":
        fine["measurements"][0]["steps"] += 1
    else:
        data["candidates"][1]["changed"] = False
    with pytest.raises(ValueError):
        view.check(data, info, None)
