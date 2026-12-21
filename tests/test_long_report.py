from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import long_drive as report
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from nanollm.gears import dynamics, large, tournament
from nanollm.gears import long_drive as ld

P = large.read(ld.PLAN)
ORIGINAL = large.read(ld.PARENT)


def example_study():
    return dict(
        plan=P, programs={k: ORIGINAL["programs"][k] for k in P["arms"]}, setups=ld.settings(P)
    )


def exact_motion(study, key):
    """A solvable constant-output case to isolate work and signed angle accounting."""
    plan = study["plan"]
    spec = report.metadata(study, key, ORIGINAL["parts"])
    dt, ends, _ = ld.grid(plan, key[0])
    trace = np.zeros((ends[-1] + 1, 11))
    t = trace[:, 0] = np.arange(len(trace)) * dt
    sign = np.sign(spec["load_pn_nm"])
    pitch = spec["pitch_ps"]
    rate = sign * np.pi / (8 * pitch)
    time = t
    if key[0] == "cold":
        time = np.where(
            t < pitch, (t - pitch / np.pi * np.sin(np.pi * t / pitch)) / 2, t - pitch / 2
        )
    trace[:, 1] = rate * time
    trace[:, 2] = np.pi + np.pi / 16 * (0.5 + spec["clock"]) - trace[:, 1] / 2
    trace[:, 3] = -rate / 2
    if key[0] == "cold":
        trace[0, 3] = 0
    inertia = spec["inertia_amu_a2"]
    trace[:, 5] = 1 - 0.5 * dynamics.INERTIA_CONVERSION * inertia * trace[:, 3] ** 2
    trace[:, 6] = sign
    trace[:, 8:10] = 1.0
    trace[ends[0] + 2, 9] = 2
    trace[:, 10] = abs(trace[:, 1])
    pair = SimpleNamespace(ratio=0.5, follower=SimpleNamespace(inertia=inertia))
    return ld.observe(trace, pair, plan, key[0])


@pytest.mark.parametrize("mode", ld.MODES)
@pytest.mark.parametrize("i", [1, 49])
def test_portable_turns_and_signed_motion(mode, i):
    key = (mode, i, "compact_both")
    study = example_study()
    study["plan"] = dict(P, stepsize_ps=15.0)
    r = exact_motion(study, key)
    parts = ORIGINAL["parts"]
    entry = dict(result=r, digest=tournament.fingerprint(r))
    row = report.record(study, key, parts, entry)
    row = pa.Table.from_pylist([row], schema=report.SCHEMA).to_pylist()[0]
    assert report.recover(row, study, key, parts) == r
    assert r["passed"] and r["credit"] == pytest.approx(1)
    assert r["cycles"][1]["peak_step"] == 2
    assert row["samples"][-1]["time_ps"] == 14400 + 75 * (mode == "cold")
    row["load_pn_nm"] *= -1
    with pytest.raises(ValueError, match="installation"):
        report.recover(row, study, key, parts)
    row["load_pn_nm"] *= -1
    row["cycles"][1]["delivery_fraction"] = 0.2
    with pytest.raises(ValueError, match="trajectory"):
        report.recover(row, study, key, parts)
    with pytest.raises(ValueError, match="delivery"):
        report.check_boundaries(row, study["plan"])
    row["samples"][8]["output_rad"] += 0.01
    with pytest.raises(ValueError, match="registration"):
        report.check_boundaries(row, study["plan"])


def test_bootstrap_common_passes_and_start_coverage():
    draws = report.bootstrap(P, ld.settings(P))
    assert draws.shape == (8192, 64)
    assert np.array_equal(draws, report.bootstrap(P, ld.settings(P)))
    assert (draws // 16 == np.arange(64) // 16).all()
    left, right = (dict(passed=True, whole=dict(delivery_fraction=x), credit=x) for x in (0.7, 0.4))
    miss = dict(passed=False, whole=None, credit=0)
    result = report.compare([left, miss], [right, right], np.array([[0, 0], [0, 1], [1, 1]]))
    assert result["common_delivery"]["difference"] == pytest.approx(0.3)
    assert result["common_delivery"]["empty_draws"] == 1
    assert result["pass_fraction"]["difference"] == -0.5
    assert result["credit"]["difference"] == pytest.approx(-0.05)
    assert report.common([miss], [left])["difference"] is None


def test_complete_unseated_archive_roundtrip_and_damage(tmp_path, monkeypatch):
    study = example_study()
    study["experiment"] = dict(source={"_contact.so": "a", "_trajectory.so": "b"})
    missing = dict(
        status="unseated",
        reason=ld.duty.UNSEATED[0],
        passed=False,
        credit=0.0,
        cycles=[],
        whole=None,
        indices=[],
        samples=[],
    )
    entry = dict(result=missing, digest=tournament.fingerprint(missing))
    raw = {t: entry for t in ld.tasks(study)}
    monkeypatch.setattr(ld, "collect", lambda *args, **kwargs: (study, raw))
    monkeypatch.setattr(ld, "recipe", lambda: study)
    root = tmp_path / "input"
    dest = tmp_path / "data"
    atomic_json(root / "recipe.json", study)
    result = report.build(root, dest)
    assert result["rows"] == 384 and result["steps"] == 0
    assert result["primary"]["difference"] == 0
    assert result["summary"]["compact_stock"]["by_turn"][0]["started"] == 0
    pkg = Package(tmp_path / "snap")
    report.add_release(pkg, dest)
    assert pkg.totals["long_drive"]["diagnostic"] == 384
    with pytest.raises(FileExistsError):
        report.build(root, dest)
    table = dest / "long_drive.parquet"
    data = pq.read_table(table).to_pylist()
    data[-1]["credit"] = 0.9
    pq.write_table(pa.Table.from_pylist(data, schema=report.SCHEMA), table)
    meta = large.read(dest / "manifest.json")
    meta["table"]["sha256"] = digest(table)
    atomic_json(dest / "manifest.json", meta)
    with pytest.raises(ValueError, match="trajectory"):
        report.check(dest)
