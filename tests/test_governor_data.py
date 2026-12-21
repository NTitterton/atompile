"""Check the public observation boundary, transitions and independent work accounting."""

import importlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from atompile.release import Package
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.transmission import governor_data as gd


@pytest.fixture
def pack(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("governor_package")


def ideal(name, sign, dt):
    # Invent a constant-speed, lossless record to test the archive without the solver.
    n = 4800
    rate = sign * 2 * np.pi / 1200
    clock = np.arange(n + 1)
    values = np.zeros((len(clock), len(gd.SENSORS) + len(gd.OUTGOING)))
    x = dict(zip((*gd.SENSORS, *gd.OUTGOING), values.T, strict=True))
    x["time_ps"][:] = clock
    x["driver_rad"][:] = clock * rate
    x["follower_rad"][:] = -clock * rate / 4 + np.pi
    x["driver_rad_ps"][:] = rate
    x["follower_rad_ps"][:] = -rate / 4
    x["next_gain"][:-1] = 1.4
    work = sign * 567 * rate / EV_TO_PN_NM
    x["load_work_ev"][:] = work * clock
    x["net_input_ev"][:-1] = x["positive_input_ev"][:-1] = work
    x["min_r_over_sigma"][:] = x["min_clearance"][:] = 1
    x["first_over_tick"][:] = -1
    x["peak_phase_tick"][:-1] = 1
    m = dict(
        readings=n,
        steps=round(n / dt),
        dt_ps=dt,
        request=dict(support_nn=8, scale=1, pitch_ps=150),
        controller=dict(interval_ps=1, speed=25, relative=0),
        drag_ev_ps=1,
        ideal_work_ev=n * work,
        stroke_angstrom=1.5,
        gain=1.4,
        target_driver_rad_ps=rate,
        ratio=0.25,
        clock=0,
        bias_torque_pn_nm=sign * 567,
        action_sha256=gd.gv.signature(x["next_gain"][:-1]),
        span_angstrom=120.0,
        axial_angstrom=3.0,
        driver_inertia_ev_ps2=2,
        follower_inertia_ev_ps2=4,
        spring_ev_a2=1,
        damping_ev_ps_a2=0,
        mass_ev_ps2_a2=1,
    )
    spin = rate**2 + 2 * (rate / 4) ** 2
    r = dict(
        id=name,
        load_pn_nm=sign * 1620,
        speed="moving",
        seating="free",
        status="completed",
        dt_ps=dt,
        steps=m["steps"],
        initial_phase_teeth=0,
        admissible=True,
        failures="",
        throughput=1,
        late_throughput=1,
        peak_reaction_nn=0,
        min_r_over_sigma=1,
        peak_phase_teeth=0,
        positive_work_ev=n * work,
        load_work_ev=n * work,
        delta_energy_ev=0,
        mount_heat_ev=0,
        energy_error_fraction=0,
        spin_ev=spin,
        full_cost_ev=n * work + spin,
        delivery=1,
        including_spin=n * work / (n * work + spin),
        first_ps=None,
        over_ps=0,
        excursions=0,
        unseen=0,
    )
    return r, values, dict(run=m)


def test_trajectory_index_and_actual_work(pack, tmp_path):
    audit = importlib.import_module("check_governor")
    groups = [ideal("f", 1, 0.01), ideal("r", -1, 0.005)]
    rows, records, ep, mp = pack.tables(tmp_path, groups)
    assert len(rows) == len(records) == 2
    assert pq.ParquetFile(mp).metadata.num_row_groups == 2
    folder = tmp_path / "release"
    pkg = Package(folder, link_large=False)
    pkg.table("episodes", "train", ep)
    pkg.table("samples", "train", mp)
    pkg.finish(pack.CARD, "AtomPile Governor", "episodes", dict(PARENT="a" * 64, TRACES="b" * 64))
    pin = digest(folder / "manifest.json")
    a = gd.Library(folder, sha256=pin)
    assert len(a) == 2 and a.episodes() == rows
    assert a.episodes(load_pn_nm=-1620) == [rows[1]]
    with pytest.raises(ValueError):
        a.episodes(invented=1)
    assert a.episodes()[0]["offset"] == 0
    for record, (_, values, entry) in zip(rows, groups, strict=True):
        path = a[record["id"]]
        assert audit.check(path)
        pack.check(entry, values, path)
        current, action, following = path.transitions()
        assert len(path) == 4800 and action.shape == (4800,)
        assert current.shape == following.shape == (4800, 2)
        assert (current == 1).all() and (following == 1).all()
        assert set(path.state) == set(gd.SENSORS)
        assert set(path.interval) == set(gd.OUTGOING) - {"next_gain"}
        path.info["admissible"] = False
        with pytest.raises(ValueError, match="failure reasons"):
            audit.check(path)
        assert a[record["id"]].info["admissible"]
        path = a[record["id"]]
        path.interval["net_input_ev"] = -path.interval["net_input_ev"]
        with pytest.raises(ValueError, match="interval work"):
            audit.check(path)
    with pytest.raises(ValueError, match="manifest"):
        gd.Library(folder, sha256="0" * 64)


def test_terminal_and_shifted_values(pack):
    summary, values, entry = ideal("a", 1, 0.005)
    row = pack.info(0, summary, entry["run"])
    batch = pack.table("a", values)
    for k in gd.OUTGOING:
        assert batch[k].null_count == 1 and not batch[k][-1].is_valid
    for k in gd.SENSORS:
        assert not batch[k].null_count
    with pytest.raises(ValueError, match="order"):
        gd.decode(row, batch.slice(1))
    with pytest.raises(ValueError, match="control law"):
        gd.decode(dict(row, target_driver_rad_ps=-1), batch)
    with pytest.raises(ValueError, match="control law"):
        gd.decode(dict(row, action_sha256="0" * 64), batch)
    for k in ["next_gain", "over_count", "net_input_ev"]:
        i = batch.schema.get_field_index(k)
        bad = batch.set_column(i, batch.schema.field(i), batch[k].fill_null(0))
        with pytest.raises(ValueError, match="null"):
            gd.decode(row, bad)
    i = batch.schema.get_field_index("time_ps")
    bad = batch.set_column(i, batch.schema.field(i), pa.array(np.arange(4801, dtype=float) + 1.0))
    with pytest.raises(ValueError, match="sample clock"):
        gd.decode(row, bad)


def test_real_paths_when_present(pack):
    path = pack.events.directory(pack.replay.ROOT, pack.replay.REPORTS)
    if not (path / "traces.json").is_file():
        pytest.skip("Requires the complete controller replay")
    audit = importlib.import_module("check_governor")
    count = 0
    for i, (r, values, entry) in enumerate(
        pack.events.archive(pack.replay.ROOT, pack.replay.REPORTS)
    ):
        row = pack.info(i, r, entry["run"])
        launch = gd.decode(row, pack.table(row["id"], values))
        assert audit.check(launch) == row["admissible"]
        count += 1
    assert count == 144
