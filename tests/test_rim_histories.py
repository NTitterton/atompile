"""Exercise stopped angle paths and signed pulse branches without a simulator."""

from __future__ import annotations

import json

import pytest
from test_rim_reversal import cycles
from test_shape_change import histories

from atompile import rim_histories as h


def test_pulse_ancestry_and_energy():
    header = dict(energy_A_eV=-50.0, energy_B_eV=-50.01)
    item = dict(
        step="7.500",
        changed="b" * 64,
        history="example",
        drawing="drawing",
        header_json=json.dumps(header),
    )
    arms = cycles()
    index = 0
    for branch in arms.values():
        for entry in branch:
            value = entry["relative"]
            entry["record"].update(
                state_sha256=f"{index:064x}", energy_eV=header["energy_A_eV"] + value["from_A_eV"]
            )
            index += 1
    rows = list(h.pulse_rows(item, arms, {}))
    assert len(rows) == 15
    assert sum(r["start_sha256"] == item["changed"] for r in rows) == 5
    for prev, row in zip(rows[:-1], rows[1:], strict=True):
        if row["arm"] == prev["arm"]:
            assert row["start_sha256"] == prev["state_sha256"]
            assert row["index"] == prev["index"] + 1
    assert [q["status"] for q in rows[:8] if not q["torque_pN_nm"]] == list("ABAB")
    arms["hold"][0]["relative"]["from_A_eV"] += 1e-5
    with pytest.raises(ValueError, match="reference energy"):
        list(h.pulse_rows(item, arms, {}))


def test_knots_and_work():
    header = dict(energy_A_eV=0.0, energy_B_eV=0.0, torque=1000)
    item = dict(history="id", drawing="base", torque_pN_nm=1000)
    series = histories()
    for curve in series.values():
        for row in curve:
            row["state_sha256"] = f"{row['index']:064x}"
    samples = dict(
        curves=series,
        knots={
            str(k): dict(
                energy_error_eV=0.0,
                force_error_eV_A=1e-7,
                solver=dict(refine=dict(residual_eV_A=0.0)),
            )
            for k in range(1, 8)
        },
    )
    assert h.knot_checks(samples, header)["resolved"]
    scored = list(h.sample_rows(item, series["bent"]))
    assert len(scored) == 65
    assert scored[0]["internal_eV"] == scored[0]["forward_eV"] == 0
    assert scored[-1]["reverse_eV"] == scored[-1]["opposite_eV"] == 0
    assert max(r["internal_eV"] for r in scored) == pytest.approx(0.6)
    samples["knots"]["1"]["force_error_eV_A"] = 3e-6
    with pytest.raises(ValueError, match="Inconsistent"):
        h.knot_checks(samples, header)
    samples["knots"].pop("1")
    with pytest.raises(ValueError, match="Missing"):
        h.knot_checks(samples, header)
    assert h.knot_checks(dict(failure="solver"), header)["stop"] == "solver"
    for note in ("", 2):
        with pytest.raises(ValueError):
            h.knot_checks({"failure": note}, header)
    with pytest.raises(ValueError):
        h.knot_checks(dict(samples, failure="interrupted"), header)


def test_reject_unidentified_snapshot(tmp_path):
    with pytest.raises(ValueError):
        h.evidence(tmp_path, sha256="0" * 63)
    with pytest.raises(ValueError):
        h.evidence(tmp_path, sha256=h.ORIGINAL)
