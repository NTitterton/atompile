"""Recover the choices, atom identities, measurement order and exact drive request."""

import base64
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from test_rebuild_results import tables

from atompile import guide, rebuild_game, rebuild_results
from nanollm.workshop import drive_replay
from nanollm.workshop import rebuild as r


@pytest.fixture
def view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import rebuild_view

    return rebuild_view


@pytest.mark.parametrize(
    "side,mask,expected",
    [("S8", 0, 4518), ("S8", 128, 4462), ("S8", 832, 4358), ("H16", 963, 11274)],
)
def test_local_atom_order_and_precision(view, side, mask, expected):
    item = r.rows.variant(side, mask)
    data = view.points(item)
    blob = base64.b64decode(data["points"], validate=True)
    assert len(blob) == 7 * expected
    atoms = np.asarray(list(struct.iter_unpack("<Bhhh", blob)))
    left = len(item.retained)
    assert np.array_equal(atoms[:left, 0], item.part.atoms.numbers[:left])
    assert np.all(atoms[left:, 0] == 0)
    assert np.allclose(
        atoms[:, 1:] / view.XYZ, item.part.atoms.xyz, rtol=0, atol=0.5 / view.XYZ + 1e-12
    )
    assert len(atoms) - left == data["caps"] == len(item.caps)
    assert len(item.removed) == data["removed"]
    assert data["rows"] == list(item.recipe)


def reading():
    return dict(
        status="completed",
        admissible=True,
        failures=[],
        initial_phase_teeth=-0.12468,
        load_work_ev=12.3457,
        positive_work_ev=15.788,
        delta_energy_ev=-2.65,
    )


def test_phase_supply_failure_and_seating(view):
    trial = reading()
    faults = [[]]
    assert view.RECORD.size == 7
    code, phase, work, supply = struct.unpack("<BhHH", view.pack(trial, faults))
    assert (code, work, supply) == (0, 1235, 1844)
    assert phase / view.PHASE == pytest.approx(trial["initial_phase_teeth"], abs=0.5 / view.PHASE)
    trial.update(delta_energy_ev=1.4)
    assert view.RECORD.unpack(view.pack(trial, faults))[-1] == 1579
    trial.update(admissible=False, failures=["reaction", "speed"])
    blocked = view.pack(trial, faults)
    assert blocked == struct.pack("<BhHH", 1, phase, 0, 0)
    assert view.pack(trial, faults) == blocked
    trial.update(status="unseated", initial_phase_teeth=None, failures=["seating"])
    assert view.RECORD.unpack(view.pack(trial, faults)) == (2, view.ABSENT, 0, 0)
    assert faults == [[], ["reaction", "speed"], ["seating"]]


@pytest.mark.parametrize(
    "bad",
    [
        {"admissible": 0},
        {"failures": None},
        {"failures": ["reaction"]},
        {"failures": [3], "admissible": False},
        {"status": "unseated", "initial_phase_teeth": None},
        {"status": "unseated", "admissible": False, "failures": ["x"]},
        {"initial_phase_teeth": 0.5},
        {"load_work_ev": -1},
        {"positive_work_ev": float("nan")},
        {"positive_work_ev": -35},
        {"positive_work_ev": 655.5},
        {"load_work_ev": 670},
    ],
)
def test_no_clipping_or_missing_flags(view, bad):
    with pytest.raises(ValueError):
        view.pack({**reading(), **bad}, [[]])


def test_recover_moves_from_public_record(view):
    groups, _, _, rows = tables()
    data = rebuild_results.read_decisions(groups["screen"], rows)
    for i, row in enumerate(groups["screen"]):
        x = view.choices(row, data, i)
        for j, (mask, span, axial, clock) in enumerate(x["m"]):
            request = dict(
                machine=dict(s8_mask=mask, h16_mask=963, span=span, axial=axial, clock=clock),
                installation=x["s"],
                normalized=x["x"],
            )
            assert request == rebuild_game.request(row["installation"], rebuild_game.MOVES[j])
            site = r.sites()["test"][i]
            assert drive_replay.request(request) == (r.menu(site)[j], site)
        second = rebuild_game.retained(row)
        for variant in ("observed", "swapped"):
            for a, (name, seed) in enumerate(rebuild_results.KEYS):
                k = variant, rebuild_results.key(name, seed)
                j = int(x[variant][a])
                assert j == data.proposed[k][i]
                if name != "tester":
                    assert second[j] == data.installed[k][i]
        assert x["c"] == [0, 0, 1, 2]
    data.installed["observed", "base"][0] = 1
    with pytest.raises(ValueError, match="retained"):
        view.choices(groups["screen"][0], data, 0)


def test_compact_ledger_expands_shared_candidate(view, monkeypatch):
    groups, _, _, _ = tables()
    examples = []
    for rows in groups.values():
        for row in rows:
            # Simulate A and B resolving to the same physical candidate.
            row["candidate"] = [0, 1, 1, 2, 3, 4, 5]
            row["passed"][2] = row["passed"][1].copy()
            for slot in range(6):
                bits = row["passed"][row["candidate"].index(slot)]
                for d, drive in enumerate(view.shim_game.STARTS):
                    for j, case in enumerate(view.shim_game.CASES):
                        passed = bool(bits[4 * d + j])
                        v = reading()
                        v.update(
                            id=row["id"],
                            candidate=slot,
                            drive=drive,
                            case=case,
                            admissible=passed,
                            failures=[] if passed else [case],
                        )
                        examples.append(v)

    # Geometry checks on the raw physical rows have their own fixtures.
    def check(drawings, seq, trials):
        return dict(games=len(list(seq)), measurements=len(trials))

    monkeypatch.setattr(view.geometry, "verify_starts", check)
    packed = view.ledger(None, groups, reversed(examples))
    assert packed["physical"] == len(examples)
    decoded = list(view.RECORD.iter_unpack(base64.b64decode(packed["outcomes"], validate=True)))
    offset = 0
    for stage in rebuild_results.STAGES:
        for i, row in enumerate(groups[stage]):
            assert packed["offsets"][stage][i] == offset
            seq = decoded[offset : offset + 56]
            assert seq[8:16] == seq[16:24]
            assert [int(p[0] == 0) for p in seq] == sum(row["passed"], [])
            offset += 56
    assert offset == len(decoded)
    item = examples[0]
    item.update(admissible=not item["admissible"], failures=["slip"] if item["admissible"] else [])
    with pytest.raises(ValueError, match="position"):
        view.ledger(None, groups, examples)


def test_no_active_data_or_overflow(view):
    page = view.render({"site": "</script><script>1</script>"})
    assert page.count("<script") == 2 and "__REBUILD_JSON__" not in page
    assert "fetch(" not in page and ".innerHTML" not in page
    assert "default-src 'none'" in page and 'src="http' not in page
    assert 'id="pose"' in page and 'id="screen"' in page
    with pytest.raises(ValueError):
        view.render({"x": float("nan")})
    with pytest.raises(ValueError):
        view.render({"x": "x" * 1_000_000})


def test_public_measurements_and_html(view):
    archive = rebuild_game.DIRECTORY
    edition = guide.read()["editions"].get("rebuild")
    tables = [
        ("games", "test"),
        ("measurements", "test"),
        ("decisions", "test"),
        ("rotors", "geometry"),
    ]
    if not (
        edition
        and view.PAGE.exists()
        and all((archive / "data" / a / b).exists() for a, b in tables)
    ):
        pytest.skip("Retrieve the four Rebuild tables and the published page")
    payload = view.payload(archive, edition["manifest"])
    page = view.PAGE.read_text()
    assert view.render(payload) == page
    data = json.loads(
        page.split('id="measurements" type="application/json">', 1)[1].split("</script>", 1)[0]
    )
    assert data["physical"] == 47296
    assert len(data["sites"]) == 384
    assert len(base64.b64decode(data["outcomes"])) == data["stride"] * 848 * 7 * 8
    assert data["summary"]["test"]["paired"] == json.loads(view.REPORT.read_bytes())["primary"]
