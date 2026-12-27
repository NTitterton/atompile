"""Force sign, member flags and frozen-basis subtraction on small arrays."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_patch_results as r

    return r


def fragment():
    return dict(
        topology=dict(numbers=[6, 6, 1, 1]),
        coordinates_angstrom=[[i, 0.0, 0.0] for i in range(4)],
        axis=[1.0, 0.0, 0.0],
        move=[1, 2, 3],
    )


def test_full_piece_and_member_flags(driver):
    f = np.zeros((4, 4, 3))
    f[:, 0, 0] = 100.0
    f[:, 1:, 0] = [0.1, 0.2, 0.3]
    f[:, 2, 1] = 0.8
    mid = dict(force_ev_a=f, energy_ev=np.zeros(4))
    minus = dict(energy_ev=np.full(4, 0.0006))
    plus = dict(energy_ev=np.full(4, -0.0006))
    m = driver.quantities(fragment(), mid, minus, plus, 0.001, 4, 0.05)
    assert m["projected_ev_a"] == pytest.approx(0.6)
    assert m["length_ev_a"] == pytest.approx(1.0)
    assert m["interpret"] and m["max_error_ev_a"] < 1e-10
    minus["energy_ev"][1] = 0.0001
    m = driver.quantities(fragment(), mid, minus, plus, 0.001, 4, 0.05)
    assert m["failed_members"] == [1] and not m["interpret"]
    assert m["projected_ev_a"] == pytest.approx(0.6)
    plus["energy_ev"][0] = np.nan
    with pytest.raises(ValueError):
        driver.quantities(fragment(), mid, minus, plus, 0.001, 4, 0.05)


def test_positive_gaps_required_at_fixed_and_shifted_positions(driver):
    mid = dict(
        force_ev_a=np.zeros((1, 4, 3)),
        energy_ev=[1.0],
        gap_ev=1.0,
        ao=6,
        cycles=4,
        points=500,
        dispersion_ev=0.0,
        dispersion_force_ev_a=np.zeros((4, 3)),
    )
    shift = dict(mid, gap_ev=0.0)
    for sequence in ((shift, mid, mid), (mid, shift, mid), (mid, mid, shift)):
        with pytest.raises(ValueError, match="gap"):
            driver.quantities(fragment(), *sequence, 0.001, 1, 0.005)


def test_counterpoise_removes_ghost_response(driver):
    method = {}
    book = {"inputs/tooth-1": fragment()}
    for pos, h in (("minus", -0.002), ("plus", 0.002)):
        book[f"{driver.PBE}/tooth-1-{pos}"] = dict(
            energy_ev=[-0.25 * h], recipe=dict(origin="id"), points=502, ao=70
        )
        for side, k in (("input", 1), ("output", 2)):
            recipe = dict(
                protocol=driver.base.PIN,
                origin="id",
                key="tooth-1",
                extra=driver.digest(Path(driver.extra.__file__)),
                model=method,
                step=h,
                real=side,
            )
            book[f"counterpoise/tooth-1-{side}-{pos}"] = dict(
                recipe=recipe,
                ao=70,
                points=502,
                cycles=6,
                electrons=6 if side == "input" else 8,
                gap_ev=2.0,
                aux=103,
                electronic_ev=-0.1 * k * h,
            )
    row = driver.counterpoise(book, "tooth-1", method)
    assert row["uncorrected_ev_a"] == pytest.approx(0.25)
    assert row["corrected_ev_a"] == pytest.approx(-0.05)
    book["counterpoise/tooth-1-input-minus"]["points"] += 1
    with pytest.raises(ValueError, match="grid"):
        driver.counterpoise(book, "tooth-1", method)


def test_measurement_coverage(driver):
    assert sum(len(driver.names(k)) for k in driver.GEOMETRIES) == 58
    assert driver.extra.designation("basis") == ("tooth-2", "def2-tzvp", 1)
    with pytest.raises(ValueError):
        driver.extra.designation("core-1")
