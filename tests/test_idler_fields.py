"""The two static screens must share one idler pose and opposite virtual-work signs."""

import importlib
import math
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def eq(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("idler_equilibrium")


def test_join_only_matching_idlers(eq):
    f = eq.fields
    menu = list(f.menu())
    assert len(menu) == len(set(menu)) == 360
    left = [e for e in menu if e.link == "ab"]
    right = [e for e in menu if e.link == "bc"]
    assert len({f.join(a, b) for a in left for b in right if a.last == b.first}) == 7200
    with pytest.raises(ValueError, match="Mismatched"):
        f.join(left[0], right[-1])
    with pytest.raises(ValueError, match="Mismatched"):
        f.join(right[0], left[0])


def test_one_middle_rotor_and_two_virtual_phases(eq):
    f = eq.fields
    for i in (0, 90, 180, 270):
        menu = tuple(f.menu())
        x = f.grid(menu[i])
        y = f.grid(menu[i + 60])
        assert x.shape == y.shape == (32 * f.SAMPLES, len(f.PHASES), 4)
        np.testing.assert_array_equal(x[..., 1], y[..., 0])
        for j in (0, 5, 14, 27):
            for k in (1, 5, 12, 26):
                a, b = x[:, j, 0], x[:, j, 1]
                c = y[:, k, 1]
                u = a / (math.pi / 4) + (b - math.pi) / (math.pi / 8) - 0.5 - f.CLOCKS[0]
                v = b / (math.pi / 8) + (c - math.pi) / (math.pi / 16) - 0.5 - f.CLOCKS[1]
                np.testing.assert_allclose(u, f.PHASES[j], rtol=0, atol=1e-13)
                np.testing.assert_allclose(v, f.PHASES[k], rtol=0, atol=1e-13)
                bias = eq.tilt("ab", eq.LOADS) * u.mean() + eq.tilt("bc", eq.LOADS) * v.mean()
                np.testing.assert_allclose(
                    bias, eq.tilt("bc", eq.LOADS) * (f.PHASES[k] - f.PHASES[j]), atol=1e-13
                )


@pytest.mark.parametrize("idx", [0, 60])
def test_harmonic_branches_for_both_signs_and_no_solution(eq, idx):
    f = eq.fields
    edge = tuple(f.menu())[idx]
    pa, pb, pc = (math.tau / n for n in (8, 16, 32))

    class Spring:
        def contacts(self, poses):
            a, b = poses[..., 0], poses[..., 1]
            if idx == 0:
                phase = a / pa + (b - math.pi) / pb - 0.5 - f.CLOCKS[0]
                period, col = pa, 4
            else:
                phase = a / pb + (b - math.pi) / pc - 0.5 - f.CLOCKS[1]
                period, col = pc, 5
            result = np.zeros((*phase.shape, 8))
            result[..., 0] = 0.5 * 25 * phase**2
            result[..., col] = -25 * phase / period
            result[..., 7] = 0.8
            return result

    mesh = Spring()
    turns = np.arange(3) / f.SAMPLES
    raw = mesh.contacts(f.grid(edge)[:3])
    raw[1, :, 7] = 0.4
    raw[2, :, 4:6] = 100
    x = eq.refine(edge, mesh, turns, raw)
    assert x.shape == (3, 3, len(eq.COLUMNS))
    assert np.all(x[:, 0, 0] == 1) and np.all(x[:, 1:] == 0)
    b = eq.tilt(edge.link, eq.LOADS)
    np.testing.assert_allclose(x[:, 0, 1], -b / 25, rtol=0, atol=2e-6)
    np.testing.assert_allclose(x[:, 0, 2], -(b**2) / 50, rtol=0, atol=1e-9)
    assert np.max(np.abs(x[:, 0, 3])) < 5e-5


def test_cad_work_derivatives(eq):
    f = eq.fields
    if not (f.PARENT / "manifest.json").exists() or not f.parts.LIBRARY.exists():
        pytest.skip("Private AtomPile copy and native kernels required")
    stock = f.Stock(f.PARENT)
    for i in (0, 60, 175, 284):
        edge = tuple(f.menu())[i]
        mesh = stock.mesh(edge)
        step = 1e-6
        phases = np.array([-step, 0, step])
        raw = mesh.contacts(f.poses(edge, 0.5, phases))
        for b in eq.tilt(edge.link, eq.LOADS):
            energy = raw[:, 0] + phases * b
            slope = (energy[2] - energy[0]) / (2 * step)
            assert eq.gradient(edge.link, raw[1], b) == pytest.approx(slope, rel=2e-6, abs=2e-5)


def test_idler_load_uses_the_vector_difference_and_wraps_phase(eq):
    s = importlib.import_module("idler_screen")
    a = np.zeros((4, len(eq.COLUMNS)))
    b = np.zeros_like(a)
    for r in (a, b):
        r[:, 0] = 1
        r[:, -1] = 0.76
    a[:, 1] = [0.2, 0.1, 0, -0.1]
    b[:, 1] = -0.06
    a[:, 5:8] = [1.0, 0, 1.0]
    b[:, 5:8] = [-1.0, 0, 1.0]
    a[:, 9] = 1.2
    b[:, 8] = -1.2
    a[:, 2] = [0, 1, 2, 1]
    b[:, 2] = 2 - a[:, 2]
    v = s.summary(a, b, 1620)
    assert v["phase"] == pytest.approx(0.26)
    assert v["jump"] == pytest.approx(0.3)
    assert v["force_nn"] == pytest.approx(2 * s.EV_PER_ANGSTROM_TO_NN)
    assert v["rms_hold"] == v["range_ev"] == 0
    assert v["risk"] == pytest.approx(0.26 / 0.3)
    assert v["roughness"] == pytest.approx(0.5)
    assert s.rank([v] * 3)["loads"] == pytest.approx(v["risk"] + 0.2)
    b[1] = 0
    w = s.summary(a, b, -1620)
    assert w["missing"] == 1 and w["risk"] is None
    assert not s.rank([v, v, w])


def test_static_choices_match_idler_and_break_ties(eq):
    s = importlib.import_module("idler_screen")
    scores = [(i, j, layout, {k: 2.0 for k in s.METHODS}) for i, j, layout in s.pairs()]
    choices = s.choose(scores[::-1])
    assert choices == s.choose(scores)
    assert len(set((r["left"], r["right"]) for r in choices)) == 12
    assert [r["layout"]["edits"][1] for r in choices] == list(s.f.CUTS) * 3
    with pytest.raises(ValueError, match="No complete"):
        s.choose(scores[:15])
    fake = np.zeros((3, 256, 12))
    fake[:, 0, 0] = 1
    with pytest.raises(ValueError, match="virtual work"):
        s.check("ab", fake)


def test_replay_every_idler_screen(eq):
    s = importlib.import_module("idler_screen")
    doc = s.replay(Path("reports"))
    assert doc["layouts"] == 7200 and doc["cells"] == 21600
    assert doc["missing_samples"] == 37626
    assert sum(doc["complete_by_idler"].values()) == doc["complete"] == 5566
    assert doc["inside_all_static_limits"] == 1039
    assert len({(r["left"], r["right"]) for r in doc["choices"]}) == 12
    assert [r["layout"]["edits"][1] for r in doc["choices"]] == list(s.f.CUTS) * 3
