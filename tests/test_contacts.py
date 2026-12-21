from types import SimpleNamespace

import numpy as np
import pytest

from atompile import contact
from nanollm.gears import fragments


def test_closure_removes_duplicate_caps_and_screens_trivalent_shells():
    graph = [{1, 3}, {0, 2}, {1, 3}, {0, 2}, {5}, {4}]
    assert fragments.closure({0, 2}, graph) == {0, 1, 2, 3}
    assert fragments.matching({0, 2}, graph) is None
    assert fragments.matching({0, 1, 2, 3}, graph) == [[0, 1], [2, 3]]
    assert fragments.matching({0, 1, 2}, graph) is None
    with pytest.raises(ValueError):
        fragments.neighbors([6, 6], [[0, 1], [1, 0]])
    with pytest.raises(ValueError):
        fragments.neighbors([6, 1, 6], [[0, 1], [1, 2]])


def test_cap_geometry_and_contact_direction():
    x = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    t = dict(
        center=[0, 2, 1],
        numbers=[6, 6, 1],
        source=[0, 1],
        caps=[[0, 2]],
        cap_length_angstrom=fragments.LENGTH,
        edges=[[0, 2]],
    )
    model = fragments.coords(t, x)
    np.testing.assert_allclose(model[2], [0.0, 1.095, 0.0])
    np.testing.assert_allclose(fragments.outward(model, t), [-1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="overlap"):
        fragments.coords({**t, "caps": [[0, 1]]}, x)


def test_sign_grid_and_missing_displacements():
    offsets = sorted(
        {i * 0.01 for i in range(-18, 19)}
        | {
            sign * d
            for d in (1e-5, 5.0e-5, 0.0001, 0.0005, 0.001, 0.002, 0.005)
            for sign in (1, -1)
        }
    )

    def row(x):
        return dict(
            offset_angstrom=x,
            energy_ev=(x - 0.05) ** 2 - 1,
            force_ev_a=0.1 - 2 * x,
            gap_angstrom=1.35 + x,
        )

    samples = list(map(row, offsets))
    idx, best = contact.check_grid(samples, row(0)["energy_ev"], 0.1, 1.35)
    assert not best["boundary"] and best["best_sample_angstrom"] == 0.05
    shift = [idx[x]["energy_ev"] for x in (-0.002, 0.002)]
    assert np.isclose(contact.derivative(0.002, shift, 0.1)["central_ev_a"], 0.1)
    with pytest.raises(ValueError, match="disagrees"):
        contact.derivative(0.002, shift[::-1], 0.1)
    with pytest.raises(ValueError, match="Missing"):
        contact.check_grid(samples[1:], row(0)["energy_ev"], 0.1, 1.35)
    with pytest.raises(ValueError, match="Inconsistent"):
        contact.check_grid(
            [{**samples[0], "gap_angstrom": 1}] + samples[1:], row(0)["energy_ev"], 0.1, 1.35
        )


def test_incomplete_contact_study_rejected(tmp_path):
    from atompile.fetch import atomic_json

    atomic_json(tmp_path / "manifest.json", dict(version="contacts-v1", results={}, complete=False))
    with pytest.raises(ValueError, match="Partial"):
        contact.add_release(SimpleNamespace(path=tmp_path), tmp_path)


def test_sparse_gradient_profile(tmp_path, monkeypatch):
    from pathlib import Path

    from atompile.fetch import digest

    key = "h15558-1-opened"
    data = tmp_path / ("line-" + contact.PBE) / key
    data.mkdir(parents=True)
    row = dict(
        method=contact.PBE,
        fragment=key,
        split="diagnostic",
        contact=15558,
        shell=1,
        preparation="opened",
        settings='{"model":"test"}',
        input_sha256="xyz",
        result_sha256="reference",
        center=[0, 1, 2],
        positions_angstrom=[[0, 0, 2], [0, 0, 3], [0, 0, 0]],
        direction=[0, 0, 1],
        energy_ev=-1.0,
        h_to_bushing_angstrom=2.0,
        projected_ev_a=0,
    )
    for d in contact.OFFSETS:
        if d:
            (data / f"{d:+04d}.json").write_text(str(d))
    marker = digest(Path("scripts/cluster_profile.py"))

    def calc(path, k, sha, offset, method):
        assert k == key and sha == "xyz" and method == contact.PBE
        x = float(path.read_text()) / 1000
        f = -2 * x
        return dict(
            recipe=dict(settings={"model": "test"}, profile=marker, center="reference"),
            forces_ev_a=[[0, 0, f], [0, 0, -f], [0, 0, 0]],
            projected_h_ev_a=f,
            h_angstrom=[0, 0, 2 + x],
            energy_ev=-1 + x * x,
            gap_angstrom=2 + x,
        )

    monkeypatch.setattr(contact, "calculated", calc)
    rows, best = contact.profile(tmp_path, row)
    assert len(rows) == len(best["measurements"]) == 11 and best["best_sample_angstrom"] == 0
    assert rows[0]["projected_ev_a"] == 0.36
    assert rows[5]["result_sha256"] == "reference"
    assert rows[-1]["relative_ev"] == pytest.approx(0.18**2)
    (data / "-010.json").write_text("+10")
    with pytest.raises(ValueError, match="Wrong displacement"):
        contact.profile(tmp_path, row)
    with pytest.raises(ValueError):
        contact.build(tmp_path, tmp_path / "out", profiles=True, pilot=True)


def test_standalone_contact_view_uses_measured_data(tmp_path):
    from nanollm.gears import contact_view

    record = dict(
        fragment="h15558-2-damped",
        method=contact.PBE,
        center=[0, 1, 2],
        positions_angstrom=[[0, 0, 9], [0, 1, 9], [0, 0, 7]],
        contact=15558,
        shell=2,
        input_sha256="abc",
        source_ids=[15558, 5632, 5373],
        atom_numbers=[1, 6, 6],
        bond_index=[[0, 1]],
        formula="C2H",
        preparation="damped",
        direction=[0, 0, 1],
        full_airebo_h_ev_a=[0.3, 0.02, 0.9],
        projected_ev_a=0.8,
    )
    data = contact_view.payload([record], [])
    fragment = data[record["fragment"]]
    assert fragment["at"][0] == [0, 0, 0]
    assert fragment["at"][2] == [0, 0, -2]
    assert fragment["full"] == 0.9
    assert fragment["series"][contact.PBE] == [[0.0, 0.0, 0.8]]
    with pytest.raises(ValueError, match="Mismatched"):
        contact_view.payload([record, record], [])
    scan = dict(
        fragment=record["fragment"],
        method=contact.PBE,
        offset_angstrom=0.1,
        relative_ev=0.1,
        projected_ev_a=0.4,
    )
    with pytest.raises(ValueError, match="zero"):
        contact_view.payload([record], [scan])
    path = tmp_path / "contacts.html"
    contact_view.render(path, data, "</script>fake")
    html = path.read_text()
    assert "%%MEASUREMENTS%%" not in html and "</script>fake" not in html
    assert html.count("</script>") == 2
    with pytest.raises(FileExistsError):
        contact_view.render(path, data, "abc")


def test_recovered_scf_requires_tighter_solver_and_unshifted_residual():
    from pathlib import Path

    from atompile.fetch import digest

    method = dict(
        version="shifted-scf-1",
        level_shift_hartree=0.12,
        diis_space=16,
        convergence=1e-11,
        gradient_tolerance=1e-6,
        residual_limit=1e-4,
        config_script=digest(Path("scripts/cluster_energy.py")),
    )
    info = dict(
        retry=method, settings={"method": "pbe"}, script=digest(Path("scripts/cluster_retry.py"))
    )
    row = dict(recipe=info, cycles=29, orbital_residual=2e-6)
    assert contact.recovery(row)["cycles"] == 29
    with pytest.raises(ValueError, match="Invalid SCF"):
        contact.recovery(dict(row, orbital_residual=1.5e-3))
    with pytest.raises(ValueError, match="Invalid SCF"):
        contact.recovery(dict(row, recipe=dict(info, retry=dict(method, convergence=1e-6))))


def test_newton_energy_history_and_orbital_tests_are_required():
    from pathlib import Path

    from atompile.fetch import digest

    retry = dict(
        version="newton-scf-1",
        guess_grid=0,
        guess_shift_hartree=0.35,
        guess_steps=12,
        max_macro=14,
        max_inner=8,
        convergence=1e-10,
        gradient_tolerance=5e-6,
        residual_limit=1e-4,
        config_script=digest(Path("scripts/cluster_energy.py")),
    )
    recipe = dict(
        script=digest(Path("scripts/cluster_newton.py")),
        retry=retry,
        settings=dict(method="pbe", grid=1, basis="def2-svp"),
        hartree_ev=27.21139,
    )
    row = dict(
        recipe=recipe,
        energy_ev=-27.31139,
        dispersion_ev=-0.1,
        cycles=1,
        history=[dict(cycle=1, energy_hartree=-1.0, gradient=0.00001)],
        orbital_residual=0.000002,
        gap_ev=0.3,
        energy_check_hartree=1e-12,
    )
    assert contact.recovery(row)["gap_ev"] == 0.3
    for key, bad in (
        ("gap_ev", -0.2),
        ("orbital_residual", 0.005),
        ("energy_check_hartree", 1e-6),
        ("history", []),
        ("energy_ev", -27.31),
        ("cycles", 2),
    ):
        with pytest.raises(ValueError, match="second-order"):
            contact.recovery({**row, key: bad})


def test_reference_panels_exclude_only_an_entire_shell():
    whole = contact.requirements()
    limited = contact.requirements(2)
    assert set(whole) == set(limited) == contact.CORE
    for method in contact.CORE:
        assert len(whole[method]) == 12
        if method != contact.PBE:
            assert whole[method] == limited[method]
    assert set(limited[contact.PBE]) == contact.profile_keys()
    info = contact.coverage(2)
    assert set(info["omitted_pbe"]) == {k for k in contact.keyset() if "-3-" in k}
    assert len(info["omitted_pbe"]) == 4 and info["reason"]
    assert contact.coverage(3)["omitted_pbe"] == []
    for invalid in (0, 1, "2", True, 2.0, 4):
        with pytest.raises(ValueError, match="complete PBE"):
            contact.requirements(invalid)


def test_archived_fragment_panel_matches_its_producer():
    from pathlib import Path

    from atompile.fetch import digest

    root = Path(__file__).resolve().parents[1]
    receipt = contact.load(root / "reports/contacts.json")
    assert receipt["producer"] == digest(Path(contact.__file__))
    assert receipt["profile_code"] == digest(root / "scripts/cluster_profile.py")
    data = root / "artifacts/atompile/contacts"
    if data.exists():
        assert contact.validate(data) == receipt
