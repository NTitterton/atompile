"""Exercise the existing control trajectories and the direct observation checks."""

import pytest

from nanollm.workshop import third_grid as panel

g = panel.g


def test_an_extra_measurement_or_link_is_rejected(tmp_path):
    root = tmp_path / "runs"
    group = g.jobs([g.REF], {})[:3]
    phase = panel.PHASES[0]
    (root / phase).mkdir(parents=True)
    for k in group:
        panel.path(root, phase, k).touch()
    panel.inventory(root, phase, group)
    with pytest.raises(ValueError):
        panel.inventory(root, phase, group[:-1])
    with pytest.raises(ValueError):
        panel.path(root, phase, (g.REF, 0, 0, "5fs"))
    link = tmp_path / "redirect"
    link.symlink_to(root)
    with pytest.raises(ValueError):
        panel.path(link, phase, group[0])
    for workers in (0, 13, True, 0.25):
        with pytest.raises(ValueError):
            panel.run(phase, root, "0" * 64, workers, 9)


def test_repeated_nominee_must_match_every_start_across_both_archives():
    reference = panel.two.verify_controls()
    reordered = [
        {step: dict(reversed(tuple(records.items()))) for step, records in row.items()}
        for row in reference
    ]
    panel.check_bands(reference, reordered)
    records = reordered[-1][g.loads.PANELS[-1]]
    key = g.loads.CODE[-1]
    original = records[key]
    records[key] = dict(original, changed=True)
    with pytest.raises(ValueError):
        panel.check_bands(reference, reordered)
    del records[key]
    with pytest.raises(ValueError):
        panel.check_bands(reference, reordered)


def test_equal_to_uniform_is_never_a_win():
    reference = panel.two.verify_controls()
    roles = {k: dict(drawing=g.REF, original=False) for k in g.ROLES}
    roles["local"] = None
    # Synthetic third grid uses the finer archived record as a duplicate.
    readings = {
        key: reference[key[2]]["1.25fs"][g.loads.CODE[key[1]]] for key in g.jobs([g.REF], {})
    }
    data = {g.REF: reference}
    result = g.grade(roles, data, readings)
    assert not result["primary"] and result["qualified"]["local"] is None
    assert result["counts"][g.REF]["strict"] == 81
    assert result["comparisons"]["league"]["efficiency"] == dict.fromkeys(g.ORDER, 0.0)
    readings.pop(next(iter(readings)))
    with pytest.raises(ValueError, match="every launch"):
        g.grade(roles, data, readings)
