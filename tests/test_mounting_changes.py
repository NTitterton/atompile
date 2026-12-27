"""The endpoints are held fixed when assembling or verifying mixed machines."""

import itertools

import pytest

from nanollm.rival import evaluation as ev
from nanollm.rival import game, league
from nanollm.workshop import mounting_changes as study


def test_measure_only_missing_pairs():
    builds, reference, extra = study.specifications()
    assert set(builds) == set(study.LABELS)
    assert reference[2] == extra[2] and len(extra[2]) == 192
    assert builds["000"] == game.Build(0, 59, 82.1, -2.0, 0)
    assert builds["111"] == game.Build(0, 59, 81.5, -5.75, 5)
    assert builds["101"] == game.Build(0, 59, 81.5, -2.0, 5)
    assert list(extra[0]["groups"]) == list(study.LABELS[1:-1])
    assert set(extra[1]) == {
        game.Build(0, 59, *args) for args in itertools.product((81.5, 82.1), (-2.0, -5.75), (0, 5))
    } - set(reference[1])


def test_no_extra_tooth_or_empty_change():
    first = game.Build(0, 59, 81.5, -5.75, 5)
    with pytest.raises(ValueError, match="cuts"):
        study.exchange(first, first.intact())
    with pytest.raises(ValueError, match="must change"):
        study.exchange(first, game.Build(0, 59, 81.5, -2.0, 0))


def test_one_numerical_build(tmp_path):
    a = {"host": 1}
    b = {"host": 2}
    league.store(ev.record_path(tmp_path, 16), dict(run=a))
    study.check_host(tmp_path, a, allow_missing=True)
    with pytest.raises(ValueError, match="build"):
        study.check_host(tmp_path, b, allow_missing=True)
    with pytest.raises(FileNotFoundError):
        study.check_host(tmp_path, a)
