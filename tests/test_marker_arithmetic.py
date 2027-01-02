"""Keep numerical alignment separate from picking the best answer."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import marker_arithmetic as study
from atompile.fetch import digest


def readings():
    _, previous = study.history()
    packets = {}
    x = np.array(previous["raw"]["packed"])
    original = x[:8]
    for k, order in study.permutations().items():
        stages = {
            key: dict(
                channels=4,
                changed=0,
                tokens=0,
                prefix=0,
                pads=0,
                maximum=None if key == "experts" else 0.0,
            )
            for key in study.STAGES
        }
        layers = [dict(layer=n, stages=deepcopy(stages), first_half="c" * 64) for n in range(36)]
        reordered = original[np.arange(8)[:, None], order]
        pairs = x if k == "masked" else np.concatenate((original, reordered))
        packets[k] = dict(
            order=order, layers=layers, scores=pairs.tolist(), prefix=previous["prefixes"]["packed"]
        )
    return packets, previous


def test_both_permutations_and_the_unchanged_half_are_required():
    runs, old = readings()
    q = study.summarize(runs, old)
    assert q["success"]
    assert q["conditions"]["masked"]["aligned"]["scores"]["changed"] == 256
    assert q["conditions"]["permuted"]["aligned"]["scores"]["changed"] == 0
    runs["permuted"]["layers"][7]["first_half"] = "9" * 64
    q = study.summarize(runs, old)
    assert not q["success"] and q["changed_layers"] == [7]


def test_detect_a_hidden_difference_even_if_the_final_score_recovers():
    runs, old = readings()
    part = runs["compact"]["layers"][11]["stages"]["output"]
    part.update(tokens=2, changed=3, maximum=0.125)
    result = study.summarize(runs, old)
    assert not result["success"] and result["conditions"]["compact"]["first"]["output"] == 11
    part["changed"] = 1
    with pytest.raises(ValueError):
        study.summarize(runs, old)


def test_changed_controls_and_dropped_layers():
    runs, old = readings()
    for field, val in [("prefix", "1" * 64), ("scores", []), ("layers", []), ("order", [])]:
        broken = runs | dict(masked=runs["masked"] | {field: val})
        with pytest.raises(ValueError):
            study.summarize(broken, old)
    runs["compact"]["scores"][10][7][1] += 1
    q = study.summarize(runs, old)
    assert not q["success"] and q["conditions"]["compact"]["aligned"]["scores"]["changed"] == 1


def test_terminal_layer_observations():
    args = dict(channels=4, changed=1, tokens=1, prefix=1, pads=0, maximum=0.125)
    study.validate_stage("key", args, True)
    for key in ("query", "attention", "mixture", "output", "experts"):
        with pytest.raises(ValueError):
            study.validate_stage(key, args, True)
    with pytest.raises(ValueError):
        study.restore(np.zeros((16, 16, 2)), [[0] * 16] * 8)
    with pytest.raises(ValueError):
        study.restore(np.zeros((8, 16, 2)), study.permutations()["permuted"])


def test_frozen_record():
    if not study.OUT.exists():
        pytest.skip("Pending the frozen numerical check")
    data = study.d.read(study.OUT, digest(study.OUT))
    assert study.check(data) == data["analysis"]
