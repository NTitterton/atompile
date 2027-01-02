"""Test a direct pass or fail task without loading language model weights."""

import numpy as np
import pytest

from atompile import tooth_grades as t
from atompile.fetch import digest


def layouts():
    return [f"{i:08b}XYZ00000" for i in range(16)]


def test_all_examples_are_measurements():
    assert t.settings()["primary_count"] == 1152
    examples = t.examples()
    assert examples["000"] == [False] * 3 and examples["201"] == [True, True, False]
    assert examples["313"] == [True] * 3 and examples["101"] == [True, False, False]
    assert all(examples[k] == [t.experiment.predict(k, i) for i in (2, 3, 4)] for k in t.SUPPORT)
    assert len(t.questions(layouts())) == 768
    with pytest.raises(ValueError):
        t.questions(layouts()[:-1])


def test_reverse_changes_only_marker_order():
    a, b = layouts()[0], t.examples()
    words, labels = t.question(("examples", 0, 1, "0", 1, "forward"), a, b)
    assert "Use 1 for pass" in words and " 201=1 " in words and "proposed rule" not in words
    reverse, back = t.question(("examples", 0, 1, "0", 1, "backward"), a, b)
    assert (
        words == reverse and labels == back[::-1] and labels[0] == " 000=" and labels[-1] == " 303="
    )
    words, markers = t.question(("rule", 0, 1, "0", 0, "forward"), a, b)
    assert "Use 0 for pass" in words and " 201=0 " in words and "proposed rule" in words
    assert markers == labels


def test_marker_indices_label_swaps_and_order():
    shape = (len(t.FORMS), 32)
    blank = np.zeros(shape, np.float32)
    scores = {k: blank.copy() for k in t.DESIGNERS}
    for name, z in scores.items():
        # Always choose digit 1. Equal and opposite margins must cancel.
        z[:, 1::2] = 2
        if name != "base":
            for i, (mode, j, load, b, yes, direction) in enumerate(t.FORMS):
                if (mode, j, load, b) == ("rule", 14, 1, "1"):
                    # Triple 213 is option 11 (2*4+3) and appears fifth in reverse.
                    option = 11 if direction == "forward" else 4
                    z[i, 2 * option + yes] += 0.25
    panels = t.forecast(scores)
    index = (14 * 32 + t.TRIPLES.index("213")) * 3 + 1
    assert panels["base"]["examples"]["ties"] == 1536
    assert panels["base"]["rule"]["by_label"] == [0, 1536]
    for key in t.p.STAGES:
        raw = panels[key]["rule"]
        assert raw["totals"][index] == 3_000_000 and raw["passes"] == 1
        assert raw["answers"][index] == "1" and raw["order_changes"] == 0 and raw["ties"] == 1535
        assert panels[key]["examples"]["passes"] == 0
    with pytest.raises(ValueError):
        t.forecast({})
    with pytest.raises(ValueError):
        t.margins(blank.astype(np.float64))


def test_trained_vote_sizes():
    assert len(t.DESIGNERS) == 10
    assert {x for k in t.VOTES for x in t.keys(k)} == set(t.DESIGNERS)
    assert len(t.FORMS) == 768 and len(t.FORMS) * len(t.DESIGNERS) * 32 == 245760


def test_published_readouts():
    if not t.READOUT.exists():
        pytest.skip("Awaiting three-neighbor forecasts")
    report = t.locked(digest(t.READOUT))
    assert report["decisions"] == 12288 and report["readouts"] == 245760
