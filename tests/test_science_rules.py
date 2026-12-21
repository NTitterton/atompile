"""Reproduce the public controls without reading the private model predictions."""

import hashlib
import json
from pathlib import Path

import pytest

from atompile import science_rules as r
from atompile.fetch import digest


def question(task, body, options):
    choices = list("ABCDEF"[: len(options)])
    labels = "  ".join(f"{k} {s}" for k, s in zip(choices, options, strict=True))
    text = body + "\n" + labels + "\nReturn one letter."
    return dict(
        id=hashlib.sha256(text.encode()).hexdigest(),
        section="science",
        task=task,
        prompt=[{"role": "user", "content": text}],
        choices=choices,
    )


def test_public_geometry():
    lines = "\nNearest offsets in Å, up to eight within 5 Å\nC 0 1 0\nN 2 0 0"
    q = question(
        "shell",
        "How many listed sites are within 1.65 Å of H at the origin?" + lines,
        ["0", "1", "2", "3", "4", "5 or more"],
    )
    assert r.choose(q, {})[0] == ("B",)
    a = question(
        "angle", "Angle" + lines, ["<75°", "75–100°", "100–115°", "115–140°", "140–165°", ">165°"]
    )
    assert r.choose(a, {})[0] == ("B",)
    f = question("force", "Force" + lines, ["+x", "-x", "+y", "-y", "+z", "-z"])
    assert r.choose(f, {})[0] == ("D",)
    with pytest.raises(ValueError):
        r.choose(dict(a, answer="B"), {})
    with pytest.raises(ValueError):
        r.choose(dict(a, choices=list("FEDCBA")), {})
    with pytest.raises(ValueError):
        list(r.answer([json.dumps(f)] * 2, {}))


def test_rules_ignore_additional_coordinates_and_keep_ties():
    p = question("population", "Which site?", ["Rb near ", "O near Cl 1.51 O 2.32"])
    h = question("population", "Which site?", ["C near O 1.53", "C near N 1.22"])
    priors = dict(comparisons={"O Rb": {"Rb": 4}, "C C": {"C": 7}})
    assert r.choose(p, priors) == (("A",), "different_elements")
    assert r.choose(h, priors) == (("A", "B"), "same_element")
    d = question("density", "Which pair?", ["H–C at 1.100 Å", "C–H at 1.099 Å"])
    assert r.choose(d, {}) == (("B",), "same_pair")
    e = question("energy", "Pair\nA\nH 0 0 0\nC 1 0 0\nB\nH 0 0 0\nC -1.5 0 0", ["first", "second"])
    assert r.choose(e, {}) == (("B",), "no_cell")
    s = question("species", "Mask", ["H", "O", "C", "Ge"])
    assert r.choose(s, dict(offered={"C": 7, "H": 100}, correct={"C": 4, "H": 10})) == (
        ("C",),
        "common_menu",
    )
    m = question("phonon", "Modes", ["stable", "unstable"])
    assert r.choose(m, dict(phonon={"stable": 2, "unstable": 3}))[0] == ("B",)


def test_public_scores():
    root = Path("reports")
    info = json.loads((root / "science-controls.json").read_bytes())
    assert info["priors"] == digest(root / "science-priors.json")
    assert info["csv_sha256"] == digest(root / "science-controls.csv")
    assert info["scores"] == digest(root / "science-scores.json")
    assert info["script"] == digest(Path(r.__file__))
    for split, n in (("test", 2502), ("validation", 1652)):
        obj = info[split]
        assert obj["total"]["questions"] == n
        assert set(obj["tasks"]) == set(r.METHODS)
        assert sum(x["questions"] for x in obj["groups"]) == n
        for key in ("angle", "shell"):
            assert obj["tasks"][key]["rule_correct"] == obj["tasks"][key]["questions"]
        assert obj["total"]["rule_correct"] == sum(x["rule_correct"] for x in obj["tasks"].values())
    test = info["test"]
    assert test["total"]["rule_correct"] == 1750
    assert test["total"]["both_correct"] + test["total"]["model_only"] == 1339
    for row in [test["total"], *test["groups"], *test["tasks"].values()]:
        assert (
            row["both_correct"] + row["model_only"] + row["rule_only"] + row["neither"]
            == row["questions"]
        )
