"""Replay the structural checks on the frozen decisions without weights or Torch."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint


def read(path):
    return json.loads(Path(path).read_bytes())


def test_receipts():
    spec = read("configs/turn-variation.json")
    assert spec["policy"] == digest(Path("configs/full-policy.json"))
    initial = Path("reports/full-fits-short.json")
    assert digest(initial) == spec["baseline"]
    start = read(initial)
    other = read("reports/variation-short-fits.json")
    assert other["plan"]["parent"] == spec["baseline"]
    assert other["plan"]["protocol"] == digest(Path("configs/turn-variation.json"))
    assert other["plan"]["script"] == digest(Path("scripts/variation_fit.py"))
    assert start["context"] == fingerprint(start["plan"])
    assert other["context"] == fingerprint(other["plan"])
    assert start["duels"] == 1843200 and other["duels"] == 9216000
    assert start["updates"] == 2400 and other["updates"] == 12000
    for doc, rows in [(start, start["fits"]), (other, other["records"])]:
        assert sum(r["updates"] for v in rows.values() for r in v["curve"]) == doc["updates"]
        assert sum(r.get("duels", 0) for v in rows.values() for r in v["curve"]) == doc["duels"]
        for k, v in rows.items():
            assert v["context"] == doc["context"] and v["seed"] in spec["seeds"]
            assert len(v["curve"]) == 8 and v["parameters"] == 189120
            assert k == v["name"] and all(q["updates"] == 50 for q in v["curve"])
            if ".league." in k:
                assert v["initial"] == rows[k.replace(".league.", ".sft.")]["sha256"]
                assert sum(q["duels"] for q in v["curve"]) == 614400
            else:
                assert v["initial"] is None
    desc = other["projection"]
    assert desc["shares"]["half"] == pytest.approx(0.5)
    assert desc["shares"]["swap"] == pytest.approx(1 - desc["shares"]["raw"])
    assert desc["shares"]["swap"] == pytest.approx(desc["ratio"] / (1 + desc["ratio"]))


def test_replay_choices():
    doc = read("reports/variation-short.json")
    assert doc["source"] == digest(Path("reports/variation-short-fits.json"))
    assert doc["script"] == digest(Path("scripts/variation_choices.py"))
    assert doc["protocol"] == digest(Path("configs/turn-variation.json"))
    src = Path("reports/variation-short-choices.csv.gz")
    assert digest(src) == doc["csv"]
    with gzip.open(src, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["id"] for r in rows}) == 1344
    assert set(doc["validation"]) == set(rows[0]) - {"id", "role"}
    assert all(r[k] in ta.CODES for r in rows for k in doc["validation"])
    old = read("reports/full-validation-short.json")["metrics"]
    states = read("reports/full-states.json")["roles"]
    for role in ("validation", "test"):
        group = [r for r in rows if r["role"] == role]
        assert len(group) == ta.SIZES[role]
        assert (
            fingerprint([r["id"] for r in group])
            == doc["order"][role]
            == states[role]["prompts"]["order"]
        )
        for key, entry in doc["validation"].items():
            if key.endswith(".constant"):
                assert {r[key] for r in group} == {doc["modal"][key.removesuffix(".constant")]}
            if role == "validation":
                seq = [r[key] for r in group]
                assert fingerprint(seq) == entry["order"]
                assert Counter(seq).most_common(1)[0] == (entry["popular"], entry["frequency"])
                assert len(set(seq)) == entry["distinct"]
                for k in ("perfect", "passes"):
                    assert sum(a[k] for a in entry["meshes"].values()) == entry[k]
                if key.startswith("raw.delivery.") and not key.endswith(".constant"):
                    for k, v in old[key.replace("raw.delivery.", "short.")].items():
                        assert entry[k] == v
