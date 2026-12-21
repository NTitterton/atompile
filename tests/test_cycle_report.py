"""Exercise the referee with known counterfactuals before unlocking any test outcomes."""

import csv
import io
from collections import Counter

import pytest

from nanollm.gears import cycle_exam as exam
from nanollm.gears import cycle_report as ref


def invented(rows):
    # Deliberately disagree on mean, worst-case, and whether all cases pass.
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(
        [
            "id",
            "slot",
            "mesh",
            "code",
            "roles",
            "selected",
            "condition",
            "token",
            "status",
            "accurate",
            "admissible",
            "failures",
            "credited_delivery",
        ]
    )
    slots = Counter()
    for q in rows:
        cell = q["mesh"], q["load_pn_nm"], q["pitch_ps"]
        slot = slots[cell]
        slots[cell] += 1
        for rank, p in enumerate(q["proposals"], 1):
            for c in ref.CASES + ((ref.FINE,) if slot == 0 else ()):
                ok = rank != 1 or c not in ("reverse", ref.FINE)
                out.writerow(
                    [
                        q["id"],
                        slot,
                        q["mesh"],
                        p["code"],
                        f"v1.rank{rank}",
                        "",
                        c,
                        "example",
                        "completed",
                        "true",
                        str(ok).lower(),
                        "" if ok else "support",
                        (0.8 if rank == 1 else 0.5) if ok else 0,
                    ]
                )
    return buf.getvalue().encode()


def test_the_three_scores_are_different():
    rows = exam.questions()
    raw = invented(rows)
    readings = ref.readings(raw, rows)
    assert len(readings) == 480
    assert sum(map(len, readings.values())) == 96 * 5 * 4 + 24 * 5
    a, b = ({r["id"]: r["proposals"][i]["code"] for r in rows} for i in range(2))
    panel = ref.compare(rows, readings, a, b)
    q = panel["submission"]
    assert q["overall"]["attempts"] == 384
    assert q["overall"]["passed"] == 288
    assert q["overall"]["all_passed"] == 0
    assert q["overall"]["delivery"] == pytest.approx(0.6)
    assert q["overall"]["failures"] == {"support": 96}
    assert q["fine_flips"] == q["fine_nominal"]["attempts"] == 24
    assert q["by_condition"]["reverse"]["passed"] == 0
    assert all(v["passed"] == 96 for v in q["by_gear"].values())
    assert panel["opponent"]["overall"]["all_passed"] == 96
    p = panel["paired"]
    assert p["changed"] == p["better"] == 96
    assert p["tied"] == p["worse"] == 0
    assert p["difference"] == pytest.approx(0.1)
    assert p["percentiles"] == pytest.approx([0.1, 0.1])
    assert p["mean_utility_difference"] == pytest.approx(-0.05)
    assert p["mean_duel_reward"] == pytest.approx(0.0375)
    back = ref.compare(rows, readings, b, a)["paired"]
    assert p["difference"] == -back["difference"]
    assert p["mean_duel_reward"] == -back["mean_duel_reward"]
    ties = ref.compare(rows, readings, a, a)["paired"]
    assert ties["tied"] == 96 and ties["mean_duel_reward"] == ties["changed"] == 0
    with pytest.raises(ValueError, match="per player"):
        ref.compare(rows, readings, {}, b)


def test_reject_missing_extra_or_invalid_trials():
    rows = exam.questions()
    raw = invented(rows)
    for modified in (
        raw.rsplit(b"\n", 2)[0] + b"\n",
        raw + raw.splitlines()[1] + b"\n",
        raw.replace(b"v1.rank1", b"v1.rank2", 1),
        raw.replace(b"false,support,0", b"false,support,0.4", 1),
        raw.replace(b"true,true,,0.8", b"true,true,,nan", 1),
        raw.replace(b"completed", b"collision", 1),
        raw.replace(b",far,", b",near,", 1),
        raw.replace(b",0,S8-H16,", b",4,S8-H16,", 1),
    ):
        assert raw != modified
        with pytest.raises(ValueError):
            ref.readings(modified, rows)


def test_submitted_and_report(tmp_path):
    import gzip
    import hashlib

    rows = exam.questions()
    choices = [tmp_path / "a.json", tmp_path / "b.json"]
    for j, path in enumerate(choices):
        exam.save({r["id"]: r["proposals"][j]["code"] for r in rows}, path)
    data = invented(rows)
    pin = hashlib.sha256(data).hexdigest()
    path = tmp_path / "marks.gz"
    path.write_bytes(gzip.compress(data))
    one = ref.submitted(rows, choices[1], None, path, pin)
    two = ref.submitted(rows, choices[1], choices[0], path, pin)
    assert one == two
    assert one["paired"]["difference"] == pytest.approx(-0.1)
    assert "-10.00 percentage points" in ref.table(one)
    assert "384/384" in ref.table(one)
    wrong = tmp_path / "wrong"
    wrong.write_text("{}")
    with pytest.raises(ValueError, match="one entry"):
        ref.submitted(rows, choices[0], wrong, tmp_path / "absent", pin)
    with pytest.raises(ValueError, match="Unexpected benchmark"):
        ref.submitted(rows, choices[1], choices[0], path, "0" * 64)
