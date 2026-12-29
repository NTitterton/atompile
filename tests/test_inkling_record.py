"""Check both blind Inkling practice runs without a grade file."""

from collections import Counter

from atompile import inkling_practice as p


def test_inkling_replay():
    data = p.read(p.RECORD, "bc77c448c5f2c1158c72e6ccbeb3dee5cd75bccd8e2fb0d387723d1637390e84")
    again = p.read(p.REPEAT, "5dbcc9b7cb6e997244bd97bbd3e9c33b42f663a2324af73bac662e8bb73a9ddd")
    audit = p.compare(data, again)
    assert audit == dict(
        identical=True,
        decisions=672,
        matched_logits=4032,
        maximum_difference=0.0,
        different_answers=0,
    )
    first, second = [
        {r["id"]: r["answer"] for r in data["records"] if r["view"] == key}
        for key in p.scorer.ORDERS
    ]
    assert len(first) == 384 and len(second) == 288
    assert Counter(first.values()) == dict(A=242, B=32, C=14, D=18, E=30, F=48)
    assert Counter(second.values()) == dict(A=149, B=33, C=15, D=11, E=26, F=54)
    assert sum(first[q] == v for q, v in second.items()) == 179
    assert sum(abs(ord(first[q]) - ord(v)) == 3 for q, v in second.items()) == 53
    for event, balance in zip(
        ["output", "light", "diameter", "mount", "repair", "exchange"],
        [11, 21, 21, 0, 0, 0],
        strict=True,
    ):
        keys = [k for k in second if k.startswith(event + ".")]
        assert len(keys) == 48
        assert sum(abs(ord(first[k]) - ord(second[k])) == 3 for k in keys) == balance
        if balance == 0:
            assert all(first[k] == second[k] == "A" for k in keys)
    assert {v for q, v in first.items() if q.startswith("forecast.")} == {"A"}
