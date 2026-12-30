"""Test reversal scoring with signed errors, blocked trials and duplicate nominees."""

import pytest

from atompile import reversible_results as r

ROLES = dict(reference="0" * 16, equal="1" * 16, balanced="2" * 16, any="2" * 16)


def body(plus, minus):
    return dict(residual=1e-8, refined=[[plus, minus]] * r.q.SIZE)


def data():
    return dict(
        zip(
            sorted(set(ROLES.values())),
            [body(100, -100), body(50, -125), body(93, -95)],
            strict=True,
        )
    )


def test_reversal():
    result = r.grade({str(k): data() for k in r.DELTAS}, ROLES)
    assert result["readings"] == 73728
    assert result["misses"] == 0
    panel = result["spacings"]["0"]
    assert panel["vs_reference"]["equal"]["equal"]["improved"]
    assert not panel["vs_reference"]["equal"]["balanced"]["improved"]
    assert panel["primary"]["improved"]
    assert panel["vs_reference"]["any"]["any"]["improved"]
    assert not panel["vs_equal"]["improved"]
    assert panel["primary"]["ratios"][0] == [44373, 50000]


def test_miss():
    gear = data()
    gear[ROLES["balanced"]] = body(r.q.cost.MIN, -50)
    result = r.compare(gear, ROLES)
    assert result["primary"] == dict(status="miss", improved=False)
    assert result["outcomes"][ROLES["balanced"]]["combined"]["misses"] == r.q.SIZE
    assert result["vs_equal"]["status"] == "miss"


def test_exclusions():
    for bad in [None, {}, dict(ROLES, equal=ROLES["reference"]), dict(ROLES, any="99")]:
        with pytest.raises(ValueError):
            r.validate(bad)
    with pytest.raises(ValueError):
        r.grade({}, ROLES)
    with pytest.raises(ValueError):
        r.compare({}, ROLES)
    for change in [
        dict(refined=[[5, 6]]),
        dict(residual=0.1),
        dict(residual=float("nan")),
        dict(other=4),
    ]:
        with pytest.raises(ValueError):
            r.shape(body(12, 18) | change)
    with pytest.raises(ValueError):
        r.compare(data() | {ROLES["reference"]: body(1, 0)}, ROLES)


def test_unused_positions():
    assert {r.angles(i) * 1024 for i in range(r.q.SIZE)} == set(range(1, 16384, 4))
    for invalid in [-1, 4096, 1.0]:
        with pytest.raises(ValueError):
            r.angles(invalid)
