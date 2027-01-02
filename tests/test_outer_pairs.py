"""Neighborhoods include both installed cuts, including wrapped or overlapping sites."""

import pytest

from atompile import outer_pairs as o


@pytest.fixture(scope="module")
def enc():
    return o.settings()["encoding"]


@pytest.mark.parametrize("pair", o.d.PAIRS)
def test_all_pairs(pair, enc):
    x, y = pair
    form = o.d.pattern("2101233012301113", pair)
    a, b = (o.question(form, enc, v) for v in o.VIEWS)
    assert a[0] == b[0] and " ".join(form) in a[0]
    for j, (one, two) in enumerate(zip(a[1], b[1], strict=True)):
        code = str(j // 4) + str(j % 4)
        w = form.replace("X", code[0]).replace("Y", code[1])
        open_ = form.replace("X", "4").replace("Y", "5")

        def triple(word, k):
            return (word * 3)[15 + k : 18 + k]

        def group(k, w=w):
            edges = (w * 3)[14 + k : 19 + k : 4]
            return triple(w, k) + edges

        end = f"@{j:02d}:{triple(open_, j)}="
        assert two == f" {code}:{group(x)}/{group(y)}" + end
        assert one == f" {code}:{triple(w, x)}99/{triple(w, y)}99" + end
        assert one != two


def test_bad_holes_and_missing_view():
    enc = o.settings()["encoding"]
    for bad in ("YX" + "0" * 14, "XY" + "0" * 13, "XY" + "9" * 14):
        with pytest.raises(ValueError):
            o.question(bad, enc, "masked")
    with pytest.raises(ValueError, match="presentation"):
        o.question("X" + "0" * 14 + "Y", enc, "full")


@pytest.mark.parametrize(
    "new,yes",
    [(-1, False), (0, False), (1, True), (20, True), (39, True), (40, False), (41, False)],
)
def test_strict_gate(new, yes):
    assert o.acceptable(10, new) == yes
    assert not o.acceptable(0, new)
    assert not o.acceptable(-1, new)
    with pytest.raises(ValueError):
        o.acceptable(10, float(new))


def test_precondition():
    if not o.fine.RESULT.exists():
        pytest.skip("Awaiting the original finer-step study")
    result = o.gate(o.digest(o.fine.RESULT))
    assert result["original"] == 204224726 and result["divisor"] == 122880000000
    assert result["proceed"] == (0 < result["joint"] < 2 * result["original"])
