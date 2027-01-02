"""Keep the ordered rotor, origin and per-pose status intact."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import released_shapes as a

K = "157-m-" + "0" * 16


def digest(x):
    return hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()


def sample():
    x = np.array([[0.0, 0, 0], [1.5, 0, 0], [2.55, 0, 0]])
    hub = np.array([True, False, False])
    body = SimpleNamespace(x=x, hub=hub, z=np.array([6, 6, 1]))
    ini = dict(positions_angstrom=x.tolist(), loaded_sha256="a" * 64, key=K, start_sha256=digest(x))

    def result(k, y, e):
        v = np.column_stack((y, np.zeros_like(y)))
        return dict(
            key=k,
            energy_eV=e,
            state_sha256=digest(v),
            positions_angstrom=y.tolist(),
            forces_eV_A=v[:, 3:].tolist(),
        )

    ref = result(K[6:], x, -10.0)
    y = x.copy()
    y[1, 1] = 0.125
    end = result(K, y, -9.0)
    link = dict(
        drawing=K[6:],
        key=K,
        loaded_sha256="a" * 64,
        start_sha256=digest(x),
        isolated_sha256=ref["state_sha256"],
        release_sha256=end["state_sha256"],
        maximum_A=0.125,
        site=1,
        delta_eV=1.0,
    )
    return link, body, ref, ini, end


def test_state():
    link, b, ref, ini, end = sample()
    case = a.observe(link, b, ref, ini, end)
    assert case.shifts().tolist() == [0.0, 0.125, 0.0]
    assert case.distances(0, 1)[:3] == [1.5] * 3 and case.distances(0, 1)[-1] > 1.5
    with pytest.raises(ValueError):
        case.distances(2, 0)
    with pytest.raises(ValueError):
        case.distances(0, 3)
    with pytest.raises(ValueError):
        case.distances(False, 2)
    missing = dict(link, release_sha256=None)
    stopped = a.observe(missing, b, ref, ini, None)
    assert stopped.distances(1, 2)[3] is None
    with pytest.raises(ValueError):
        stopped.shifts()
    with pytest.raises(ValueError):
        a.observe(link, b, ref, ini, None)


@pytest.mark.parametrize(
    "field",
    [
        "maximum_A",
        "site",
        "delta_eV",
        "loaded_sha256",
        "start_sha256",
        "isolated_sha256",
        "release_sha256",
        "drawing",
        "key",
    ],
)
def test_different_measurement(field):
    link, b, ref, ini, end = sample()
    with pytest.raises(ValueError):
        a.observe(dict(link, **{field: 0}), b, ref, ini, end)


def test_moved_hub():
    link, b, _, ini, _ = sample()
    y = b.x.copy()
    y[0] = 0.01
    changed = digest(y)
    with pytest.raises(ValueError):
        a.start(
            b,
            dict(ini, start_sha256=changed, positions_angstrom=y.tolist()),
            dict(link, start_sha256=changed),
        )


def test_key():
    assert a.drawing(K) == "0" * 16
    for value in (K + "0", "158" + K[3:], K.replace("-m", "-p"), K[:-1] + "7", None):
        with pytest.raises(ValueError):
            a.drawing(value)
    assert a.counts(17)["trials"] == {"release": 18}
    for n in (True, 0, 19, 18.0):
        with pytest.raises(ValueError):
            a.counts(n)


def test_disjoint_pairs_and_missing():
    item = dict(
        key=K,
        source_key=None,
        state_sha256="d" * 64,
        drawing=K[6:],
        status="usable",
        pairs=dict(driver=[], follower=[[20, 300, 1.99]]),
    )
    row = a.close_pairs(item)
    assert a.d.encode(a.pair_record(row)) == a.d.encode(item)
    for x in (
        dict(row, count=None),
        dict(row, site_j=[]),
        dict(row, site_i=[300]),
        dict(row, distance_A=[2.0]),
    ):
        with pytest.raises(ValueError):
            a.pair_record(x)
    stop = dict(item, status="unresolved", state_sha256=None, pairs=None)
    assert a.pair_record(a.close_pairs(stop)) == stop
    with pytest.raises(ValueError):
        a.close_pairs(dict(stop, status="usable"))
    with pytest.raises(ValueError):
        a.close_pairs(dict(item, pairs=dict(driver=[1], follower=[])))
