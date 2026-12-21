import numpy as np
import pytest

from nanollm.gears import policy_windows as impact


def controls(n=6200):
    ts = {}
    for j, k in enumerate(impact.CENTERS.values()):
        t = np.zeros((n + j * 1000, 10))
        t[:, 0] = np.arange(len(t)) * 0.01
        t[1512 + j * 700, 9] = 4.5
        ts[k] = t
    return ts


def test_separate_matched_peaks_clamp_and_ties():
    data = controls(6162)
    data["uniform-full"][6400, 9] = 80
    data["model-full"][5900, 9] = 4.5
    stop, peaks = impact.choose(data)
    assert stop == 6161
    assert peaks["model-full"] == dict(step=1512, force_nn=4.5, start_ps=12)
    assert peaks["uniform-full"] == dict(step=2212, force_nn=4.5, start_ps=19)
    data["model-full"][0, 9] = 10
    data["uniform-full"][6160, 9] = 10
    _, peaks = impact.choose(data)
    assert peaks["model-full"]["start_ps"] == 0
    assert peaks["uniform-full"]["start_ps"] == 55.61
    data["model-full"][50, 0] += 0.04
    with pytest.raises(ValueError, match="Invalid rigid"):
        impact.choose(data)
    data["model-full"] = data["model-full"][:420]
    with pytest.raises(ValueError, match="Too little"):
        impact.choose(data)


def test_plan_rechecks_dual_control():
    p, _ = impact.settings()
    stop, peaks = impact.choose(controls())
    for key, name in impact.CENTERS.items():
        start = peaks[name]["start_ps"]
        inputs = {
            k: dict(adapter="123" if i == 0 else None, pair_sha256=k, trace=k)
            for i, k in enumerate(p["pairs"])
        }
        conf = dict(
            study=key,
            protocol=p,
            comparison_sha256=impact.digest(impact.study.PLAN),
            pairs=p["pairs"],
            plans=p["plans"],
            inputs=inputs,
            last_common_step=stop,
            peaks=peaks,
            start_ps=start,
            code=impact.digest(impact.Path(impact.__file__)),
        )
        designs = {
            k: dict(
                pair_sha256=k,
                rigid_motion_sha256=k,
                rigid=dict(peak_net_contact_nn=4.5, peak_net_contact_ps=peaks[k]["step"] / 100),
                relaxation=dict(recipe=dict(start_ps=start)),
            )
            for k in p["pairs"]
        }
        impact.validate(conf, designs)
        with pytest.raises(ValueError, match="Unmatched"):
            impact.validate(dict(conf, start_ps=start + 0.5), designs)
        designs[name]["pair_sha256"] = "bad"
        with pytest.raises(ValueError, match="Wrong policy"):
            impact.validate(conf, designs)
