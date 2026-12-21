import numpy as np
import pytest

from nanollm.gears.refinement import restart_script, tail_forces


def test_cg_script_keeps_both_bushings_and_limits():
    mask = np.array([True, False, False, True])
    script = restart_script(2, mask, 900, 0.01)
    assert "min_style cg" in script and "fire" not in script
    assert "group clamps id 1 4" in script
    assert "minimize 0 0.01 900 9000" in script
    with pytest.raises(ValueError):
        restart_script(2, mask, -10, 0.01)
    frame = np.zeros((4, 8))
    frame[:, 1] = [1, 1, 2, 1]
    frame[:, 5] = [9, 1, -3, 4]
    measurements = tail_forces(frame, mask, 2)
    assert [item["id"] for item in measurements["largest"]] == [3, 2]
    assert measurements["largest"][0]["rotor"] == "follower"
    assert measurements["mobile_force_quantiles_ev_a"][-1] == 3
