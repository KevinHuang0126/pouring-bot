import numpy as np
import pytest

pytest.importorskip("pydrake")
from pour_planner import early_aim_correction


def test_calibration_moves_along_actual_horizontal_bearing():
    start = np.array([.18, -.3])
    receiver = start + [.03, .04]
    np.testing.assert_allclose(early_aim_correction(.84, start, receiver, .02), [.012, .016])
    np.testing.assert_array_equal(early_aim_correction(.84, start, receiver, 0.), [0., 0.])


def test_calibration_leaves_hold_and_return_unchanged_and_has_smooth_endpoints():
    start, receiver = [0., 0.], [1., 0.]
    for phase in (0., .67, 1., 1.1):
        np.testing.assert_array_equal(early_aim_correction(phase, start, receiver, .03), [0., 0.])
    for phase in (.670001, .999999):
        assert np.linalg.norm(early_aim_correction(phase, start, receiver, .03)) < 1e-10
    close = early_aim_correction(.84, start, [.009, .012], .03)
    np.testing.assert_allclose(close, [.009, .012])
