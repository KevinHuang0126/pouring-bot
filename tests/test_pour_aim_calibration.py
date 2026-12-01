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
        np.testing.assert_array_equal(early_aim_correction(phase, start, receiver, .03, 9.), [0., 0.])
    for phase in (.670001, .999999):
        assert np.linalg.norm(early_aim_correction(phase, start, receiver, .03, 9.)) < 1e-10
    close = early_aim_correction(.84, start, [.009, .012], .03)
    np.testing.assert_allclose(close, [.009, .012])


@pytest.mark.parametrize("start, expected", [(9., 0.), (9.5, .01), (10., .02)])
def test_taper_crosses_tilt_to_hold_with_continuous_velocity(start, expected):
    def shift(seconds):
        return early_aim_correction(seconds / 10., [0., 0.], [1., 0.], .02, start)[0]

    assert shift(10.) == pytest.approx(expected)
    assert shift(6.7) == 0.
    assert shift(7.8) == pytest.approx(.02)
    assert shift(start + 1.) == 0.
    dt = 1e-6
    assert (shift(10.) - shift(10. - dt)) / dt == pytest.approx(
        (shift(10. + dt) - shift(10.)) / dt, abs=1e-6)


def test_benchmark_passes_same_timing_to_both_grasps(monkeypatch, tmp_path):
    import benchmark_grasp_transfer as benchmark

    calls = []
    monkeypatch.setattr(benchmark, "run_logged", lambda _, args, __: calls.append(args))
    settings = benchmark.Settings(early_aim_offset_mm=20., aim_taper_start_s=9.5)
    trial = dict(wall_m=.003, floor_m=.004, source_x_m=.498, source_y_m=-.057,
                 fill_fraction=.25, particle_spacing_m=.0035)
    for method in benchmark.METHODS:
        benchmark.run_drake(trial, method, settings, tmp_path / "profile.json", tmp_path)
    assert benchmark.Settings().early_aim_offset_mm == 20.
    assert benchmark.Settings().aim_taper_start_s == 10.
    for args in calls:
        assert args[args.index("--early-aim-offset-mm") + 1] == 20.
        assert args[args.index("--aim-taper-start-s") + 1] == 9.5
