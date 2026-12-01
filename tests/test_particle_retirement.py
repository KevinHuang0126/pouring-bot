import json

import numpy as np
import pytest

from drake_trajectory_export import TrajectoryRecorder
from evaluate_sph_spill import DEFAULT_TEMPLATE, classify
from prepare_sph_pouring import PouringConfig, prepare_scene


def test_retirement_keeps_original_scoring_denominator():
    points = np.array([[.110, 0., .05], [0., 0., .19], [.4, .4, .2]])
    result = classify(points, [0., 0., .16], np.eye(3), retired_particles=2, retired_below_zero=1)
    assert result["total_particles"] == 5
    assert result["active_particles"] == 3
    assert result["in_receiver"] == 1
    assert result["collected_fraction"] == .2
    assert result["outside_both"] == 3
    assert result["active_outside_both"] == 1
    assert result["below_world_z_zero"] == 1
    empty = classify(np.empty((0, 3)), [0., 0., .16], np.eye(3), retired_particles=2)
    assert empty["total_particles"] == empty["retired_particles"] == empty["outside_both"] == 2


def test_native_retirement_preserves_survivor_state_and_volume(tmp_path):
    sph = pytest.importorskip("pysplishsplash")
    if not hasattr(sph.FluidModel, "retireEscapedParticles"):
        pytest.skip("Retirement binding has not been built")
    from sph_drake_replay import DrakeReplay, EscapeRetirement, prepare_animated_scene, replay_scene

    recorder = TrajectoryRecorder()
    recorder.rows = [[t, "source", 0., 0., .3, 1., 0., 0., 0.] for t in (0., .10)]
    trajectory = recorder.save(tmp_path / "source.csv")
    replay = DrakeReplay(trajectory, hold_source=True)
    config = PouringConfig(source_cup=(.02, .003, .04, .004), receiver_cup=(.025, .003, .04, .004),
                           receiver_origin=(.2, 0., .2), fill_fraction=.2, particle_radius=.00175, max_time_step=.0001)
    scene = prepare_scene(trajectory, tmp_path / "scene", DEFAULT_TEMPLATE, settings=config, export_fps=0.)
    animated = scene.with_name("scene_animated.json")
    prepare_animated_scene(scene, animated)
    payload = json.loads(animated.read_text())
    for body in payload["RigidBodies"]:
        body["mapResolution"] = [24, 24, 24]
    animated.write_text(json.dumps(payload))

    retirement = EscapeRetirement(requested_plane_z=0.)
    tracked = []
    initial_count = None

    def sample(simulation, _, end):
        nonlocal initial_count
        if end < .04 or tracked:
            return
        model = simulation.getFluidModel(0)
        initial_count = model.numActiveParticles()
        p = np.asarray(model.getFieldBuffer("position"))[:initial_count]
        v = np.asarray(model.getFieldBuffer("velocity"))[:initial_count]
        ids = np.asarray(model.getFieldBuffer("id"))[:initial_count]
        # Below-plane particles retire even with upward velocity or a
        # neighbor across the plane. The fourth particle stays above.
        indices = [0, 2, 4, 6]
        tracked.extend(int(ids[i]) for i in indices)
        p[indices] = [[-1, 0, -.10], [-.5, 0, -.02], [-.7, 0, -.002], [-.7, 0, .002]]
        v[indices] = [[0, 0, -.04], [0, 0, .10], [0, 0, -.04], [0, 0, .04]]
        keep = ~np.isin(ids, tracked[:3])
        fields = ("position", "velocity", "density", "p / rho^2", "p_v / rho^2", "velocity difference")
        expected = {name: np.asarray(model.getFieldBuffer(name))[:initial_count][keep].copy()
                    for name in fields}
        expected_ids = ids[keep].copy()
        retirement.advance(model)
        survivor_count = model.numActiveParticles()
        assert retirement.count == 3
        np.testing.assert_array_equal(ids[:survivor_count], expected_ids)
        for name in fields:
            np.testing.assert_array_equal(np.asarray(model.getFieldBuffer(name))[:survivor_count],
                                          expected[name])

    _, _, final_positions = replay_scene(animated, replay, .045, tmp_path / "height",
                                         headless=True, retirement=retirement, on_step=sample)
    assert len(final_positions) + retirement.count == initial_count
    assert retirement.below_zero == retirement.count
    assert retirement.volume_m3 == pytest.approx(retirement.count * (2 * config.particle_radius)**3)

    def drain(simulation, start, _):
        if start == 0.:
            model = simulation.getFluidModel(0)
            np.asarray(model.getFieldBuffer("position"))[:, 2] = -.10
            np.asarray(model.getFieldBuffer("velocity"))[:, 2] = -1.

    from visualize_pour import load_frames

    retirement = EscapeRetirement(requested_plane_z=0.)
    payload["Configuration"]["enableVTKExport"] = True
    animated.write_text(json.dumps(payload))
    empty_output = tmp_path / "empty"
    _, _, final_positions = replay_scene(animated, replay, .002, empty_output,
                                         retirement=retirement, on_step=drain)
    assert not len(final_positions)
    assert retirement.count == initial_count
    frames = load_frames(empty_output, payload["Configuration"]["dataExportFPS"])
    assert frames[0][2].shape == (3, 0)


def test_escape_plane_accounts_for_swept_orientation_and_kernel_clearance():
    pytest.importorskip("pysplishsplash")
    from types import SimpleNamespace
    from sph_drake_replay import EscapeRetirement

    simulation = SimpleNamespace(GRAVITATION=0, numberOfFluidModels=lambda: 1,
                                 is2DSimulation=lambda: False, getSupportRadius=lambda: .01,
                                 getVec3ValueReal=lambda _: np.array([0., 0., -9.81]))
    replay = SimpleNamespace(hold_source=False, times=np.array([0., 1., 2.]),
                             interpolation=SimpleNamespace(translation=lambda t: np.c_[t*0, t*0, .2 + t*.01]))
    receiver = SimpleNamespace(getVertices=lambda: [[0., 0., .16]])
    retirement = EscapeRetirement()
    retirement.configure(simulation, replay, 0., 2., None, receiver, .15)
    assert retirement.geometry_lower_bound_z == pytest.approx(.05)
    assert retirement.plane_z == pytest.approx(.01999)
    with pytest.raises(ValueError, match="Escape plane must be at or below"):
        EscapeRetirement(.04).configure(simulation, replay, 0., 2., None, receiver, .15)
