import numpy as np
import pytest

from diagnose_sph_exits import read_particles, rim_crossings, shell_distance
from prepare_sph_pouring import cylindrical_profile


def test_rim_crossing_uses_opening_and_outward_direction():
    profile = cylindrical_profile((.025, .003, .08, .004))
    before = np.array([[0, 0, .079], [.021, 0, .079], [0, 0, .082], [0, 0, .070]])
    after = np.array([[0, 0, .081], [.033, 0, .081], [0, 0, .079], [.03, 0, .071]])
    rows, fractions = rim_crossings(profile, before, after)
    np.testing.assert_array_equal(rows, [0])
    np.testing.assert_allclose(fractions, [.5])
    np.testing.assert_allclose(shell_distance(profile, [[.025, 0, .08], [0, 0, .006]]), [0, .002])


def test_binary_vtk_uses_scalar_ids_and_associates_fields(tmp_path):
    def block(*values, dtype):
        return np.asarray(values, dtype=dtype).tobytes() + b"\n"

    vtk = tmp_path / "data.vtk"
    data = (b"# vtk DataFile Version 4.1\nsample\nBINARY\nDATASET UNSTRUCTURED_GRID\nPOINTS 2 float\n"
            + block([1, 2, 3], [4, 5, 6], dtype=">f4")
            + b"CELLS 2 4\n" + block(1, 0, 1, 1, dtype=">u4")
            + b"CELL_TYPES 2\n" + block(1, 1, dtype=">u4")
            + b"POINT_DATA 2\nSCALARS id unsigned_int 1\nLOOKUP_TABLE id_table\n"
            + block(31, 5, dtype=">u4") + b"FIELD FieldData 2\n"
            + b"velocity 3 2 float\n" + block([9, 0, 0], [1, 0, 0], dtype=">f4")
            + b"density 1 2 float\n" + block(900, 1000, dtype=">f4"))
    vtk.write_bytes(data)
    ids, p, v, rho = read_particles(vtk)
    np.testing.assert_array_equal(ids, [31, 5])
    np.testing.assert_array_equal(p[:, 0], [1, 4])
    np.testing.assert_array_equal(v[:, 0], [9, 1])
    np.testing.assert_array_equal(rho, [900, 1000])
    vtk.write_bytes(data[:-5])
    with pytest.raises(ValueError, match="Truncated"):
        read_particles(vtk)



def test_isolated_droplet_keeps_ballistic_velocity_near_receiver(tmp_path):
    pytest.importorskip("pysplishsplash")
    import json

    from drake_trajectory_export import TrajectoryRecorder
    from evaluate_sph_spill import DEFAULT_TEMPLATE
    from prepare_sph_pouring import PouringConfig, prepare_scene, write_particle_samples
    from sph_drake_replay import DrakeReplay, prepare_animated_scene, replay_scene

    # Separate ballistic reference near the receiver rim. The initial position
    # and velocity match the last saved frame before the observed sideways kick.
    position = np.array([.7489153, .12561116, .32453555])
    velocity = np.array([.561785, -.077941865, -1.5540379])
    recorder = TrajectoryRecorder()
    recorder.rows = [[t, "source", .3, .14, .41, 1., 0., 0., 0.] for t in (0., .04)]
    trajectory = recorder.save(tmp_path / "source.csv")
    config = PouringConfig(source_cup=(.020, .003, .05, .004),
                           receiver_cup=(.037, .003, .09, .004), receiver_origin=(.72, .14, .20),
                           particle_radius=.0015, fill_fraction=.2, max_time_step=.001)
    scene = prepare_scene(trajectory, tmp_path / "scene", DEFAULT_TEMPLATE, settings=config, export_fps=0.)
    animated = scene.with_name("scene_animated.json")
    prepare_animated_scene(scene, animated)
    data = json.loads(animated.read_text())
    data["RigidBodies"][0]["mapResolution"] = [20] * 3
    data["initialFill"] = {"initialized_particle_count": 1}
    data["FluidModels"][0].update(translation=[0., 0., 0.], rotationAngle=0.)
    write_particle_samples(scene.parent / "initial_fluid.geo", position[None, :])
    animated.write_text(json.dumps(data))

    initial_clock = None
    errors = []

    def observe(simulation, _, end, *_unused):
        nonlocal initial_clock
        model = simulation.getFluidModel(0)
        if initial_clock is None:
            initial_clock = end
            model.setPosition(0, position)
            model.setVelocity(0, velocity)
        assert simulation.numberOfNeighbors(0, 0, 0) == 0
        expected = velocity + np.array([0., 0., -9.81]) * (end - initial_clock)
        errors.append(float(np.linalg.norm(model.getVelocity(0) - expected)))

    replay_scene(animated, DrakeReplay(trajectory, hold_source=True), .04, tmp_path / "out",
                 headless=True, step_observer=observe)
    assert len(errors) > 20
    assert max(errors) < 1e-4
