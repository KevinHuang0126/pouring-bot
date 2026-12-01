import json

import numpy as np
import pytest

from drake_trajectory_export import TrajectoryRecorder
from evaluate_sph_spill import DEFAULT_TEMPLATE
from prepare_sph_pouring import PouringConfig, prepare_scene, write_particle_samples


@pytest.fixture(params=(.003, .0035), ids=("3.0-mm", "3.5-mm"))
def viscosity_scene(tmp_path, request):
    sph = pytest.importorskip("pysplishsplash")
    from sph_drake_replay import DrakeReplay, prepare_animated_scene, replay_scene
    from trace_sph_exits import viscosity_parameters

    recorder = TrajectoryRecorder()
    recorder.rows = [[t, "source", 0., 0., .3, 1., 0., 0., 0.] for t in (0., .1)]
    trajectory = recorder.save(tmp_path / "source.csv")
    config = PouringConfig(source_cup=(.024, .003, .06, .004),
                           receiver_cup=(.025, .003, .04, .004),
                           receiver_origin=(.2, 0., .2), fill_fraction=.32,
                           particle_radius=request.param / 2, max_time_step=.0001)
    scene = prepare_scene(trajectory, tmp_path / "scene", DEFAULT_TEMPLATE,
                          settings=config, export_fps=0.)
    animated = scene.with_name("scene_animated.json")
    prepare_animated_scene(scene, animated)
    payload = json.loads(animated.read_text())
    payload["Configuration"]["cflMethod"] = 0
    for body in payload["RigidBodies"]:
        body["mapResolution"] = [20] * 3
    payload["FluidModels"][0].update(translation=[0, 0, 0], rotationAngle=0.)
    replay = DrakeReplay(trajectory, hold_source=True)

    def solve(label, points, n_bulk, speed=0., tolerance=.01, wall_viscosity=0.):
        observed = {}
        write_particle_samples(scene.parent / "initial_fluid.geo", points)
        payload["initialFill"]["initialized_particle_count"] = len(points)
        animated.write_text(json.dumps(payload))

        def capture(sim, start, end, h, *_):
            model = sim.getFluidModel(0)
            count = model.numActiveParticles()

            def field(name):
                return np.asarray(model.getFieldBuffer(name))[:count]

            ids = field("id")
            order = np.argsort(ids)
            p = field("position")
            p[order] = points
            velocities = field("velocity")
            velocities[:, 0] = .04 * np.sin(290 * p[:, 1]) + .008 * np.sin(410 * p[:, 2])
            velocities[:, 1] = .018 * np.cos(350 * p[:, 0])
            velocities[:, 2] = 0.
            detached = ids >= n_bulk
            velocities[detached, 2] = np.where(ids[detached] % 2, speed, -speed)
            for i in range(count):
                model.setAcceleration(i, [0., 0., 0.])
            field("density")[:] = model.getDensity0()
            sim.performNeighborhoodSearch()
            for i in np.flatnonzero(detached):
                actual = sim.numberOfNeighbors(0, 0, int(i))
                expected = np.count_nonzero(np.linalg.norm(p[detached] - p[i], axis=1)
                                            < sim.getSupportRadius()) - 1
                assert actual == expected
            visc = model.getViscosityBase()
            try:
                rms, peak, ratio, failed = viscosity_parameters(visc)
            except RuntimeError:
                observed["missing_binding"] = True
                return
            params = {visc.getName(i): i for i in range(visc.numParameters())}
            visc.setValueFloat(visc.MAX_ERROR, tolerance)
            visc.setValueFloat(params["viscosityBoundary"], wall_viscosity)
            model.computeViscosity()
            observed.update(h=h, ratio=visc.getValueFloat(ratio),
                            peak=visc.getValueFloat(peak), rms=visc.getValueFloat(rms),
                            failed=visc.getValueUInt(failed),
                            iterations=visc.getValueUInt(visc.ITERATIONS),
                            impulses=field("velocity difference")[order][:n_bulk].copy())

        replay_scene(animated, replay, .00001, tmp_path / label, headless=True, step_observer=capture)
        if observed.get("missing_binding"):
            pytest.skip("Component convergence binding has not been built")
        assert observed["h"] == pytest.approx(.0001)
        assert observed["failed"] == 0
        assert observed["ratio"] <= 1.
        return observed

    return solve, request.param


def test_fixed_timestep_disconnected_viscosity_is_independent(viscosity_scene):
    solve, spacing = viscosity_scene
    grid = np.indices((8, 8, 8)).reshape(3, -1).T * spacing + [.1, .1, .8]
    bulk = solve("bulk", grid, len(grid))
    assert bulk["iterations"] > 0
    assert np.linalg.norm(bulk["impulses"], axis=1).max() > 1e-4
    for count, speed in ((1, .1), (1, 1000.), (64, 25.), (64, 1000.)):
        detached = np.stack([np.arange(count) * .02 - 2., np.full(count, -.4),
                             np.full(count, .4)], axis=1)
        sample = solve(f"detached_{count}_{speed}", np.vstack([grid, detached]),
                                 len(grid), speed)
        np.testing.assert_allclose(sample["impulses"], bulk["impulses"], atol=2e-8, rtol=1e-6)

    satellite = grid[:32] - [2., .4, .4]
    fast_component = solve("fast_component", np.vstack([grid, satellite]),
                                     len(grid), 1000.)
    assert fast_component["iterations"] > 0
    np.testing.assert_allclose(fast_component["impulses"], bulk["impulses"], atol=2e-8, rtol=1e-6)


def test_connected_wall_and_free_surface_match_tight_reference(viscosity_scene):
    solve, spacing = viscosity_scene
    grid = np.indices((6, 6, 8)).reshape(3, -1).T * spacing + [-.0075, -.0075, .3048]
    standard = solve("wall", grid, len(grid), wall_viscosity=.01)
    tight = solve("tight", grid, len(grid), tolerance=2e-5, wall_viscosity=.01)
    slip = solve("slip", grid, len(grid))
    delta = np.linalg.norm(standard["impulses"] - tight["impulses"], axis=1).max()
    signal = np.linalg.norm(tight["impulses"], axis=1).max()
    assert signal > 1e-4
    assert np.linalg.norm(slip["impulses"] - tight["impulses"], axis=1).max() > 1e-5
    assert delta <= .015 * signal
    assert tight["peak"] < standard["peak"]
