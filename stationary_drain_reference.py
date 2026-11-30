"""A small gravity-driven stationary cup reference, separate from the recorded replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from diagnose_sph_exits import speed_stats, write_csv
from drake_trajectory_export import TrajectoryRecorder
from evaluate_sph_spill import DEFAULT_TEMPLATE
from prepare_sph_pouring import PouringConfig, initial_profile_fill, prepare_scene, write_particle_samples
from sph_drake_replay import DrakeReplay, prepare_animated_scene, replay_scene
from trace_sph_exits import ExitTrace


def run(output):
    scene_dir = output / "scene"
    scene_dir.mkdir(parents=True, exist_ok=False)
    tilt = Rotation.from_euler("y", 86, degrees=True)
    quat = tilt.as_quat(scalar_first=True)
    origin = np.array([0., 0., .40])
    duration = .65
    recorder = TrajectoryRecorder()
    recorder.rows = [[t, "source", *origin, *quat] for t in (0., duration)]
    trajectory = recorder.save(output / "source.csv")
    config = PouringConfig(source_cup=(.020, .003, .05, .004),
                           receiver_cup=(.035, .003, .055, .004),
                           receiver_origin=(.085, 0., .20), fill_fraction=.5,
                           particle_radius=.0015, max_time_step=.0005)
    static = prepare_scene(trajectory, scene_dir, DEFAULT_TEMPLATE, settings=config, export_fps=0.)
    scene = static.with_name("scene_animated.json")
    prepare_animated_scene(static, scene)
    data = json.loads(scene.read_text())
    profile = config.source_cavity()
    lattice, _ = initial_profile_fill(profile, .70, config.particle_radius)
    # Fill from the bottom in world coordinates and release at zero velocity.
    # A tilted lattice with a local-z fill would create an unrelated slosh.
    world_z = tilt.apply(lattice)[:, 2]
    points = lattice[np.argsort(world_z, kind="stable")[:round(.70 * len(lattice))]]
    count = len(points)
    write_particle_samples(scene_dir / "initial_fluid.geo", points)
    data["initialFill"] = {"initialized_particle_count": count}
    for body in data["RigidBodies"]:
        body["mapResolution"] = [32] * 3
    scene.write_text(json.dumps(data, indent=2))
    replay = DrakeReplay(trajectory, hold_source=True)
    trace = ExitTrace(replay, config, data["Configuration"]["gravitation"], (0., duration), [])
    replay_scene(scene, replay, duration, output, headless=True, step_observer=trace)
    write_csv(output / "step_exit_trace.csv", trace.exits)
    write_csv(output / "step_rim_trace.csv", trace.rows)
    outer_lip = profile.inner[-1]
    lowest_rim = tilt.apply([outer_lip[1], 0., outer_lip[0]])[2]
    initial_head = float(max(0, tilt.apply(points)[:, 2].max() - lowest_rim))
    summary = dict(initial_particles=count, initial_head_above_lowest_rim_m=initial_head,
                   initial_torricelli_scale_m_s=float(np.sqrt(2 * 9.81 * initial_head)),
                   relative_exit_speed_m_s=speed_stats([e["exit_relative_speed_m_s"] for e in trace.exits]))
    (output / "reference.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
