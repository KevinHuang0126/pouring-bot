
#!/usr/bin/env python3
"""Experimental one-way Drake -> SPlisHSPlasH trajectory replay.

Requires:
    pysplishsplash Python bindings
    drake_vessel_trajectory.csv
    sph_pouring_trial/scene_static.json

The Drake trajectory prescribes the source vessel pose and velocity.
"""

import argparse
import csv
from dataclasses import dataclass
import json
from math import fsum
from time import perf_counter
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from drake_trajectory_export import PoseInterpolation, load_trajectory as load_recorded_poses

import pysplishsplash as sph


from prepare_sph_pouring import SphNumericalError


def load_trajectory(path):
    samples = load_recorded_poses(path).get("source", [])
    if len(samples) < 2:
        raise ValueError("Expected at least two source pose samples")
    stamps, values = zip(*samples)
    stamps = np.asarray(stamps)
    values = np.asarray(values)
    times = stamps - stamps[0]
    return float(stamps[0]), times, PoseInterpolation(times, values[:, :3], values[:, [4, 5, 6, 3]])


class DrakeReplay:
    def __init__(self, trajectory, *, hold_source=False):
        self.hold_source = hold_source
        self.input_time_origin_s, self.times, self.interpolation = load_trajectory(trajectory)

    def pose(self, t):
        return self.interpolation.pose(self.times[0] if self.hold_source else t)

    def velocity(self, t):
        if self.hold_source or t < self.times[0] or t > self.times[-1]:
            return np.zeros(3), np.zeros(3)
        return self.interpolation.velocity(t)

    def apply(self, boundary, t, *, stationary=False, update_mesh=True):
        body = boundary.getRigidBodyObject()
        if stationary or self.hold_source:
            p, R = self.pose(t)
            q = Rotation.from_matrix(R).as_quat()
            v = omega = np.zeros(3)
        else:
            p, q, v, omega = self.interpolation.sample(t)

        # The binding uses Eigen quaternion coefficient order (x, y, z, w).
        body.setPosition(p)
        body.setRotation(q)
        body.setVelocity(v)
        body.setAngularVelocity(omega)
        if update_mesh:
            body.updateMeshTransformation()

        # CFL takes the square root of the maximum velocity accumulator.
        speed_bound = np.linalg.norm(v) + boundary.getMaxDist() * np.linalg.norm(omega)
        boundary.setMaxVel(speed_bound ** 2)


def prepare_animated_scene(static_scene, output_scene):
    with open(static_scene) as f:
        scene = json.load(f)

    bodies = scene.get("RigidBodies", [])

    if len(bodies) != 2:
        raise ValueError("Expected two scene bodies in source, receiver order")

    bodies[0].update(isDynamic=False, isAnimated=True)
    bodies[1].update(isDynamic=False, isAnimated=False)

    with open(output_scene, "w") as f:
        json.dump(scene, f, indent=2)


class StepDiagnostics:
    """Trace the fastest changes by particle ID across neighbor sorting."""

    def __init__(self, path):
        self.path = path
        self.previous = {}
        self.rows = []
        self.previous_motion = None

    def sample(self, simulation, source_time, start, end, source, receiver):
        dt = end - start
        snapshots = {}
        speed = []
        workspace_speed = []
        receiver_speed = []
        density = []
        strongest = (-1.,)
        impact = None
        max_projection = 0.
        for j in range(simulation.numberOfFluidModels()):
            model = simulation.getFluidModel(j)
            if not model.numActiveParticles():
                continue
            n = model.numActiveParticles()
            def field(name):
                return np.asarray(model.getFieldBuffer(name))[:n]
            # Sort by persistent ID before copying native buffers, which the
            # next neighborhood search can reorder in place.
            order = np.argsort(field("id"))
            ids = field("id")[order]
            p, v, rho = (field(name)[order] for name in ("position", "velocity", "density"))
            speeds = np.linalg.norm(v, axis=1)
            speed.extend(speeds)
            density.extend(rho)
            workspace_speed.extend(speeds[p[:, 2] >= 0.])
            if receiver is not None:
                origin, contains = receiver
                receiver_speed.extend(speeds[contains(p - origin)])
            prior_ids, prior_p, prior_v = self.previous.get(j, (ids, p - dt * v, np.zeros_like(v)))
            if not np.array_equal(ids, prior_ids):
                prior_indices = np.searchsorted(prior_ids, ids)
                if np.any(prior_indices >= len(prior_ids)) or not np.array_equal(prior_ids[prior_indices], ids):
                    raise RuntimeError("Unexpected new particle IDs in replay diagnostics")
                prior_p, prior_v = prior_p[prior_indices], prior_v[prior_indices]
            prior = np.stack((prior_p, prior_v), axis=1)
            changes = np.linalg.norm(v - prior[:, 1], axis=1)
            projection = np.linalg.norm(p - prior[:, 0] - dt * v, axis=1)
            max_projection = max(max_projection, float(projection.max()))
            k = int(changes.argmax())
            if changes[k] > strongest[0]:
                i = int(order[k])
                impulse = dt * model.getAcceleration(i)
                impact = (model, j, i, prior[k, 0])
                mass = model.getMass(i)
                strongest = (
                    changes[k], ids[k], np.linalg.norm(impulse),
                    np.linalg.norm(v[k] - prior[k, 1] - impulse),
                    rho[k], projection[k], *p[k], *prior_v[k], *v[k],
                    .5 * mass * np.dot(prior_v[k], prior_v[k]), .5 * mass * np.dot(v[k], v[k]),
                )
            snapshots[j] = ids, p, v
        self.previous = snapshots
        if impact is None:
            return
        model, fluid_index, particle_index, prior_position = impact
        wall_samples = {}
        for i in range(simulation.numberOfBoundaryModels()):
            boundary = simulation.getBoundaryModel(i)
            rigid_body = boundary.getRigidBodyObject()
            label = "source" if rigid_body.isAnimated() else "receiver"
            local = Rotation.from_quat(rigid_body.getRotation()).inv().apply(
                prior_position - rigid_body.getPosition()
            )
            distance = sph.Utilities.SDFFunctions.distance(boundary.getMap(), local, 0.)
            if distance == np.finfo(float).max:
                distance = None  # Outside the volume-map domain.
            volume = boundary.getBoundaryVolume(fluid_index, particle_index)
            sample = boundary.getBoundaryXj(fluid_index, particle_index)
            contribution = model.getDensity0() * volume * simulation.W(prior_position - sample)
            wall_samples[label] = (distance, contribution)
        body = source.getRigidBodyObject()
        motion = np.r_[body.getVelocity(), body.getAngularVelocity()]
        previous_time, previous_motion = self.previous_motion or (start - dt, motion)
        acceleration = (motion - previous_motion) / (start - previous_time)
        self.previous_motion = start, motion
        solver = simulation.getTimeStep()
        self.rows.append((
            start, end, source_time, len(speed), *np.percentile(speed, [50, 95, 99]),
            max(speed), max(workspace_speed, default=0.), len(receiver_speed), max(receiver_speed, default=0.),
            max(density), *strongest, max_projection,
            *wall_samples["source"], *wall_samples["receiver"],
            *motion, *acceleration, solver.getNumIterations(),
        ))

    def save(self):
        with self.path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "step_start_s", "time_s", "source_pose_time_s", "particles",
                "speed_p50_m_s", "speed_p95_m_s", "speed_p99_m_s", "speed_max_m_s",
                "workspace_max_speed_m_s",
                "receiver_particles", "receiver_max_speed_m_s", "density_max_kg_m3",
                "max_delta_v_m_s", "max_delta_v_particle_id", "nonpressure_delta_v_m_s",
                "residual_delta_v_m_s", "max_delta_v_density_kg_m3",
                "max_delta_v_position_correction_m", "max_delta_v_x_m", "max_delta_v_y_m",
                "max_delta_v_z_m", "particle_vx_before", "particle_vy_before", "particle_vz_before",
                "particle_vx_after", "particle_vy_after", "particle_vz_after",
                "particle_ke_before_j", "particle_ke_after_j", "max_position_correction_m",
                "source_sdf_m", "source_boundary_density_kg_m3",
                "receiver_sdf_m", "receiver_boundary_density_kg_m3",
                "source_vx_m_s", "source_vy_m_s", "source_vz_m_s",
                "source_wx_rad_s", "source_wy_rad_s", "source_wz_rad_s",
                "source_ax_m_s2", "source_ay_m_s2", "source_az_m_s2",
                "source_alphax_rad_s2", "source_alphay_rad_s2", "source_alphaz_rad_s2",
                "pressure_iterations",
            ))
            writer.writerows(self.rows)


def require_retirement_binding():
    if not hasattr(sph.FluidModel, "retireEscapedParticles"):
        raise RuntimeError("Escaped-particle retirement requires the patched binding. Run scripts/setup_sph.sh.")


@dataclass
class EscapeRetirement:
    requested_plane_z: float | None = None
    plane_z: float | None = None
    geometry_lower_bound_z: float | None = None
    support_radius: float | None = None
    count: int = 0
    below_zero: int = 0
    volume_m3: float = 0.

    def configure(self, simulation, replay, start, end, source, receiver, source_radius):
        gravity = simulation.getVec3ValueReal(simulation.GRAVITATION)
        if (simulation.numberOfFluidModels() != 1 or simulation.is2DSimulation()
                or not np.isfinite(gravity).all()
                or not np.array_equal(gravity[:2], [0., 0.]) or gravity[2] >= 0):
            raise ValueError("Retirement requires a 3D single-fluid scene with downward Z gravity")

        # PCHIP translation stays within the endpoint range on each segment.
        # The bounding radius covers source rotation between CSV samples.
        if replay.hold_source:
            z = replay.pose(start)[0][2]
            vertices = np.asarray(source.getVertices()) - source.getPosition()
            source_floor = z + vertices[:, 2].min()
        else:
            knots = replay.times[(replay.times > start) & (replay.times < end)]
            origins = replay.interpolation.translation(np.r_[start, knots, end])
            source_floor = origins[:, 2].min() - source_radius
        receiver_floor = np.asarray(receiver.getVertices())[:, 2].min()
        self.geometry_lower_bound_z = float(min(source_floor, receiver_floor))
        self.support_radius = simulation.getSupportRadius()
        # Reserve two kernel radii for Bender volume-map contributions and
        # another kernel radius for fluid interaction clearance.
        safe_max = self.geometry_lower_bound_z - 3 * self.support_radius
        plane = safe_max - 1e-5 if self.requested_plane_z is None else self.requested_plane_z
        if not np.isfinite(plane) or plane > safe_max:
            raise ValueError(f"Escape plane must be at or below {safe_max:.6g} m for this replay")
        self.plane_z = float(plane)
        print(f"Escape plane z={self.plane_z:.4f} m, geometry bound "
              f"z={self.geometry_lower_bound_z:.4f} m, support={self.support_radius:.4f} m", flush=True)

    @staticmethod
    def active_volume(model):
        return fsum(model.getMass(i) for i in range(model.numActiveParticles())) / model.getDensity0()

    def advance(self, model):
        count, below_zero, volume = model.retireEscapedParticles(self.plane_z)
        self.count += count
        self.below_zero += below_zero
        self.volume_m3 += volume


def replay_scene(scene_path, replay, duration, output, *, settle_duration=0.0, on_step=None,
                 diagnostics=False, diagnostic_receiver=None, headless=False, start_time=0.,
                 final_hold_duration=0., retirement=None, step_observer=None, sample_particles=True):
    """Return solver time, last applied trajectory time, and all fluid centers.

    The optional step callback receives the simulation and the start and
    end times on the solver clock, including any settling time.
    """
    if not np.isfinite(settle_duration) or settle_duration < 0:
        raise ValueError("Settling duration must be finite and nonnegative")
    if not np.isfinite(final_hold_duration) or final_hold_duration < 0:
        raise ValueError("Final hold duration must be finite and nonnegative")
    if retirement is not None:
        require_retirement_binding()
    trace = StepDiagnostics(Path(output) / "step_diagnostics.csv") if diagnostics else None
    clock_start = perf_counter()
    scene = json.loads(Path(scene_path).read_text())
    parameters = scene["Configuration"]
    vtk_enabled = not headless and parameters.get("enableVTKExport", True)
    simulator = sph.Exec.SimulatorBase()
    simulator.init(
        sceneFile=str(scene_path), outputDir=str(output),
        useGui=False, initialPause=False,
    )
    simulator.initSimulation()

    try:
        simulation = sph.Simulation.getCurrent()
        if simulation.getBoundaryHandlingMethod() != sph.BoundaryHandlingMethods.Bender2019:
            raise ValueError("Replay requires Bender2019 volume-map boundaries")

        boundary_simulator = simulator.getBoundarySimulator()
        if not isinstance(boundary_simulator, sph.Exec.StaticBoundarySimulator):
            raise RuntimeError("Replay requires a StaticBoundarySimulator")

        if scene.get("initialFillFrame") == "source":
            # Native FluidBlocks sample an axis-aligned lattice. Move both
            # position fields before deferred sorting or any force evaluation.
            origin, rotation = replay.pose(start_time)
            for j in range(simulation.numberOfFluidModels()):
                model = simulation.getFluidModel(j)
                n = model.numActiveParticles()
                for field in ("position", "position0"):
                    positions = np.asarray(model.getFieldBuffer(field))[:n]
                    positions[:] = positions @ rotation.T + origin
        initial_count = sum(simulation.getFluidModel(j).numActiveParticles()
                            for j in range(simulation.numberOfFluidModels()))

        if "initialFill" in scene and initial_count != scene["initialFill"]["initialized_particle_count"]:
            raise RuntimeError("SPH loaded a different number of initial particles than prepared")

        # The binding exposes deferred initialization through runSimulation().
        # Start past a temporary stop time so it initializes without stepping.
        tm = sph.TimeManager.getCurrent()
        initial_time = tm.getTime()
        simulator.setValueFloat(simulator.STOP_AT, 1.0)
        tm.setTime(2.0)
        simulator.runSimulation()
        tm.setTime(initial_time)
        simulator.setValueFloat(simulator.STOP_AT, -1.0)

        boundaries = [
            simulation.getBoundaryModel(i)
            for i in range(simulation.numberOfBoundaryModels())
        ]
        sources = [bm for bm in boundaries if bm.getRigidBodyObject().isAnimated()]
        if len(boundaries) != 2 or len(sources) != 1:
            raise RuntimeError("Expected an animated source and a static receiver")

        source = sources[0]
        body = source.getRigidBodyObject()
        offsets = np.asarray(body.getVertices()) - body.getPosition()
        source_radius = float(np.linalg.norm(offsets, axis=1).max())
        source.setMaxDist(source_radius)
        retired_count = 0
        if retirement is not None:
            receiver = next(bm for bm in boundaries if bm is not source).getRigidBodyObject()
            retirement.configure(simulation, replay, start_time, start_time + duration, body,
                                 receiver, source_radius)
            retirement_model = simulation.getFluidModel(0)
            initial_positions = np.asarray(retirement_model.getFieldBuffer("position"))[:initial_count]
            if np.any(initial_positions[:, 2] < retirement.plane_z):
                raise ValueError("Initialized particles must be above the escape plane")
            initial_volume = retirement.active_volume(retirement_model)

        init_seconds = perf_counter() - clock_start
        solver = simulation.getTimeStep()
        minimum_dt = np.inf
        boundary_seconds = solver_seconds = frame_tracking_seconds = diagnostics_seconds = 0.
        retirement_seconds = 0.
        trajectory_start = None if settle_duration else initial_time
        pose_time = start_time
        final_hold_start = None
        step_count = 0
        next_sample = 0.
        samples = []
        fluid_frames = []
        output = Path(output)
        vtk_output = output / "vtk"
        previous_frames = {
            path.name: path.stat().st_mtime_ns
            for path in vtk_output.glob("ParticleData_Fluid_*.vtk")
        }
        if settle_duration:
            print(f"Settling fluid for {settle_duration:g} s with the source fixed", flush=True)
        else:
            print("Starting Drake-driven SPH replay", flush=True)
        while True:
            step_start = tm.getTime()
            if trajectory_start is None and step_start - initial_time >= settle_duration:
                trajectory_start = step_start
                print(f"Starting Drake replay at solver t={step_start:.6f} s", flush=True)
            settling = trajectory_start is None
            trajectory_time = 0.0 if settling else step_start - trajectory_start
            started = perf_counter()
            if not settling and trajectory_time >= duration:
                if not final_hold_duration:
                    break
                if final_hold_start is None:
                    final_hold_start = step_start
                    pose_time = start_time if replay.hold_source else start_time + duration
                    replay.apply(source, pose_time, stationary=True, update_mesh=not headless)
                if step_start - final_hold_start >= final_hold_duration:
                    break
            else:
                pose_time = start_time if replay.hold_source else start_time + trajectory_time
                if step_count == 0 or not (settling or replay.hold_source):
                    replay.apply(source, pose_time, stationary=settling, update_mesh=not headless)
            boundary_seconds += perf_counter() - started
            # The solver samples the maps at the updated pose and uses the
            # rigid body's point velocities. step() alone only exports frames.
            started = perf_counter()
            if retirement is not None or step_observer is not None:
                step_size = tm.getTimeStepSize()
            if not headless and retirement is None:
                if not simulator.timeStepNoGUI():
                    raise SphNumericalError("SPH stopped before the requested duration")
            else:
                solver.step()
            solver_seconds += perf_counter() - started
            current_time = tm.getTime()
            if not np.isfinite(current_time) or current_time <= step_start:
                raise SphNumericalError("SPH simulation time stopped advancing")
            step_count += 1
            # VTK has no timestamp. Record the step that produced each frame
            # and the vessel pose sampled by that step.
            last_dt = current_time - step_start
            minimum_dt = min(minimum_dt, last_dt)
            if trace is not None:
                started = perf_counter()
                trace.sample(simulation, pose_time, step_start, current_time, source, diagnostic_receiver)
                diagnostics_seconds += perf_counter() - started
            if step_observer is not None:
                step_observer(simulation, step_start, current_time, step_size, pose_time,
                              settling or replay.hold_source or final_hold_start is not None)
            if on_step is not None:
                on_step(simulation, step_start, current_time)
            if retirement is not None:
                started = perf_counter()
                retirement.advance(retirement_model)
                if retirement.count != retired_count:
                    # The solver computed its next step before compaction.
                    # Reapply the same policy with the original input h.
                    tm.setTimeStepSize(step_size)
                    simulation.updateTimeStepSize()
                    retired_count = retirement.count
                retirement_seconds += perf_counter() - started
                if not headless:
                    started = perf_counter()
                    boundary_simulator.timeStep()
                    simulator.step()
                    solver_seconds += perf_counter() - started
            if vtk_enabled:
                started = perf_counter()
                frame = len(fluid_frames) + 1
                vtk_path = vtk_output / f"ParticleData_Fluid_{frame}.vtk"
                if (vtk_path.is_file()
                        and vtk_path.stat().st_mtime_ns != previous_frames.get(vtk_path.name)):
                    fluid_frames.append((frame, current_time, pose_time,
                                         replay.input_time_origin_s + pose_time))
                frame_tracking_seconds += perf_counter() - started
            if sample_particles and current_time >= next_sample:
                peak_speed, peak_acceleration, peak_z = 0., 0., None
                active = 0
                for j in range(simulation.numberOfFluidModels()):
                    model = simulation.getFluidModel(j)
                    n = model.numActiveParticles()
                    if not n:
                        continue
                    active += n
                    v = np.asarray(model.getFieldBuffer("velocity"))[:n]
                    speeds = np.linalg.norm(v, axis=1)
                    index = int(np.argmax(speeds))
                    if peak_z is None or speeds[index] > peak_speed:
                        peak_speed = float(speeds[index])
                        peak_z = float(model.getPosition(index)[2])
                    acceleration = np.array([model.getAcceleration(i) for i in range(n)])
                    peak_acceleration = max(peak_acceleration, float(np.linalg.norm(acceleration, axis=1).max()))
                dt = current_time - step_start
                samples.append((current_time, replay.input_time_origin_s + pose_time, dt,
                                step_count, peak_speed, peak_acceleration, peak_z, active, retired_count))
                next_sample = current_time + .5
                print(f"t={current_time:.3f} s steps={step_count} dt={dt:.6g} s "
                      f"active={active} retired={retired_count} peak_active_speed={peak_speed:.3g} m/s "
                      f"z={peak_z}", flush=True)

        if fluid_frames:
            with (output / "fluid_frames.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("frame", "time_s", "source_pose_time_s", "drake_time_s"))
                writer.writerows(fluid_frames)

        print(f"Replay completed at t={tm.getTime():.3f} s after {step_count} steps. "
              f"Retired {retired_count} particles.")
        print(f"Output directory {output}")
        positions = np.array([
            model.getPosition(i)
            for model in (simulation.getFluidModel(j)
                          for j in range(simulation.numberOfFluidModels()))
            for i in range(model.numActiveParticles())
        ]).reshape(-1, 3)
        if sample_particles:
            with (output / "replay_samples.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("solver_time_s", "drake_time_s", "dt_s", "steps",
                                 "peak_particle_speed_m_s", "peak_nonpressure_acceleration_m_s2",
                                 "fastest_particle_z_m", "active_particles", "retired_particles"))
                writer.writerows(samples)
        simulated = tm.getTime() - initial_time
        wall_s = perf_counter() - clock_start
        metrics = {
            "wall_s": wall_s,
            "wall_s_per_simulated_s": wall_s / simulated,
            "initialized_particles": initial_count,
            "active_particles": len(positions),
            "retired_particles": retired_count,
            "retired_volume_ml": retirement.volume_m3 * 1e6 if retirement is not None else 0.,
            "retirement_s": retirement_seconds,
            "last_dt_s": last_dt,
            "sampled_peak_particle_speed_m_s": max((row[4] for row in samples), default=None),
            "sampled_peak_nonpressure_acceleration_m_s2": max((row[5] for row in samples), default=None),
            "initialization_s": init_seconds,
            "simulated_s": simulated,
            "steps": step_count,
            "average_dt_s": simulated / step_count,
            "minimum_dt_s": minimum_dt,
            "boundary_and_interpolation_s": boundary_seconds,
            "solver_and_native_export_s": solver_seconds,
            "frame_tracking_s": frame_tracking_seconds,
            "diagnostics_s": diagnostics_seconds,
            "vtk_frames": len(fluid_frames),
        }
        if len(positions) + retired_count != initial_count:
            raise RuntimeError(f"Particle accounting mismatch: initialized {initial_count}, "
                               f"active {len(positions)}, retired {retired_count}")
        if retirement is not None:
            accounted = retirement.active_volume(retirement_model) + retirement.volume_m3
            if not np.isclose(accounted, initial_volume, rtol=1e-10, atol=0.):
                raise RuntimeError(f"Native fluid volume changed from {initial_volume} to {accounted} m³")
        (output / "replay_timing.json").write_text(json.dumps(metrics, indent=2) + "\n")
        return tm.getTime(), pose_time, positions
    finally:
        simulator.cleanup()
        if trace is not None:
            trace.save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trajectory",
        default="drake_vessel_trajectory.csv",
    )
    parser.add_argument(
        "--scene",
        default="sph_pouring_trial/scene_static.json",
    )
    parser.add_argument(
        "--duration", type=float, default=3.0
    )
    parser.add_argument(
        "--output",
        default="sph_pouring_trial/animated_output",
    )
    parser.add_argument("--settle-duration", type=float, default=0.0, metavar="SECONDS")
    args = parser.parse_args()

    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive and finite")

    if not np.isfinite(args.settle_duration) or args.settle_duration < 0:
        parser.error("--settle-duration must be finite and nonnegative")

    scene_path = Path(args.scene).resolve()
    replay = DrakeReplay(args.trajectory)
    # Keep relative scene assets and the volume-map cache resolvable.
    with NamedTemporaryFile(
        dir=scene_path.parent, prefix="scene_animated_", suffix=".json"
    ) as animated_scene:
        prepare_animated_scene(scene_path, animated_scene.name)
        replay_scene(
            animated_scene.name, replay, args.duration, Path(args.output).resolve(),
            settle_duration=args.settle_duration,
        )


if __name__ == "__main__":
    main()
