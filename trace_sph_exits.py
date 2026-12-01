"""Replay a recorded SPH scene in isolation and trace rim exits by persistent ID."""

import argparse
from contextlib import ExitStack
import csv
from dataclasses import replace
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import pysplishsplash as sph

from diagnose_sph_exits import rim_crossings, shell_distance, speed_stats, vector_columns, write_csv
from evaluate_sph_spill import classify
from prepare_sph_pouring import PouringConfig, cylindrical_profile, initial_profile_fill, write_particle_samples
from sph_drake_replay import DrakeReplay, EscapeRetirement, replay_scene


def viscosity_parameters(viscosity):
    names = ("viscoResidualRms", "viscoResidualPeak", "viscoResidualRatio",
             "viscoUnconvergedComponents")
    parameters = {viscosity.getName(i): i for i in range(viscosity.numParameters())}
    try:
        return [parameters[name] for name in names]
    except KeyError as exc:
        raise RuntimeError("Native binding lacks component viscosity diagnostics") from exc


class SolverAudit:
    def __init__(self, steps, densities, capture):
        self.steps = csv.writer(steps)
        self.densities = csv.writer(densities)
        self.capture = capture
        self.parameters = None
        self.next_sample = 0.
        self.steps.writerow(("start_s", "end_s", "h_s", "next_h_before_retirement_s",
                             "active_particles", "density_iterations", "viscosity_iterations",
                             "viscosity_rms_m_s", "viscosity_peak_m_s", "viscosity_target_ratio",
                             "unconverged_components"))
        self.densities.writerow(("solver_s", "drake_s", "region", "particle_count",
                                 "median_signed_error", "p95_compression", "max_compression"))

    def __call__(self, simulation, start, end, h, source_time, stationary):
        model = simulation.getFluidModel(0)
        viscosity = model.getViscosityBase()
        if self.parameters is None:
            self.parameters = viscosity_parameters(viscosity)
        rms, peak, ratio, failed = self.parameters
        count = model.numActiveParticles()
        self.steps.writerow((start, end, h, sph.TimeManager.getCurrent().getTimeStepSize(),
                             count, simulation.getTimeStep().getNumIterations(),
                             viscosity.getValueUInt(viscosity.ITERATIONS),
                             viscosity.getValueFloat(rms), viscosity.getValueFloat(peak),
                             viscosity.getValueFloat(ratio), viscosity.getValueUInt(failed)))
        if start >= self.next_sample and count:
            self.next_sample = start + .1
            position = np.asarray(model.getFieldBuffer("position"))[:count]
            density = np.asarray(model.getFieldBuffer("density"))[:count]
            error = density / model.getDensity0() - 1
            above = position[:, 2] >= 0
            neighbors = np.fromiter((simulation.numberOfNeighbors(0, 0, i) for i in range(count)),
                                    dtype=int, count=count)
            for name, mask in (("above_dense_support", above & (neighbors >= 20)),
                               ("above_sparse_support", above & (neighbors < 20)),
                               ("below_zero", ~above)):
                values = error[mask]
                if values.size:
                    self.densities.writerow((end, source_time + self.capture.replay.input_time_origin_s,
                                             name, len(values), np.median(values),
                                             max(0., np.quantile(values, .95)), max(0., values.max())))
        self.capture(simulation, start, end, h, source_time, stationary)


class ExitTrace:
    def __init__(self, replay, config, gravity, window, watched):
        self.replay = replay
        self.profile = config.source_cavity()
        self.receiver = config.receiver_profile or cylindrical_profile(config.receiver_cup)
        self.receiver_origin = config.receiver_origin
        self.receiver_rotation = config.receiver_rotation().as_matrix()
        self.particle_ml = (2 * config.particle_radius) ** 3 * 1e6
        self.gravity = np.asarray(gravity)
        self.window = window
        self.watched = np.asarray(watched, dtype=np.uint32)
        self.rows = []
        self.exits = []
        self.previous = None
        self.last_projection = {}

    def __call__(self, simulation, start, end, h, source_time, stationary):
        if not self.window[0] - .001 <= source_time <= self.window[1]:
            return
        model = simulation.getFluidModel(0)
        count = model.numActiveParticles()

        def field(name):
            return np.asarray(model.getFieldBuffer(name))[:count]

        if not count:
            self.previous = None
            return
        ids, p, v = field("id"), field("position"), field("velocity")
        origin, rotation = self.replay.pose(source_time)
        local = (p - origin) @ rotation
        if self.previous is not None:
            previous_time, old_ids, old_p, old_v, old_local = self.previous
            _, left, right = np.intersect1d(old_ids, ids, assume_unique=True, return_indices=True)
            cross_rows, fractions = rim_crossings(self.profile, old_local[left], local[right])
            crossed = {int(right[row]): (int(left[row]), float(frac)) for row, frac in zip(cross_rows, fractions)}
            # Drift over a native substep exposes the position projection applied
            # before the solvers. Double precision here avoids extra subtraction noise.
            integrate_from = p[right].astype(float) - h * v[right].astype(float)
            projection = integrate_from - old_p[left]
            projected = np.linalg.norm(projection, axis=1) > 2e-6
            self.last_projection.update({int(ids[i]): end for i in right[projected]})
            near_rim = np.linalg.norm(local[right] - [0, 0, self.profile.inner[-1][0]], axis=1) <= (
                self.profile.outer[-1][1] + simulation.getSupportRadius())
            selected = np.isin(ids[right], self.watched) | np.isin(right, list(crossed))
            receiver_local = (p[right] - self.receiver_origin) @ self.receiver_rotation
            near_receiver = ((np.linalg.norm(receiver_local[:, :2], axis=1)
                              <= self.receiver.outer[-1][1] + 3 * simulation.getSupportRadius())
                             & (np.abs(receiver_local[:, 2] - self.receiver.inner[-1][0])
                                <= 3 * simulation.getSupportRadius()))
            receiver_rows = np.flatnonzero(near_receiver)
            if len(receiver_rows):
                horizontal = np.linalg.norm(v[right[receiver_rows], :2], axis=1)
                selected[receiver_rows[horizontal.argmax()]] = True
            rim_rows = np.flatnonzero(near_rim)
            if len(rim_rows):
                speed = np.linalg.norm(v[right[rim_rows]], axis=1)
                selected[rim_rows[speed.argmax()]] = True
            viscosity = field("velocity difference")
            pressure = field("pressure acceleration")
            rho = field("density")
            pressure_warm = field("p / rho^2")
            divergence_warm = field("p_v / rho^2")
            boundaries = []
            for index in range(simulation.numberOfBoundaryModels()):
                boundary = simulation.getBoundaryModel(index)
                is_source = boundary.getRigidBodyObject().isAnimated()
                boundaries.append(("source" if is_source else "receiver", boundary,
                                   origin if is_source else self.receiver_origin,
                                   rotation if is_source else self.receiver_rotation))
            for j in np.flatnonzero(selected):
                i, k = int(right[j]), int(left[j])
                pid = int(ids[i])
                correction = -old_v[k] if projected[j] else np.zeros(3)
                pressure_dv = h * pressure[i]
                nonpressure_dv = h * model.getAcceleration(i)
                other_nonpressure = nonpressure_dv - h * self.gravity - viscosity[i]
                divergence_residual = v[i] - old_v[k] - correction - nonpressure_dv - pressure_dv
                boundary_pressure, boundary_divergence = np.zeros(3), np.zeros(3)
                wall_metrics = {}
                for name, boundary, body_origin, body_rotation in boundaries:
                    local_before = (old_p[k] - body_origin) @ body_rotation
                    distance = float(sph.Utilities.SDFFunctions.distance(boundary.getMap(), local_before, 0.))
                    wall_metrics[f"{name}_map_sdf_before_m"] = (
                        distance if abs(distance) < float(np.finfo(np.float32).max) else None
                    )
                    wall_metrics[f"{name}_kernel_gradient_weighted_m_inv"] = 0.
                    volume = boundary.getBoundaryVolume(0, i)
                    if volume:
                        point = boundary.getBoundaryXj(0, i)
                        gradient = -volume * simulation.gradW(integrate_from[j] - point)
                        wall_metrics[f"{name}_kernel_gradient_weighted_m_inv"] = float(np.linalg.norm(gradient))
                        boundary_pressure += pressure_warm[i] / h * gradient
                        boundary_divergence += divergence_warm[i] * gradient
                row = dict(
                    particle_id=pid, solver_time_s=end, drake_time_s=source_time + self.replay.input_time_origin_s,
                    dt_s=h, local_z_m=float(local[i, 2]), speed_m_s=float(np.linalg.norm(v[i])),
                    near_source_rim=bool(near_rim[j]), near_receiver_rim=bool(near_receiver[j]),
                    horizontal_m_s=float(np.linalg.norm(v[i, :2])),
                    neighbor_count=simulation.numberOfNeighbors(0, 0, i), density_kg_m3=float(rho[i]),
                    penetration_projection_inferred=bool(projected[j]),
                    recent_penetration_inferred=end - self.last_projection.get(pid, -np.inf) <= .01,
                    **wall_metrics,
                    **vector_columns("position_m", p[i]), **vector_columns("velocity_m_s", v[i]),
                    **vector_columns("gravity_dv_m_s", h * self.gravity),
                    **vector_columns("pressure_dv_m_s", pressure_dv),
                    **vector_columns("viscosity_dv_m_s", viscosity[i]),
                    **vector_columns("other_nonpressure_dv_m_s", other_nonpressure),
                    **vector_columns("divergence_plus_residual_dv_m_s", divergence_residual),
                    **vector_columns("estimated_boundary_pressure_dv_m_s", boundary_pressure),
                    **vector_columns("estimated_boundary_divergence_dv_m_s", boundary_divergence),
                    **vector_columns("estimated_penetration_dv_m_s", correction),
                    **vector_columns("position_projection_m", projection[j]),
                )
                self.rows.append(row)
                if i in crossed:
                    k, frac = crossed[i]
                    pose_time = previous_time + frac * (source_time - previous_time)
                    x, rot = self.replay.pose(pose_time)
                    local_exit = old_local[k] + frac * (local[i] - old_local[k])
                    world = x + rot @ local_exit
                    vel = old_v[k] + frac * (v[i] - old_v[k])
                    linear, angular = self.replay.velocity(pose_time) if not stationary else (np.zeros(3), np.zeros(3))
                    relative = vel - linear - np.cross(angular, world - x)
                    receiver_local = ((world - self.receiver_origin) @ self.receiver_rotation)[None, :]
                    shell = min(shell_distance(self.profile, local_exit[None, :])[0],
                                shell_distance(self.receiver, receiver_local)[0])
                    self.exits.append(dict(
                        **row, exit_solver_time_s=start + frac * (end - start),
                        exit_drake_time_s=pose_time + self.replay.input_time_origin_s,
                        remaining_ml=int(self.profile.contains(local).sum()) * self.particle_ml,
                        shell_distance_approx_m=float(shell),
                        exit_world_speed_m_s=float(np.linalg.norm(vel)),
                        exit_relative_speed_m_s=float(np.linalg.norm(relative)),
                        exit_horizontal_m_s=float(np.linalg.norm(vel[:2])), exit_vertical_m_s=float(vel[2]),
                        exit_relative_horizontal_m_s=float(np.linalg.norm(relative[:2])),
                        exit_relative_vertical_m_s=float(relative[2]),
                        **vector_columns("exit_position_m", world), **vector_columns("exit_velocity_m_s", vel),
                        **vector_columns("exit_relative_velocity_m_s", relative),
                        **vector_columns("vessel_velocity_m_s", linear),
                        **vector_columns("vessel_angular_rad_s", angular),
                    ))
        self.previous = source_time, ids.copy(), p.copy(), v.copy(), local


def run(args):
    original = args.run / "sph"
    source_scene = original / "scene"
    report = json.loads((original / "spill_report.json").read_text())
    scene = json.loads((source_scene / "scene_animated.json").read_text())
    config = PouringConfig(**json.loads((args.run / "drake/cups.json").read_text()))
    args.output.mkdir(parents=True, exist_ok=False)
    scene_dir = args.output / "scene"
    scene_dir.mkdir()
    for body in scene["RigidBodies"]:
        mesh = Path(body["geometryFile"])
        if not mesh.is_file():
            mesh = source_scene / mesh.name
        copy = scene_dir / mesh.name
        shutil.copyfile(mesh, copy)
        body["geometryFile"] = str(copy.resolve())
        if args.map_resolution is not None:
            body["mapResolution"] = [args.map_resolution] * 3
    original_cache = source_scene / "Cache"
    if original_cache.is_dir() and args.map_resolution is None and args.spacing is None:
        shutil.copytree(original_cache, scene_dir / "Cache")
    trajectory = scene_dir / "source_trajectory.csv"
    shutil.copyfile(source_scene / trajectory.name, trajectory)
    particle_file = scene["FluidModels"][0]["particleFile"]
    if args.spacing is None:
        shutil.copyfile(source_scene / particle_file, scene_dir / particle_file)
    else:
        config = replace(config, particle_radius=args.spacing / 2)
        points, metrics = initial_profile_fill(config.source_cavity(), config.fill_fraction, config.particle_radius)
        write_particle_samples(scene_dir / particle_file, points)
        density = next(material["density0"] for material in scene["Materials"] if material["id"] == "Fluid")
        metrics.update(particle_spacing_m=args.spacing, rest_density_kg_m3=density,
                       nominal_particle_mass_kg=args.spacing**3 * density,
                       target_fluid_mass_kg=metrics["target_volume_ml"] * density * 1e-6,
                       estimated_initialized_mass_kg=metrics["estimated_initialized_volume_ml"] * density * 1e-6)
        scene["initialFill"] = metrics
        scene["Configuration"]["particleRadius"] = config.particle_radius
    if args.max_dt is not None:
        scene["Configuration"].update(timeStepSize=args.max_dt, cflMaxTimeStepSize=args.max_dt)
    if not args.vtk:
        scene["Configuration"]["enableVTKExport"] = False
    path = scene_dir / "scene_animated.json"
    path.write_text(json.dumps(scene, indent=2))
    replay = DrakeReplay(trajectory)
    start = report["sph_start"]["selected_elapsed_s"]
    duration = report["requested_duration_s"]
    if args.end_drake_time is not None:
        duration = args.end_drake_time - replay.input_time_origin_s - start
        if not 0 < duration <= report["requested_duration_s"]:
            raise ValueError("Requested end lies outside the original replay interval")
    window = np.array(args.window) - replay.input_time_origin_s
    trace = ExitTrace(replay, config, scene["Configuration"]["gravitation"], window, args.particle_ids)
    retire = report["escape_retirement"]["enabled"] if args.retire_escaped is None else args.retire_escaped
    retirement = EscapeRetirement(requested_plane_z=report["escape_retirement"]["requested_plane_z_m"]) if retire else None
    started = perf_counter()
    try:
        with ExitStack() as audit_files:
            observer = trace
            if args.solver_audit:
                steps = audit_files.enter_context((args.output / "solver_audit.csv").open("x", newline=""))
                densities = audit_files.enter_context((args.output / "density_audit.csv").open("x", newline=""))
                observer = SolverAudit(steps, densities, trace)
            time, pose, positions = replay_scene(
                path, replay, duration, args.output, start_time=start,
                settle_duration=report["requested_settle_duration_s"],
                final_hold_duration=report["requested_final_hold_duration_s"] if args.end_drake_time is None else 0.,
                headless=not args.vtk, retirement=retirement, step_observer=observer,
            )
    finally:
        write_csv(args.output / "step_exit_trace.csv", trace.exits)
        write_csv(args.output / "step_particle_trace.csv", trace.rows)
    origin, rotation = replay.pose(pose)
    counts = classify(positions, origin, rotation, config=config, retired_particles=retirement.count if retirement else 0,
                      retired_below_zero=retirement.below_zero if retirement else 0)
    if counts["total_particles"] != scene["initialFill"]["initialized_particle_count"]:
        raise RuntimeError("Replay particle count differs from the initialized denominator")
    result = dict(**counts, wall_s=perf_counter() - started, solver_time_s=time,
                  applied_drake_time_s=pose + replay.input_time_origin_s,
                  particle_spacing_m=config.particle_radius * 2, retire_escaped=retire,
                  initial_fill=scene["initialFill"], source_run=str(args.run.resolve()),
                  sph_start=report["sph_start"], source_held_fixed=False,
                  escape_retirement={"plane_z_m": retirement.plane_z if retirement else None},
                  rim_max_m_s=max((row["speed_m_s"] for row in trace.rows if row["near_source_rim"]), default=None),
                  receiver_rim_max_horizontal_m_s=max(
                      (row["horizontal_m_s"] for row in trace.rows if row["near_receiver_rim"]), default=None),
                  late_exit_speed_m_s=speed_stats([row["exit_relative_speed_m_s"] for row in trace.exits
                                                  if row["remaining_ml"] <= 25.]))
    (args.output / "spill_report.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=float, nargs=2, metavar=("START", "END"), required=True,
                        help="Instrument this interval on the original Drake clock")
    parser.add_argument("--end-drake-time", type=float)
    parser.add_argument("--particle-ids", type=int, nargs="*", default=[])
    parser.add_argument("--spacing", type=float)
    parser.add_argument("--max-dt", type=float)
    parser.add_argument("--map-resolution", type=int)
    parser.add_argument("--retire-escaped", action=argparse.BooleanOptionalAction)
    parser.add_argument("--vtk", action="store_true")
    parser.add_argument("--solver-audit", action="store_true", help="Record native component viscosity and density metrics.")
    args = parser.parse_args()
    if not args.window[0] < args.window[1]:
        parser.error("The trace window must have increasing endpoints")
    if any(value is not None and (not np.isfinite(value) or value <= 0)
           for value in (args.spacing, args.max_dt)):
        parser.error("Spacing and maximum timestep must be positive")
    if args.map_resolution is not None and args.map_resolution < 2:
        parser.error("Map resolution must be at least 2")
    run(args)


if __name__ == "__main__":
    main()
