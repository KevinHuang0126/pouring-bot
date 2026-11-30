"""Audit a completed single-fluid SPlisHSPlasH replay without changing its files."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from drake_trajectory_export import PoseInterpolation, load_trajectory
from prepare_sph_pouring import PouringConfig, cylindrical_profile


def read_particles(path):
    """Read persistent IDs and fields from binary legacy VTK, validating row counts."""
    with path.open("rb") as stream:
        header = [stream.readline().split() for _ in range(5)]
        if header[2] != [b"BINARY"] or header[4][0] != b"POINTS":
            raise ValueError(f"Unsupported VTK layout in {path}")
        count = int(header[4][1])

        def block(dtype, length):
            values = np.fromfile(stream, dtype=dtype, count=length)
            if values.size != length or stream.readline().strip():
                raise ValueError(f"Truncated or malformed VTK block in {path}")
            return values

        def expect(*tokens):
            if stream.readline().split() != list(tokens):
                raise ValueError(f"Unexpected VTK header in {path}: expected {tokens}")

        real_types = {b"float": ">f4", b"double": ">f8"}
        n = str(count).encode()
        positions = block(real_types[header[4][2]], 3 * count).reshape(-1, 3)
        expect(b"CELLS", n, str(2 * count).encode())
        cells = block(">u4", 2 * count).reshape(-1, 2)
        if not (np.all(cells[:, 0] == 1) and np.array_equal(cells[:, 1], np.arange(count))):
            raise ValueError(f"Invalid point connectivity in {path}")
        expect(b"CELL_TYPES", n)
        if np.any(block(">u4", count) != 1):
            raise ValueError(f"Expected vertex cells in {path}")
        expect(b"POINT_DATA", n)
        expect(b"SCALARS", b"id", b"unsigned_int", b"1")
        expect(b"LOOKUP_TABLE", b"id_table")
        ids = block(">u4", count)
        fields = stream.readline().split()
        if fields[:2] != [b"FIELD", b"FieldData"]:
            raise ValueError(f"Missing VTK particle attributes in {path}")
        data = {}
        for _ in range(int(fields[2])):
            name, components, rows, dtype = stream.readline().split()
            size = int(components)
            if rows != n:
                raise ValueError(f"Inconsistent VTK attribute count in {path}")
            data[name] = block(real_types[dtype], count * size).reshape(count, size)
    velocity, density = data[b"velocity"], data[b"density"].ravel()
    if (velocity.shape != positions.shape or len(density) != count
            or len(np.unique(ids)) != count or not all(np.isfinite(x).all() for x in (positions, velocity, density))):
        raise ValueError(f"Invalid particle state in {path}")
    return ids, positions, velocity, density


def rim_crossings(profile, before, after):
    """Return rows and bracket fractions for outward center crossings of the open rim."""
    height, radius = profile.inner[-1]
    rows = np.flatnonzero(profile.contains(before) & (after[:, 2] >= height))
    alpha = (height - before[rows, 2]) / (after[rows, 2] - before[rows, 2])
    xy = (before[rows] + alpha[:, None] * (after[rows] - before[rows]))[:, :2]
    half_segment = np.pi / profile.segments
    angle = np.arctan2(xy[:, 1], xy[:, 0]) % (2 * half_segment) - half_segment
    across = np.linalg.norm(xy, axis=1) * np.cos(angle) <= radius * np.cos(half_segment)
    return rows[across], alpha[across]


def shell_distance(profile, points):
    """Unsigned distance to the axisymmetric shell, including the rim and floor."""
    points = np.asarray(points)
    meridian = np.c_[points[:, 2], np.linalg.norm(points[:, :2], axis=1)]
    shell = np.asarray([(0, 0), *profile.outer, *reversed(profile.inner), (profile.inner[0][0], 0)])
    start, delta = shell[:-1], np.diff(shell, axis=0)
    offset = meridian[:, None, :] - start
    t = np.clip(np.sum(offset * delta, axis=-1) / np.sum(delta**2, axis=-1), 0, 1)
    return np.linalg.norm(offset - t[..., None] * delta, axis=-1).min(axis=1)


def write_csv(path, rows):
    if rows:
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, rows[0])
            writer.writeheader()
            writer.writerows(rows)


def vector_columns(prefix, vector):
    return {f"{prefix}_{axis}": float(value) for axis, value in zip("xyz", vector)}


def speed_stats(values):
    return (dict(count=len(values), median=float(np.median(values)),
                 p90=float(np.quantile(values, .9)), maximum=float(np.max(values))) if len(values)
            else dict(count=0, median=None, p90=None, maximum=None))


def audit(run, output, outlier_count):
    from visualize_pour import read_vtk_points

    fluid = run / "sph"
    report = json.loads((fluid / "spill_report.json").read_text())
    scene_dir = fluid / "scene"
    scene = json.loads((scene_dir / "scene_animated.json").read_text())
    config = PouringConfig(**json.loads((run / "drake/cups.json").read_text()))
    source = config.source_cavity()
    receiver = config.receiver_profile or cylindrical_profile(config.receiver_cup)
    receiver_rotation = config.receiver_rotation().as_matrix()
    trajectory = scene_dir / "source_trajectory.csv"
    if trajectory.read_bytes() != (run / "drake/source_trajectory.csv").read_bytes():
        raise ValueError("The SPH and Drake trajectory snapshots differ")
    times, poses = zip(*load_trajectory(trajectory)["source"])
    poses = np.asarray(poses)
    interpolation = PoseInterpolation(np.asarray(times) - times[0], poses[:, :3], poses[:, [4, 5, 6, 3]])
    with (fluid / "fluid_frames.csv").open() as stream:
        frames = [(int(r["frame"]), float(r["time_s"]), float(r["source_pose_time_s"]), float(r["drake_time_s"]))
                  for r in csv.DictReader(stream)]
    numbers, stamps, source_times, drake_times = np.asarray(frames).T
    actual_numbers = {int(path.stem.rsplit("_", 1)[1]) for path in (fluid / "vtk").glob("ParticleData_Fluid_*.vtk")}
    if (not np.array_equal(numbers, np.arange(1, len(frames) + 1))
            or actual_numbers != set(numbers) or np.any(np.diff(stamps) <= 0)
            or np.any(np.diff(source_times) < 0)
            or not np.allclose(source_times + times[0], drake_times, rtol=0, atol=1e-9)):
        raise ValueError("Invalid frame-to-pose mapping")
    origins, rotations = interpolation.pose(source_times)
    particle_ml = report["initial_fill"]["nominal_particle_volume_ml"]
    support = 4 * scene["Configuration"]["particleRadius"]
    retired_plane = report["escape_retirement"]["plane_z_m"]
    exits, rim_timeseries = [], []
    disappeared = []
    horizontal_peaks = {}
    position_coherence = []
    reordered_frames = 0
    prev = None
    max_viewer_error = 0.
    for index, (number, stamp, source_time, drake_time) in enumerate(frames):
        vtk = fluid / "vtk" / f"ParticleData_Fluid_{number}.vtk"
        ids, p, v, rho = read_particles(vtk)
        max_viewer_error = max(max_viewer_error, float(np.max(np.abs(read_vtk_points(vtk).T - p), initial=0)))
        origin, rotation = origins[index], rotations[index]
        local = (p - origin) @ rotation
        inside = source.contains(local)
        rim = np.linalg.norm(local - [0, 0, source.inner[-1][0]], axis=1) <= source.inner[-1][1] + support
        rim_timeseries.append(dict(solver_time_s=stamp, drake_time_s=drake_time,
                                   remaining_ml=float(inside.sum() * particle_ml),
                                   rim_max_m_s=float(np.max(np.linalg.norm(v[rim], axis=1), initial=0))))
        horizontal = np.linalg.norm(v[:, :2], axis=1)
        for name, mask in (
            ("all", np.ones(len(p), dtype=bool)),
            ("rim", rim),
            ("outside_source_near_receiver", ~inside & (np.linalg.norm(
                p[:, :2] - np.asarray(config.receiver_origin)[:2], axis=1) < .085)
             & (p[:, 2] < config.receiver_origin[2] + receiver.inner[-1][0] + .025)),
        ):
            if mask.any() and drake_time >= 36.5:
                k = np.flatnonzero(mask)[np.argmax(horizontal[mask])]
                event = dict(particle_id=int(ids[k]), frame=number, drake_time_s=drake_time,
                             horizontal_m_s=float(horizontal[k]), speed_m_s=float(np.linalg.norm(v[k])),
                             density_kg_m3=float(rho[k]), inside_source=bool(inside[k]),
                             **vector_columns("world_position_m", p[k]),
                             **vector_columns("world_velocity_m_s", v[k]))
                if name not in horizontal_peaks or event["horizontal_m_s"] > horizontal_peaks[name]["horizontal_m_s"]:
                    horizontal_peaks[name] = event
        if prev is not None:
            prev_ids, prev_p, prev_v, prev_rho, prev_local, previous_inside = prev
            _, previous_index, current_index = np.intersect1d(prev_ids, ids, assume_unique=True, return_indices=True)
            if len(current_index) != len(ids):
                raise ValueError("A new or previously retired particle ID appeared")
            dt = stamp - frames[index - 1][1]
            integrated = (.5 * dt) * (v[current_index] + prev_v[previous_index])
            displacement = p[current_index] - prev_p[previous_index]
            position_coherence.append(float(np.median(np.linalg.norm(displacement - integrated, axis=1))))
            if len(prev_ids) != len(ids):
                disappeared.extend(prev_p[~np.isin(prev_ids, ids), 2].tolist())
            reordered_frames += int(np.any(np.diff(current_index[np.argsort(previous_index)]) < 0))
            rows, fractions = rim_crossings(source, prev_local[previous_index], local[current_index])
            if len(rows):
                left, right = previous_index[rows], current_index[rows]
                t_exit = frames[index - 1][2] + fractions * (source_time - frames[index - 1][2])
                x_exit, r_exit = interpolation.pose(t_exit)
                a = fractions[:, None]
                crossing_local = (1 - a) * prev_local[left] + a * local[right]
                world = np.einsum("nij,nj->ni", r_exit, crossing_local) + x_exit
                velocity = (1 - a) * prev_v[left] + a * v[right]
                receiver_local = (world - config.receiver_origin) @ receiver_rotation
                distances = np.minimum(shell_distance(source, crossing_local), shell_distance(receiver, receiver_local))
                neighbors = cKDTree(p).query_ball_point(p[right], support, return_length=True) - 1
                for j, (i, k, frac, t) in enumerate(zip(left, right, fractions, t_exit)):
                    linear, angular = interpolation.velocity(t) if source_time != frames[index - 1][2] else (np.zeros(3), np.zeros(3))
                    rel = velocity[j] - linear - np.cross(angular, world[j] - x_exit[j])
                    exits.append(dict(
                        particle_id=int(ids[k]), frame=number, drake_time_s=float(t + times[0]),
                        solver_time_s=float(stamps[index - 1] + frac * (stamp - stamps[index - 1])),
                        bracket_s=float(stamp - stamps[index - 1]),
                        remaining_ml=float(((1 - frac) * previous_inside + frac * inside.sum()) * particle_ml),
                        world_speed_m_s=float(np.linalg.norm(velocity[j])),
                        relative_speed_m_s=float(np.linalg.norm(rel)),
                        horizontal_m_s=float(np.linalg.norm(velocity[j, :2])), vertical_m_s=float(velocity[j, 2]),
                        relative_horizontal_m_s=float(np.linalg.norm(rel[:2])), relative_vertical_m_s=float(rel[2]),
                        density_kg_m3=float((1 - frac) * prev_rho[i] + frac * rho[k]),
                        neighbors_next_frame=int(neighbors[j]), shell_distance_approx_m=float(distances[j]),
                        penetration_correction_recent="unobserved",
                        **vector_columns("world_position_m", world[j]),
                        **vector_columns("world_velocity_m_s", velocity[j]),
                        **vector_columns("relative_velocity_m_s", rel),
                        **vector_columns("vessel_velocity_m_s", linear),
                        **vector_columns("vessel_angular_rad_s", angular),
                    ))
        elif len(ids) != report["total_particles"]:
            raise ValueError("The first VTK frame is missing initialized particles")
        prev = ids, p, v, rho, local, inside.sum()

    fastest = sorted(exits, key=lambda row: -row["relative_speed_m_s"])[:outlier_count]
    wanted = {row["particle_id"] for row in [*fastest, *horizontal_peaks.values()]}
    tracked = []
    previous_by_id = {}
    for index, (number, stamp, _, drake_time) in enumerate(frames):
        ids, p, v, rho = read_particles(fluid / "vtk" / f"ParticleData_Fluid_{number}.vtk")
        selected = np.flatnonzero(np.isin(ids, list(wanted)))
        if not len(selected):
            continue
        local = (p[selected] - origins[index]) @ rotations[index]
        neighbors = cKDTree(p).query_ball_point(p[selected], support, return_length=True) - 1
        distances = shell_distance(source, local)
        receiver_local = (p[selected] - config.receiver_origin) @ receiver_rotation
        receiver_distances = shell_distance(receiver, receiver_local)
        for j, k in enumerate(selected):
            pid = int(ids[k])
            prev_t, prev_v = previous_by_id.get(pid, (stamp, v[k]))
            nongravity = v[k] - prev_v - np.array([0, 0, -9.81]) * (stamp - prev_t)
            tracked.append(dict(particle_id=pid, frame=number, solver_time_s=stamp, drake_time_s=drake_time,
                                local_z_m=float(local[j, 2]), source_shell_distance_approx_m=float(distances[j]),
                                receiver_shell_distance_approx_m=float(receiver_distances[j]),
                                neighbors=int(neighbors[j]), density_kg_m3=float(rho[k]),
                                speed_m_s=float(np.linalg.norm(v[k])),
                                nongravity_delta_v_m_s=float(np.linalg.norm(nongravity)),
                                **vector_columns("world_velocity_m_s", v[k]),
                                **vector_columns("world_position_m", p[k])))
            previous_by_id[pid] = stamp, v[k]

    peak_ballistic = None
    if event := horizontal_peaks.get("all"):
        pid, number = event["particle_id"], event["frame"]
        history = {row["frame"]: row for row in tracked if row["particle_id"] == pid}
        if number - 1 in history:
            a, b = history[number - 1], history[number]

            def coordinates(row, prefix):
                return np.array([row[f"{prefix}_{axis}"] for axis in "xyz"])

            gravity = np.asarray(scene["Configuration"]["gravitation"])
            dt = b["solver_time_s"] - a["solver_time_s"]
            t = np.linspace(0, dt, 301)[:, None]
            ballistic = coordinates(a, "world_position_m") + t * coordinates(a, "world_velocity_m_s") + .5 * t**2 * gravity
            receiver_local = (ballistic - config.receiver_origin) @ receiver_rotation
            source_local = (ballistic - origins[number - 2]) @ rotations[number - 2]
            peak_ballistic = dict(
                particle_id=pid, source_minimum_distance_m=float(shell_distance(source, source_local).min()),
                receiver_minimum_distance_m=float(shell_distance(receiver, receiver_local).min()),
                nongravity_delta_v_m_s=b["nongravity_delta_v_m_s"],
                bracket_s=dt, previous_frame=a, peak_frame=b,
            )
    summary = dict(frames=len(frames), reordered_frames=reordered_frames,
                   max_viewer_position_error_m=max_viewer_error,
                   final_frame_active=len(prev[0]), retired_between_frames=len(disappeared),
                   report_retired=report["retired_particles"], report_active=report["active_particles"],
                   retirement_plane_z_m=retired_plane,
                   last_seen_z_before_retirement_m=speed_stats(np.asarray(disappeared)),
                   consecutive_frame_dt_s=speed_stats(np.diff(stamps)),
                   world_exit_speed_m_s=speed_stats([e["world_speed_m_s"] for e in exits]),
                   relative_exit_speed_m_s=speed_stats([e["relative_speed_m_s"] for e in exits]),
                   late_relative_exit_speed_m_s=speed_stats([e["relative_speed_m_s"] for e in exits if e["remaining_ml"] <= 25]),
                   median_frame_position_integration_residual_m=float(np.median(position_coherence)),
                   late_horizontal_peaks=horizontal_peaks,
                   peak_horizontal_ballistic_bracket=peak_ballistic,
                   maximum_near_rim=max(rim_timeseries, key=lambda row: row["rim_max_m_s"]),
                   outliers=fastest)
    write_csv(output / "exits.csv", exits)
    write_csv(output / "outlier_tracks.csv", tracked)
    write_csv(output / "rim_timeseries.csv", rim_timeseries)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if exits:
        plot(output, exits, tracked, fastest, horizontal_peaks.get("all"))
    return summary


def plot(output, exits, tracked, fastest, horizontal_peak):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, key, xlabel in zip(axes, ("drake_time_s", "remaining_ml"), ("Drake time (s)", "Fluid remaining (mL)")):
        ax.scatter([e[key] for e in exits], [e["relative_speed_m_s"] for e in exits], s=7, alpha=.35)
        ax.scatter([e[key] for e in fastest], [e["relative_speed_m_s"] for e in fastest], s=12, color="tab:red")
        ax.set(xlabel=xlabel, ylabel="Vessel-relative exit speed (m/s)")
    fig.savefig(output / "exit_velocities.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    for event in fastest[:5]:
        pid = event["particle_id"]
        rows = [row for row in tracked if row["particle_id"] == pid
                and -1.5 <= row["drake_time_s"] - event["drake_time_s"] <= .5]
        ax.plot([row["drake_time_s"] - event["drake_time_s"] for row in rows],
                [row["speed_m_s"] for row in rows], marker=".", label=str(pid))
    ax.axvline(0, color="black", linestyle="--")
    ax.set(xlabel="Time relative to estimated rim crossing (s)", ylabel="World speed (m/s)")
    ax.legend(title="Particle ID")
    fig.savefig(output / "outlier_tracks.png", dpi=160)
    plt.close(fig)
    if horizontal_peak is not None:
        pid, event_time = horizontal_peak["particle_id"], horizontal_peak["drake_time_s"]
        rows = [row for row in tracked if row["particle_id"] == pid and abs(row["drake_time_s"] - event_time) < .35]
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
        times = [row["drake_time_s"] for row in rows]
        axes[0].plot(times, [np.hypot(row["world_velocity_m_s_x"], row["world_velocity_m_s_y"])
                             for row in rows], ".-", label="Horizontal speed")
        axes[0].plot(times, [row["nongravity_delta_v_m_s"] for row in rows], ".-",
                     label="Frame velocity change after subtracting gravity")
        axes[0].set(ylabel="Speed or velocity change (m/s)", title=f"Particle {pid}")
        axes[0].legend()
        for vessel in ("source", "receiver"):
            axes[1].plot(times, [1e3 * row[f"{vessel}_shell_distance_approx_m"] for row in rows],
                         ".-", label=vessel.capitalize())
        axes[1].set(ylabel="Distance to shell (mm)", xlabel="Drake time (s)")
        axes[1].legend()
        for ax in axes:
            ax.axvline(event_time, color="black", linestyle="--")
        fig.savefig(output / "peak_horizontal_track.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outliers", type=int, default=10)
    args = parser.parse_args()
    if args.outliers < 1:
        parser.error("--outliers must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    audit(args.run, args.output, args.outliers)


if __name__ == "__main__":
    main()
