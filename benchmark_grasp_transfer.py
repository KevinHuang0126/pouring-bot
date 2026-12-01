"""Compare ML and fixed-height grasps on paired, reproducible Drake/SPH runs."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import io
import json
from math import comb, isfinite
from pathlib import Path
import random
import statistics
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp

import numpy as np
from scipy.spatial.transform import Rotation

from drake_trajectory_export import load_trajectory
from run_ml_sph_pour import (
    SHASHA_COMMIT, MODEL_SEED, TRAINING_DIR,
    fit_grasp_model, select_grasp, upstream_file,
    hollow_profile,
    load_shape_modules,
    select_particle_spacing,
)

ROOT = Path(__file__).resolve().parent
METHODS = ("ml", "manual")
SOURCE_POSITIONS = ((.508, -.047), (.498, -.057))
NOVEL_DEVELOPMENT_RUNS = ("novel_n1_20261122_100949_seed93717", "novel_n5_20261122_101555_seed93717")
FINAL_HOLD_S = 1.
COUNTS = ("total_particles", "in_receiver", "in_source", "outside_both", "below_world_z_zero")
RETIREMENT_OPTIONS = ("retire_escaped", "escape_plane_z")
RETIREMENT_FIELDS = ("active_particles", "retired_particles", "retired_volume_ml", "active_outside_both")
FAST_SPACING_M = (.006, .005, .004, .0035)
FAST_TIMEOUT_S = 295
FINE_TIMEOUT_S = 1200
CALIBRATION_TRIALS = (2, 19, 30)
FAST_PROTOCOL = "height-retirement-6mm-v1"
VOLUME_FIELDS = ("initial_volume_ml", "source_volume_ml", "received_volume_ml", "spilled_volume_ml",
                 "unresolved_airborne_volume_ml", "dispensed_volume_ml", "pouring_efficiency_percent",
                 "spill_percent_of_dispensed", "transfer_percent_of_initial",
                 "efficiency_lower_percent", "efficiency_upper_percent")
SCORING = (
    "Primary score is pouring efficiency, received / (received + confirmed spill). "
    "Physical Drake failures score zero overall and skip SPH. Unresolved particles are reported separately. "
    "Undefined efficiency and software or numerical failures have missing scores."
)
SCHEMA_VERSION = 3
DRAKE_STAGES = ("feasible_grasp", "initial_grasp", "pickup", "transport", "pour_pose", "active_pour")
SAMPLE_FIELDS = ("family", "height_m", "mass_kg", "radius_scale", "source_x_m", "source_y_m",
                 "wall_m", "floor_m", "fill_fraction", "particle_spacing_m",
                 "normalized_height_radius_m")


class SphNumericalFailure(RuntimeError):
    pass


class SphTimeout(RuntimeError):
    pass


class DrakeFailure(ValueError):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


@dataclass(frozen=True)
class Settings:
    trials: int = 10
    seed: int = 84211
    fixed_grasp_height: float = .09
    particle_spacing: float = .0035
    fill_fraction_min: float = .25
    fill_fraction_max: float = .65
    retire_escaped: bool = True
    escape_plane_z: float | None = None
    sph_start_time: str = "auto"
    geometry_set: str = "mixed"
    balanced_families: bool = False
    early_aim_offset_mm: float = 20.
    aim_taper_start_s: float = 10.

    def __post_init__(self):
        if self.geometry_set not in ("mixed", "familiar", "held-out"):
            raise ValueError("Unknown geometry set")
        if self.sph_start_time not in ("auto", "0"):
            raise ValueError("SPH start time must be auto or 0")
        if self.trials < 1 or self.seed < 0:
            raise ValueError("Trials must be positive and the seed must be nonnegative")
        if not 0 < self.fixed_grasp_height < .16:
            raise ValueError("Fixed grasp height must be positive and below 0.16 m")
        if self.aim_taper_start_s not in (9., 9.5, 10.):
            raise ValueError("Unsupported taper start")
        if not isfinite(self.early_aim_offset_mm) or self.early_aim_offset_mm < 0:
            raise ValueError("Early aim offset must be finite and nonnegative")
        if not isfinite(self.particle_spacing) or self.particle_spacing <= 0:
            raise ValueError("Particle spacing must be finite and positive")
        if not 0 < self.fill_fraction_min <= self.fill_fraction_max <= 1:
            raise ValueError("Fill bounds must satisfy 0 < min <= max <= 1")
        if self.escape_plane_z is not None and (not self.retire_escaped or not isfinite(self.escape_plane_z)):
            raise ValueError("A finite escape plane requires escaped-particle retirement")


def training_profiles():
    return json.loads(upstream_file(f"{TRAINING_DIR}/settings.json"))


def profile_hash(profile):
    return sha256(json.dumps(profile, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_profiles():
    with TemporaryDirectory(prefix="grasp-benchmark-profiles-") as snapshot:
        _, _, _, transfer, diverse = load_shape_modules(Path(snapshot))
        training = training_profiles()
        if set(training["profiles"]) & set(transfer.NOVEL_PROFILES):
            raise ValueError("Held-out family appears in training")
        development_hashes = set()
        for run in NOVEL_DEVELOPMENT_RUNS:
            settings = json.loads(upstream_file(f"grasp_dataset/novel_shape_tests/{run}/settings.json"))
            development_hashes.update(profile_hash(profile) for profile in settings["geometry_profiles"].values())
        return (
            {"familiar": training["profiles"], "held-out": transfer.NOVEL_PROFILES},
            {"familiar": (diverse.varied_profile, training["severity"]),
             "held-out": (transfer.varying_profile, .045)},
            {profile_hash(profile) for profile in training["geometry_profiles"].values()},
            development_hashes,
        )


class ProfileRandom(random.Random):
    def uniform(self, low, high):
        value = super().uniform(low, high)
        if (low, high) == (.96, 1.04):
            self.radius_scale = value
        return value


def sample_trials(settings, inputs):
    profiles, variations, training_hashes, development_hashes = inputs
    wall, floor = .003, .004
    splits = (["familiar"] * ((settings.trials + 1) // 2)
              + ["held-out"] * (settings.trials // 2)) if settings.geometry_set == "mixed" else [
                  settings.geometry_set] * settings.trials
    schedule_rng = random.Random(settings.seed)
    schedule = []
    for split in dict.fromkeys(splits):
        families = sorted(profiles[split])
        schedule_rng.shuffle(families)
        for index in range(splits.count(split)):
            family = families[index % len(families)] if settings.balanced_families else schedule_rng.choice(families)
            schedule.append((split, family))
    schedule_rng.shuffle(schedule)
    children = np.random.SeedSequence(settings.seed).spawn(settings.trials)
    seen = training_hashes | development_hashes
    for number, ((split, family), child) in enumerate(zip(schedule, children), 1):
        seed = int(child.generate_state(1, dtype=np.uint64)[0])
        rng = ProfileRandom(seed)
        vary, severity = variations[split]
        for _ in range(200):
            profile = vary(profiles[split][family], rng, severity)
            normalized_hash = profile_hash(profile)
            if normalized_hash in seen:
                continue
            height = rng.uniform(.14, .16)
            mass = rng.uniform(.050, .070)
            # Randomize between the two source locations validated by the collector.
            position = rng.randrange(2)
            source_x, source_y = SOURCE_POSITIONS[position]
            fill = rng.uniform(settings.fill_fraction_min, settings.fill_fraction_max)
            try:
                hollow = hollow_profile(profile, height, wall, floor)
                select_particle_spacing(hollow, fill, settings.particle_spacing)
            except ValueError:
                continue
            seen.add(normalized_hash)
            yield {
                "trial": number, "seed": seed, "family": family, "geometry_split": split,
                "height_m": height, "mass_kg": mass, "radius_scale": rng.radius_scale,
                "position_index": position, "source_x_m": source_x, "source_y_m": source_y,
                "fill_fraction": fill, "wall_m": wall, "floor_m": floor,
                "particle_spacing_m": settings.particle_spacing,
                "normalized_height_radius_m": profile, "profile_hash": normalized_hash,
                "training_profile_overlap": False, "novel_development_profile_overlap": False,
                "training_family_overlap": family in profiles["familiar"],
                "geometry_id": profile_hash([height, wall, floor, profile]),
                "methods": {name: {"status": "pending"} for name in METHODS},
            }
            break
        else:
            raise ValueError(f"Could not sample a new seedable geometry for trial {number}")


def freeze_predictions(trials):
    import sklearn

    with TemporaryDirectory(prefix="grasp-benchmark-model-") as snapshot:
        directory = Path(snapshot)
        generator, collector, trainer, transfer, _ = load_shape_modules(directory)
        model, fraction, rows = fit_grasp_model(directory, transfer)
        for trial in trials:
            profile = trial["normalized_height_radius_m"]
            com, _, _ = generator.calc_inertia(profile, trial["height_m"], trial["mass_kg"])
            prediction = {key: trial[key] for key in ("geometry_id", "family", "radius_scale", "height_m",
                                                       "mass_kg", "position_index")}
            grasp = select_grasp(model, trainer, collector, transfer, prediction, profile, com)
            trial["frozen_ml"] = {"grasp_height_m": grasp, "candidate_scores": prediction.get("candidate_scores", []),
                                  "model_score": prediction.get("model_score")}
            radius, _ = collector.local_geometry(profile, trial["height_m"], trial["fixed_grasp_fraction"])
            trial["manual_width_feasible"] = 2 * radius <= collector.MAX_LOCAL_DIAMETER_M
        return {
            "commit": SHASHA_COMMIT, "dataset": TRAINING_DIR,
            "training_csv_sha256": sha256((directory / "trials.csv").read_bytes()).hexdigest(),
            "settings_sha256": sha256((directory / "settings.json").read_bytes()).hexdigest(),
            "eligible_training_rows": rows, "seed": MODEL_SEED, "parameters": model.get_params(),
            "sklearn_version": sklearn.__version__, "features": trainer.CANDIDATE_FEATURES,
            "feature_definitions": f"{SHASHA_COMMIT}:train_shape_grasp_model.py",
            "feature_definitions_sha256": sha256(upstream_file("train_shape_grasp_model.py")).hexdigest(),
            "target": "stable_grasp_success", "candidate_fractions": transfer.FRACTIONS,
            "max_local_diameter_m": collector.MAX_LOCAL_DIAMETER_M,
            "selection": "maximum predicted success probability, then smallest fraction",
            "upstream_learned_fixed_fraction": fraction,
        }


def run_logged(script, args, log, *, timeout=None):
    with log.open("w") as stream:
        result = subprocess.run(
            [sys.executable, "-u", str(ROOT / script), *map(str, args)],
            stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT, timeout=timeout,
        )
    if script == "evaluate_sph_spill.py" and result.returncode == 3:
        raise SphNumericalFailure(f"SPH numerical failure. See {log.name}.")
    if result.returncode:
        raise RuntimeError(f"{script} exited with code {result.returncode}. See {log.name}.")


def run_drake(trial, method, settings, profile, attempt):
    args = [
        "--profile-json", profile, "--wall", trial["wall_m"], "--floor", trial["floor_m"],
        "--source-x", trial["source_x_m"], "--source-y", trial["source_y_m"],
        "--fill-fraction", trial["fill_fraction"], "--particle-spacing", trial["particle_spacing_m"],
        "--grasp-mode", method, "--output", attempt / "run", "--drake-only", "--headless",
    ]
    if method == "manual":
        args.extend(("--grasp-height", settings.fixed_grasp_height))
    if method == "bc":
        args.extend(("--grasp-height", trial["bc_action"]["grasp_height_m"]))
    if settings.early_aim_offset_mm:
        args.extend(("--early-aim-offset-mm", settings.early_aim_offset_mm,
                     "--aim-taper-start-s", settings.aim_taper_start_s))
    run_logged("run_ml_sph_pour.py", args, attempt / "drake.log")


def sph_timeout(spacing):
    return FINE_TIMEOUT_S if spacing < .005 else FAST_TIMEOUT_S


def run_sph(package, end_time, settings, attempt, cache, *, fast=False):
    args = [
        "--station-export", package, "--sph-start-time", settings.sph_start_time,
        "--particle-spacing", settings.particle_spacing, "--end-drake-time", end_time,
        "--final-hold-duration", FINAL_HOLD_S, "--headless", "--scene-dir", cache,
        "--output", attempt / "run",
    ]
    if settings.retire_escaped:
        args.append("--retire-escaped")
        if settings.escape_plane_z is not None:
            args.extend(("--escape-plane-z", settings.escape_plane_z))
    if fast:
        args.append("--benchmark-fast")
        timeout = sph_timeout(settings.particle_spacing)
        try:
            run_logged("evaluate_sph_spill.py", args, attempt / "sph.log", timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise SphTimeout(f"SPH exceeded {timeout} seconds. See sph.log.") from exc
    else:
        run_logged("evaluate_sph_spill.py", args, attempt / "sph.log")


def fast_scoring_endpoint(path, pour_end):
    """Keep the recovery tilt and omit only a gentle, nearly upright tail."""
    times, poses = zip(*load_trajectory(path)["source"])
    times, poses = np.asarray(times), np.asarray(poses)
    rotations = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
    tilt = rotations.as_matrix()[:, 2, 2]
    speed = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1) / np.diff(times)
    spin = (rotations[:-1].inv() * rotations[1:]).magnitude() / np.diff(times)
    gentle = np.r_[((speed <= .05) & (spin <= .4)), True]
    safe = (tilt >= np.cos(np.deg2rad(15.))) & gentle
    eligible = np.flatnonzero((times >= pour_end) & np.logical_and.accumulate(safe[::-1])[::-1])
    return float(times[eligible[0]] if eligible.size else times[-1])


def prepare_fast_resume(output, state):
    from prepare_sph_pouring import PouringConfig, initial_profile_fill

    for trial in state["trials"]:
        results = [row for row in trial["methods"].values()
                   if not ((state.get("original_benchmark") or state.get("published_benchmark")) and row["status"] == "complete"
                           and row.get("failure_code") in ("drake_error", "bc_inference_error"))]
        if any(row.get("drake_success") not in (True, False) for row in results):
            raise ValueError("SPH-only resume requires resolved Drake outcomes in every pair")
        for row in results:
            if not row["drake_success"] and row.get("sph_status") != "skipped":
                raise ValueError("SPH-only resume requires a physical-failure checkpoint")
        live = [row for row in results if row["drake_success"]]
        if not live:
            continue
        configs = [PouringConfig(**read_json(output / row["cups_config"])) for row in live]
        preferred = trial.get("original_sph_spacing_m")
        candidates = (preferred, *(x for x in FAST_SPACING_M if x < preferred)) if preferred else FAST_SPACING_M
        for spacing in candidates:
            try:
                for config in configs:
                    initial_profile_fill(config.source_cavity(), config.fill_fraction, spacing / 2)
            except ValueError:
                continue
            break
        else:
            raise ValueError(f"Trial {trial['trial']} has no supported SPH spacing")
        for row in live:
            row["sph_particle_spacing_m"] = spacing
            row["sph_timeout_s"] = sph_timeout(spacing)
            row["sph_scoring_end_drake_time_s"] = fast_scoring_endpoint(
                output / row["source_trajectory"], row["pour_end_drake_time_s"])


def read_json(path):
    return json.loads(path.read_text())


def within_grasp_tolerance(before, after):
    from pour_planner import GRASP_ORIENTATION_TOLERANCE, GRASP_POSITION_TOLERANCE

    gap = np.linalg.norm(np.subtract(before["relative_xyz_m"], after["relative_xyz_m"]))
    relative_rotation = np.asarray(before["relative_rotation"]).T @ after["relative_rotation"]
    angle = Rotation.from_matrix(relative_rotation).magnitude()
    return bool(gap < GRASP_POSITION_TOLERANCE and angle < GRASP_ORIENTATION_TOLERANCE)


def measured_pour_pose(marker, samples, height):
    stamp = float(marker["drake_time_s"])
    pose = next((pose for time, pose in samples if abs(time - stamp) < 1e-9), None)
    if pose is None:
        raise ValueError("Pour marker has no matching measured source pose")
    axis = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()[:, 2]
    mouth = pose[:3] + height * axis
    mouth_error = float(np.linalg.norm(mouth - marker["target_mouth_xyz_m"]))
    axis_error = float(np.rad2deg(np.arccos(np.clip(axis @ marker["target_axis_world"], -1, 1))))
    tilt = float(np.rad2deg(np.arccos(np.clip(axis[2], -1, 1))))
    if not np.isfinite([mouth_error, axis_error, tilt]).all():
        raise ValueError("Nonfinite measured pour-pose errors")
    return {
        "drake_time_s": stamp, "mouth_xyz_m": mouth.tolist(), "mouth_error_m": mouth_error,
        "axis_error_deg": axis_error, "tilt_deg": tilt,
    }


def reached_pour_pose(measurement):
    return (measurement["mouth_error_m"] <= .075 and measurement["axis_error_deg"] <= 28.
            and measurement["tilt_deg"] >= 60.)


def inspect_drake(package, trial, result):
    status = read_json(package / "station_motion.json")
    result["drake_status"] = status
    geometry = read_json(package / "vessel_geometry.json")
    result["grasp_height_m"] = geometry["grasp_height_m"]
    result["initial_particle_count"] = status["initial_fill"]["initialized_particle_count"]
    config = read_json(package / "cups.json")
    if (config["fill_fraction"] != trial["fill_fraction"]
            or 2 * config["particle_radius"] != trial["particle_spacing_m"]):
        raise ValueError("Drake export did not preserve the paired fill and particle spacing")

    observed = status["grasp_observations"]
    failure = status.get("motion_failure")
    result.update(dict.fromkeys(DRAKE_STAGES, False))
    result["feasible_grasp"] = observed["grasp_ik_feasible"]
    if not result["feasible_grasp"]:
        raise DrakeFailure("grasp_ik_failure", "No feasible grasp IK solution")
    closure, lift = observed["closure"], observed["lift"]
    result["initial_grasp"] = len(closure["contacting_fingers"]) >= 2
    if not result["initial_grasp"]:
        raise DrakeFailure("initial_grasp_failure", "Both fingers did not contact the vessel after closure")
    result["pickup"] = (lift["source_z_m"] - closure["source_z_m"] > .06
                        and within_grasp_tolerance(closure, lift))
    if not result["pickup"]:
        raise DrakeFailure("pickup_failure", "Vessel did not rise 0.06 m while remaining stable in the gripper")
    result["transport"] = "transport" in observed and within_grasp_tolerance(lift, observed["transport"])
    if not result["transport"] or not status["pour_pose"]:
        if failure:
            raise DrakeFailure(failure["reason"], f"Drake motion failed during {failure['phase']}")
        raise DrakeFailure("incomplete_motion", "Transport or commanded tilt did not complete")
    samples = load_trajectory(package / "source_trajectory.csv")["source"]
    result["measured_pour_pose"] = measured_pour_pose(status["pour_pose"], samples, trial["height_m"])
    result["pour_pose"] = reached_pour_pose(result["measured_pour_pose"])
    if not result["pour_pose"]:
        raise DrakeFailure("invalid_endpoint", "Measured tilt endpoint missed target")
    if not status["pour_end"]:
        if failure:
            raise DrakeFailure(failure["reason"], f"Drake motion failed during {failure['phase']}")
        raise DrakeFailure("incomplete_motion", "Active pour did not complete")
    result["measured_pour_endpoint"] = end = measured_pour_pose(status["pour_end"], samples, trial["height_m"])
    result["active_pour"] = reached_pour_pose(end)
    if not result["active_pour"]:
        raise DrakeFailure("invalid_endpoint", "Measured active-pour endpoint missed target")
    return end["drake_time_s"]


def atomic_text(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(value)
    Path(stream.name).replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def stats(values):
    return {
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "population_stddev": statistics.pstdev(values) if values else None,
    }


def paired_transfer(group, seed):
    values = [row["ml_minus_baseline_pp"] for row in group]
    interval = None
    if values:
        rng = np.random.default_rng(seed)
        means = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
        interval = np.quantile(means, [.025, .975]).tolist()
    return {"count": len(values), "by_trial": group, **stats(values), "bootstrap_95_ci_pp": interval}


def paired_success(trials, stage):
    counts = dict(both_success=0, ml_only=0, manual_only=0, both_fail=0)
    keys = {(True, True): "both_success", (True, False): "ml_only",
            (False, True): "manual_only", (False, False): "both_fail"}
    missing = 0
    for trial in trials:
        pair = tuple(trial["methods"][method].get(stage) for method in METHODS)
        if None in pair:
            missing += 1
        else:
            counts[keys[pair]] += 1
    b, c = counts["ml_only"], counts["manual_only"]
    n = b + c
    p_value = min(1., 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)
    return {**counts, "missing_pairs": missing, "mcnemar_exact_p": p_value if missing < len(trials) else None}


def score_value(row, key):
    if key in ("overall_efficiency_percent", "overall_received_volume_ml") and row.get("drake_success") is False:
        return 0.
    if key == "overall_received_volume_ml":
        return row.get("received_volume_ml")
    return row.get(key)


PERFORMANCE_FIELDS = ("overall_efficiency_percent", "pouring_efficiency_percent",
                      "overall_received_volume_ml", "received_volume_ml", "spilled_volume_ml",
                      "unresolved_airborne_volume_ml", "dispensed_volume_ml", "source_volume_ml")


def paired_performance(trials, key, seed, *, comparison="ml_minus_baseline"):
    differences = []
    for trial in trials:
        left, right = (score_value(trial["methods"][method], key) for method in METHODS)
        if left is not None and right is not None:
            differences.append({"trial": trial["trial"], "ml_minus_baseline_pp": left - right})
    # The legacy bootstrap helper operates on differences regardless of units.
    result = paired_transfer(differences, seed)
    for row in result["by_trial"]:
        if "ml_minus_baseline_pp" in row:
            row[comparison] = row.pop("ml_minus_baseline_pp")
    result["bootstrap_95_ci"] = result.pop("bootstrap_95_ci_pp")
    return result


def pooled_efficiency(rows):
    measured = [row for row in rows if row.get("received_volume_ml") is not None
                and row.get("spilled_volume_ml") is not None]
    received = sum(row["received_volume_ml"] for row in measured)
    spilled = sum(row["spilled_volume_ml"] for row in measured)
    return {"trials": len(measured), "received_volume_ml": received, "spilled_volume_ml": spilled,
            "percent": 100 * received / (received + spilled) if received + spilled else None}


def original_comparison(trials, seed):
    report = {}
    for method in METHODS:
        pairs = [{"trial": t["trial"], "methods": {"ml": t["methods"][method],
                                                   "manual": t["original_methods"][method]}} for t in trials]
        methods = [t["methods"][method] for t in trials]
        baseline = [t["original_methods"][method] for t in trials]
        matched = [(a, b) for a, b in zip(methods, baseline)
                   if a.get("received_volume_ml") is not None and b.get("received_volume_ml") is not None]
        success = paired_success(pairs, "drake_success")
        success["calibrated_only"] = success.pop("ml_only")
        success["original_only"] = success.pop("manual_only")
        report[method] = {
            "paired_calibrated_minus_original": {
                key: paired_performance(pairs, key, seed, comparison="calibrated_minus_original")
                for key in (*PERFORMANCE_FIELDS, "drake_success")},
            "paired_manipulation": success,
            "pooled_efficiency_matched_sph": {
                "original": pooled_efficiency([b for a, b in matched]),
                "calibrated": pooled_efficiency([a for a, b in matched])},
            "pooled_efficiency_all_original": pooled_efficiency(baseline),
        }
    return report


def final_benchmark_report(trials, seed, *, compare_original=True):
    development = [t for t in trials if t["trial"] in CALIBRATION_TRIALS]
    other = [t for t in trials if t["trial"] not in CALIBRATION_TRIALS]
    fields = ("status", "drake_success", "sph_status", "sph_particle_spacing_m",
              "sph_runtime_s", "failure_code", *PERFORMANCE_FIELDS)
    return {
        **({"original_vs_calibrated": original_comparison(trials, seed)} if compare_original else {}),
        "excluding_calibration_trials": {
            **summarize(other, seed),
            **({"original_vs_calibrated": original_comparison(other, seed)} if compare_original else {})},
        "calibration_trials": [{
            "trial": t["trial"], "family": t["family"],
            "methods": {m: {label: {k: score_value(row, k) for k in fields}
                            for label, row in ([("original", t["original_methods"][m])] if compare_original
                                               else []) + [("calibrated", t["methods"][m])]} for m in METHODS},
        } for t in development],
    }


def summarize(trials, seed):
    by_method = {}
    for method in METHODS:
        results = [trial["methods"][method] for trial in trials]
        completed = [row for row in results if row["status"] == "complete"]
        scored = [row for row in completed if row.get("transfer_percent") is not None]
        summary = {
            "trials": len(results), "completed_trials": len(completed), "scored_trials": len(scored),
            "transfer_percent": stats([row["transfer_percent"] for row in scored]),
            "transfer_percent_given_drake_success": stats([
                row["transfer_percent"] for row in scored if row["drake_success"]
            ]),
            "sph_success_rate": (sum(row.get("sph_success") is True for row in completed)
                                 / len(completed) if completed else None),
            "sph_attempted": sum(row.get("sph_status") in ("running", "succeeded", "failed")
                                 for row in results),
            "sph_skipped_drake_failure": sum(row.get("sph_status") == "skipped" for row in completed),
            "sph_failures": sum(row.get("sph_status") == "failed" for row in completed),
            "sph_numerical_failures": sum(row.get("failure_code") == "sph_numerical_failure" for row in completed),
            "software_errors": sum(row.get("failure_code") in ("drake_error", "sph_error") for row in completed),
        }
        for key in PERFORMANCE_FIELDS:
            summary[key] = stats([v for row in completed if (v := score_value(row, key)) is not None])
        summary["pooled_volumetric_efficiency"] = pooled_efficiency(completed)
        summary["failure_adjusted_efficiency_percent"] = summary["overall_efficiency_percent"]
        summary["sph_timeouts"] = sum(row.get("failure_code") == "sph_timeout" for row in completed)
        attempted = [row["sph_success"] for row in results if row.get("sph_success") is not None]
        summary["sph_success_rate_given_drake_success"] = statistics.mean(attempted) if attempted else None
        for stage in (*DRAKE_STAGES, "drake_success"):
            values = [row[stage] for row in results if row.get(stage) is not None]
            summary[f"{stage}_rate" if stage == "drake_success" else f"{stage}_success_rate"] = (
                statistics.mean(values) if values else None
            )
        by_method[method] = summary

    matched_sph = [trial for trial in trials if all(
        trial["methods"][m].get("received_volume_ml") is not None for m in METHODS)]
    differences, conditional = [], []
    for trial in trials:
        ml, manual = (trial["methods"][method] for method in METHODS)
        if ml.get("transfer_percent") is None or manual.get("transfer_percent") is None:
            continue
        difference = {"trial": trial["trial"], "ml_minus_baseline_pp": ml["transfer_percent"] - manual["transfer_percent"]}
        differences.append(difference)
        if ml["drake_success"] and manual["drake_success"]:
            conditional.append(difference)
    return {
        "methods": by_method,
        "pooled_efficiency_matched_sph": {
            method: pooled_efficiency([trial["methods"][method] for trial in matched_sph])
            for method in METHODS
        },
        "paired_ml_minus_baseline_pp": paired_transfer(differences, seed),
        "paired_ml_minus_baseline_pp_given_both_drake_success": paired_transfer(conditional, seed),
        "paired_success": {stage: paired_success(trials, stage) for stage in (*DRAKE_STAGES, "drake_success")},
        "paired_performance": {key: paired_performance(trials, key, seed) for key in PERFORMANCE_FIELDS},
    }


def write_results(output, state):
    atomic_json(output / "trials.json", state)
    trials = state["trials"]
    columns = ("trial", "seed", "family", "height_m", "mass_kg", "radius_scale",
               "source_x_m", "source_y_m", "wall_m", "floor_m", "fill_fraction",
               "particle_spacing_m", "original_sph_spacing_m", "geometry_id", "geometry_split", "profile_hash", "position_index",
               "training_family_overlap", "training_profile_overlap", "novel_development_profile_overlap")
    fields = ("grasp_height_m", "status", "drake_success", *DRAKE_STAGES, "sph_success",
              "sph_status", "transfer_percent", "initial_particle_count", "sph_runtime_s",
              "sph_particle_spacing_m", "sph_timeout_s", "sph_scoring_end_drake_time_s",
              "overall_efficiency_percent", "overall_received_volume_ml", *VOLUME_FIELDS,
              *COUNTS, *RETIREMENT_FIELDS, "pour_end_drake_time_s", "sph_restart_used",
              "failure_stage", "failure_code", "failure_reason", "source_trajectory", "sph_report")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, (*columns, "grasp_mode", *fields))
    writer.writeheader()
    for trial in trials:
        for method, result in trial["methods"].items():
            writer.writerow({**{key: trial.get(key) for key in columns}, "grasp_mode": method,
                             **{key: score_value(result, key) for key in fields}})
    atomic_text(output / "trials.csv", stream.getvalue())

    seed = state["settings"]["seed"]
    atomic_json(output / "summary.json", {
        "settings": state["settings"], "model": state["model"], "scoring": SCORING,
        "sph_protocol": state.get("sph_protocol"),
        "sph_timeout_s": {"5_or_6_mm": FAST_TIMEOUT_S, "finer": FINE_TIMEOUT_S}
        if state.get("sph_protocol") == FAST_PROTOCOL else None, "final_hold_s": FINAL_HOLD_S,
        "original_benchmark": state.get("original_benchmark"),
        "published_benchmark": state.get("published_benchmark"),
        **(final_benchmark_report(trials, seed, compare_original=bool(state.get("original_benchmark")))
           if state.get("original_benchmark") or state.get("published_benchmark") else {}),
        "distinct_sampled_geometries": len({trial["geometry_id"] for trial in trials}),
        "distinct_sampled_configurations": len({json.dumps([trial[key] for key in SAMPLE_FIELDS]) for trial in trials}),
        **summarize(trials, seed),
        "by_geometry_split": {
            split: summarize([trial for trial in trials if trial["geometry_split"] == split], seed)
            for split in ("familiar", "held-out")
        },
        "by_family": {
            family: summarize([trial for trial in trials if trial["family"] == family], seed)
            for family in sorted({trial["family"] for trial in trials})
        },
    })


def frozen_benchmark(source):
    manifest = source / "trials.json"
    raw = manifest.read_bytes()
    state = json.loads(raw)
    if (state["schema_version"] != SCHEMA_VERSION or state["shape_generator_commit"] != SHASHA_COMMIT
            or [t["trial"] for t in state["trials"]] != list(range(1, 41))):
        raise ValueError("Expected a completed 40-pair manifest and pinned shape generator")
    settings = Settings(**{**state["settings"], "early_aim_offset_mm": 20., "aim_taper_start_s": 10.})
    published = state.get("publication", {}).get("version") == 1
    provenance = "published_benchmark" if published else "original_benchmark"
    state["settings"] = asdict(settings)
    state[provenance] = {"directory": str(source.resolve()), "manifest_sha256": sha256(raw).hexdigest()}
    state.pop("sph_protocol", None)
    fields = ("status", "drake_success", "sph_status", "sph_particle_spacing_m",
              "sph_runtime_s", "transfer_percent", "failure_code", *VOLUME_FIELDS, *PERFORMANCE_FIELDS)
    for trial in state["trials"]:
        saved = trial["methods"]
        if set(saved) != set(METHODS) or any(row["status"] != "complete" for row in saved.values()):
            raise ValueError(f"Original trial {trial['trial']} lacks completed paired outcomes")
        resolutions = {row["sph_particle_spacing_m"] for row in saved.values()
                       if row.get("sph_particle_spacing_m") is not None}
        if len(resolutions) > 1 or not resolutions.issubset(FAST_SPACING_M):
            raise ValueError(f"Original trial {trial['trial']} lacks consistent supported spacing")
        trial["original_sph_spacing_m"] = next(
            iter(resolutions), trial.get("original_sph_spacing_m") if published else None)
        if not published:
            trial["original_methods"] = {method: {key: row.get(key) for key in fields}
                                         for method, row in saved.items()}
        for method, row in saved.items():
            expected = (trial["frozen_ml"]["grasp_height_m"] if method == "ml"
                        else settings.fixed_grasp_height)
            if row.get("grasp_height_m") != expected:
                raise ValueError(f"Original trial {trial['trial']} {method} grasp height differs")
        trial["methods"] = {m: {"status": "pending"} for m in METHODS}
    return state, settings


def benchmark(output, overrides=None, *, resume=False, drake_only=False, resume_sph=False, from_benchmark=None):
    """Finish and checkpoint all Drake attempts before starting SPH."""
    overrides = overrides or {}
    if resume_sph and (not resume or drake_only or overrides):
        raise ValueError("--resume-sph requires --resume and uses the fixed fast SPH protocol")
    if from_benchmark is not None:
        if resume or not drake_only:
            raise ValueError("--from-benchmark starts a new --drake-only run")
        if any(key not in ("early_aim_offset_mm", "aim_taper_start_s") for key in overrides):
            raise ValueError("Frozen runs use all of the original benchmark configuration settings")
        if overrides.get("early_aim_offset_mm", 20.) != 20. or overrides.get("aim_taper_start_s", 10.) != 10.:
            raise ValueError("Frozen runs require the approved 20 mm correction and 10 s taper start")
    manifest = output / "trials.json"
    if resume:
        state = read_json(manifest)
        if state["schema_version"] != SCHEMA_VERSION or state["shape_generator_commit"] != SHASHA_COMMIT:
            raise ValueError("Benchmark manifest version or pinned generator differs. Use a new output directory.")
        settings = Settings(**{"early_aim_offset_mm": 0., "aim_taper_start_s": 9., **state["settings"]})
        if ("sph_start_time" in overrides and not drake_only
                and not any("sph_attempt" in result for trial in state["trials"] for result in trial["methods"].values())):
            settings = replace(settings, sph_start_time=overrides["sph_start_time"])
            state["settings"] = asdict(settings)
        if any(getattr(settings, key) != value for key, value in overrides.items()):
            raise ValueError("Resume options must match the saved benchmark settings")
    else:
        settings = Settings(**overrides)
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError("Choose a new or empty output directory, or use --resume")
        if from_benchmark is not None:
            state, settings = frozen_benchmark(from_benchmark)
        else:
            trials = list(sample_trials(settings, load_profiles()))
            for trial in trials:
                trial["fixed_grasp_fraction"] = settings.fixed_grasp_height / trial["height_m"]
            model = freeze_predictions(trials)
            state = {
                "model": model,
                "schema_version": SCHEMA_VERSION, "shape_generator_commit": SHASHA_COMMIT,
                "settings": asdict(settings), "trials": trials,
            }
    if (state.get("original_benchmark") or state.get("published_benchmark")) and not (drake_only or resume_sph):
        raise ValueError("Use --drake-only or --resume-sph for the frozen benchmark")
    if resume_sph and state.get("sph_protocol") != FAST_PROTOCOL:
        if any("sph_attempt" in row for trial in state["trials"] for row in trial["methods"].values()):
            raise ValueError("Fast SPH requires a Drake-only checkpoint before the first SPH attempt")
        prepare_fast_resume(output, state)
        state["sph_protocol"] = FAST_PROTOCOL
    if state.get("sph_protocol") == FAST_PROTOCOL and not resume_sph:
        raise ValueError("Continue this checkpoint with --resume --resume-sph")
    pending = any(result["status"] != "complete" for trial in state["trials"]
                  for result in trial["methods"].values())
    if resume and not pending and (output / "trials.csv").is_file():
        try:
            summary = read_json(output / "summary.json")
            if all(summary["methods"][method]["completed_trials"] == len(state["trials"])
                   for method in METHODS):
                return state
        except (OSError, ValueError, KeyError, TypeError):
            # The manifest may have been saved before the derived outputs.
            pass
    write_results(output, state)

    stages = ("sph",) if resume_sph else ("drake",) if drake_only else ("drake", "sph")
    for stage in stages:
        for trial in state["trials"]:
            pair = output / f"trial_{trial['trial']:03d}"
            for method, result in trial["methods"].items():
                if result["status"] != ("pending" if stage == "drake" else "drake_complete"):
                    continue
                pair.mkdir(exist_ok=True)
                profile = pair / "profile.json"
                if stage == "drake":
                    atomic_json(profile, {key: trial[key] for key in (
                        "family", "height_m", "mass_kg", "normalized_height_radius_m",
                        "radius_scale", "position_index", "frozen_ml",
                    )})
                run_stage(output, state, trial, method, settings, profile, pair / method, stage)
    return state


def run_stage(output, state, trial, method, settings, profile, method_dir, stage, *,
              write_checkpoint=None):
    result = trial["methods"][method]
    method_dir.mkdir(exist_ok=True)
    attempt_key = f"{stage}_attempt"
    attempt = output / result[attempt_key] if attempt_key in result else None
    suffix = "run/drake" if stage == "drake" else "run"
    checkpoints = ("station_motion.json", "vessel_geometry.json") if stage == "drake" else ("spill_report.json",)
    reuse = False
    if attempt is not None:
        try:
            reports = [read_json(attempt / suffix / key) for key in checkpoints]
            reuse = all(isinstance(report, dict) for report in reports)
            if reuse and stage == "sph":
                reuse = str(reports[0]["sph_start"]["requested"]) == settings.sph_start_time
        except (OSError, ValueError, KeyError, TypeError):
            # Interrupted subprocesses can leave a partially written report.
            reuse = False
    if not reuse:
        attempt = Path(mkdtemp(prefix=f"{stage}-", dir=method_dir))
        result[attempt_key] = str(attempt.relative_to(output))
    folder = attempt / suffix
    if stage == "drake":
        result.update(
            source_trajectory=str((folder / "source_trajectory.csv").relative_to(output)),
            station_motion=str((folder / "station_motion.json").relative_to(output)),
            vessel_geometry=str((folder / "vessel_geometry.json").relative_to(output)),
            cups_config=str((folder / "cups.json").relative_to(output)),
            drake_log=str((attempt / "drake.log").relative_to(output)),
        )
    else:
        result.update(sph_status="running", sph_report=str((folder / "spill_report.json").relative_to(output)),
                      sph_log=str((attempt / "sph.log").relative_to(output)))
    atomic_json(output / "trials.json", state)
    print(f"Trial {trial['trial']}/{settings.trials} {method} {stage}", flush=True)
    try:
        if stage == "drake":
            if ((method == "ml" and trial["frozen_ml"]["grasp_height_m"] is None)
                    or (method == "manual" and not trial["manual_width_feasible"])
                    or (method == "bc" and not trial["bc_action"]["width_feasible"])):
                result.update(dict.fromkeys(DRAKE_STAGES, False))
                raise DrakeFailure("no_width_feasible_grasp", "No candidate meets the upstream width limit")
            if not reuse:
                run_drake(trial, method, settings, profile, attempt)
            end_time = inspect_drake(folder, trial, result)
            if state.get("original_benchmark") or state.get("published_benchmark"):
                expected = (trial["frozen_ml"]["grasp_height_m"] if method == "ml"
                            else settings.fixed_grasp_height)
                if method == "bc":
                    expected = trial["bc_action"]["grasp_height_m"]
                if result["grasp_height_m"] != expected:
                    raise ValueError("Regenerated Drake grasp height differs from the frozen choice")
            if method == "bc" and read_json(folder / "cups.json") != trial["reference_cups"]:
                raise ValueError("Regenerated BC cup configuration differs from the frozen reference")
            result.update(status="drake_complete", drake_success=True, pour_end_drake_time_s=end_time)
        else:
            fast = state.get("sph_protocol") == FAST_PROTOCOL
            scoring_end = result.get("sph_scoring_end_drake_time_s", result["pour_end_drake_time_s"])
            spacing = result.get("sph_particle_spacing_m", trial["particle_spacing_m"])
            if fast:
                settings = replace(settings, particle_spacing=spacing, sph_start_time="auto",
                                   retire_escaped=True, escape_plane_z=None)
            if not reuse:
                run_sph((output / result["source_trajectory"]).parent, scoring_end, settings, attempt,
                        output / "station_cache", **({"fast": True} if fast else {}))
            report = read_json(folder / "spill_report.json")
            if (str(report["sph_start"]["requested"]) != settings.sph_start_time
                    or report["particle_spacing_m"] != spacing
                    or report["initial_fill"]["requested_fill_fraction"] != trial["fill_fraction"]
                    or abs(report["applied_drake_time_s"] - scoring_end) > 1e-8
                    or report["requested_final_hold_duration_s"] != FINAL_HOLD_S):
                raise ValueError("SPH report does not match the start mode, paired fill, spacing, or scoring endpoint")
            counts = {key: report[key] for key in COUNTS}
            total = counts["total_particles"]
            initialized = report["initial_fill"]["initialized_particle_count"]
            if type(initialized) is not int or total != initialized or (not fast and initialized != result["initial_particle_count"]):
                raise ValueError("SPH particle total differs from the initialized denominator")
            if (any(type(value) is not int or not 0 <= value <= total for value in counts.values())
                    or not total or total != sum(counts[key] for key in ("in_source", "in_receiver", "outside_both"))):
                raise ValueError("Invalid SPH particle accounting")
            active = report.get("active_particles", total)
            retired = report.get("retired_particles", 0)
            active_outside = report.get("active_outside_both", counts["outside_both"] - retired)
            retired_volume = report.get("retired_volume_ml", 0.)
            if (report.get("escape_retirement", {}).get("enabled", False) != settings.retire_escaped
                    or not all(type(n) is int and n >= 0 for n in (active, retired, active_outside))
                    or active + retired != total or active_outside + retired != counts["outside_both"]
                    or not isfinite(retired_volume) or retired_volume < 0):
                raise ValueError("Invalid SPH retirement accounting")
            if fast and (any(key not in report for key in VOLUME_FIELDS)
                         or not np.isclose(report["spilled_volume_ml"], retired_volume, rtol=1e-6, atol=1e-9)):
                raise ValueError("Fast SPH report lacks consistent native spill accounting")
            if method == "bc" and trial["reference_initial_volume_ml"] is not None:
                if not np.isclose(report["initial_volume_ml"], trial["reference_initial_volume_ml"],
                                  rtol=1e-10, atol=0.):
                    raise ValueError("BC initialized liquid volume differs from the frozen reference")
            result.update({key: report[key] for key in VOLUME_FIELDS if key in report})
            result["overall_efficiency_percent"] = result.get("pouring_efficiency_percent")
            result.update(counts, status="complete", sph_success=True, sph_status="succeeded",
                          initial_particle_count=initialized,
                          sph_restart_used=report["sph_start"]["initial_zero_fluid_velocity_assumption_used"],
                          sph_runtime_s=report.get("sph_runtime_s"), retired_particles=retired,
                          retired_volume_ml=retired_volume, active_particles=active,
                          active_outside_both=active_outside,
                          transfer_percent=100 * counts["in_receiver"] / initialized)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, IndexError) as exc:
        physical = isinstance(exc, DrakeFailure)
        result.update(status="complete", transfer_percent=0. if physical else None,
                      overall_efficiency_percent=0. if physical else None,
                      failure_stage=stage, failure_reason=str(exc))
        if stage == "drake":
            result.update(drake_success=False if physical else None,
                          sph_status="skipped" if physical else "blocked", sph_success=None,
                          failure_code=exc.code if physical else "drake_error")
            if not physical:
                result.update(dict.fromkeys(DRAKE_STAGES))
        else:
            result.update(sph_status="failed", sph_success=False, failure_code=(
                "sph_numerical_failure" if isinstance(exc, SphNumericalFailure) else
                "sph_timeout" if isinstance(exc, SphTimeout) else "sph_error"
            ))
    (write_checkpoint or write_results)(output, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--drake-only", action="store_true")
    parser.add_argument("--from-benchmark", type=Path, help="Reuse a completed 40-pair manifest")
    parser.add_argument("--resume-sph", action="store_true", help="Use fast SPH on saved Drake outcomes only")
    parser.add_argument("--geometry-set", choices=("mixed", "familiar", "held-out"))
    parser.add_argument("--balanced-families", action=argparse.BooleanOptionalAction)
    parser.add_argument("--resume", action="store_true", help="Continue using the saved trial settings")
    defaults = Settings()
    for name, value in asdict(defaults).items():
        if name not in (*RETIREMENT_OPTIONS, "sph_start_time", "geometry_set", "balanced_families"):
            parser.add_argument("--" + name.replace("_", "-"), type=type(value), help=f"Default: {value}")
    parser.add_argument("--sph-start-time", choices=("auto", "0"),
                        help="SPH initialization mode (default: auto). Use 0 for full trajectory replay.")
    parser.add_argument("--retire-escaped", action=argparse.BooleanOptionalAction,
                        help="Retire escaped particles (enabled for new benchmarks)")
    parser.add_argument("--escape-plane-z", type=float, help="Override the safe world-Z cutoff in meters")
    args = vars(parser.parse_args())
    output, resume = args.pop("output").resolve(), args.pop("resume")
    drake_only, resume_sph = args.pop("drake_only"), args.pop("resume_sph")
    source = args.pop("from_benchmark")
    try:
        benchmark(output, {key: value for key, value in args.items() if value is not None},
                  resume=resume, drake_only=drake_only, resume_sph=resume_sph, from_benchmark=source)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"{SCORING}\nResults: {output / 'summary.json'}")


if __name__ == "__main__":
    main()
