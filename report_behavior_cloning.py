"""Join completed or partial BC results with the final calibrated benchmark."""
import argparse
from itertools import combinations
from pathlib import Path

from benchmark_grasp_transfer import (CALIBRATION_TRIALS, atomic_json, paired_success,
                                      paired_transfer, pooled_efficiency, read_json, score_value, stats)

METHODS = ("bc", "ml", "manual")
METRICS = ("overall_efficiency_percent", "pouring_efficiency_percent",
           "received_volume_ml", "spilled_volume_ml", "source_volume_ml",
           "dispensed_volume_ml", "transfer_percent_of_initial")


def summarize_method(rows):
    observed = [r["drake_success"] for r in rows if r.get("drake_success") is not None]
    summary = dict(configurations=len(rows), manipulation_scored=len(observed),
                   manipulation_success=sum(observed), manipulation_failures=len(observed)-sum(observed),
                   manipulation_success_rate=sum(observed)/len(observed) if observed else None,
                   sph_completed=sum(r.get("sph_status") == "succeeded" for r in rows),
                   sph_timeouts=sum(r.get("failure_code") == "sph_timeout" for r in rows),
                   sph_numerical_failures=sum(r.get("failure_code") == "sph_numerical_failure" for r in rows),
                   software_errors=sum(r.get("failure_code") in ("sph_error", "drake_error", "bc_inference_error")
                                       for r in rows),
                   bc_inference_errors=sum(r.get("failure_code") == "bc_inference_error" for r in rows),
                   drake_software_errors=sum(r.get("failure_code") == "drake_error" for r in rows),
                   sph_software_errors=sum(r.get("failure_code") == "sph_error" for r in rows),
                   zero_dispense=sum(r.get("sph_status") == "succeeded" and r.get("dispensed_volume_ml") == 0
                                     for r in rows),
                   pooled_volumetric_efficiency=pooled_efficiency(rows))
    for metric in METRICS:
        values = [v for row in rows if (v := score_value(row, metric)) is not None]
        summary[metric] = dict(n=len(values), **stats(values))
    return summary


def summarize(trials, seed):
    report = {"methods": {m: summarize_method([t["methods"].get(m, {}) for t in trials]) for m in METHODS},
              "comparisons": {}}
    for left, right in combinations(METHODS, 2):
        proxy = [{"trial": t["trial"], "methods": {"ml": t["methods"].get(left, {}),
                                                  "manual": t["methods"].get(right, {})}} for t in trials]
        success = paired_success(proxy, "drake_success")
        success["left_only"] = success.pop("ml_only")
        success["right_only"] = success.pop("manual_only")
        metrics = {}
        for key in METRICS:
            differences = []
            for t in proxy:
                a, b = [score_value(t["methods"][m], key) for m in ("ml", "manual")]
                if a is not None and b is not None:
                    differences.append({"trial": t["trial"], "ml_minus_baseline_pp": a-b})
            paired = paired_transfer(differences, seed)
            paired["bootstrap_95_ci"] = paired.pop("bootstrap_95_ci_pp")
            for row in paired["by_trial"]:
                row["left_minus_right"] = row.pop("ml_minus_baseline_pp")
            metrics[key] = paired
        report["comparisons"][f"{left}_vs_{right}"] = dict(
            manipulation=success, differences=metrics)
    return report


def combined(reference, bc):
    if (reference["settings"].get("early_aim_offset_mm"),
            reference["settings"].get("aim_taper_start_s")) != (20., 10.):
        raise ValueError("Use the completed final calibrated benchmark for comparison")
    original = {t["trial"]: t for t in reference["trials"]}
    evaluated = {t["trial"]: t for t in bc["trials"]}
    if len(original) != 40 or len(evaluated) != len(bc["trials"]) or not evaluated.keys() <= original.keys():
        raise ValueError("Expected unique BC trial IDs from the final 40-pair manifest")
    trials = []
    for number, trial in original.items():
        new = evaluated.get(number)
        if new and any(trial[k] != new[k] for k in (
                "profile_hash", "family", "geometry_split", "fill_fraction", "mass_kg", "height_m",
                "wall_m", "floor_m", "source_x_m", "source_y_m", "seed")):
            raise ValueError(f"BC trial {number} does not match the reference configuration")
        methods = trial["methods"].copy()
        if new:
            methods["bc"] = new["methods"]["bc"]
        trials.append({**trial, "methods": methods})
    seed = reference["settings"]["seed"]
    groups = {split: [t for t in trials if t["geometry_split"] == split]
              for split in ("familiar", "held-out")}
    training = bc["bc_policy"]["training_families"]
    return {
        "bc_policy": bc["bc_policy"],
        "bc_trials_in_manifest": len(evaluated),
        "bc_exact_training_profile_matches": [t["trial"] for t in evaluated.values()
                                             if t.get("bc_exact_training_profile")],
        "bc_training_families_by_original_group": {
            split: {"represented": sorted({t["family"] for t in group} & set(training)),
                    "absent": sorted({t["family"] for t in group} - set(training))}
            for split, group in groups.items()},
        **summarize(trials, seed),
        "by_geometry_split": {k: summarize(v, seed) for k, v in groups.items()},
        "excluding_calibration_trials": summarize([t for t in trials if t["trial"] not in CALIBRATION_TRIALS], seed),
        "calibration_trials": summarize([t for t in trials if t["trial"] in CALIBRATION_TRIALS], seed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--bc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = args.output.resolve()
    if (target.is_relative_to(args.reference.resolve())
            or target == (args.bc / "trials.json").resolve()):
        parser.error("Write combined results separately from the input manifests")
    atomic_json(target, combined(read_json(args.reference / "trials.json"), read_json(args.bc / "trials.json")))


if __name__ == "__main__":
    main()
