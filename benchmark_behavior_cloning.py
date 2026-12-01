"""Run only Kevin's BC method on the frozen final pouring experiment."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
from pathlib import Path

import benchmark_grasp_transfer as base
from behavior_cloning import BehaviorClone, CHECKPOINT
from report_behavior_cloning import summarize_method

PROFILE_FIELDS = ("family", "height_m", "mass_kg", "normalized_height_radius_m",
                  "radius_scale", "position_index")


def new_state(reference, checkpoint, selected):
    reference_manifest = base.read_json(reference / "trials.json")
    if (reference_manifest["settings"].get("early_aim_offset_mm"),
            reference_manifest["settings"].get("aim_taper_start_s")) != (20., 10.):
        raise ValueError("Use the completed final calibrated benchmark, not an earlier experiment")
    state, settings = base.frozen_benchmark(reference)
    policy = BehaviorClone(checkpoint)
    data = policy.metadata
    state["bc_policy"] = {k: data[k] for k in (
        "source_commit", "training_dataset", "seed", "demonstrations", "training_scenarios",
        "training_families", "features", "classes")}
    state["bc_policy"]["checkpoint_sha256"] = policy.sha256
    state["published_benchmark"] = state.pop("original_benchmark",
                                            state.get("published_benchmark"))
    state["trials"] = [t for t in state["trials"] if not selected or t["trial"] in selected]
    source = {t["trial"]: t["methods"] for t in reference_manifest["trials"]}
    for trial in state["trials"]:
        trial.pop("original_methods", None)
        references = list(source[trial["trial"]].values())
        cups = [base.read_json(reference / row["cups_config"]) for row in references
                if row.get("cups_config") and (reference / row["cups_config"]).is_file()]
        volumes = {row["initial_volume_ml"] for row in references if row.get("initial_volume_ml") is not None}
        if not cups or any(other != cups[0] for other in cups[1:]) or len(volumes) > 1:
            raise ValueError(f"Missing or unpaired archived configuration for trial {trial['trial']}")
        trial["reference_cups"] = cups[0]
        trial["reference_initial_volume_ml"] = next(iter(volumes), None)
        result = {"status": "pending"}
        trial["methods"] = {"bc": result}
        trial["bc_training_family"] = trial["family"] in data["training_families"]
        trial["bc_exact_training_profile"] = trial["profile_hash"] in data["training_profile_hashes"]
        try:
            action = policy.predict(trial)
            action["width_feasible"] = action["local_width_m"] <= state["model"]["max_local_diameter_m"]
            trial["bc_action"] = action
            result["grasp_height_m"] = action["grasp_height_m"]
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            result.update(status="complete", drake_success=None, sph_status="blocked",
                          failure_stage="inference", failure_code="bc_inference_error", failure_reason=str(exc))
    return state, settings


def write_results(output, state):
    base.atomic_json(output / "trials.json", state)
    fields = ("trial", "family", "geometry_split", "seed", "bc_training_family",
              "bc_exact_training_profile", "status", "grasp_height_m", "drake_success",
              *base.DRAKE_STAGES, "sph_status", "sph_particle_spacing_m", "sph_timeout_s",
              "sph_runtime_s", "overall_efficiency_percent", *base.VOLUME_FIELDS,
              "failure_code", "failure_reason", "source_trajectory", "sph_report")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    trials = state["trials"]
    for trial in trials:
        row = trial["methods"]["bc"]
        writer.writerow({k: row.get(k, trial.get(k)) for k in fields})
    base.atomic_text(output / "trials.csv", stream.getvalue())
    results = [t["methods"]["bc"] for t in trials]
    base.atomic_json(output / "summary.json", {
        "bc_policy": state["bc_policy"],
        "progress": dict(Counter(r["status"] for r in results)),
        **summarize_method(results),
    })


def benchmark(reference, output, *, stage, resume=False, selected=(), checkpoint=CHECKPOINT):
    if output.resolve().is_relative_to(reference.resolve()):
        raise ValueError("The BC output must be separate from the reference experiment")
    if resume:
        state = base.read_json(output / "trials.json")
        settings = base.Settings(**state["settings"])
        archived = state["published_benchmark"]["manifest_sha256"]
        if sha256((reference / "trials.json").read_bytes()).hexdigest() != archived:
            raise ValueError("Reference manifest differs from the frozen BC input")
        if selected and not set(selected) <= {t["trial"] for t in state["trials"]}:
            raise ValueError("Requested trials are absent from the frozen checkpoint")
    else:
        if stage != "drake":
            raise ValueError("Start with --drake-only")
        if output.exists() and any(output.iterdir()):
            raise ValueError("Use a new or empty BC output directory, or --resume")
        state, settings = new_state(reference, checkpoint, selected)
        output.mkdir(parents=True, exist_ok=True)
        write_results(output, state)

    if stage == "sph" and state.get("sph_protocol") != base.FAST_PROTOCOL:
        base.prepare_fast_resume(output, state)
        for trial in state["trials"]:
            row = trial["methods"]["bc"]
            preferred = trial["original_sph_spacing_m"]
            if preferred is not None and row.get("sph_particle_spacing_m", preferred) != preferred:
                raise ValueError(f"Trial {trial['trial']} cannot use the archived pair resolution")
        state["sph_protocol"] = base.FAST_PROTOCOL
        write_results(output, state)

    for trial in state["trials"]:
        row = trial["methods"]["bc"]
        if selected and trial["trial"] not in selected:
            continue
        if row["status"] != ("pending" if stage == "drake" else "drake_complete"):
            continue
        pair = output / f"trial_{trial['trial']:03d}"
        pair.mkdir(exist_ok=True)
        profile = pair / "profile.json"
        if stage == "drake":
            base.atomic_json(profile, {k: trial[k] for k in PROFILE_FIELDS})
        base.run_stage(output, state, trial, "bc", settings, profile, pair / "bc", stage,
                       write_checkpoint=write_results)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trial", type=int, choices=range(1, 41), action="append", default=[],
                        metavar="1..40", help="Select a smoke subset. Omit for all 40.")
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--drake-only", action="store_true")
    mode.add_argument("--sph", action="store_true")
    args = parser.parse_args()
    try:
        benchmark(args.reference, args.output, stage="drake" if args.drake_only else "sph",
                  resume=args.resume, selected=args.trial)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
