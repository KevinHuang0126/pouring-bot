import csv
import json
from pathlib import Path

import pytest

import benchmark_grasp_transfer as bench
from drake_trajectory_export import TrajectoryRecorder


def vary(profile, rng, severity):
    scale = rng.uniform(.96, 1.04)
    return [(z, r * scale) for z, r in profile]


PROFILES = (
    {"familiar": {"cylinder": [(0., .026), (1., .026)]},
     "held-out": {"funnel": [(0., .024), (1., .032)]}},
    {"familiar": (vary, .08), "held-out": (vary, .045)},
    set(), set(),
)


@pytest.fixture
def simulations(monkeypatch):
    monkeypatch.setattr(bench, "load_profiles", lambda: PROFILES)
    def freeze(trials):
        for trial in trials:
            trial["frozen_ml"] = {"grasp_height_m": .1}
            trial["manual_width_feasible"] = True
        return {}

    monkeypatch.setattr(bench, "freeze_predictions", freeze)
    calls = []
    failures = {}
    interrupt_after = set()

    def run_logged(script, args, log, *, timeout=None):
        if script == "run_ml_sph_pour.py":
            # --drake-only is a flag, and --grasp-height may follow it.
            def get(name):
                return args[args.index(name) + 1]

            method = get("--grasp-mode")
            run = Path(get("--output"))
            trial_id = run.parents[2].name
            calls.append((trial_id, method, "drake", list(args)))
            config = {
                "particle_radius": float(get("--particle-spacing")) / 2,
                "fill_fraction": float(get("--fill-fraction")),
            }
            package = run / "drake"
            package.mkdir(parents=True)
            failure = failures.get((trial_id, method))
            end = {"drake_time_s": 3., "target_mouth_xyz_m": [.65, .14, .46],
                   "target_axis_world": [1., 0., 0.]}
            if failure in ("no_pour", "slip"):
                end = None
            motion_failure = None
            if failure == "slip":
                motion_failure = {"reason": "slip_or_drop", "phase": "tilt",
                                  "position_error_m": .03, "orientation_error_deg": 2.}
            relative = {"relative_xyz_m": [0., 0., .1], "relative_rotation": [
                [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]}
            observations = {
                "grasp_ik_feasible": True,
                "closure": {**relative, "source_z_m": .25, "contacting_fingers": ["left"] if failure == "no_contact" else ["left", "right"]},
                "lift": {**relative, "source_z_m": .26 if failure == "pickup" else .40},
                "transport": {**relative, "source_z_m": .40},
            }
            if failure == "transport_shift":
                observations["transport"]["relative_xyz_m"] = [.04, 0., .1]
            bench.atomic_json(package / "station_motion.json", {
                "grasp_observations": observations,
                "initial_fill": {"initialized_particle_count": 10},
                "pour_pose": end,

                "pickup_success": failure != "pickup",
                "motion_completed": failure not in ("pickup", "slip", "no_pour", "abort"),
                "pour_end": None if failure == "abort" else end, "motion_failure": motion_failure,
            })
            bench.atomic_json(package / "cups.json", config)
            bench.atomic_json(package / "vessel_geometry.json", {
                "grasp_height_m": .10 if method == "ml" else float(get("--grasp-height")),
            })
            height = json.loads(Path(get("--profile-json")).read_text())["height_m"]
            c = 2**-.5
            rec = TrajectoryRecorder()
            rec.rows = [
                [1., "source", .5, -.05, .25, 1., 0., 0., 0.],
                [3., "source", .65 - height, .14, .46, c, 0., c, 0.],
                [5., "source", .65, .14, .25, 1., 0., 0., 0.],
            ]
            if failure == "upright":
                rec.rows[1][5:] = [1., 0., 0., 0.]
            rec.save(package / "source_trajectory.csv")
        else:
            def get(name):
                return args[args.index(name) + 1]

            package = Path(get("--station-export"))
            method = package.parents[2].name
            trial_id = package.parents[3].name
            calls.append((trial_id, method, "sph", list(args)))
            if failures.get((trial_id, method)) == "sph":
                raise bench.SphNumericalFailure("Solver error")
            fast = "--benchmark-fast" in args
            assert get("--end-drake-time") == (5. if fast else 3.)
            assert timeout == (bench.FAST_TIMEOUT_S if fast else None)
            assert get("--final-hold-duration") == bench.FINAL_HOLD_S
            config = bench.read_json(package / "cups.json")
            assert get("--particle-spacing") == (.006 if fast else 2 * config["particle_radius"])
            run = Path(get("--output"))
            run.mkdir(parents=True)
            receiver = 0 if failures.get((trial_id, method)) == "zero" else (7 if method == "ml" else 4)
            retire = "--retire-escaped" in args
            retired = 1 if retire else 0
            from evaluate_sph_spill import volume_metrics
            volumes = volume_metrics({"total_particles": 10, "in_source": 1, "in_receiver": receiver,
                                      "retired_particles": retired, "active_outside_both": 9 - receiver - retired},
                                     float(get("--particle-spacing"))**3 * 1e6)
            bench.atomic_json(run / "spill_report.json", {
                **volumes,
                "total_particles": 10, "in_receiver": receiver,
                "sph_start": {"requested": get("--sph-start-time"),
                              "initial_zero_fluid_velocity_assumption_used": get("--sph-start-time") == "auto"}, "sph_runtime_s": 4.5,
                "escape_retirement": {"enabled": retire},
                "active_particles": 10 - retired, "retired_particles": retired,
                "retired_volume_ml": volumes["spilled_volume_ml"] if fast else retired * .04, "active_outside_both": 9 - receiver - retired,
                "in_source": 1, "outside_both": 9 - receiver, "below_world_z_zero": 1,
                "particle_spacing_m": get("--particle-spacing"),
                "initial_fill": {"requested_fill_fraction": config["fill_fraction"],
                                 "initialized_particle_count": 10},
                "applied_drake_time_s": get("--end-drake-time"),
                "requested_final_hold_duration_s": get("--final-hold-duration"),
            })
        if (trial_id, method, script) in interrupt_after:
            raise KeyboardInterrupt

    monkeypatch.setattr(bench, "run_logged", run_logged)
    return calls, failures, interrupt_after


def test_randomized_trials_are_reproducible_and_paired(tmp_path, simulations):
    calls, _, _ = simulations
    settings = bench.Settings()
    expected = list(bench.sample_trials(settings, PROFILES))
    assert expected == list(bench.sample_trials(settings, PROFILES))
    assert len({trial["seed"] for trial in expected}) == 10
    assert len({trial["height_m"] for trial in expected}) == 10
    assert len({trial["mass_kg"] for trial in expected}) == 10
    assert len({trial["source_x_m"] for trial in expected}) == 2
    assert len({trial["fill_fraction"] for trial in expected}) == 10
    assert len({trial["geometry_id"] for trial in expected}) == 10
    bench.benchmark(tmp_path)
    summary = bench.read_json(tmp_path / "summary.json")
    assert summary["distinct_sampled_configurations"] == summary["distinct_sampled_geometries"] == 10

    assert all(item[2] == "drake" for item in calls[:20])
    assert all(item[2] == "sph" for item in calls[20:])
    for ml, manual in zip(calls[:20:2], calls[1:20:2]):
        flags = ("--profile-json", "--wall", "--floor", "--source-x", "--source-y",
                 "--fill-fraction", "--particle-spacing")
        for flag in flags:
            assert ml[3][ml[3].index(flag) + 1] == manual[3][manual[3].index(flag) + 1]
        assert "--grasp-height" not in ml[3]
        assert manual[3][manual[3].index("--grasp-height") + 1] == .09
    with (tmp_path / "trials.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 20


def test_physical_drake_failures_score_zero_and_numerical_failures_are_missing(tmp_path, simulations):
    calls, failures, _ = simulations
    failures.update({
        ("trial_001", "ml"): "pickup",
        ("trial_002", "manual"): "upright",
        ("trial_003", "ml"): "no_pour",
        ("trial_003", "manual"): "sph",
    })
    state = bench.benchmark(tmp_path, {"trials": 3, "fixed_grasp_height": .08})
    trials = state["trials"]
    for trial, method in ((1, "ml"), (2, "manual"), (3, "ml")):
        failure = trials[trial - 1]["methods"][method]
        assert not failure["drake_success"]
        assert failure["transfer_percent"] == 0
        assert failure["failure_reason"]
        assert failure["sph_status"] == "skipped" and failure["sph_success"] is None
        assert failure["failure_stage"] == "drake"
        assert not any(call[:3] == (f"trial_{trial:03d}", method, "sph") for call in calls)
    assert trials[0]["methods"]["ml"]["failure_code"] == "pickup_failure"
    assert trials[2]["methods"]["ml"]["failure_code"] == "incomplete_motion"
    assert trials[1]["methods"]["manual"]["failure_code"] == "invalid_endpoint"
    assert "missed target" in trials[1]["methods"]["manual"]["failure_reason"]
    sph_error = trials[2]["methods"]["manual"]
    assert sph_error["drake_success"] and not sph_error["sph_success"]
    assert sph_error["transfer_percent"] is None
    assert sph_error["failure_code"] == "sph_numerical_failure"
    assert sph_error["sph_status"] == "failed" and sph_error["failure_stage"] == "sph"
    success = trials[0]["methods"]["manual"]
    assert success["grasp_height_m"] == .08
    assert success["transfer_percent"] == 40.
    assert success["sph_status"] == "succeeded"
    assert success["initial_particle_count"] == 10
    assert success["sph_runtime_s"] == 4.5
    assert success["active_particles"] == 9
    assert success["retired_particles"] == 1
    assert success["retired_volume_ml"] == .04
    assert success["active_outside_both"] == 4
    assert (success["in_source"], success["outside_both"], success["below_world_z_zero"]) == (1, 5, 1)
    summary = bench.read_json(tmp_path / "summary.json")
    assert summary["methods"]["manual"]["transfer_percent"]["mean"] == pytest.approx(40. / 2)
    assert summary["methods"]["manual"]["drake_success_rate"] == pytest.approx(2 / 3)
    assert summary["methods"]["manual"]["sph_success_rate"] == pytest.approx(1 / 3)
    assert summary["methods"]["ml"]["transfer_percent"]["median"] == 0
    assert summary["methods"]["manual"]["transfer_percent_given_drake_success"]["mean"] == 40
    assert summary["methods"]["manual"]["sph_attempted"] == 2
    assert summary["methods"]["manual"]["sph_skipped_drake_failure"] == 1
    assert summary["methods"]["manual"]["sph_failures"] == 1
    assert summary["paired_ml_minus_baseline_pp_given_both_drake_success"]["count"] == 0
    assert summary["paired_ml_minus_baseline_pp"]["mean"] == 15
    assert [row["ml_minus_baseline_pp"] for row in summary["paired_ml_minus_baseline_pp"]["by_trial"]] == [
        -40., 70.,
    ]


def test_resume_recovers_completed_report_and_skips_completed_stages(tmp_path, simulations, monkeypatch):
    calls, _, interrupt_after = simulations
    interrupt_after.add(("trial_002", "ml", "evaluate_sph_spill.py"))
    with pytest.raises(KeyboardInterrupt):
        bench.benchmark(tmp_path, {"trials": 2, "seed": 42})
    saved = bench.read_json(tmp_path / "trials.json")
    assert saved["trials"][0]["methods"]["ml"]["status"] == "complete"
    assert saved["trials"][1]["methods"]["ml"]["status"] == "drake_complete"
    monkeypatch.setattr(bench, "load_profiles", lambda: pytest.fail("Resume sampled again"))
    with pytest.raises(ValueError, match="Resume options"):
        bench.benchmark(tmp_path, {"seed": 7}, resume=True)

    calls.clear()
    bench.benchmark(tmp_path, resume=True)
    assert [call[:3] for call in calls] == [("trial_002", "manual", "sph")]
    calls.clear()
    bench.benchmark(tmp_path, resume=True)
    assert not calls



@pytest.mark.parametrize("start", ["auto", "0"])
def test_start_mode_and_drake_conditional_pairs(tmp_path, simulations, start):
    calls, failures, _ = simulations
    failures.update({("trial_001", "ml"): "slip", ("trial_002", "ml"): "abort",
                     ("trial_003", "manual"): "zero"})
    state = bench.benchmark(tmp_path, {"trials": 3, "sph_start_time": start})
    for trial, code in zip(state["trials"], ("slip_or_drop", "incomplete_motion")):
        result = trial["methods"]["ml"]
        assert result["failure_code"] == code
        assert result["sph_status"] == "skipped"
        assert result["transfer_percent"] == 0
        assert (tmp_path / result["source_trajectory"]).exists()
    slip = state["trials"][0]["methods"]["ml"]["drake_status"]["motion_failure"]
    assert slip["position_error_m"] == .03
    assert all(call[1] == "manual" or call[0] == "trial_003"
               for call in calls if call[2] == "sph")
    for _, _, stage, args in calls:
        if stage == "sph":
            assert args[args.index("--sph-start-time") + 1] == start
    valid_zero = state["trials"][2]["methods"]["manual"]
    assert valid_zero["transfer_percent"] == 0 and valid_zero["sph_status"] == "succeeded"
    summary = bench.read_json(tmp_path / "summary.json")
    assert summary["settings"]["sph_start_time"] == start
    paired = summary["paired_ml_minus_baseline_pp_given_both_drake_success"]
    assert paired["mean"] == paired["median"] == 70
    assert paired["count"] == 1
    with pytest.raises(ValueError, match="Resume options"):
        bench.benchmark(tmp_path, {"sph_start_time": "0" if start == "auto" else "auto"}, resume=True)


def test_legacy_resume_rejects_without_modifying_manifest(tmp_path, simulations):
    bench.atomic_json(tmp_path / "trials.json", {"schema_version": 1, "shape_generator_commit": bench.SHASHA_COMMIT})
    original = (tmp_path / "trials.json").read_bytes()
    with pytest.raises(ValueError, match="manifest version"):
        bench.benchmark(tmp_path, resume=True)
    assert (tmp_path / "trials.json").read_bytes() == original
    assert not simulations[0]


def test_resume_reuses_saved_drake_export(tmp_path, simulations):
    calls, _, interrupt_after = simulations
    interrupt_after.add(("trial_001", "ml", "run_ml_sph_pour.py"))
    with pytest.raises(KeyboardInterrupt):
        bench.benchmark(tmp_path, {"trials": 1, "sph_start_time": "0"})

    calls.clear()
    state = bench.benchmark(tmp_path, resume=True)
    assert [call[1:3] for call in calls] == [("manual", "drake"), ("ml", "sph"), ("manual", "sph")]
    assert state["trials"][0]["methods"]["ml"]["drake_success"]


def test_resume_replaces_incompatible_sph_checkpoint(tmp_path, simulations):
    calls, _, interrupt_after = simulations
    interruption = ("trial_001", "ml", "evaluate_sph_spill.py")
    interrupt_after.add(interruption)
    with pytest.raises(KeyboardInterrupt):
        bench.benchmark(tmp_path, {"trials": 1, "sph_start_time": "0"})
    saved = bench.read_json(tmp_path / "trials.json")
    old_path = tmp_path / saved["trials"][0]["methods"]["ml"]["sph_report"]
    report = bench.read_json(old_path)
    report["sph_start"]["requested"] = "auto"
    bench.atomic_json(old_path, report)

    interrupt_after.remove(interruption)
    calls.clear()
    state = bench.benchmark(tmp_path, resume=True)
    assert [call[1:3] for call in calls] == [("ml", "sph"), ("manual", "sph")]
    assert bench.read_json(old_path)["sph_start"]["requested"] == "auto"
    result = state["trials"][0]["methods"]["ml"]
    assert result["sph_status"] == "succeeded"
    assert bench.read_json(tmp_path / result["sph_report"])["sph_start"]["requested"] == "0"


def test_drake_only_then_resume_without_fitting_again(tmp_path, simulations, monkeypatch):
    calls, _, _ = simulations
    bench.benchmark(tmp_path, {"trials": 2}, drake_only=True)
    assert [call[2] for call in calls] == ["drake"] * 4
    monkeypatch.setattr(bench, "freeze_predictions", lambda _: pytest.fail("Refit on resume"))
    calls.clear()
    bench.benchmark(tmp_path, {"sph_start_time": "0"}, resume=True)
    assert [call[2] for call in calls] == ["sph"] * 4


def test_upstream_holdout_balance_and_leakage():
    from collections import Counter

    inputs = bench.load_profiles()
    _, _, hashes, development = inputs
    trials = list(bench.sample_trials(bench.Settings(trials=40, seed=84213, balanced_families=True), inputs))
    assert Counter(trial["geometry_split"] for trial in trials) == {"familiar": 20, "held-out": 20}
    held_out = Counter(trial["family"] for trial in trials if trial["geometry_split"] == "held-out")
    assert held_out == dict.fromkeys(("hourglass", "stepped", "double_bulge", "collared"), 5)
    familiar = Counter(trial["family"] for trial in trials if trial["geometry_split"] == "familiar")
    assert len(familiar) == 9 and max(familiar.values()) - min(familiar.values()) == 1
    assert not (hashes | development).intersection(trial["profile_hash"] for trial in trials)
    for trial in trials:
        assert trial["training_family_overlap"] == (trial["geometry_split"] == "familiar")
    first = trials[0]
    blocked = (*inputs[:2], hashes | {first["profile_hash"]}, development)
    resampled = list(bench.sample_trials(bench.Settings(trials=40, seed=84213, balanced_families=True), blocked))
    assert resampled[0]["profile_hash"] != first["profile_hash"]
    assert resampled[0]["family"] == first["family"]


def test_frozen_model_fits_once_and_preserves_candidate_fields(monkeypatch):
    from collections import Counter
    from run_ml_sph_pour import select_grasp as upstream_select

    calls = Counter()
    real_fit = bench.fit_grasp_model

    def fit(*args):
        calls["fits"] += 1
        return real_fit(*args)

    trials = list(bench.sample_trials(bench.Settings(trials=4), bench.load_profiles()))
    for trial in trials:
        trial["fixed_grasp_fraction"] = .09 / trial["height_m"]
    expected = {trial["geometry_id"]: trial for trial in trials}

    def select(model, trainer, collector, transfer, geometry, profile, com):
        calls[id(model)] += 1
        trial = expected[geometry["geometry_id"]]
        assert geometry["radius_scale"] == trial["radius_scale"]
        assert geometry["position_index"] == trial["position_index"]
        assert profile == trial["normalized_height_radius_m"]
        return upstream_select(model, trainer, collector, transfer, geometry, profile, com)

    monkeypatch.setattr(bench, "fit_grasp_model", fit)
    monkeypatch.setattr(bench, "select_grasp", select)
    provenance = bench.freeze_predictions(trials)
    assert sorted(calls.values()) == [1, 4]
    assert provenance["seed"] == 93717
    assert provenance["upstream_learned_fixed_fraction"] == .73
    assert all(trial["frozen_ml"]["candidate_scores"] for trial in trials)


def test_paired_statistics_and_missing_pairs():
    pairs = [(True, False)] * 5 + [(True, True), (False, False), (None, True)]
    trials = [{"methods": {method: {"pickup": value} for method, value in zip(bench.METHODS, pair)}}
              for pair in pairs]
    assert bench.paired_success(trials, "pickup") == {
        "both_success": 1, "ml_only": 5, "manual_only": 0, "both_fail": 1,
        "missing_pairs": 1, "mcnemar_exact_p": .0625,
    }
    data = [{"trial": i, "ml_minus_baseline_pp": v} for i, v in enumerate((0., 10.))]
    assert bench.paired_transfer(data, 42)["bootstrap_95_ci_pp"] == [0., 10.]


def test_software_error_is_missing_and_blocks_sph(tmp_path, simulations, monkeypatch):
    monkeypatch.setattr(bench, "run_drake", lambda *args: (_ for _ in ()).throw(RuntimeError("broken")))
    state = bench.benchmark(tmp_path, {"trials": 1})
    for result in state["trials"][0]["methods"].values():
        assert result["failure_code"] == "drake_error"
        assert result["drake_success"] is result["transfer_percent"] is None
        assert result["sph_status"] == "blocked"
    assert not simulations[0]



def test_no_width_feasible_candidate_skips_drake_and_sph(tmp_path, simulations, monkeypatch):
    def freeze(trials):
        trials[0]["frozen_ml"] = {"grasp_height_m": None, "candidate_scores": []}
        trials[0]["manual_width_feasible"] = True
        return {}

    monkeypatch.setattr(bench, "freeze_predictions", freeze)
    state = bench.benchmark(tmp_path, {"trials": 1})
    result = state["trials"][0]["methods"]["ml"]
    assert result["failure_code"] == "no_width_feasible_grasp"
    assert result["feasible_grasp"] is False
    assert result["transfer_percent"] == 0
    assert [call[1:3] for call in simulations[0]] == [("manual", "drake"), ("manual", "sph")]



def test_closure_contact_and_transport_relative_pose(tmp_path, simulations):
    _, failures, _ = simulations
    failures[("trial_001", "ml")] = "no_contact"
    failures[("trial_001", "manual")] = "transport_shift"
    state = bench.benchmark(tmp_path, {"trials": 1}, drake_only=True)
    ml, manual = (state["trials"][0]["methods"][method] for method in bench.METHODS)
    assert ml["feasible_grasp"] and not ml["initial_grasp"] and not ml["pickup"]
    assert ml["failure_code"] == "initial_grasp_failure"
    assert manual["initial_grasp"] and manual["pickup"] and not manual["transport"]
    assert manual["sph_status"] == "skipped"



def test_fast_resume_pairs_geometry_skips_failures_and_never_runs_drake_again(tmp_path, simulations):
    calls, failures, _ = simulations
    failures[("trial_002", "manual")] = "pickup"
    settings = {"trials": 2, "fill_fraction_min": .25, "fill_fraction_max": .25}
    initial = bench.benchmark(tmp_path, settings, drake_only=True)
    assert initial["trials"][1]["methods"]["manual"]["drake_success"] is False
    drake_calls = len(calls)
    checkpoint = bench.benchmark(tmp_path, resume=True, resume_sph=True)
    assert {call[2] for call in calls[drake_calls:]} == {"sph"}
    assert len(calls) - drake_calls == 3
    assert checkpoint["sph_protocol"] == bench.FAST_PROTOCOL
    summary = bench.read_json(tmp_path / "summary.json")
    assert summary["paired_performance"]["overall_efficiency_percent"]["count"] == 2
    assert summary["paired_performance"]["pouring_efficiency_percent"]["count"] == 1
    rejected = checkpoint["trials"][1]["methods"]["manual"]
    assert rejected["sph_status"] == "skipped" and rejected.get("sph_attempt") is None
    before = len(calls)
    bench.benchmark(tmp_path, resume=True, resume_sph=True)
    assert len(calls) == before


def test_frozen_manifest_keeps_geometry_and_predictions_and_resets_outcomes(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    methods = {
        "ml": {"status": "complete", "grasp_height_m": .08, "drake_success": True,
               "sph_particle_spacing_m": .004, "received_volume_ml": 8., "spilled_volume_ml": 2.},
        "manual": {"status": "complete", "grasp_height_m": .09, "drake_success": False},
    }
    frozen_ml = {"grasp_height_m": .08, "score": .99}
    saved = dict(schema_version=bench.SCHEMA_VERSION, shape_generator_commit=bench.SHASHA_COMMIT,
                 settings={"trials": 40}, model={"seed": 4}, sph_protocol=bench.FAST_PROTOCOL,
                 trials=[dict(trial=i, frozen_ml=frozen_ml, methods=methods, fill_fraction=.42)
                         for i in range(1, 41)])
    bench.atomic_json(original / "trials.json", saved)
    state, settings = bench.frozen_benchmark(original)
    assert bench.read_json(original / "trials.json") == saved
    assert state["model"] == saved["model"] and "sph_protocol" not in state
    assert settings.early_aim_offset_mm == 20. and settings.aim_taper_start_s == 10.
    t = state["trials"][0]
    assert t["frozen_ml"] == frozen_ml and t["fill_fraction"] == .42
    assert t["methods"] == {m: {"status": "pending"} for m in bench.METHODS}
    assert t["original_sph_spacing_m"] == .004
    assert t["original_methods"]["ml"]["received_volume_ml"] == 8.
    assert bench.sph_timeout(.004) == 1200
    assert bench.sph_timeout(.005) == bench.sph_timeout(.006) == 295
    assert bench.pooled_efficiency([methods["ml"], methods["manual"]])["percent"] == 80.


def test_publication_manifest_reseeds_without_original_outcomes():
    source = bench.ROOT / "results" / "final_benchmark"
    state, settings = bench.frozen_benchmark(source)
    assert len(state["trials"]) == 40 and settings.trials == 40
    assert settings.early_aim_offset_mm == 20 and settings.aim_taper_start_s == 10
    assert "published_benchmark" in state and "original_benchmark" not in state
    assert all("original_methods" not in trial and
               all(row["status"] == "pending" for row in trial["methods"].values())
               for trial in state["trials"])
    report = bench.final_benchmark_report(state["trials"], settings.seed, compare_original=False)
    assert "original_vs_calibrated" not in report
    assert len(report["calibration_trials"]) == 3
