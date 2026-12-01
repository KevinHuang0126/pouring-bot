import json

import numpy as np
import pytest

import benchmark_grasp_transfer as base
import benchmark_behavior_cloning as bench
from behavior_cloning import BehaviorClone, CHECKPOINT, FEATURES, cup_features
from report_behavior_cloning import combined


REFERENCE = base.ROOT / "results" / "final_benchmark"


def test_published_frozen_bc_actions_preserve_config_and_training_split():
    state, settings = bench.new_state(REFERENCE, CHECKPOINT, [])
    raw = base.read_json(REFERENCE / "trials.json")
    assert settings.early_aim_offset_mm == 20. and settings.aim_taper_start_s == 10.
    for t, saved in zip(state["trials"], raw["trials"], strict=True):
        assert t["trial"] == saved["trial"]
        assert all(t[k] == saved[k] for k in (*bench.PROFILE_FIELDS, "source_x_m", "source_y_m",
                                              "wall_m", "floor_m", "fill_fraction", "seed"))
        assert list(t["methods"]) == ["bc"]
        assert t["bc_training_family"] == (t["geometry_split"] == "familiar")
        assert not t["bc_exact_training_profile"]
        assert t["bc_action"]["width_feasible"]
        spacings = {r["sph_particle_spacing_m"] for r in saved["methods"].values()
                    if r.get("sph_particle_spacing_m") is not None}
        assert t["original_sph_spacing_m"] == next(iter(spacings), saved["original_sph_spacing_m"])
    assert state["trials"][1]["bc_action"]["fraction"] == .60
    assert state["trials"][18]["bc_action"]["fraction"] == .73


def test_policy_features_and_normalization_preserve_training_semantics(tmp_path):
    clone = BehaviorClone()
    t = {"height_m": .15, "mass_kg": .05, "normalized_height_radius_m": [[0., .03], [1., .03]]}
    observation = cup_features(t)
    assert list(observation) == list(FEATURES)
    np.testing.assert_allclose(list(observation.values()), [.15, .05, .5, .06, *([.03] * 6)])
    action = clone.predict(t)
    np.testing.assert_allclose(action["standardized_features"],
                               (np.array(list(observation.values())) - clone.mean) / clone.scale)
    assert sum(action["class_probabilities"].values()) == pytest.approx(1.)
    assert action["fraction"] == float(max(action["class_probabilities"], key=action["class_probabilities"].get))
    assert clone.predict({**t, "position_index": 99, "fill_fraction": .9}) == action
    invalid = tmp_path / "checkpoint.json"
    invalid.write_text(json.dumps({**clone.metadata, "scale": [0.] * 10}))
    with pytest.raises(ValueError, match="checkpoint"):
        BehaviorClone(invalid)


def test_combined_report_keeps_software_missing_and_physical_zero():
    state, _ = bench.new_state(REFERENCE, CHECKPOINT, [2, 19])
    a, b = state["trials"]
    a["methods"]["bc"] = dict(status="complete", drake_success=False, sph_status="skipped")
    b["methods"]["bc"] = dict(status="complete", drake_success=None, failure_code="bc_inference_error")
    result = combined(base.read_json(REFERENCE / "trials.json"), state)
    summary = result["methods"]["bc"]
    assert summary["manipulation_scored"] == 1 and summary["manipulation_failures"] == 1
    assert summary["bc_inference_errors"] == 1
    assert summary["overall_efficiency_percent"]["mean"] == 0.
    assert summary["pouring_efficiency_percent"]["n"] == summary["received_volume_ml"]["n"] == 0
    assert result["comparisons"]["bc_vs_ml"]["manipulation"]["missing_pairs"] == 39


def test_bc_resume_skips_completed_drake_attempt(monkeypatch, tmp_path):
    calls = []

    def fake_stage(output, state, trial, method, settings, profile, method_dir, stage, *, write_checkpoint):
        assert method == "bc" and stage == "drake"
        calls.append(trial["trial"])
        trial["methods"]["bc"].update(status="complete", drake_success=False, sph_status="skipped")
        write_checkpoint(output, state)

    monkeypatch.setattr(base, "run_stage", fake_stage)
    out = tmp_path / "bc"
    bench.benchmark(REFERENCE, out, stage="drake", selected=[2, 19])
    bench.benchmark(REFERENCE, out, stage="drake", resume=True)
    assert calls == [2, 19]
