"""Verify the completed local archives and write the portable BC and combined data."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_behavior_cloning import combined, METRICS

METHODS = ("ml", "bc", "manual")
LOCAL_FIELDS = ("drake_attempt", "sph_attempt", "drake_log", "sph_log",
                "source_trajectory", "station_motion", "cups_config", "vessel_geometry", "sph_report")
VOLUMES = ("initial_volume_ml", "received_volume_ml", "spilled_volume_ml", "source_volume_ml",
           "unresolved_airborne_volume_ml", "dispensed_volume_ml")


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_group(rows, report, seed):
    from math import comb

    by_method = {m: {int(r["trial"]): r for r in rows if r["grasp_mode"] == m} for m in METHODS}
    for method, cases in by_method.items():
        r = report["methods"][method]
        group = list(cases.values())
        assert sum(c["drake_success"] == "True" for c in group) == r["manipulation_success"]
        assert sum(c["drake_success"] == "False" for c in group) == r["manipulation_failures"]
        assert sum(c["sph_status"] == "succeeded" for c in group) == r["sph_completed"]
        assert sum(c["failure_code"] == "sph_timeout" for c in group) == r["sph_timeouts"]
        assert sum(c["sph_status"] == "succeeded" and float(c["dispensed_volume_ml"]) == 0
                   for c in group) == r["zero_dispense"]
        for key in METRICS:
            xs = [float(c[key]) for c in group if c[key] != ""]
            assert len(xs) == r[key]["n"]
            if xs:
                for name, fn in (("mean", statistics.mean), ("median", statistics.median),
                                 ("population_stddev", statistics.pstdev)):
                    assert np.isclose(fn(xs), r[key][name], rtol=1e-12, atol=1e-12)
        received, spilled = (sum(float(c[k]) for c in group if c[k])
                             for k in ("received_volume_ml", "spilled_volume_ml"))
        assert np.isclose(100 * received / (received + spilled), r["pooled_volumetric_efficiency"]["percent"])
    for comparison, result in report["comparisons"].items():
        left, right = map(by_method.__getitem__, comparison.split("_vs_"))
        pairs = [(left[i], right[i]) for i in sorted(left.keys() & right.keys())]
        discord = [sum((a["drake_success"], b["drake_success"]) == pair for a, b in pairs)
                   for pair in (("True", "False"), ("False", "True"))]
        n = sum(discord)
        p = min(1., 2 * sum(comb(n, k) for k in range(min(discord) + 1)) / 2**n)
        assert p == result["manipulation"]["mcnemar_exact_p"]
        for key, metric in result["differences"].items():
            vals = np.array([float(a[key]) - float(b[key]) for a, b in pairs if a[key] and b[key]])
            assert len(vals) == metric["count"]
            if vals.size:
                rng = np.random.default_rng(seed)
                simulated = rng.choice(vals, (10000, len(vals)), replace=True).mean(axis=1)
                assert np.isclose(vals.mean(), metric["mean"])
                np.testing.assert_allclose(np.quantile(simulated, [.025, .975]), metric["bootstrap_95_ci"])


def build(rf_root, bc_root, output):
    rf, bc = [load(root / "trials.json") for root in (rf_root, bc_root)]
    assert rf["settings"] == bc["settings"]
    assert (rf["settings"]["early_aim_offset_mm"], rf["settings"]["aim_taper_start_s"]) == (20, 10)
    assert rf["sph_protocol"] == bc["sph_protocol"]
    assert len(rf["trials"]) == len(bc["trials"]) == 40
    checkpoint = Path(__file__).resolve().parents[1] / "models/behavior_cloning/kevin_logistic.json"
    assert bc["bc_policy"]["checkpoint_sha256"] == digest(checkpoint)
    assert bc["published_benchmark"]["manifest_sha256"] == digest(rf_root / "trials.json")
    archived = load(bc_root / "three_method_summary.json")
    assert combined(rf, bc) == archived
    for k, v in load(bc_root / "summary.json").items():
        if k not in ("progress", "bc_policy"):
            assert v == archived["methods"]["bc"][k], k

    rf_csv, bc_csv = read_csv(rf_root / "trials.csv"), read_csv(bc_root / "trials.csv")
    assert len(rf_csv) == 80 and len(bc_csv) == 40
    for row in bc_csv:
        row["grasp_mode"] = "bc"
    csv_by_id = {(int(r["trial"]), r["grasp_mode"]): r for r in rf_csv + bc_csv}
    assert len(csv_by_id) == 120
    spacing = {m: Counter() for m in METHODS}
    timeouts = {m: [] for m in METHODS}
    scene_configuration = {}
    sph_reports = 0
    unresolved_reports = 0
    for old, new in zip(rf["trials"], bc["trials"], strict=True):
        for key in ("trial", "geometry_id", "profile_hash", "family", "geometry_split", "normalized_height_radius_m",
                    "seed", "source_x_m", "source_y_m", "position_index", "height_m", "mass_kg", "radius_scale",
                    "fill_fraction", "wall_m", "floor_m", "particle_spacing_m"):
            assert old[key] == new[key], (old["trial"], key)
        pair_spacings = set()
        reference_pose = None
        for method, r in {**old["methods"], **new["methods"]}.items():
            root = bc_root if method == "bc" else rf_root
            row = csv_by_id[old["trial"], method]
            assert r["status"] == row["status"] == "complete"
            for k in ("drake_success", "sph_status", "failure_code"):
                assert (str(r.get(k)) if r.get(k) is not None else "") == row[k]
            for k in (*METRICS, *VOLUMES):
                value = r.get(k)
                assert value == (float(row[k]) if row[k] else None), (old["trial"], method, k)
            assert load(root / r["cups_config"]) == new["reference_cups"]
            geometry = load(root / r["vessel_geometry"])
            assert geometry["early_aim_offset_mm"] == 20 and geometry["aim_taper_start_s"] == 10
            with (root / r["source_trajectory"]).open(newline="") as f:
                pose = next(csv.DictReader(f))
            if reference_pose is None:
                reference_pose = pose
            assert pose == reference_pose, (old["trial"], method, "initial pose")
            d = r.get("sph_particle_spacing_m")
            if d is not None:
                pair_spacings.add(d)
                spacing[method][str(d)] += 1
                assert r["sph_timeout_s"] == (295 if d >= .005 else 1200)
            if r.get("failure_code") == "sph_timeout":
                timeouts[method].append({"trial": old["trial"], "particle_spacing_m": d, "timeout_s": r["sph_timeout_s"]})
            if r["sph_status"] == "succeeded":
                path = root / r["sph_report"]
                report = load(path)
                assert all(report[k] == r[k] for k in (*VOLUMES, "pouring_efficiency_percent"))
                received, spilled = report["received_volume_ml"], report["spilled_volume_ml"]
                assert np.isclose(sum(report[k] for k in VOLUMES[1:5]), report["initial_volume_ml"])
                assert np.isclose(report["total_particles"] * d**3 * 1e6, report["initial_volume_ml"])
                expected = 100 * received / (received + spilled) if received + spilled else None
                assert (report["pouring_efficiency_percent"] is None if expected is None
                        else np.isclose(expected, report["pouring_efficiency_percent"]))
                assert report["escape_retirement"]["enabled"] and report["requested_final_hold_duration_s"] == 1
                assert report["sph_start"]["requested"] == "auto"
                scene = load(path.parent / "scene/scene_animated.json")
                assert not scene["Configuration"]["enableVTKExport"]
                fingerprint = (scene["Configuration"], scene["Materials"])
                previous = scene_configuration.setdefault(d, fingerprint)
                assert fingerprint == previous, (old["trial"], method, d)
                sph_reports += 1
                unresolved_reports += bool(report["unresolved_airborne_volume_ml"])
        assert len(pair_spacings) <= 1, (old["trial"], pair_spacings)
    rows = [csv_by_id[i, m] for i in range(1, 41) for m in METHODS]
    seed = rf["settings"]["seed"]
    check_group(rows, archived, seed)
    for split in ("familiar", "held-out"):
        check_group([r for r in rows if r["geometry_split"] == split], archived["by_geometry_split"][split], seed)
    check_group([r for r in rows if int(r["trial"]) not in (2, 19, 30)],
                archived["excluding_calibration_trials"], seed)

    bc_dir = output / "behavior_cloning"
    bc.pop("published_benchmark")
    bc["reference_manifest"] = "../trials.json"
    bc["publication"] = {"version": 1, "source_sha256": {
        name: digest(bc_root / name) for name in ("trials.json", "trials.csv", "summary.json")}}
    for t in bc["trials"]:
        i = t["trial"]
        r = t["methods"]["bc"]
        rel = Path(f"trial_{i:03d}")
        save(bc_dir / rel / "profile.json", load(bc_root / rel / "profile.json"))
        for k in LOCAL_FIELDS:
            old = r.pop(k, None)
            if not old:
                continue
            path = bc_root / old
            if k == "source_trajectory":
                r["source_trajectory_sha256"] = digest(path)
                if i == 2:
                    target = rel / path.name
                    (bc_dir / target).write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
                    r[k] = target.as_posix()
                    r["published_source_trajectory_sha256"] = digest(bc_dir / target)
                continue
            if k in ("cups_config", "vessel_geometry", "sph_report") or (k == "station_motion" and i == 2):
                if path.is_file():
                    target = rel / path.name
                    obj = load(path)
                    if k == "sph_report":
                        obj.pop("output_dir", None)
                    save(bc_dir / target, obj)
                    r[k] = target.as_posix()
    for row in bc_csv:
        r = bc["trials"][int(row["trial"]) - 1]["methods"]["bc"]
        for k in ("source_trajectory", "sph_report"):
            row[k] = r.get(k, "")
    write_csv(bc_dir / "trials.csv", bc_csv)
    save(bc_dir / "trials.json", bc)
    save(bc_dir / "summary.json", load(bc_root / "summary.json"))

    comparison = output / "three_method"
    rf_portable = {(int(r["trial"]), r["grasp_mode"]): r for r in read_csv(output / "trials.csv")}
    shared_columns = ("height_m", "mass_kg", "radius_scale", "source_x_m", "source_y_m",
                      "wall_m", "floor_m", "fill_fraction", "particle_spacing_m",
                      "original_sph_spacing_m", "geometry_id", "profile_hash", "position_index")
    joined = []
    for row in rows:
        current = row.copy()
        portable = current if row["grasp_mode"] == "bc" else rf_portable[int(row["trial"]), row["grasp_mode"]]
        if row["grasp_mode"] == "bc":
            frozen = rf_portable[int(row["trial"]), "ml"]
            for k in shared_columns:
                current[k] = frozen[k]
        prefix = "../behavior_cloning/" if row["grasp_mode"] == "bc" else "../"
        for k in LOCAL_FIELDS:
            current.pop(k, None)
        for k in ("source_trajectory", "sph_report"):
            current[k] = prefix + portable[k] if portable.get(k) else ""
        joined.append(current)
    write_csv(comparison / "trials.csv", joined)
    assert combined(load(output / "trials.json"), bc) == archived
    save(comparison / "three_method_summary.json", archived)
    save(comparison / "reproducibility.json", {
        "archived_manifests_sha256": {"rf_fixed": digest(rf_root / "trials.json"),
                                      "bc": digest(bc_root / "trials.json"),
                                      "three_method_summary": digest(bc_root / "three_method_summary.json")},
        "portable_manifests": ["../trials.json", "../behavior_cloning/trials.json"],
        "checkpoint_sha256": digest(checkpoint), "bootstrap_seed": seed, "bootstrap_draws": 10000,
        "attempts_by_spacing_m": spacing, "timeouts": timeouts,
        "verified_sph_reports": sph_reports, "completed_reports_with_unresolved_volume": unresolved_reports,
        "verified_method_outcomes": len(rows),
    })
    print(f"Verified {len(rows)} outcomes, {sph_reports} SPH reports, and paired statistics")
    print("Attempted spacings:", spacing, "Timeouts:", timeouts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rf", required=True, type=Path)
    parser.add_argument("--bc", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/final_benchmark"))
    args = parser.parse_args()
    build(args.rf.resolve(), args.bc.resolve(), args.output.resolve())
