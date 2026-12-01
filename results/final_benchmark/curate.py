"""Verify the final archive and copy its portable publication subset."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
import statistics

import numpy as np


METHODS = ("ml", "manual")
DEVELOPMENT = {2, 19, 30}
METRICS = ("overall_efficiency_percent", "pouring_efficiency_percent", "received_volume_ml",
           "spilled_volume_ml", "source_volume_ml", "dispensed_volume_ml",
           "transfer_percent_of_initial")


def load(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def equal(x, y):
    if x is None or y is None:
        assert x is y, (x, y)
    else:
        assert math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-10), (x, y)


def verify_subset(rows, summary, seed):
    groups = {m: [r for r in rows if r["grasp_mode"] == m] for m in METHODS}
    for m, group in groups.items():
        result = summary["methods"][m]
        equal(statistics.mean(r["drake_success"] == "True" for r in group),
              result["drake_success_rate"])
        assert sum(r["failure_code"] == "sph_timeout" for r in group) == result["sph_timeouts"]
        assert sum(r["sph_status"] in ("succeeded", "failed") for r in group) == result["sph_attempted"]
        for name in METRICS[:-1]:
            vals = [float(r[name]) for r in group if r[name]]
            for key, fun in (("mean", statistics.mean), ("median", statistics.median),
                             ("population_stddev", statistics.pstdev)):
                equal(fun(vals) if vals else None, result[name][key])
        received = sum(float(r["received_volume_ml"]) for r in group if r["received_volume_ml"])
        spilled = sum(float(r["spilled_volume_ml"]) for r in group if r["spilled_volume_ml"])
        equal(100 * received / (received + spilled) if received + spilled else None,
              result["pooled_volumetric_efficiency"]["percent"])

    pairs = [(left, right) for left, right in zip(*groups.values(), strict=True)]
    for a, b in pairs:
        assert a["trial"] == b["trial"]
    b = sum((a["drake_success"], b["drake_success"]) == ("True", "False") for a, b in pairs)
    c = sum((a["drake_success"], b["drake_success"]) == ("False", "True") for a, b in pairs)
    equal(min(1., 2 * sum(math.comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b+c)),
          summary["paired_success"]["drake_success"]["mcnemar_exact_p"])
    for key, paired in summary["paired_performance"].items():
        differences = [(int(a["trial"]), float(a[key]) - float(b[key]))
                       for a, b in pairs if a[key] and b[key]]
        assert paired["count"] == len(differences)
        for row, (trial, delta) in zip(paired["by_trial"], differences, strict=True):
            assert row["trial"] == trial
            equal(row["ml_minus_baseline"], delta)
        if differences:
            vals = np.array([d for _, d in differences])
            equal(vals.mean(), paired["mean"])
            rng = np.random.default_rng(seed)
            samples = rng.choice(vals, size=(10000, len(vals)), replace=True).mean(axis=1)
            for x, y in zip(np.quantile(samples, [.025, .975]), paired["bootstrap_95_ci"], strict=True):
                equal(x, y)


def curate(source, output):
    source, output = source.resolve(), output.resolve()
    if source == output:
        raise ValueError("Use a separate publication directory")
    state, summary = (load(source / f"{name}.json") for name in ("trials", "summary"))
    with (source / "trials.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    assert len(rows) == 80 and len(state["trials"]) == 40
    by_id = {(int(r["trial"]), r["grasp_mode"]): r for r in rows}
    assert len(by_id) == 80
    report_count = 0
    ignored_paths = ("drake_attempt", "station_motion", "drake_log", "sph_attempt", "sph_log")
    for trial in state["trials"]:
        trial.pop("original_methods", None)
        pair = Path(f"trial_{trial['trial']:03d}")
        profile = output / pair / "profile.json"
        profile.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / pair / profile.name, profile)
        data = load(profile)
        for key, value in data.items():
            assert trial[key] == value
        for method, result in trial["methods"].items():
            row = by_id[trial["trial"], method]
            for key in ("status", "drake_success", "sph_status"):
                assert row[key] == str(result[key])
            for key in METRICS:
                expected = 0. if key == "overall_efficiency_percent" and not result["drake_success"] else result.get(key)
                equal(float(row[key]) if row[key] else None, expected)
            showcase = (trial["trial"], method) == (2, "ml")
            for field in ignored_paths:
                if field != "station_motion" or not showcase:
                    result.pop(field, None)
            case = pair / method
            for key in ("cups_config", "vessel_geometry", "source_trajectory", "sph_report", "station_motion"):
                old = result.pop(key, None)
                if not old or not (source / old).is_file():
                    continue
                old = source / old
                relative = case / old.name
                if key == "source_trajectory":
                    result["source_trajectory_sha256"] = sha256(old.read_bytes()).hexdigest()
                    if not showcase:
                        continue
                if key == "sph_report":
                    report = load(old)
                    for field in (*METRICS[1:], "initial_volume_ml", "unresolved_airborne_volume_ml"):
                        equal(report[field], result[field])
                    r, s, air = (report[f] for f in ("received_volume_ml", "spilled_volume_ml",
                                                     "unresolved_airborne_volume_ml"))
                    equal(r + s + air, report["dispensed_volume_ml"])
                    equal(r + s + air + report["source_volume_ml"], report["initial_volume_ml"])
                    equal(100 * r / (r + s) if r + s else None, report["pouring_efficiency_percent"])
                    equal(report["total_particles"] * report["particle_spacing_m"] ** 3 * 1e6,
                          report["initial_volume_ml"])
                    report_count += 1
                    report.pop("output_dir", None)
                    write(output / relative, report)
                else:
                    (output / relative).parent.mkdir(parents=True, exist_ok=True)
                    if key == "source_trajectory":
                        portable = old.read_bytes().replace(b"\r\n", b"\n")
                        (output / relative).write_bytes(portable)
                        result["published_source_trajectory_sha256"] = sha256(portable).hexdigest()
                    else:
                        shutil.copyfile(old, output / relative)
                result[key] = relative.as_posix()
            for key in ("source_trajectory", "sph_report"):
                row[key] = result.get(key, "")
    seed = state["settings"]["seed"]
    verify_subset(rows, summary, seed)
    for split, group in summary["by_geometry_split"].items():
        verify_subset([r for r in rows if r["geometry_split"] == split], group, seed)
    for family, group in summary["by_family"].items():
        verify_subset([r for r in rows if r["family"] == family], group, seed)
    verify_subset([r for r in rows if int(r["trial"]) not in DEVELOPMENT],
                  summary["excluding_calibration_trials"], seed)
    hashes = {name: sha256((source / name).read_bytes()).hexdigest()
              for name in ("trials.csv", "trials.json", "summary.json")}
    for document in (state, summary):
        document.pop("original_benchmark", None)
        document.pop("original_vs_calibrated", None)
        document["publication"] = {"version": 1, "source_sha256": hashes}
    summary["excluding_calibration_trials"].pop("original_vs_calibrated", None)
    for trial in summary["calibration_trials"]:
        for method in trial["methods"].values():
            method.pop("original", None)
    fields = [key for key in fields if key not in ignored_paths]
    with (output / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, document in (("trials", state), ("summary", summary)):
        write(output / f"{name}.json", document)
    for path in output.rglob("*.json"):
        assert not re.search(r'/home/|grasp_transfer_40_uiLisD', path.read_text()), path
    print(f"Verified {len(rows)} rows and {report_count} SPH reports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    curate(args.source, args.output)
