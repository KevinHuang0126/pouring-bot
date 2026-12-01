import csv
import json
from pathlib import Path

from report_behavior_cloning import combined
from scripts.publish_three_method_results import check_group


RESULTS = Path(__file__).resolve().parents[1] / "results" / "final_benchmark"


def test_published_three_method_results():
    def read(path):
        return json.loads((RESULTS / path).read_text())

    report = read("three_method/three_method_summary.json")
    assert combined(read("trials.json"), read("behavior_cloning/trials.json")) == report
    with (RESULTS / "three_method/trials.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 120
    assert {(int(row["trial"]), row["grasp_mode"]) for row in rows} == {
        (trial, method) for trial in range(1, 41) for method in ("ml", "bc", "manual")
    }
    check_group(rows, report, read("three_method/reproducibility.json")["bootstrap_seed"])

    for row in rows:
        received = row["received_volume_ml"]
        efficiency = row["overall_efficiency_percent"]
        if row["drake_success"] == "False":
            assert not received and float(efficiency) == 0
        elif row["failure_code"] == "sph_timeout":
            assert not received and not efficiency
        elif float(row["dispensed_volume_ml"]) == 0:
            assert float(received) == 0 and not efficiency
