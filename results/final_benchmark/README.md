# Final calibrated benchmark data

The publication includes **120 outcomes** from 40 matched configurations.
This directory holds the calibrated RF/fixed-height reference. The
[BC data](behavior_cloning/README.md) and [three-method comparison and figures](three_method/README.md)
complete the dataset. See the [experiment](../../docs/THREE_METHOD_BENCHMARK.md).

This directory contains the final 40 paired vessel configurations and 80
Drake attempts. Each pair compares the upstream frozen ML grasp choice against
a fixed 90 mm grasp, using the same calibrated pouring path. Start with the
[experiment and statistics](../../docs/FINAL_BENCHMARK.md) or the
[reproduction commands](../../README.md#reproduce-the-40-pair-benchmark).

- [trials.csv](trials.csv) contains one row per method and configuration. An
  empty cell indicates a missing or undefined metric, while numeric zero is a
  measured zero or the prescribed overall score for a physical failure.
- [summary.json](summary.json) contains per-method, paired, geometry split
  and family statistics. It includes development Trials 2, 19 and 30
  separately and an analysis excluding those trials.
- [trials.json](trials.json) contains the final manifest, frozen choices and
  candidate features, random seeds, actual per-method resolution, pose and
  flow provenance. `--from-benchmark results/final_benchmark` seeds a new run
  from this manifest without retraining.
- Each `trial_NNN/profile.json` is the frozen sampled geometry used by the Drake
  command. The `ml/` and `manual/` directories contain their cup and vessel
  configuration files and a compact spill report when SPH completed.
- [Trial 2 ML](trial_002/ml) includes one measured trajectory for replay and its
  station-motion metadata for Meshcat. The other measured trajectories can
  be regenerated. Their hashes appear in the manifest where available.

## Publication transformations

The source archive is preserved locally. [curate.py](curate.py) copied the
profiles and configurations unchanged and localized retained paths relative
to this directory. It removed attempt paths, logs, unpublished trajectory
pointers, archived spill report output paths, and prior-experiment comparison
records. In the CSV, trajectory/report locations are relative if shipped,
otherwise blank. Numeric fields, nulls, model provenance, timing,
classifications and published final-run statistics retain their saved values.
The published CSV files use LF line endings. The manifest records both the
archive hash and the published hash for the retained trajectory. A hash of
each source CSV/JSON file is in the publication metadata. The curator
checks CSV–manifest consistency, matches all 59 spill reports, verifies volume
conservation, and independently recomputes the method and paired statistics.

## Figures

Regenerate all PNG and vector PDF files from the curated CSV and JSON.

```bash
.venv/bin/python results/final_benchmark/plot_results.py
```

| Figure | PNG | PDF |
|---|---|---|
| Manipulation success, Wilson 95% intervals | [PNG](figures/01_manipulation_success.png) | [PDF](figures/01_manipulation_success.pdf) |
| Failure-adjusted efficiency | [PNG](figures/02_overall_efficiency_percent.png) | [PDF](figures/02_overall_efficiency_percent.pdf) |
| Conditional efficiency | [PNG](figures/03_pouring_efficiency_percent.png) | [PDF](figures/03_pouring_efficiency_percent.pdf) |
| Familiar and held-out splits | [PNG](figures/04_geometry_split.png) | [PDF](figures/04_geometry_split.pdf) |
| Mean liquid volumes | [PNG](figures/05_liquid_volumes.png) | [PDF](figures/05_liquid_volumes.pdf) |
| Individual paired efficiencies | [PNG](figures/06_paired_trials.png) | [PDF](figures/06_paired_trials.pdf) |
| Paired mean differences, bootstrap 95% intervals | [PNG](figures/07_paired_confidence_intervals.png) | [PDF](figures/07_paired_confidence_intervals.pdf) |
| Simulation outcomes | [PNG](figures/08_outcome_counts.png) | [PDF](figures/08_outcome_counts.pdf) |
