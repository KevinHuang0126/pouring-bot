# Three-method comparison

- [trials.csv](trials.csv) joins all 120 method outcomes on the original trial
  number. `ml` denotes random forest, `bc` behavior cloning and `manual`
  the fixed 90 mm grasp. Shared BC geometry fields are copied from the
  verified reference configuration. Published paths resolve from this
  directory.
- [three_method_summary.json](three_method_summary.json) contains the method,
  split and calibration-exclusion summaries and all matched comparisons.
- [reproducibility.json](reproducibility.json) records archive and model hashes,
  particle-spacing counts, timeouts and bootstrap settings.
- The [source archive curator](../../../scripts/publish_three_method_results.py)
  cross-checks measured results against the CSV and manifests before producing
  the portable data. [Reproduction commands](../../../README.md#regenerate-published-analysis-and-figures)
  regenerate the combined summary and figures from these published files.

## Trial columns

| Column family | Meaning |
|---|---|
| `trial`, `geometry_id`, `profile_hash`, `seed` | Frozen configuration and random seed |
| `family`, `geometry_split`, overlap flags | Original RF split and separate BC training-coverage flags |
| Dimensions, `source_x_m`, `source_y_m`, `fill_fraction` | Frozen source configuration. Full profile and receiver geometry are in the manifests and trial directories |
| `grasp_mode`, `grasp_height_m` | Grasp policy and selected height |
| `drake_success`, stage flags, `failure_code` | Manipulation outcome, stage checks and failure reason |
| `sph_status`, `sph_particle_spacing_m`, `sph_timeout_s` | Fluid outcome, actual solver spacing and applicable timeout |
| `initial_volume_ml`, `received_volume_ml`, `spilled_volume_ml`, `source_volume_ml`, `unresolved_airborne_volume_ml`, `dispensed_volume_ml` | Initial, received, confirmed spilled, remaining, unresolved and total dispensed liquid in mL |
| `pouring_efficiency_percent`, `overall_efficiency_percent`, `transfer_percent_of_initial` | Defined efficiency, failure-adjusted efficiency and fraction of initial liquid received, each in percent |

Blank fluid values represent unmeasured or undefined outcomes. Physical
manipulation failures have a zero overall score and blank fluid volumes.
A completed zero-dispense case has measured volumes and blank efficiency.
Timeouts retain their outcome and solver settings with missing fluid scores.
See the [full metric and statistical definitions](../../../docs/THREE_METHOD_BENCHMARK.md).

## Figures

| Figure | PNG | Vector PDF |
|---|---|---|
| Manipulation success | [PNG](figures/01_manipulation.png) | [PDF](figures/01_manipulation.pdf) |
| Overall and conditional efficiency | [PNG](figures/02_efficiency.png) | [PDF](figures/02_efficiency.pdf) |
| Pooled efficiency | [PNG](figures/03_pooled.png) | [PDF](figures/03_pooled.pdf) |
| Manipulation success by split | [PNG](figures/04_split_manipulation.png) | [PDF](figures/04_split_manipulation.pdf) |
| Efficiency by split | [PNG](figures/05_split_efficiency.png) | [PDF](figures/05_split_efficiency.pdf) |
| Mean liquid volumes | [PNG](figures/06_volumes.png) | [PDF](figures/06_volumes.pdf) |
| Individual trial efficiencies | [PNG](figures/07_trial_efficiency.png) | [PDF](figures/07_trial_efficiency.pdf) |
| Paired differences and 95% intervals | [PNG](figures/08_paired_intervals.png) | [PDF](figures/08_paired_intervals.pdf) |
| Outcome counts | [PNG](figures/09_outcomes.png) | [PDF](figures/09_outcomes.pdf) |
| Calibration exclusion sensitivity | [PNG](figures/10_calibration_sensitivity.png) | [PDF](figures/10_calibration_sensitivity.pdf) |
