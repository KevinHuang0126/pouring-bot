# Behavior cloning results

- [trials.csv](trials.csv) contains 40 method outcomes keyed by `trial`.
- [trials.json](trials.json) records frozen geometry, pose, fill, seeds, grasp
  decisions, solver settings, model provenance and method outcomes.
- [summary.json](summary.json) contains the BC aggregate and completion counts.
- Each `trial_NNN/` contains the sampled profile and the exported source and
  receiver geometry. Completed SPH cases include a compact spill report.
  [Trial 2](trial_002/) also contains the measured source trajectory and the
  Meshcat station-motion metadata.

Paths are relative to this directory. The publication normalized JSON formatting
and replay CSV line endings, omitted local logs and other trajectory pointers,
and removed the spill reports’ output directory. Recorded scores, nulls,
configuration values and archive checksums are retained. See the
[combined data dictionary](../three_method/README.md) and
[policy description](../../../docs/BEHAVIOR_CLONING.md).
