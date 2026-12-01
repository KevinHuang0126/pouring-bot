# Replay and diagnostic workflows

The main README shows the final measured replay. These entry points also
support controls and external trajectories. Keep local outputs under
`sph_pouring_trial/` and use new directories for each run.

## Fixed outflow control

```bash
control=sph_pouring_trial/control_120deg
.venv/bin/python station_sph_export.py --controlled "$control" --vessel test_tube
.venv/bin/python evaluate_sph_spill.py \
  --station-export "$control" --output "${control}_sph" --export-fps 30
.venv/bin/python visualize_pour.py --fluid-output "${control}_sph" --no-robot
```

## Alternate station export and manual replay

```bash
run=sph_pouring_trial/station_test_tube
.venv/bin/python visualize_station.py --vessel test_tube --export-dir "$run"
.venv/bin/python evaluate_sph_spill.py \
  --station-export "$run" --output "${run}_sph" --sph-start-time auto
```

For an external measured trajectory, pass `--trajectory PATH
--config PATH` to the evaluator. The configuration needs the matching source
and receiver dimensions or inner/outer profiles, receiver pose, fill fraction,
and particle radius. The attached trial cup configurations show the expected
JSON format. Prefer `--sph-start-time auto` for a validated stationary restart,
or `--sph-start-time 0` to include initial motion and slosh. Use
`--end-drake-time SECONDS --final-hold-duration SECONDS` for a fixed scoring
horizon. Set `--scene-dir PATH` to reuse generated volume maps. For a
minimal environment smoke test, pass `--duration 0.4 --headless` with
`--sph-start-time 0`.

The standard evaluator can emit detailed diagnostics with `--diagnostics`.
For per-particle trajectories and rim exits in a saved visual replay, see
[the investigation notes](WAISTED_BOTTLE_SPH_DIAGNOSTICS.md). Those earlier
engineering controls are separate from the final paper dataset.
