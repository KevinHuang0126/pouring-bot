# Pouring Bot

This project uses a simulated KUKA iiwa robot to test whether a learned grasp
selection policy improves the reliability of pouring across vessel shapes.
Drake executes the manipulation and records the vessel poses. SPlisHSPlasH
replays those poses with liquid particles to measure the fluid outcome.

## Final results

Each of 40 frozen vessel configurations was attempted with random forest (RF),
behavior cloning (BC), and a fixed 90 mm grasp.

| Metric | RF | BC | Fixed height |
|---|---:|---:|---:|
| Manipulation success | 36/40 (90%) | 34/40 (85%) | 26/40 (65%) |
| Failure-adjusted pouring efficiency | 68.03% (36) | 59.31% (34) | 51.06% (38) |
| Conditional pouring efficiency | 76.53% (32) | 72.02% (28) | 80.84% (24) |
| Pooled volumetric efficiency | 81.23% (34) | 81.17% (31) | 83.83% (25) |
| SPH timeouts | 2 | 3 | 1 |
| Zero-dispense completions | 2 | 3 | 1 |

Parentheses in the efficiency rows give the number of attempts in the metric.
RF achieved the highest manipulation success and failure-adjusted efficiency.
All paired 95% intervals for failure-adjusted efficiency differences include
zero.

[Three-method experiment](docs/THREE_METHOD_BENCHMARK.md) ·
[Data and figures](results/final_benchmark/README.md) ·
[Simulation architecture](docs/SPH_SIMULATION.md) ·
[Behavior cloning](docs/BEHAVIOR_CLONING.md)

## How it works

1. Generate a shared vessel geometry, fill and initial pose for each matched trial.
2. RF ranks candidate grasp heights by predicted stability. BC classifies the
   demonstrated grasp-height action from vessel features. The baseline selects
   a fixed **90 mm**. Drake executes and checks grasp, lift, transport and pour.
3. Export the measured pose of the source. Seed the hollow source vessel
   and replay the recorded motion in native SPH with a stationary receiver.
4. Count received, confirmed spilled, remaining and unresolved liquid.
   Pouring efficiency is received divided by received plus confirmed spill.

An initial simulation revealed that the early stream systematically undershot
the receiver. All three methods use the final shared 20 mm receiver-directed
correction, removed smoothly over 10–11 s on the tilt clock. The simplified
fluid model remains available, and the calibrated station path is selectable.
SPH is a one-way replay. It does not feed fluid forces back into Drake.

## Install on Linux or WSL

Check out `wyatt/behavior-cloning-benchmark` and run from the repository root.
Use a supported Linux Python 3.12–3.14 interpreter. The archived benchmark used
Python 3.14. Setup requires GitHub and PyPI access. Drake fetches its packaged
robot description dependencies on first use.

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake pkg-config python3-dev python3-venv \
  xorg-dev libgl1-mesa-dev libglu1-mesa-dev
bash scripts/setup_sph.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

The setup script installs [pinned Python dependencies](requirements.txt),
builds the pinned SPlisHSPlasH binding with the repository's patches, and
registers it in `.venv`. Set `PYTHON` to select your interpreter or
`BUILD_JOBS` to control compilation. Rerun setup after changing native
patches. An environment override for `PYTHONPATH` can take precedence over the
installed binding, so use a fresh shell for reproduction.

The published profiles, frozen ML scores and pinned generator support
regenerating the final Drake cases without a separate training checkout.
For prediction on new, unfrozen profiles, the original upstream training
and feature pipeline remains available via `git fetch origin shasha/ml-grasp-dataset`.
The originating commit and hashes are in the [published manifest](results/final_benchmark/trials.json).

## Replay one published simulation

The example reproduces the 6 mm SPH replay for the archived Trial 2 ML
trajectory. It writes local 30 FPS frames and launches looping Meshcat. Use
a new output directory for each run.

```bash
case=results/final_benchmark/trial_002/ml
out=sph_pouring_trial/public_trial_002_ml
end=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["requested_end_drake_time_s"])' "$case/spill_report.json")

.venv/bin/python evaluate_sph_spill.py \
  --station-export "$case" --output "$out" \
  --scene-dir sph_pouring_trial/station_cache \
  --particle-spacing 0.006 --sph-start-time auto \
  --end-drake-time "$end" --final-hold-duration 1 \
  --retire-escaped --export-fps 30

.venv/bin/python visualize_pour.py --fluid-output "$out" --station-export "$case"
```

Open the Meshcat URL printed by the viewer. The optional robot is reconstructed
from the measured vessel trajectory and post-lift grasp pose. Add
`--no-robot` for fluid and vessel playback. For headless scoring, replace
`--export-fps 30` with `--headless --benchmark-fast` and omit the viewer.

For a fresh Drake run of Trial 2 with the same saved grasp, use the frozen
profile. The 3.5 mm argument below is the original Drake export’s fill-lattice
setting. Use the actual 6 mm spacing when running SPH. A fixed-height recreation
uses `--grasp-mode manual --grasp-height 0.09` and a different output directory.

```bash
.venv/bin/python run_ml_sph_pour.py \
  --profile-json results/final_benchmark/trial_002/profile.json \
  --grasp-mode ml --wall 0.003 --floor 0.004 \
  --source-x 0.498 --source-y -0.057 --fill-fraction 0.25902422654406265 \
  --particle-spacing 0.0035 --early-aim-offset-mm 20 --aim-taper-start-s 10 \
  --headless --drake-only --output sph_pouring_trial/public_trial_002_drake
```

For regenerated fluid scoring use the new `drake/` export, with an endpoint
selected by the benchmark's recorded-tail rule. The complete benchmark driver
handles this automatically. The direct station runner accepts
`--early-aim-offset-mm 0` for the original path.

## Reproduce the 40-pair benchmark

The published dataset is read-only input. The first command creates a **new**
checkpoint and regenerates Drake trajectories. The second stage reads those
checkpoints and runs SPH serially. Physical manipulation failures skip SPH.
The actual particle spacing is shared within each pair and uses the recorded
resolution when seedable.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=sph_pouring_trial/final_reproduction
.venv/bin/python -u benchmark_grasp_transfer.py --output "$out" \
  --from-benchmark results/final_benchmark --drake-only \
  --early-aim-offset-mm 20 --aim-taper-start-s 10
```

Resume interrupted Drake, or run this command again to check its checkpoint:

```bash
.venv/bin/python -u benchmark_grasp_transfer.py --output "$out" --resume --drake-only
```

After Drake completes, start or resume SPH:

```bash
.venv/bin/python -u benchmark_grasp_transfer.py --output "$out" --resume --resume-sph
```

Run one driver per output directory. Progress prints the current trial and
method, and `trials.json` updates as attempts are checkpointed. `trials.csv`
and `summary.json` provide paired comparisons and the calibration-exclusion
analysis. The SPH limits are 295 s at 5 or 6 mm and 1,200 s below 5 mm.
Wall-clock timeouts and exact numerical outputs can vary across hosts.

## Run and resume behavior cloning

The BC benchmark runs only BC. A single case uses `--trial 2` on both
commands below and a dedicated output directory. The frozen policy selects
the grasp and the shared calibrated controller executes it. For all 40
configurations, omit the trial filter as shown.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ref=results/final_benchmark
bc=sph_pouring_trial/bc_reproduction
.venv/bin/python -u benchmark_behavior_cloning.py --reference "$ref" --output "$bc" --drake-only
.venv/bin/python -u benchmark_behavior_cloning.py --reference "$ref" --output "$bc" --resume --sph
```

For interrupted Drake, rerun its command with `--resume`. Use the same SPH
command to continue SPH. Follow progress in the terminal or inspect
`$bc/trials.json`. The [BC guide](docs/BEHAVIOR_CLONING.md#replay-and-compare)
includes replay commands for an arbitrary regenerated case. For the published
BC Trial 2, use `case=results/final_benchmark/behavior_cloning/trial_002`
and a distinct output directory in the [30 FPS Meshcat example](#replay-one-published-simulation).

## Regenerate published analysis and figures

These commands read the curated data and do not run Drake or SPH.

```bash
ref=results/final_benchmark
report=$(mktemp -d)
.venv/bin/python report_behavior_cloning.py --reference "$ref" \
  --bc "$ref/behavior_cloning" --output "$report/three_method_summary.json"
cmp "$report/three_method_summary.json" "$ref/three_method/three_method_summary.json"
.venv/bin/python "$ref/three_method/plot_results.py"
```

## Additional tools and contributors

- [SPH simulation and final calibration](docs/SPH_SIMULATION.md)
- [Native viscosity convergence](docs/VISCOSITY_COMPONENT_CONVERGENCE.md)
- [Replay, controls and diagnostics](docs/REPLAY_GUIDE.md)
- [Contributor workflow](CONTRIBUTING.md)
- Tests: `.venv/bin/python -m pytest -q`

| Contributor | Contributions |
|---|---|
| Shasha | Starter scene, workspace and manipulation controls, vessel generation and grasp learning |
| Kevin | Repository organization and collaboration, behavior cloning and initial ML optimization experiments |
| Wyatt | Fluid and physics modeling, SPH integration, benchmark and trajectory calibration |
