# Behavior cloning in the calibrated benchmark

Kevin's branch at commit 5e1fd34c147200472f48c0358c4852b6b4245afb
implements a **discrete cup-to-grasp policy**. Its output is a single finger
height fraction (0.33, 0.47, 0.60, 0.73 or 0.80) chosen before closure.
It outputs no joints, Cartesian commands or pouring trajectory. The offline
evaluation held out geometry indices or families and looked up the recorded
outcome for the predicted fraction. The existing demonstration videos are
illustrations of these fits.

There was no serialized trained estimator on the source branch. The checked-in
[portable checkpoint](../models/behavior_cloning/kevin_logistic.json) is a
one-time fit of the upstream StandardScaler and LogisticRegression
(LBFGS, L2 with C=1, intercept, tolerance 0.0001, max_iter=1000,
seed 4210, scikit-learn 1.9.1) to all 203 original successful
demonstrations across 86 geometry–position scenarios. The extraction drops
simulation errors, timeouts, missing summaries and missing upright metrics,
then uses successful stable actions as expert labels. Each successful
candidate contributes one row. The loss is multinomial cross-entropy.
The optional [export script](../scripts/freeze_bc_policy.py) checks the
reconstructed expert table against the archived table and verifies the
exported argmax against sklearn. No benchmark configuration or outcome is
used to fit a scaler or weights. The checkpoint SHA-256 is
`06b6a423c4581eec7bcb05b143beeebc82fd0f6b9f7ce04101cba415cde75e55`.
The fit uses the original expert corpus
and is distinct from Kevin's fold-specific estimators. See the
[archived training and evaluation code](../vendor/kevin/README.md).
The random forest evaluates candidate success separately. BC learns the
distribution of successful actions across its five classes.

Inference loads the JSON checkpoint by default. To reproduce the checkpoint
from the pinned upstream corpus in an installed environment, run:

```bash
git fetch origin kevin/behavior-cloning
.venv/bin/python scripts/freeze_bc_policy.py --repository . --output /tmp/kevin_logistic.json
```

The observation is height, mass, center-of-mass fraction, maximum diameter and
smooth profile radii at 0%, 20%, 40%, 60%, 80% and 100% of height. Features use
the original generator's center of mass and the original profile interpolation.
We apply the checkpoint mean and scale by feature, multiply by the coefficient
matrix, add the intercept, and choose the highest logit. No fill, pose,
outcome, or original ML prediction enters the policy. BC inference needs NumPy
and the existing pinned generator. Training reproduction also uses pandas,
scikit-learn and the upstream Git blobs.

Training contains nine families (cylinder, conical, flared rim, funnel, goblet,
inverted taper, round bottom, shouldered and waisted bottle). These cover the
20 original familiar-family configurations. The 20 original held-out cases
(hourglass, stepped, double bulge and collared) have no training-family
representation. The profile-hash audit found no exact match among the 40.
BC family membership and exact overlap are recorded separately since the
original split is defined by the ML experiment.

## Shared protocol

The BC driver copies the frozen configuration and leaves the reference results
in place. BC supplies the requested height to the existing Drake controller.
The common 76 mm width check is applied to the classifier's selected action
without re-ranking or a fallback. The station then handles approach, closure,
lift, transport, the shared 20 mm calibrated pour with the 10–11 s taper, and
recovery. This isolates grasp selection. Physical manipulation failures score
zero overall and skip SPH. Inference and software errors are missing scores
with distinct error codes.

For a successful attempt the benchmark computes the safe restart and shortened
scoring window from its measured trajectory. It checks the exported vessel
configuration against the archived one and uses the recorded pair spacing
where available. If neither baseline had an SPH spacing, the same method-
independent cavity and fill preflight determines spacing. The same corrected
solver, headless single-thread settings, retirement, one-second hold and
295/1200 s timeouts apply. See the [simulation details](SPH_SIMULATION.md).

## Run and monitor

Use the setup in the main README. Pick a new output directory. The local final
archive or the published directory can serve as the reference.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ref=results/final_benchmark
out=sph_pouring_trial/bc_reproduction
python=.venv/bin/python
"$python" -u benchmark_behavior_cloning.py --reference "$ref" --output "$out" --drake-only
"$python" -u benchmark_behavior_cloning.py --reference "$ref" --output "$out" --resume --sph
```

For interrupted Drake, add --resume to the Drake command. SPH uses the
same resume command for starting and continuing. The driver prints each
attempt as it starts and checkpoints trials.json and the CSV and JSON
summary. Run only one driver per output directory. Add --trial 2 --trial 19
to a **new** output for a two-configuration Drake smoke. The same trial
flag can limit a subsequent SPH resume to one archived success.

## Replay and compare

For a selected BC trial with a completed SPH report, use the stored measured
trajectory, resolution and endpoint for a separate 30 FPS replay.

```bash
trial=2
readarray -t info < <("$python" - "$out" "$trial" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
r = next(t for t in json.loads((out / "trials.json").read_text())["trials"]
         if t["trial"] == int(sys.argv[2]))["methods"]["bc"]
if r["sph_status"] != "succeeded":
    raise SystemExit("Choose a completed SPH attempt")
print((out / r["source_trajectory"]).parent)
print(r["sph_particle_spacing_m"])
print(r["sph_scoring_end_drake_time_s"])
PY
)
vis="$out/visual_$trial"
"$python" evaluate_sph_spill.py --station-export "${info[0]}" --output "$vis" \
  --particle-spacing "${info[1]}" --end-drake-time "${info[2]}" \
  --sph-start-time auto --final-hold-duration 1 --retire-escaped --export-fps 30
"$python" visualize_pour.py --fluid-output "$vis" --station-export "${info[0]}"
```

Generate the comparison in a separate command.

```bash
"$python" report_behavior_cloning.py --reference "$ref" --bc "$out" \
  --output "$out/three_method_summary.json"
```

The report joins the original trial IDs, supports incomplete BC runs, uses
metric-specific sample sizes and reports exact McNemar tests and paired
bootstrap intervals. It reports original-family splits and a separate
analysis excluding Trials 2, 19 and 30. The comparison does not impute
unmeasured volumes or assign zero to a numerical failure, timeout or an
undefined efficiency.
