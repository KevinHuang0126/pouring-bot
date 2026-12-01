# Final three-method pouring benchmark

The random forest (RF) completed 36 of 40 manipulations, behavior cloning
(BC) completed 34, and fixed height completed 26. RF had the highest
manipulation success rate and mean failure-adjusted efficiency. The paired
intervals for failure-adjusted efficiency all include zero.

## Design and settings

There are 40 matched vessel configurations and 120 attempts. Twenty
configurations come from the original familiar-family split and twenty from
the held-out split. The archive checks confirmed matching sampled profiles,
dimensions, mass, wall, floor, requested fill, initial source pose, receiver
geometry and position within each configuration. Sampling seed was 84213.
RF chooses a height from frozen success predictions (training seed 93717),
BC chooses a height from frozen demonstration logits (seed 4210), and fixed
height uses 90 mm. Both learned models have no training examples from the
four held-out families. Three benchmark configurations informed a shared
trajectory correction during system development, so training holdout does
not imply independence from development.

All methods use common rigid-body Drake manipulation checks and the same
calibrated controller. It shifts the mouth toward the receiver by 20 mm,
ramps over 6.7–7.8 s of the tilt clock, and tapers over 10–11 s. This experiment
varies grasp selection. SPH measures flow by replaying each resulting measured
vessel trajectory. Restart and scoring endpoints depend on the measured motion.

| Attempted SPH spacing | RF | BC | Fixed height | Timeout cap |
|---|---:|---:|---:|---:|
| 6 mm | 22 | 22 | 15 | 295 s |
| 5 mm | 9 | 7 | 7 | 295 s |
| 4 mm | 4 | 4 | 3 | 1,200 s |
| 3.5 mm | 1 | 1 | 1 | 1,200 s |

Resolution matched within every configuration with more than one attempted
SPH replay. Counts differ because manipulation failures skip SPH. Completed
SPH scenes used the same native fluid and solver settings at each spacing.
The shared evaluator uses safe restart when its assumptions hold, a
motion-derived shortened endpoint, a 1 s settling hold, and height-based
retirement. RF timed out in Trials 13 and 14 at 5 mm. BC timed out in Trials
14 and 18 at 5 mm and Trial 39 at 3.5 mm. Fixed height timed out in Trial
14 at 5 mm. [Solver and trajectory details](SPH_SIMULATION.md)

## Metrics

Write $R$ for received, $S$ for confirmed spill, $L$ for source remainder,
$U$ for unresolved liquid, and $V_0$ for initialized volume. All volumes
are in mL. A successful manipulation passes the benchmark’s feasibility,
grasp, lift, transport and active-pour checks.

| Metric | Definition |
|---|---|
| Manipulation success | Successful attempts divided by attempts with a classified outcome |
| Pouring efficiency | $100R/(R+S)$ when $R+S>0$ |
| Conditional efficiency | Mean of defined per-trial efficiencies among completed SPH runs |
| Failure-adjusted overall efficiency | Mean of defined per-trial efficiencies plus zero scores for physical manipulation failures |
| Pooled volumetric efficiency | $100\sum R/(\sum R+\sum S)$ over completed SPH runs |
| Dispensed volume | $R+S+U=V_0-L$ |
| Transfer fraction | $100R/V_0$ |
| Remaining and spilled volumes | $L$ stays in the source. $S$ is the confirmed retired volume |

Timeouts, software or numerical failures, and undefined zero-dispense ratios
receive no efficiency score. A physical failure contributes an overall zero
with no measured liquid volumes. Zero-dispense runs contribute measured
volumes to volume summaries. All 90 completed runs had zero unresolved
liquid. Confirmed spill excludes the source remainder.

## Overall results

Efficiency summaries below show mean / median / population standard deviation.
Volume summaries use all completed SPH runs, including zero-dispense cases.

| Metric | Random forest | Behavior cloning | Fixed height |
|---|---:|---:|---:|
| Manipulation success | 36/40 (90%) | 34/40 (85%) | 26/40 (65%) |
| Physical failures | 4 | 6 | 14 |
| SPH attempted / completed / timed out | 36 / 34 / 2 | 34 / 31 / 3 | 26 / 25 / 1 |
| Zero-dispense runs | 2 | 3 | 1 |
| Overall efficiency (%) | 68.03 / 88.22 / 34.54 (n=36) | 59.31 / 65.98 / 38.58 (n=34) | 51.06 / 64.58 / 41.30 (n=38) |
| Conditional efficiency (%) | 76.53 / 90.94 / 26.29 (n=32) | 72.02 / 89.95 / 29.87 (n=28) | 80.84 / 86.45 / 17.10 (n=24) |
| Pooled efficiency | 81.23% (n=34) | 81.17% (n=31) | 83.83% (n=25) |
| Mean / median received (mL) | 56.44 / 57.67 (n=34) | 53.09 / 54.14 (n=31) | 66.92 / 54.65 (n=25) |
| Mean confirmed spill (mL) | 13.04 (n=34) | 12.32 (n=31) | 12.91 (n=25) |
| Mean source remainder (mL) | 28.12 (n=34) | 31.44 (n=31) | 21.28 (n=25) |
| Mean dispensed (mL) | 69.49 (n=34) | 65.41 (n=31) | 79.84 (n=25) |
| Mean transfer fraction | 56.53% (n=34) | 53.56% (n=31) | 64.99% (n=25) |

No inference, software or SPH numerical errors were recorded.

## Familiar and held-out results

| Split | Method | Manipulation | Completed / timeout / zero dispense | Overall mean (n) | Conditional mean (n) | Pooled efficiency (n) |
|---|---|---:|---:|---:|---:|---:|
| Familiar | RF | 17/20 | 17 / 0 / 2 | 72.11% (18) | 86.53% (15) | 86.68% (17) |
| Familiar | BC | 17/20 | 16 / 1 / 3 | 67.21% (16) | 82.72% (13) | 88.24% (16) |
| Familiar | Fixed | 9/20 | 9 / 0 / 1 | 38.69% (19) | 91.90% (8) | 91.60% (9) |
| Held-out | RF | 19/20 | 17 / 2 / 0 | 63.94% (18) | 67.70% (17) | 75.46% (17) |
| Held-out | BC | 17/20 | 15 / 2 / 0 | 52.29% (18) | 62.75% (15) | 73.86% (15) |
| Held-out | Fixed | 17/20 | 16 / 1 / 0 | 63.42% (19) | 75.31% (16) | 77.98% (16) |

## Paired comparisons

Manipulation uses an exact two-sided McNemar test, with all 40 pairs for
each contrast. Efficiency differences use only pairs with both
failure-adjusted scores available. The within-pair differences are
resampled with replacement 10,000 times using NumPy's default RNG
seeded at 84213 for each contrast. The 2.5th and 97.5th percentiles of
the bootstrap means give the interval. The tests and confidence intervals
are unadjusted for multiple comparisons.

| Contrast | Manipulation difference | Left-only / right-only success | McNemar p | Paired overall efficiency difference | 95% CI | Pairs |
|---|---:|---:|---:|---:|---:|---:|
| RF − fixed | +25 pp | 11 / 1 | 0.00635 | +11.68 pp | [−3.84, 27.71] pp | 35 |
| BC − fixed | +20 pp | 11 / 3 | 0.05737 | +7.63 pp | [−11.37, 26.55] pp | 34 |
| RF − BC | +5 pp | 4 / 2 | 0.68750 | +6.45 pp | [−6.58, 20.29] pp | 32 |

The analysis JSON stores BC minus RF, so that contrast's sign and interval
ends are reversed in this table. A paired mean difference is computed on
matched observations and can differ from subtracting the separate method
means. BC versus fixed did not meet the 5% manipulation significance
threshold. The three overall efficiency intervals include zero.

## Sensitivity analysis excluding development Trials 2, 19 and 30

| Metric | RF | BC | Fixed height |
|---|---:|---:|---:|
| Manipulation success | 33/37 | 31/37 | 23/37 |
| SPH completed / timeout / zero dispense | 31 / 2 / 2 | 28 / 3 / 3 | 22 / 1 / 1 |
| Overall mean | 66.65% (n=33) | 57.01% (n=31) | 48.72% (n=35) |
| Conditional mean | 75.85% (n=29) | 70.69% (n=25) | 81.20% (n=21) |
| Pooled efficiency | 80.98% (n=31) | 80.86% (n=28) | 84.23% (n=22) |

Paired overall differences were +12.33 pp for RF − fixed (32 pairs,
95% CI [−4.77, 30.11]), +7.90 pp for BC − fixed (31 pairs, [−12.58,
28.36]), and +7.12 pp for RF − BC (29 pairs, [−7.68, 22.20]).

## Interpretation

Learned grasp selection improved observed manipulation reliability.
RF reduced failures from 14 to 4 and BC reduced them to 6. BC was
competitive with RF, and RF led in both manipulation and mean overall
efficiency. Successful manipulation and effective fluid transfer are
distinct goals. The grasp policies were trained on grasp and manipulation
outcomes, without SPH fluid-efficiency targets. All three methods pooled
about 81–84% of resolved dispensed liquid into the receiver. Conditioning
on successful, scored pours selects different sets of vessel configurations
for each method. The fixed-height conditional mean reflects that selection
and should not be interpreted as the end-to-end mean.

SPH is a one-way numerical replay with variable particle resolution and
no physical experimental validation. Timeouts and completed zero-dispense
runs change the available sample for efficiency. The exclusion analysis
assesses one shared calibration on the non-development cases. It does not
remove all effects of prior system development on held-out families.

[Trial data, analysis and figures](../results/final_benchmark/README.md) ·
[BC model and reproduction](BEHAVIOR_CLONING.md)
