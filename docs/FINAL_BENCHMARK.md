# Calibrated RF and fixed-height benchmark

See the [final three-method benchmark](THREE_METHOD_BENCHMARK.md) for the
matched behavior-cloning results and combined analysis.

ML grasp selection improved manipulation success from **65% to 90%**. Mean
failure-adjusted pouring efficiency was **68.03% with ML** and **51.06% with
fixed height**, using the available per-method scores. The paired estimate was
**+11.68 percentage points** with a 95% interval of **−3.84 to +27.71**. This
benchmark supports a manipulation advantage, while the failure-adjusted
efficiency difference remains uncertain.

## Experimental design

The sample contains 40 vessel configurations, split between 20 familiar-family
and 20 held-out-family configurations. Each has one ML and one fixed-height
attempt, for 80 manipulations. Within a pair the profile, dimensions, mass,
initial pose and requested fill are shared. The ML method uses the frozen
upstream grasp-stability predictions. The baseline uses 90 mm. The sampled
geometry seed is 84213. The frozen model provenance, feature values, profiles
and hashes are in the [manifest](../results/final_benchmark/trials.json).

The familiar split contains cylinder, conical, flared rim, funnel, goblet,
inverted taper, round bottom, shouldered and waisted bottle. The held-out
split comprises hourglass, stepped, double bulge and collared, with five
configurations each. Held-out refers to the training-family split used when
the configurations were frozen.

The final trajectory applies the same receiver-directed 20 mm correction to
both methods. On the 10 s tilt clock it ramps in over 6.7–7.8 s and tapers
over 10.0–11.0 s in the fixed-angle hold. Trials 2, 19 and 30 informed this
calibration. The 37-configuration sensitivity analysis below excludes them.
Drake checks feasibility, finger contact, lift, grasp stability, transport
and the measured pour pose. The two fluid replays in a pair use the same
spacing when both run. See the [simulation pipeline](SPH_SIMULATION.md) for
motion and classification thresholds.

The fluid stage uses the saved pair resolution where available and seedable.
The fallback searches 6, 5, 4 and 3.5 mm from coarse to fine as needed for the
cavity and fill. Of the 62 attempted SPH replays, 37 used 6 mm, 16 used 5 mm,
7 used 4 mm and 2 used 3.5 mm. The cap is 295 s at 5 or 6 mm and 1,200 s below
5 mm. All three timeouts in this dataset were at 5 mm. SPH uses the safe
restart and shortened replay protocol with a fixed 1 s endpoint settling hold.

## Metrics and denominators

Let $V_0$ be initialized volume, $R$ receiver volume, $S$ confirmed spill,
$L$ source remainder and $U$ unresolved liquid. Units are mL.

| Metric | Definition and included observations |
|---|---|
| Manipulation success rate | Attempts passing all Drake checks divided by attempts with a classified outcome |
| Pouring efficiency | $100R/(R+S)$, defined when $R+S>0$ |
| Conditional pouring efficiency | Summary of defined efficiency among completed, scored SPH pours |
| Failure-adjusted overall efficiency | Per-attempt defined efficiency or zero for a physical Drake failure. Undefined efficiency, timeout and software/numerical errors are missing |
| Pooled volumetric efficiency | $100\sum R/(\sum R+\sum S)$ over measured SPH volumes, weighting by resolved dispensed volume |
| Received, spilled and remaining volumes | $R$, $S$ and $L$, measured from endpoint particle centers and retired-particle counts |
| Dispensed volume | $D=R+S+U=V_0-L$ |
| Transfer fraction | $100R/V_0$ on measured SPH replays |
| Confirmed spill fraction of dispensed volume | $100S/D$ when $D>0$. The unresolved fraction is reported separately |

Received, spill, source remainder and unresolved liquid partition the initial
volume. Physical failures have no measured volume. The raw CSV leaves
undefined ratios and unavailable measurements blank. Three completed SPH runs
dispensed zero liquid (ML Trials 4 and 8 and fixed-height Trial 7). All 59
completed SPH runs had zero unresolved volume. The three timeouts were ML Trial
13 and both attempts in Trial 14. No completed software or SPH numerical
failure is present in the final data.

## Overall results

Efficiency entries show **mean / median / population standard deviation**,
in percent. Volumes are in mL. The volume sample includes the completed
zero-dispense cases.

| Metric | ML | Fixed height |
|---|---:|---:|
| Manipulation success | 36/40 (90%) | 26/40 (65%) |
| Physical manipulation failures | 4 | 14 |
| SPH attempted / completed / timed out | 36 / 34 / 2 | 26 / 25 / 1 |
| Defined conditional efficiency | 76.53 / 90.94 / 26.29 (n=32) | 80.84 / 86.45 / 17.10 (n=24) |
| Failure-adjusted efficiency | 68.03 / 88.22 / 34.54 (n=36) | 51.06 / 64.58 / 41.30 (n=38) |
| Pooled volumetric efficiency | 81.23% (n=34) | 83.83% (n=25) |
| Mean received | 56.44 (n=34) | 66.92 (n=25) |
| Mean confirmed spill | 13.04 (n=34) | 12.91 (n=25) |
| Mean source remainder | 28.12 (n=34) | 21.28 (n=25) |
| Mean dispensed | 69.49 (n=34) | 79.84 (n=25) |
| Mean fraction of initial liquid transferred | 56.53% (n=34) | 64.99% (n=25) |

The two methods have different sets of completed SPH runs. Conditional and
pooled summaries describe those observed pours. The paired comparisons below
restrict the analysis to pairs in which both observations for a metric exist.

## Familiar and held-out results

| Split and method | Drake success | SPH completed / timed out | Failure-adjusted mean (n) | Conditional mean (n) | Pooled efficiency (n) | Mean received / spill (n) |
|---|---:|---:|---:|---:|---:|---:|
| Familiar, ML | 17/20 | 17 / 0 | 72.11% (18) | 86.53% (15) | 86.68% (17) | 61.94 / 9.52 (17) |
| Familiar, fixed | 9/20 | 9 / 0 | 38.69% (19) | 91.90% (8) | 91.60% (9) | 87.27 / 8.01 (9) |
| Held-out, ML | 19/20 | 17 / 2 | 63.94% (18) | 67.70% (17) | 75.46% (17) | 50.95 / 16.57 (17) |
| Held-out, fixed | 17/20 | 16 / 1 | 63.42% (19) | 75.31% (16) | 77.98% (16) | 55.48 / 15.67 (16) |

## Pairwise analysis

Differences are ML minus fixed height. Confidence intervals resample complete
pairs with replacement, using 10,000 draws, seed 84213 and the 2.5th and 97.5th
percentiles of the mean. The exact two-sided McNemar manipulation test uses the
11 ML-only and 1 fixed-only successes. Both succeeded in 25 pairs and both
failed in 3 pairs, giving **p=0.00635**. By split the exact p-values are
0.00781 (familiar) and 0.625 (held-out).

| Paired endpoint | Pairs | Mean difference | 95% confidence interval |
|---|---:|---:|---:|
| Failure-adjusted efficiency, all trials | 35 | +11.68 pp | [−3.84, +27.71] pp |
| Conditional efficiency, all trials | 23 | −8.75 pp | [−18.52, −0.52] pp |
| Received volume | 24 | −8.85 mL | [−18.58, −1.21] mL |
| Confirmed spill volume | 24 | +2.63 mL | [−1.58, +8.37] mL |
| Failure-adjusted efficiency, familiar | 17 | +27.22 pp | [+4.43, +50.77] pp |
| Failure-adjusted efficiency, held-out | 18 | −3.00 pp | [−22.00, +16.44] pp |
| Failure-adjusted efficiency, excluding development | 32 | +12.33 pp | [−4.77, +30.11] pp |
| Conditional efficiency, excluding development | 20 | −10.78 pp | [−22.25, −1.38] pp |

For pairs with both efficiencies defined, the conditional interval is below
zero. This result is conditional on both methods completing and dispensing
liquid. The overall interval crosses zero. The split comparisons are
descriptive and no multiplicity adjustment was applied.

Excluding development Trials 2, 19 and 30, manipulation success was 33/37
(89.19%) for ML and 23/37 (62.16%) for fixed height. Failure-adjusted means
were 66.65% (n=33) and 48.72% (n=35). Conditional means were 75.85% (n=29)
and 81.20% (n=21). Mean received volumes were 57.21 mL (n=31) and 69.74 mL
(n=22). Mean confirmed spill was 13.44 and 13.06 mL using those same volume
samples. The development-case efficiencies below are from the final benchmark.

| Trial | Family | ML efficiency | Fixed-height efficiency |
|---|---|---:|---:|
| 2 | Waisted bottle | 98.35% | 98.81% |
| 19 | Stepped | 60.35% | 50.43% |
| 30 | Cylinder | 90.61% | 85.76% |

## Interpretation and limits

- Resolution varies by configuration, which changes discretization and particle
  volume. Shared spacing controls this within pairs. The experiment does not
  characterize convergence across resolutions.
- Timeouts and zero-dispense cases reduce the measured sample. Excluding them
  makes conditional comparisons dependent on which cases complete and dispense.
- The flow model has no physical validation here. The effective viscosity,
  simplified vessel geometry, solver tolerances and endpoint classification
  affect the observed volumes.
- The stationary restart can omit earlier slosh or spill, and imposed SPH
  wall motion prevents the fluid from feeding back into the robot dynamics.
- Three configurations informed one shared calibration. The exclusion analysis
  shows what the benchmark says on the other configurations under that calibration.

[Trial CSV](../results/final_benchmark/trials.csv) ·
[Full final-only summary](../results/final_benchmark/summary.json) ·
[Figures and data notes](../results/final_benchmark/README.md)
