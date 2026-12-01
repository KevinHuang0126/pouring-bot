# Waisted-bottle SPH exit diagnostics

## Evidence from the archived replay

Run `sph_pouring_trial/video_waisted_bottle_20261130_125536` used 3.0 mm spacing, 50% fill, a 1 ms maximum timestep, CFL factor 0.125, 48³ Bender volume maps, and a 0.5 s stationary restart at Drake 26.6 s. It took 1,511 s wall time. The endpoint accounting is 4,163 particles collected (77.36%), 793 retired and counted as spill (14.74%), and 425 left in the source (7.90%) out of 5,381 initialized. The accounted fluid volume is 145.287 mL at nominal particle volume.

The 958 VTK files and frame timestamps agree. The viewer reads the recorded particle centers exactly, and the scene and station trajectories are byte-identical. In 241 consecutive frame pairs the surviving particles changed array order. The VTK point-data ID is persistent, whereas VTK cell connectivity indices identify rows in the current frame. No removed ID reappeared. The first and last VTK counts and the 793 disappearing IDs match native accounting. The median frame interval is 33.34 ms.

| Source volume at estimated exit | Events | Relative median (m/s) | P90 (m/s) | Max (m/s) |
| --- | ---: | ---: | ---: | ---: |
| All observed | 4,956 | 0.223 | 0.402 | 0.525 |
| Above 100 mL | 1,677 | 0.132 | 0.174 | 0.225 |
| Below or equal to 25 mL | 501 | 0.399 | 0.439 | 0.493 |

These are outward crossings from a sampled interior position through the faceted mouth, with velocities linearly bracketed from persistent-ID VTK samples. Sub-frame exit/reentry and nonlinear trajectories can be missed. A particle can cross more than once. The late group has medians of three neighboring particles at the next saved frame, about 672 kg/m³ raw kernel density, and 2.5 mm axisymmetric distance to the nearest solid. Within that late group, Spearman correlations of speed with density, next-frame neighbors and geometric boundary distance were −0.27, −0.12 and +0.18. Low SPH kernel density at a free surface reflects incomplete kernel support and is insufficient to establish a pressure error.

The fastest estimated mouth crossing was ID 1025 at Drake 36.932 s. The highest sampled speed near the source rim was 0.728 m/s (ID 944). The strongest late horizontal outlier in the scene was ID 577 at Drake 37.867 s. It was outside the source and its horizontal speed rose from 0.567 to 1.177 m/s in one frame bracket. Subtracting gravity leaves a 0.935 m/s velocity change. An unforced ballistic extrapolation from the previous frame passes within approximately 3.5 mm of the receiver rim, inside the 6 mm kernel support. The particle has zero nearby neighbors at the peak frame and subsequently retains its horizontal velocity while accelerating downward under gravity. This localizes the strongest event to the receiver vicinity and leaves open a receiver boundary impulse or an interaction with nearby fluid earlier in the bracket. In Drake 36.6–38.1 s the vessel tilt was 85.4–86.0°, center speed at most 0.0117 m/s, and angular speed at most 5.50°/s.

A native SDF-only probe along ID 577's gravity-only path gives minimum receiver clearances of 3.521 mm at 48³ and 3.502 mm at 72³, versus 3.503 mm from the geometric profile. The closest-point gradients differ in direction by about 0.6°. This probe supports proximity to a real rim and shows little SDF resolution error along the estimated path. It leaves the time-dependent boundary volume contribution and actual particle force attribution open.

## Demonstrated divergence-solver defect

An isolated, one-particle reference uses ID 577's position and velocity from the preceding frame, the original receiver geometry and map, and the original timestep policy. This is a separate ballistic test, with no reconstruction of the drained bottle. On the archived solver it reproduces a receiver-rim kick. One 0.1 ms step adds 0.657 m/s after gravity is subtracted. The velocity change budget has zero density-pressure and viscosity contributions, zero penetration projection at the event, and nonzero DFSPH divergence pressure. The cumulative velocity error against gravity-only flight reaches 1.172 m/s, even though the particle never penetrates the receiver and has zero fluid neighbors.

The native solver's particle-deficiency logic clamped a local copy of the density rate at initialization. Its iteration later read the unclamped rate and zeroed only the convergence residual, then updated divergence pressure using the unmasked equation. The patch persists the deficient-row rate mask and excludes those rows from their own divergence pressure update. Supported neighbors can still exert pressure on a deficient particle. The density-pressure solve, viscosity and penetration fallback are unchanged. The Bender fallback itself zeros velocity at actual penetration, which did not occur in the isolated reproduction.

In the isolated before/after comparison, maximum horizontal speed fell from 1.0928 to 0.5672 m/s, its launch value. The velocity error against gravity fell from 1.1724 to 0.000014 m/s. Both runs conserved the single fluid particle. The new regression fails on the archived native binding and passes on the separately linked corrected binding. The full suite passed with the corrected binding.

The isolated test was repeated before and after the fix. The condition change is applied alone in each row. These results are from the separate receiver reference, with no late-pour fluid state reconstruction.

| Isolated receiver condition | Original max velocity error (m/s) | Corrected max velocity error (m/s) |
| --- | ---: | ---: |
| 3.0 mm spacing, 1 ms maximum, 48³ map | 1.1724 | 0.0000140 |
| Escape retirement enabled | 1.1724 | 0.0000140 |
| 3.5 mm spacing | 1.3588 | 0.0000119 |
| 0.25 ms maximum timestep | 1.1902 | 0.0000141 |
| 72³ receiver map | 1.1703 | 0.0000140 |

This identifies a mechanism that can produce the observed class of kicks. The archived 30 Hz snapshots cannot attribute every impulse in the original multi-particle run to that mechanism. The archive has no native solver checkpoint. The replay and sensitivity commands start from the exact recorded pre-pour state, and the ballistic test is never substituted for that state.

The instrumented 3.0 mm original-solver replay ending at Drake 37.4 s matched the archive's sampled timings, speeds and retirement counts through the first retirements. In the Drake 36.6–37.4 s measurement window, its below-25 mL exit speeds were 0.412 m/s median, 0.456 m/s P90 and 0.496 m/s maximum (141 crossings). The peak sampled rim speed was 0.898 m/s. At the earlier endpoint it had collected 70.19%, with 15.22% outside both vessels, and counted all 5,381 particles. It ran in 604 s. These earlier-horizon scores differ in meaning from the archived full-horizon scores.

The separate stationary 86° reference used zero vessel motion and 1,047 particles. Median, P90, and maximum exit speeds were 0.302, 0.499, and 1.018 m/s before the correction and 0.300, 0.511, and 1.008 m/s after it. The initial head gives a Torricelli scale of 0.684 m/s. The early transient in this coarse reference does not establish a physical velocity bound for the original moving-bottle replay.

## Reproduce in WSL

Use the existing venv with the patched native binding. Plotting requires Matplotlib. Rebuild with `bash scripts/setup_sph.sh` to include the divergence fix. Build in a separate environment using `POURING_VENV` when retaining the original binding for paired comparisons. The archived visual playback requires no rebuild. Output directories below are new.

```bash
# Run from the repository root.
export PYTHONPATH="$PWD/.venv/splishsplash/build/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d /tmp/pouring-mpl.XXXXXX)"
run="$PWD/sph_pouring_trial/video_waisted_bottle_20261130_125536"
out=$(mktemp -d "$PWD/sph_pouring_trial/waisted_diagnostics_XXXXXX")

.venv/bin/python visualize_pour.py --fluid-output "$run/sph"
```

The viewer command above plays the original VTK frames and poses. Run the diagnostics in another shell or after closing the viewer. Set `run` and `out` in that shell.

```bash
.venv/bin/python diagnose_sph_exits.py --run "$run" --output "$out/archive"
.venv/bin/python stationary_drain_reference.py --output "$out/stationary"
```

To regenerate the simulation and its VTK visualization from the archived initialization and complete Drake trajectory, including both source and receiver events:

```bash
.venv/bin/python trace_sph_exits.py --run "$run" --output "$out/replay" --vtk \
  --window 36.6 38.1 --particle-ids 1025 944 929 864 654 577
.venv/bin/python visualize_pour.py --fluid-output "$out/replay"
```

For controls, reuse the same replay start, settling duration and end time across conditions. Set `--end-drake-time 38.1` on **every** condition to stop at that time. Omit it from every condition to compare full-horizon transfer and spill. The 3.5 mm condition reseeds at the archived target fill with a different lattice. Each run starts from the original pre-pour initialization. The finer map is justified as a sensitivity check because the archived map cell spans are comparable to the 3 mm walls.

```bash
trace() {
  .venv/bin/python trace_sph_exits.py --run "$run" --output "$out/$1" \
    --window 36.6 38.1 --end-drake-time 38.1 --particle-ids 1025 944 929 864 654 577 "${@:2}"
}
trace current
trace no-retirement --no-retire-escaped
trace spacing-35 --spacing .0035
trace max-dt-025 --max-dt .00025
trace maps-72 --map-resolution 72
```

The step observer reads the post-solve arrays before retirement, joins adjacent steps by persistent ID, and writes the initial neighbors used by the native solver, density, source and receiver SDF values, wall-kernel gradients, and velocity components. The final DFSPH pressure acceleration and Weiler velocity difference come from the solver fields. Divergence is inferred as the velocity budget residual after subtracting pressure, native nonpressure acceleration and estimated penetration reset. The boundary pressure and divergence terms are reconstructed from stored warm-start scalars and the volume-map kernel contribution. They are subsets of their respective solve terms. Projection is inferred from position drift relative to the native integrator, and its velocity contribution uses the observed implementation's reset rule. Recent projection uses a 10 ms window. These quantities are diagnostic estimates, with float-rounding and projection-order uncertainty. A trace window is required to keep data collection bounded.
