# Drake-to-SPH simulation

The pipeline separates robot manipulation from fluid scoring.

```mermaid
flowchart LR
    A[Paired vessel configuration] --> B[RF, BC or 90 mm grasp]
    B --> C[Drake station and manipulation checks]
    C --> D[Measured source poses]
    A --> E[Hollow meshes and initial fill]
    D --> F[SPlisHSPlasH replay]
    E --> F
    F --> G[Volume accounting and paired statistics]
```

## Geometry and grasp selection

[Behavior cloning](BEHAVIOR_CLONING.md) chooses one of the same five height
fractions from vessel features. All three methods share the Drake controller
and SPH evaluation.

The generator samples height (0.14–0.16 m), mass (0.05–0.07 kg), a normalized
height–radius profile and radius scale, two initial horizontal positions, and a
25–65% target fill fraction. A trial shares those values across the three
methods. The saved configuration includes all knots, dimensions, seeds, split
and geometry hashes. Drake uses the generated SDF and its rigid collision
proxies. The SPH adapter uses the same outer profile, constructs inner rings
using the saved radial wall and floor thicknesses, and triangulates the closed
solid shell with 48 angular facets. The final receiver is stationary with its
base at world `[0.72, 0.14, 0.20]` m.

The pinned upstream forest predicts **stable grasp success**. It has 350 trees,
uses seed 93717 and the 450 eligible records from
`diverse_n10_p1_20261122_103654_seed84210` at commit
`2fadb4b0dbf88d2c626bdfb9371d5978ccd474a3`. The inputs include vessel
dimensions, mass, center of mass, local radius and slope, and nearby profile
features. Candidate height fractions are 0.33, 0.47, 0.60, 0.73 and 0.80.
The upstream width filter rejects a local diameter greater than 76 mm. The
highest probability wins, breaking ties toward the smaller fraction. The fixed
baseline uses an absolute height of **0.090 m** and the same width limit.
The published runs and their reproduction use the saved rankings and grasp
heights. The model predicts manipulation stability and receives no SPH score
as an input. See the manifest for training file hashes and the full feature list.
[Published manifest](../results/final_benchmark/trials.json)

## Drake and the final pour clock

The station uses a KUKA iiwa7 and a WSG gripper. It approaches, closes, lifts,
raises for clearance, transports, tilts, holds and recovers. The benchmark
checks the grasp IK and width, bilateral closure contact, a lift above 60 mm,
and the retained vessel-to-gripper transform through transport. Relative grasp
drift is checked against 25 mm and 20° tolerances. The sampled vessel axis
and mouth must reach the commanded pour pose and the end of the active pour.
Those checks require at least 60° tilt, at most 75 mm mouth error and at
most 28° axis error. The planner aborts on detected slip or tracking failure.
Physical failures skip SPH.

The simplified fluid model estimates an outlet velocity from fill-dependent
head and tilt activation, traces a ballistic jet and integrates a reservoir
flow rate. The station uses this model for stream display and flow estimates.
Exported generated-vessel runs complete the prescribed tilt and hold even if
the surrogate empties early. The final metric comes from the particle replay.

An initial simulation showed systematic undershooting, particularly early in the
pour. The calibrated motion adds up to **20 mm horizontally toward the receiver**,
along the vector from the commanded mouth to the receiver center. On the
existing ten-second tilt clock it activates with cubic smoothstep from **6.7 to
7.8 s**, stays at full strength through **10.0 s**, then returns to zero with
smoothstep over **10.0–11.0 s** while the tilt angle stays fixed. The correction
and its first derivative are continuous across the tilt-to-hold transition. The
recovery target and simplified fluid equations are preserved. The same correction
is applied to both grasp methods. Trials 2, 19 and 30 informed the calibration
and are also excluded in a separate final analysis. Zero offset remains available.

## Measured trajectory and coordinates

The exporter records simulation time, source position in meters and orientation
as a scalar-first quaternion in a world frame with Z up. The vessel frame
origin is at the outer bottom center and local +Z points toward the rim.
SPH transforms local mesh vertices and the source-frame seed points using the
measured rotation and translation. It reconstructs translation with PCHIP and
rotation with a quaternion rotation spline, takes their derivatives for wall
velocity, and imposes the vessel pose at each step. The velocity at a wall point
is the rigid translation plus angular velocity crossed with its offset from the
body origin. The receiver mesh stays fixed. For classification the inverse
transform maps particle centers into each vessel’s cavity coordinates.

This is **one-way replay**. Drake computes robot and vessel motion first. The
imposed SPH walls can accelerate the fluid, and fluid forces in the replay do
not update the robot or the saved vessel trajectory. Meshcat renders the SPH
snapshots and can reconstruct an illustrative robot pose with IK from the
recorded vessel pose and grasp. It does not replay original joint telemetry.

## SPH initialization and settings

The seed generator computes target volume from the hollow cavity and fill
fraction. It fills a cubic lattice from the floor upward to the target particle
count, testing sphere-center clearance against the local inner profile. The
seeded liquid is initially at rest. For spacing (d), native radius is
$r=d/2$, the nominal volume per particle is $d^3$ m³, and the nominal mass
is $\rho_0 d^3$. Multiply m³ by $10^6$ for mL. The initialized volume
is the integer particle count times $d^3$, allowing a rounding difference
from the requested fill. The pair shares its actual resolution.

| Setting | Final implementation |
|---|---|
| Native solver | SPlisHSPlasH at `dba6b26b9387ab6bdd187d6df0a7c9d490d03500`, single precision, CompactNSearch, one benchmark thread |
| Pressure formulation | DFSPH density and divergence projections, precomputed cubic-spline kernel and gradient |
| Kernel support | $4r=2d$ |
| Boundary treatment | Bender2019 volume maps at $48^3$ per vessel, with velocities from the imposed rigid motion |
| Material | Rest density 1,000 kg/m³, Weiler 2018 implicit kinematic viscosity 0.01 m²/s, native default zero boundary viscosity |
| Gravity | World `[0, 0, -9.81]` m/s² |
| Timestep | CFL method 1, factor 0.125, 1 ms initial step and cap, 0.1 ms native floor |
| Density solve | 2–100 iterations, 0.05% configured error tolerance |
| Divergence solve | Enabled, cap of 100 iterations, 0.1% configured error tolerance |
| Viscosity solve | Block-Jacobi-preconditioned CG by connected component, 100 iterations and 0.01 relative residual reduction tolerance with local roundoff floor |
| Export | Headless benchmark with VTK and detailed particle sampling disabled |

The particle density calculation sums fluid kernel masses and boundary volume
contributions scaled by rest density. DFSPH projects velocity to limit
compression and runs a separate divergence correction to limit further density
growth. The effective viscosity above is a simulation setting. It has not been
calibrated to measured water outflow.

The automatic restart looks for a safe quiet interval before the detected
pouring onset using limits on tilt, translation, spin, acceleration and rim
headroom. It targets a 2 s lead-in, seeds from rest at the selected pose and
holds that pose for 0.5 s before advancing the trajectory. If validation
fails it replays from the beginning. The shortened replay retains tilting and
recovery and omits only a nearly upright recorded tail with sampled speeds
at or below 0.05 m/s and 0.4 rad/s and tilt within 15° of vertical. It holds
the endpoint fixed for 1 s to settle the fluid.

## Retirement, numerical corrections and scoring

There is no geometry that can return falling particles from below the
vessels. A fixed horizontal retirement plane is at least three kernel
support radii below a conservative lower bound on the receiver and swept
source geometry. Every active particle below that plane is removed from
the active prefix. The native implementation compacts the state, keeps
persistent IDs and warm-start quantities for survivors, updates the neighbor
set, and recomputes CFL after removal. Retired liquid still contributes its
original volume to confirmed spill. Removing ballistic particles saves
neighbor, pressure, viscosity and integration work and avoids holding the
global CFL step at its floor because of otherwise irrelevant particles.

Three native solver changes matter for this replay. The DFSPH timestep patch
keeps the same step size through both solves and integration and chooses the
next CFL step afterward. The divergence patch persists the deficient-row
density-rate mask and zeros that row’s divergence pressure below 20 neighbors
in 3-D, while supported neighbors may still influence it. The viscosity
initial guess is the current right-hand side, avoiding reuse of a stale
impulse in detached particles. The connected-component convergence patch
keeps disconnected particles from setting the residual tolerance elsewhere and
checks the true residual for each component. These changes address numerical
artifacts while retaining the underlying material and boundary models.
[Viscosity convergence derivation](VISCOSITY_COMPONENT_CONVERGENCE.md)

At the endpoint, particle centers inside the receiving cavity count as received,
those in the source cavity count as remaining, and retired particles count as
confirmed spill. Active particles outside both cavities remain unresolved.
Source remainder, received, confirmed spill and unresolved volumes reconcile to
initialized volume. See the benchmark documentation for efficiency denominators
and handling of undefined values. [Final benchmark](FINAL_BENCHMARK.md)
