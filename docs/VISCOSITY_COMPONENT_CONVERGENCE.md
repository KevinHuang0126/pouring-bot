# Weiler viscosity convergence

The archived bottle uses the native Weiler 2018 implicit viscosity model. Its
velocity system is \(Ax=b\), with \(A=I-\Delta t L\). The operator \(L\) includes
the original fluid viscosity and the linear-in-fluid-velocity part of boundary
viscosity. In the native sign convention, the prescribed wall term
\(b_i^\mathrm{wall}\) gives \(b_i=v_i-(\Delta t/\rho_i)b_i^\mathrm{wall}\).
The initial-guess patch supplies \(x_0=b\). Unmodified upstream instead seeded
\(x_0\) with the current velocity plus the previous viscosity velocity difference.
Both versions use the same block Jacobi preconditioner, with a three-by-three
inverse block for each particle.

Previously Eigen CG computed \(r=b-Ax\) and stopped when its recursively
updated squared Euclidean norm fell below
\(\max(\epsilon^2\lVert b\rVert_2^2,\operatorname{minNormal}(\mathrm{Real}))\),
or when the iteration budget ran out. Eigen returned zero directly when
\(b=0\). The scene uses the defaults \(\epsilon=0.01\) and 100 iterations.
An isolated particle with no wall interaction has an identity row. Its
residual can be zero at the initial guess while its speed inflates
\(\lVert b\rVert_2\). In the prior fixed-step probe, one isolated particle
at 5 m/s suppressed a 0.003895 m/s peak viscosity impulse in an unchanged
fluid block.

A fixed absolute L2 tolerance attaches a velocity scale to the criterion
and makes its per-particle interpretation depend on particle count. An
absolute per-particle tolerance removes that count dependence and still
requires a velocity scale. A global relative tolerance based on the initial
residual removes the identity-row problem and still lets a disconnected,
internally viscous component control accuracy elsewhere. A row-relative
criterion based only on each row's initial residual would be too strict for
rows with zero initial residual that receive viscosity through neighbors.

The correction runs independent preconditioned CG recurrences on the connected
components of the viscosity matrix. Same-phase fluid neighbors determine
these components. A prescribed wall velocity adds no off-diagonal coupling
between fluid unknowns. The viscosity matrix, right-hand side, preconditioner,
initial guess, and physical coefficients remain in use. Off-diagonal particle
pairs are symmetric in the mass inner product, which is used for CG and the
L2 test.

For each component and norm \(N\), the stopping target is
\(\max(\epsilon N(r_0),8\epsilon_\mathrm{mach}[N(b)+N(r_0)])\). Both the
mass-weighted L2 norm and the largest Euclidean particle residual must pass.
The first controls the component residual. The second limits the largest row
error even at high particle counts. The second term in each target accounts
for subtraction roundoff at the scale of the local velocity system. Component
updates stop independently while sharing the existing matrix traversal. The
solver checks the true residual against both targets before accepting an
iterate and can restart a component within the original iteration budget.
An iteration cap or breakdown that leaves a finite residual above target is
visible in the diagnostics.

With the rebuilt binding, the `--solver-audit` option to `trace_sph_exits.py`
records the actual viscosity update count, true residual RMS and maximum in
m/s, largest component target ratio, and unconverged component count for each
step. The density log gives raw compression statistics above the world-zero
plane for particles with at least 20 fluid neighbors and for sparser particles,
plus a below-plane group. These are support proxies. Raw density deficits in
sparse regions also reflect truncated kernel support at free surfaces. The
audit records the timestep proposed by the solver before retirement can
recompute it.
