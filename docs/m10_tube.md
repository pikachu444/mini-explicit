# M10 closed square tube

**The n=0.5 tube meets the 15% full force–stroke L₂ limit** in the
CPU float64 free-step, 80 ns and 40 ns runs. The errors are 12.8955%,
13.9014% and 14.0941%. The separate linear-hardening control remains
outside the limit at 17.4947%. This qualification covers the specified
integral response. Individual shell stresses remain unqualified.

The largest identified difference after correcting the section is the
warped-shell spin projection. Matching its dimensional form in an
isolated SI calculation brings L₂ to 3.7138% and 3.2078% respectively.
Changing only OpenCourant’s work length unit changes its own curves
by 14.29% and 16.48%. Mini preserves unit invariance.

The reference case in `examples/m10_tube.py` uses SI units, a 60 × 60 × 180 mm
closed mid-surface and 1.5 mm thickness. All four faces share corner nodes.
A 0.9 mm alternating inward and outward half sine
across each face is multiplied by a squared sine over the first 24 mm.
The rate-independent LAW2 steel uses 7800 kg/m³, 210 GPa, Poisson ratio
0.3 and flow stress 250 + 450 √εp MPa. Use QEPH, four integration points,
Iplas=1, Dn=0.015 and no erosion. Physical stabilization and the TYPE1
group's membrane viscosity enter IE. Viscous hourglass work enters HG. The complete tube starts at 40 m/s
toward a fixed frictionless plane. A 16 kg mass is evenly divided among
the rear nodes, constrained laterally and rotationally but free to move
independently along the axis. The run lasts 2.75 ms with CFL 0.8.
TYPE7 uses all nodes and all faces, a 1.5 mm gap, automatic stiffness,
default normal damping and no friction. Short impact checks use both shell
families, devices and precisions.

## Identical deck and clocks

The full stroke uses 10 × 30 quads per face, 1,200 quads and 1,240
nodes. Both solvers read the Starter and Engine from
`examples.m10_tube.tube_deck()`. The per-node `/ADMAS/0/1` mass is
0.4 kg on each of 40 guided rear nodes. Native Starter warning 312 flags
their membership in both the guided group and the wall set. The guide
leaves axial motion free and all 40 nodes remain clear of the wall at
every output. The effective native gap, section, damping, plasticity and
added mass are checked in the Starter listing. The rate coefficient is
zero. Mesh convergence and the 4,800-quad full stroke remain unverified.

The Windows OpenCourant build `opencourant-20261011` runs once in a
module-scoped fixture. The local source checkout is `b86362f3`. Exact
binary-to-source correspondence has not been established. The 10 ns
requested interval yields an animation and a time-history sample at each
of 7,428 native cycles. Output precedes the final drift. The last sample
is at 2.749938 ms, 62 ns before the stop. The comparison shortens the last
10 µs bin to the shared clock endpoint. It never extrapolates native data.
For mini, frame count equals cycles plus one including final synchronization.

The tube and strip tests use `tests/m10_replay.py` to retain the initial
state and every subsequent Step 4b or final state. The tube observer
copies coordinates, normal wall impulse and energy channels into device
buffers and reads them in batches of 128, including the partial tail.
The geometry check still processes 32 consecutive drifts at a time,
sharing the boundary frame. Every drift contributes to the impulse
clock, crossing certificate, contact duration and maximum balance error.
The test buffers are separate from the production solver's memory plan.

### CUDA observation cost

The following wall times in seconds cover the first 1,000 float32
cycles on an RTX 3060 Laptop GPU with warm kernels. The strip used
28 quads. The raw run disabled intermediate energy and frame output.
The next three columns time the original callbacks within a separate
every-step run. The frame column excludes the geometry check. The
last column times the complete replay with batching.

| Case | Raw run | Energy callbacks | Frame callbacks | Geometry | Original total | Batched total |
|---|---:|---:|---:|---:|---:|---:|
| Tube | 6.471 | 0.247 | 1.388 | 0.157 | 8.091 | 6.802 |
| Strip | 1.162 | 0.215 | 0.387 | — | 1.774 | 1.305 |

The strip checks clearance after replay. The tube geometry time includes
the independent KD-tree search, swept separation and projection. The
initial 1,000 cycles do not represent the cost of later folds. The
solver still reads the step size and status at each cycle.

The unfiltered Windows runs produced the following pytest wall times.
The GPU was shared with another compute process during the final run.
Its workload varied. The runs also differ in float32 arithmetic and
test coverage, so the timing changes cannot be attributed to batching
alone. The full float32 tube took longer despite the lower observed
output overhead.

| Test | Round 4 (s) | 2026-12-29 (s) |
|---|---:|---:|
| CUDA float32 tube | 1,284.99 | 1,889.13 |
| CUDA float64 tube | 2,098.80 | 1,070.34 |
| CUDA float32 strip | 173.26 | 74.24 |
| CUDA float64 strip | 169.72 | 71.98 |
| Full suite | 5,486.88 | 4,771.37 |

Round 4 had 3,207 passes and two failures. The Round 5 full run passed all
3,214 tests with 33 warnings, zero failures, zero errors and zero skips.
The subsequent contact and LAW2 corrections use the fast suite and
targeted shell, contact, native and infrastructure tests. The tube crush
results above are from Round 5.

### Force and impulse clocks

Recover native wall impulse from global axial momentum plus 40 times
the initial mass of 16.50554394146 kg. The wall supplies the only external
axial impulse. In `engine/source/engine/resol.F` the wall runs before output.
The first native sample already includes 0.337457658 N s. Preserve this
impulse by setting the left endpoint of bin one to the pre-impact value
of zero. The initial mini impulse is 0.337433367 N s. Subtracting the
first native sample would remove 33.746 kN from the first bin.

The mini impulse accumulator is staggered. At each interior time use
`J_i + (J_(i+1) − J_i) dt_old / (dt_old + dt_next)`. This interpolates
between the two adjacent half-steps, consistent with the centered
momentum in `engine/source/output/ecrit.F` lines 190–225. Preserve both
the pre-impact zero and the final measured impulse. The solver still
reports the raw impulse. The test saves both histories. On the original
CPU float64 trajectory this clock correction alone changes the first
10 µs bin from 159.139013 to 163.104459 kN. On the current CPU float64
trajectory it changes 166.334686 to 170.330688 kN.

Compute each force as the change of impulse between interpolated bin
edges divided by elapsed time. Use mean rear-ring travel for stroke.
Integrate the piecewise constant force between 18 and 90 mm for EA.
Mean force equals EA divided by 72 mm. This integral measures crush
response. The work of the stationary wall is a separate diagnostic.
Integrate squared errors exactly on the union of the two displacement
grids over their common extent and normalize by the native squared-force
integral before taking the square root. No phase shift or smoothing is used.

Count contiguous runs of negative axial increments along each deformed
face centerline. Require progressive folding, sustained contact, zero
swept node–face crossings and zero singular removals. Peak p/g must stay
at or below 0.35 and the time-weighted p95 of contacting frame maxima
at or below 0.20. Require final |HG/IE| ≤ 5% and maximum balance error
≤ 3%. The reference limits are 15% for peak and force–stroke L₂, 10%
for mean and EA, and one fold. The native balance uses translational and
rotational KE, IE, HG and contact energy less external work, divided by
pre-impact KE. See `engine/source/output/th/hist2.F` lines 299–329.
Mini subtracts signed contact and wall work. Its staggered KE trails
the displacement clock by half a step, an O(dt) timing difference.

## Swept geometry

`tests/m10_native_tube.py` checks ANIM times, initial coordinates,
oriented connectivity and shell activity before applying the native node
permutation. The binary layout follows `engine/source/output/anim/generate/genani.F`.
The wall display geometry is excluded. For both solvers an independent
SciPy KD-tree selects nonincident node–quad pairs from swept boxes.
The relative coordinates of a bilinear surface during a linear drift are
convex combinations of eight endpoint corners. Subdivide the parameter
square until one coordinate excludes zero. Unresolved intervals fail.
This certificate is independent of the solver's BVH and force assembly.
The common p/g observer uses the M9 projection probe separately. It
certifies the recorded coordinates, including the native float32 ANIM
precision, through the last sample. Pure edge–edge crossing lies outside
this test.

## Measured free-step response

| Run | Cycles | Peak kN | Mean kN | EA J | Travel mm | J (N s) | Final folds |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU f32 | 23,841 | 170.331765 | 42.270903 | 3043.50500 | 99.895564 | 121.278564 | 5,5,5,5 |
| CPU f64 | 23,772 | 170.330688 | 42.189593 | 3037.65069 | 99.899971 | 121.088123 | 5,5,5,5 |
| CUDA f32 | 23,841 | 170.331765 | 42.270903 | 3043.50500 | 99.895564 | 121.278564 | 5,5,5,5 |
| CUDA f64 | 23,772 | 170.330688 | 42.189593 | 3037.65069 | 99.899971 | 121.088123 | 5,5,5,5 |
| OpenCourant | 7,428 | 195.497012 | 43.318737 | 3118.94903 | 99.763757 | 124.329458 | 5,5,5,5 |

| Run | Onset µs | Duration µs | Max p/g | p95 | HG/IE % | Max balance error % | Fourth reversal µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU f32 | 285.072 | 2256.994 | 0.03685126 | 0.02744524 | 0.191749 | 0.010569 | 2004.425 |
| CPU f64 | 285.548 | 2256.827 | 0.03713184 | 0.02423667 | 0.194157 | 0.010569 | 1992.600 |
| CUDA f32 | 285.072 | 2256.994 | 0.03685126 | 0.02744524 | 0.191749 | 0.010569 | 2004.425 |
| CUDA f64 | 285.548 | 2256.827 | 0.03713184 | 0.02423667 | 0.194157 | 0.010569 | 1992.600 |
| OpenCourant | 291.247 | 2264.413 | 0.03378143 | 0.02679936 | 0.000000 | 0.124602 | 1963.418 |

| Run | Peak error % | Mean and EA error % | Native full L₂ % | L₂ vs CPU f64 % |
|---|---:|---:|---:|---:|
| CPU f32 | 12.87245 | 2.41889 | 12.59768 | 4.69460163 |
| CPU f64 | 12.87300 | 2.60659 | 12.89548 | 0.00000000 |
| CUDA f32 | 12.87245 | 2.41889 | 12.59768 | 4.69460163 |
| CUDA f64 | 12.87300 | 2.60659 | 12.89548 | 0.00000358 |

CPU–CUDA L₂ with CPU as reference is 3.96 × 10⁻¹³% in float32 and
0.00000358% in float64. All four float32 versus float64 pairings
give 4.694602%. The float32 time, stroke, compression and fold arrays
agree exactly. The cumulative wall impulses differ by at most
1.43 × 10⁻¹⁴ N s. The swept checks found no crossing or singular removal.

### Float32 reproducibility

The Round 4 unfiltered run exceeded the 2% same-precision limit at
2.566054%. Two effects appeared early. Parallel addition rounded
opposing nodal loads in different orders. At the second step six stress entries
also differed by up to 64 Pa. The two devices can round the LAW2
hardening power differently in single precision. QEPH now gathers active corners in
input order and sums forces and moments in double before storing them.
LAW2 evaluates the hardening power and its derivative in double.

With these two corrections the CPU float32 curve still differed from
float64 by 5.021791%. The spin solve and subtraction of nearly equal
rigid components now use double precision as well. The dimensionless
projection and its transpose are unchanged. In a 987-step check through
320 µs the 21 sampled states agreed across devices for positions,
velocities, rotations, forces, moments, stresses and histories. The two
wall impulses were 17.42499008216944 and 17.424990082169437 N s.
The assembly scratch space adds 112 bytes per float32 quad, all on
device. A cancellation test recovers 2 N from a prior 1 N plus
2²⁶, 1 and −2²⁶ N and excludes a deleted neighbor carrying 100 N.

![Free-step tube comparison](figures/verify_m10_tube.svg)

## Why free steps differ

The limiter counts below belong to the **earlier time-step investigation**.
Original and corrected refer to the runs before and after restoring
membrane damping, both preceding the TYPE1 section changes. They isolate
the origin of the cycle count. The current production totals are above.

The table gives the next step in µs at each cycle index. For both mini
columns the element limit won at every listed index. The contact and
sweep reductions left it unchanged. The columns have different physical
times. Use the matched trace below for field comparisons.

| Cycle | Original mini | Corrected mini | Native listing | Native limiter |
|---:|---:|---:|---:|---|
| 0 | 0.56378893 | 0.55539552 | 0.7776 | NODE 81 |
| 1 | 0.56272641 | 0.55436445 | 0.7771 | NODE 1 |
| 5 | 0.55930426 | 0.55110886 | 0.7761 | NODE 91 |
| 10 | 0.55570086 | 0.54779859 | 0.7746 | NODE 91 |
| 50 | 0.54450972 | 0.53779206 | 0.7667 | NODE 40 |

* In `miniexp/elements/_shell4_qeph_kernels.py`, the initial length
  is the minimum of the edge lengths and area over longest diagonal.
  The limiting value is 4.242640687 mm. With wave speed 6020.183016 m/s
  and CFL 0.8 the original step follows directly. The corrected section
  also multiplies by `1/(sqrt(1+d²)+d)` once, with d = max(Dm,Dn).
  Neither rotary inertia nor a through-thickness transit limits this case.
* The native QEPH path uses a different length in
  `engine/source/elements/shell/coquez/czcorc.F` lines 359–400.
  The characteristic length is area divided by the square root of
  `FACI (1.25 + HS) max(|diagonal/2|²)`. The nodal stiffness path
  includes the damping correction in
  `engine/source/elements/sh3n/coquedk/cndt3.F` lines 82–85.
  `engine/source/time_step/dtnoda.F` lines 657–735 give an initial
  nodal limit of 0.8 √(2m/k). At node 81, m = 0.0004214827092 kg
  and k = 892213067.35 N/m reproduce 0.77760774 µs. The listing
  identifies 122 NODE and 7,306 SHELL steps. The mean is 0.370221 µs,
  the TH median 0.326494 µs and the final printed step 0.3260 µs.
* A CPU float64 diagnostic recorded the running minimum after the
  element, pair, nodal and sweep kernels. A second replay took separate
  minima at the two `reduce_dt` calls in `_penalty_kernels.py`, splitting
  half-clearance travel from the prospective-pair stiffness bound.
  These extra observations were confined to a diagnostic copy. Each
  accepted step and the full recorded field history matched the
  corresponding uninstrumented-kernel run.

| Winning limit | Original | Corrected |
|---|---:|---:|
| Shell Courant | 1,086 | 1,168 |
| Current pair tangent stiffness | 18,831 | 11,577 |
| Prospective pair tangent stiffness in sweep | 3,762 | 10,791 |
| Half-clearance travel | 0 | 0 |
| Accumulated nodal stiffness and damping | 0 | 0 |
| Terminal cap | 1 | 1 |
| Total | 23,680 | 23,537 |

The hyperbolic penalty law limits the phase advance to 0.1 radians,
giving `0.1 / sqrt(k_t Σ w_i²/m_i)` for free normal motion, including
the secondary with unit weight. The first prospective limit in the
original run occurs at cycle 628, 285.690895 µs, followed by current
contact at cycle 630, 285.900557 µs. The first corrected prospective and current limits occur at
285.379945 and 285.694671 µs. The original median step is
0.101480 µs and the corrected median is 0.101824 µs. Pair stiffness
therefore accounts for the long run. The phase limit was left unchanged.

## Earlier corrections retained in this run

**Membrane viscosity.** Starter prints the input Dm of zero before
element grouping. `starter/source/properties/shell/hm_read_prop01.F`
lines 303–312 map Ishell=24 to GEO(171)=23. In
`starter/source/elements/shell/coque/set_elgroup_param.F` lines 65–116,
the TYPE1 group gets Dm=0.015 independently of Dn. This also applies
to triangles sharing the property. Direct Python properties retain an
explicit dry option. The example sets the same effective Dm as the deck.

`engine/source/materials/mat_share/cmain3.F` and `mulawc.F90` lines
3024–3054 and 3096–3099 add a viscous membrane resultant and trapezoidal
work. The LAW2 axial stress contribution is
`1.414 Dm sqrt(E/rho) sqrt(area) rho (eyy + 0.5 exx)` with strain
rates exx and eyy. LAW2 uses PM(27) = 5188.7452 m/s here. At 80 ns,
changing only native input Dm from zero to 10⁻¹² bypassed the group
default. The first SY_1 stayed at −123.126056 MPa while F2 changed
from −157.469536 to −123.126056 MPa and IE from 0.090415083 to
0.070698470 J. At 10 µs the impulses were 1.721258 and 1.650258 N s.
Mini had omitted this contribution. Restoring it raised the matched
peak from 164.813156 to 171.878801 kN. The regression checks resultant,
unchanged fiber stress and two-step work for both element families.

**Plane-stress convergence.** With the restored viscosity and 80 ns
steps, the old solver stopped at cycle 10,723, 857.84 µs, shell 531,
fiber index 2120. The inner return switched Newton iteration counts
near the solution. After eight outer secant updates |σzz| was
0.003431588 Pa against 0.002478578 Pa. The ninth yielded 1.56×10⁻⁷ Pa.
The iteration can now continue while its rate changes, up to the
significand bit count. The acceptance test and rollback remain intact.
`test_plane_stress_iterates_past_return_map_switch` replays the state.

## First yield at matched steps

The Engine `/DT` card sets the scale and lower limit. The control uses
`/DTIX` for both initial and maximum steps. See
`engine/source/input/freform.F` and `engine/source/engine/resol.F`.
The listing reports `0.8000000E-07` for both, every TH step is 80 ns
and added mass is zero. Mini uses `dt_init = dt_max = 8e-8`.
There are 34,376 TH samples spanning 34,375 common drifts through
2.75 ms. The native listing counts 34,377 cycles including its trailing
animation cycle. The extra sample requests and reduced animation cadence
keep the original physics. The free-step probe reproduced the original
24 global TH columns. The reference uses one deck per exponent.

The first two steps of the 80 ns run are elastic. At 0.08 µs the
corrected and native shell 1 SY_1 values are −123.0932 and −123.1261 MPa.
At 0.24 µs they are −293.6477 and −322.3605 MPa. EMAX is 0.00035375
and 0.00019246. The global IE values are 0.681898 and 0.698116 J.
By 10 µs the paired stress values are −370.847 and −370.829 MPa
and the impulses are 1.720522 and 1.721258 N s.

On the free native deck, SY_1 is −1202.390912, −1746.334592 and
−1573.897600 MPa at 0.7776077, 1.554746 and 2.331579 µs. EMIN and
EMAX are both zero throughout those three samples. At the first sample
IE is 6.902808 J and J is 0.510058 N s. Changing only the hardening
exponent to one at the same initial step gives −291.783488 MPa,
εp = 0.004493814–0.004493821, IE = 1.828866 J and J = 0.383158 N s.

A flat 6 mm row shortened by 40 m/s for 0.7776077 µs gives axial
strain magnitude 0.0051840513. The plane-stress trial from
`engine/source/materials/mat/mat002/sigeps02c.F` lines 94–107 and
162–172 gives 1063.312 MPa equivalent stress against 250 MPa yield.
In that directory `m2cplr.F` lines 92–95, 272–314 and 365–374 use
three iterations with initial hardening slope 711.512 GPa. The first
update takes 0.000852689 to −0.00217453 before clipping. The next
updates stay at zero. Solving the scalar equation to convergence
gives 0.00432513. This flat-row replay explains the observed zero
increment. At 80 ns with n=1, the 0.24 µs stress pair is
−284.539 / −284.555 MPa and EMAX is 0.00039834 / 0.00039871.

## Pre-contact diagnosis at 80 ns

Both global contact signals show **zero self-contact** through
250 µs. The first difference in plastic strain occurs at 0.24 µs.
The first rapid growth of the mean height error is in **70–80 µs**.
Different channels separate at different times.

`tests/m10_precontact.py` records both front rings, their angular velocities,
and all front-row membrane, bending, shear and plasticity channels at every
step. One extra drift centers the last impulse. The script checks the
native IDs before reordering TH columns. Odd multiples of 25 µs fall
halfway between samples and are interpolated for the tables only.

### What the clocks measure

`engine/source/output/th/thnod.F:129–145` copies V. The wall can already
have reset V and acceleration at output time
(`engine/source/constraints/general/rwall/rgwall.F:149–166,289–313`).
Node 6 illustrates the difference. At 59.12, 59.20 and 59.28 µs the
native heights are 128.6185, 62.1114 and 62.1114 nm and the recorded
velocities are −0.8089244, 0 and 0 m/s. The drift into the second
sample was still downward. Both traces now use the backward difference
of DZ over the same completed drift. Raw velocities are retained.
The earlier comparison of differently phased velocities gave maxima
of 0.03167 and 4.598 m/s through 50 and 250 µs. On the common drift
clock those values are 0.03213 and 4.58591 m/s before the corrections.
Only the impulse is centered as in `engine/source/output/ecrit.F`.

### When the fields separate

The following window maxima are absolute mini minus reference errors
on the previous implementation. Each arrow compares consecutive 10 µs
windows. Node and shell numbers are one-based.

* **40–50 µs.** Node 6 first rises above 1 pm at 46.00 µs in the old
  model and 45.28 µs in both the corrected and native models. At 50 µs
  the ring height error falls from 0.086626 to 0.000691 µm. The peak
  absolute difference over all 625 drifts falls to 0.00140 µm.
  The relative history errors for J, IE, SY_1, EMIN and EMAX are now
  0.01327%, 0.01726%, 0.33347%, 0.03275% and 0.08464%.
* **60–70 → 70–80 µs.** Ring height error grows from 0.174 to 1.554 µm,
  crossing 1 µm at 77.92 µs. Drift error grows from 0.107 to 0.292 m/s.
  Node 14 differs by 2.564 m/s at 71.20 µs before correction and 0.062 m/s after. At 80 µs node 3 has risen
  7.872 µm before correction, 14.398 µm after, and 16.515 µm in TH.
  Shell 1 xz shear error rises from 13.46 to 23.74 MPa. The corrected
  second window has a 0.322 µm ring error and 15.04 MPa shear error.
* **100–110 → 110–120 µs.** Shell 1 M2 error grows from 7.834 to
  26.867 N, axial membrane stress from 4.757 to 18.888 MPa and SY_1
  from 7.445 to 44.308 MPa. EMAX grows more gradually from 0.00938
  to 0.01222 and global IE error from 2.345 to 2.721 J. The corrected
  second window has M2 error 15.279 N, SY_1 error 31.863 MPa,
  EMAX error 0.00510 and IE error 0.322 J.
* **210–220 → 220–230 µs.** Ring drift error grows from 0.863 to
  2.669 m/s. Shell 1 yz shear error grows from 28.81 to 152.98 MPa
  and M2 error from 5.88 to 86.33 N. The signed wall force difference
  switches from +6.58 to −10.94 kN before correction and from +8.75 to −3.23 kN after. After correction the second window
  has a 1.707 m/s drift error and a 20.22 N M2 error.
* **240–250 µs.** The old mean height error reaches 123.565 µm.
  The corrected mean differs by 3.711 µm at 250 µs, with a maximum
  of 7.484 µm at 165.36 µs over the entire trace. The worst mean
  drift error is 2.262 m/s. Local fields still separate. Node 10 at
  250 µs is at 1185.20, 1513.58 and 2140.87 µm in the old, corrected
  and reference trajectories. The maximum individual height error
  drops from 955.68 to 628.71 µm, the latter at node 10 at 249.28 µs.
  Shell 1 peak M2 error in the final window increases from 95.57 to
  219.92 N and yz shear error from 134.91 to 344.70 MPa.

### Corrected trace

Each cell gives **mini CPU float64 / OpenCourant**. F2 is axial membrane
force per unit width divided by thickness. Q2 and Q1 use the same
normalization for xz and yz. M2 is the TH channel multiplied by t²
to recover moment per unit width. SY_1 is the arithmetic mean of four
raw axial stresses, before membrane viscosity. EMIN and EMAX are
the plastic-strain extrema of shell 1.

| µs | z (µm) | vz (m/s) | J (N s) | IE (J) |
|---:|---:|---:|---:|---:|
| 50 | 0.1355 / 0.1362 | 0.0200 / 0.0209 | 6.04267 / 6.04246 | 190.166 / 190.174 |
| 75 | 1.8281 / 1.9170 | 0.6646 / 0.7232 | 7.27461 / 7.27521 | 250.598 / 250.621 |
| 100 | 14.9183 / 13.6185 | 1.1120 / 0.9275 | 8.14265 / 8.13726 | 296.049 / 295.935 |
| 125 | 47.1023 / 43.0062 | 1.7428 / 1.5673 | 9.01032 / 8.99811 | 330.014 / 329.616 |
| 150 | 100.7372 / 93.8664 | 2.4261 / 2.3960 | 9.75403 / 9.73856 | 360.071 / 359.268 |
| 175 | 167.9285 / 160.9248 | 2.7314 / 2.8397 | 10.41280 / 10.39156 | 388.223 / 387.014 |
| 200 | 239.1801 / 236.5378 | 2.8903 / 3.1427 | 11.00047 / 10.97466 | 409.870 / 408.479 |
| 225 | 316.7088 / 317.7444 | 5.7827 / 5.2152 | 11.79994 / 11.70076 | 435.686 / 432.868 |
| 250 | 501.0169 / 504.7281 | 11.4839 / 11.9856 | 13.04875 / 13.08356 | 476.413 / 475.100 |

| µs | F2 (MPa) | Qxz (MPa) | Qyz (MPa) | M2 (N) |
|---:|---:|---:|---:|---:|
| 50 | -354.30 / -354.20 | 4.95 / 5.27 | 13.21 / 14.65 | -13.98 / -14.06 |
| 75 | -390.71 / -390.54 | -38.89 / -29.32 | -5.20 / 2.11 | -5.18 / -6.26 |
| 100 | -430.50 / -422.21 | -105.82 / -90.06 | -39.08 / -32.93 | -38.06 / -42.44 |
| 125 | -373.68 / -345.59 | -130.36 / -96.28 | -32.45 / -33.35 | -114.53 / -129.41 |
| 150 | -237.02 / -196.59 | -140.64 / -109.99 | -82.61 / -71.17 | -182.58 / -186.26 |
| 175 | -122.22 / -108.57 | -137.90 / -106.43 | -53.62 / -48.54 | -202.47 / -180.53 |
| 200 | -69.92 / -66.94 | -143.84 / -116.72 | -99.03 / -86.85 | -215.68 / -201.63 |
| 225 | -99.43 / -78.18 | -105.11 / -243.75 | 61.85 / -47.82 | -157.22 / -177.07 |
| 250 | 36.87 / 43.67 | -291.21 / -280.40 | -93.49 / -31.72 | -191.71 / 28.21 |

| µs | SY_1 (MPa) | EMIN | EMAX |
|---:|---:|---:|---:|
| 50 | -341.43 / -341.34 | 0.08687 / 0.08687 | 0.09342 / 0.09332 |
| 75 | -373.91 / -373.60 | 0.13428 / 0.13405 | 0.15286 / 0.15291 |
| 100 | -416.33 / -405.99 | 0.18693 / 0.18496 | 0.23156 / 0.23237 |
| 125 | -322.30 / -288.14 | 0.20562 / 0.20217 | 0.29751 / 0.30446 |
| 150 | -181.94 / -157.51 | 0.21674 / 0.22068 | 0.33918 / 0.35549 |
| 175 | -98.88 / -97.42 | 0.23256 / 0.24033 | 0.37128 / 0.39893 |
| 200 | -54.48 / -61.21 | 0.24304 / 0.25923 | 0.40423 / 0.44106 |
| 225 | -82.29 / -74.28 | 0.25140 / 0.27537 | 0.43280 / 0.47948 |
| 250 | 33.97 / 42.40 | 0.25758 / 0.28441 | 0.45334 / 0.50893 |

![80 ns comparison of the front ring and shell 1](figures/verify_m10_precontact.svg)

## What changed in the shell

**Through-thickness integration.** For un-oriented `/PROP/TYPE1` and
`/PROP/SHELL`, `engine/source/elements/shell/coqini.F:43–79,165–202`
and `engine/source/elements/shell/coque/layini.F:239–253` place the
outer points on the surfaces. For four points the normalized positions
are ±1/2 and ±1/6. The former Gauss points were ±0.430568 and ±0.169991.
The outer bending strain therefore increases by 16.13% at fixed curvature.
Integration of the piecewise linear stress gives force weights
(1, 2, 2, 1)/6 and moment weights (−7, −6, 6, 7)/108. Both rules give
the elastic second moment t³/12. For a fully yielded antisymmetric
profile the dimensionless moment changes from 0.260634 to 13/54.
The same moment weights enter curvature work. One point remains
membrane only. Direct Python sections keep Gauss integration unless
`type1_integration=True` is selected. The example selects it explicitly.

**Transverse shear.** The previous three-dimensional J2 trial allowed
xz and yz to drive plastic flow. `engine/source/materials/mat/mat002/m2cplr.F:123–127,233–239,365–374`
keeps those stresses elastic. The TYPE1 implementation updates them
by 2G D dt outside the converged in-plane return and includes their
trapezoidal work. The two square-root shear corrections give 5/6
in the resultant. The same separation applies to LAW36 and LAW44
(`mat036/sigeps36c.F:277–278,500–511` and `mat044/sigeps44c.F:186–187,339–345`
under `engine/source/materials/mat/`). Shell Johnson–Cook damage uses
only xx, yy and xy in triaxiality as in
`engine/source/materials/fail/johnson_cook/fail_johnson_c.F:110–119`.

**QEPH stiffness.** `m2cplr.F:93–95,186–207,274–314` evaluates yield
and saturation at incoming plastic strain. Only the power derivative
uses εp + 10⁻⁷. The LAW2 factor H/(H+E) uses the current material rate.
For TYPE1 with VP=2, the return and stabilization share the section rate
from `czforc3.F:579–588` and `sigeps02c.F:135–138`. Pure engineering shear
at 200/s gives 115.470/s, below the regression's 120/s reference rate.
The live factors and flow stresses are averaged by count in
`engine/source/materials/mat_share/mulawc.F90:2811–2845`. A near-cap
regression at A=150 MPa, B=400 MPa, n=0.5 and cap 150.1 MPa gives
H=632.456 GPa at zero strain and zero at saturation. The stress return
still converges to the original tolerance.

### Checks with no coefficient change

* The listing gives ITHK=0, shear factor 5/6 and zero drilling stiffness.
  All 40 THIC histories remain 1.500 mm. The internal thickness strain
  in `mat002/sigeps02c.F:199–214` does not change the section in this
  case. See `engine/source/elements/sh3n/coquedk/cncoef3.F:74–82` and
  `engine/source/output/th/thcoq.F:319–323`.
* `starter/source/elements/shell/coque/cinmas.F:920–925,1377–1381` gives QEPH nodal rotary inertia
  m_node(A+t²)/12. A flat 6 mm square gives 3.3564375×10⁻¹⁰ kg m² per
  corner. The BT area term uses A/9. The QEPH diagonal frame and
  membrane/curvature gradients follow `engine/source/elements/sh3n/coquedk/cdkcoor3.F:330–401` and
  `coquez/czdef.F`. `coquez/czfintn.F` gives A11=230.769 GPa,
  A12=69.231 GPa, GS=67.308 GPa, C7=4/3, bending factor t²/12 and
  shear term GS/64. Dn stays 0.015.
* The maximum front-row angle between diagonal normals drops from
  0.2124° to 0.01134° through 50 µs and from 7.018° to 5.691° through
  250 µs. Maximum angular velocity differences over front nodes change
  from 1191 to 60 rad/s and from 14,192 to 15,611 rad/s respectively.
  These are geometry and angular velocity observations. They do not
  directly measure the internal native rotation operator.
* `engine/source/elements/shell/coquez/czcorp5.F:81–126,217–350` uses
  the dimensional spin projection and suppresses small out-of-plane
  offsets when z₁² < 10⁻⁸ LM. Mini retains those offsets and uses
  a unit-invariant projection with the rotational term scaled by area.
  `czcorc.F:547–587` uses a current-frame second-order spin correction.
  Mini uses midpoint geometry. An end-frame-only replay below isolates
  the frame sampling change. It omits the native spin correction.

### Sensitivity of the old 80 ns trajectory

Each row uses the same mesh, properties, material, time step and
contact parameters. Δz is the signed mean ring difference in µm.
L₂ is the cumulative force–stroke error in percent. The isolated
replays use scratch copies of the previous implementation. They are
conditional sensitivities of a nonlinear trajectory and cannot be added.

| Change | Δz 50 µs | Δz 250 µs | L₂ 50 µs | L₂ 250 µs | L₂ 2750 µs |
|---|---:|---:|---:|---:|---:|
| Previous implementation | −0.086626 | −123.565 | 0.1696 | 5.6084 | 18.2957 |
| Stop normal velocity on predicted wall crossing | −0.086626 | −123.651 | 0.1696 | 5.6108 | 18.2151 |
| Four-triangle contact projection | −0.086626 | −123.565 | 0.1696 | 5.6084 | 18.3098 |
| Dimensional spin metric in SI | −0.085305 | −110.325 | 0.1696 | 3.7416 | 18.0641 |
| Current geometry only | −0.087697 | −123.756 | 0.1689 | 5.6125 | 18.1798 |
| Small-warp cutoff | −0.086641 | −123.715 | 0.1696 | 5.5867 | 18.3511 |
| Arithmetic live factors only | −0.087717 | −120.354 | 0.1699 | 5.9061 | 18.3113 |
| Incoming yield and regularized tangent only | −0.084595 | −123.848 | 0.1697 | 5.6292 | 18.3477 |
| TYPE1 stations and moments only | −0.009634 | −116.618 | 0.3697 | 4.0518 | 17.1305 |
| Elastic transverse shear only | −0.070481 | −12.609 | 0.4163 | 7.9914 | 16.4043 |
| TYPE1 stations, moments and elastic shear | −0.000086 | −8.703 | 0.0350 | 6.3898 | 14.4332 |
| Above plus incoming and arithmetic factors, scratch replay | −0.000691 | −3.711 | 0.0353 | 4.8094 | 13.7093 |
| Production, all corrections | −0.000691 | −3.711 | 0.0353 | 4.8094 | 13.9014 |

Elastic transverse shear has the largest individual effect on the
250 µs ring height. It worsens the early force norm in isolation.
The combined changes improve both. Swapping contact projection has
zero effect through 250 µs. The wall replay changes the 250 µs error
by less than 0.09 µm. No single mechanism explains the remaining
local residuals or the n=1 late-fold error.

## Matched full strokes

The Engine control uses `/DTIX` for both initial and maximum steps,
with no added mass. Mini sets `dt_init = dt_max`. The native clock
has 34,376 rows at 80 ns and 68,751 at 40 ns. Because TH precedes
the drift, a stop on a grid point can omit the last row. The matched
driver requests another half step (40 or 20 ns) and verifies every
time through 2.750000 ms, or 250.08 µs for the short n=1 test.
The short comparison needs all 3,127 rows to center the 250 µs impulse.
Only the measured common rows enter the comparison. Contact signal
means positive mini normal force or positive native elastic contact
energy. The free-step observer instead
uses the recorded geometry.

| CPU f64 | Peak kN, mini / native | Mean kN, mini / native | EA J, mini / native | Onset µs, mini / native | Fourth reversal µs, mini / native |
|---|---:|---:|---:|---:|---:|
| 80 ns, n=0.5 | 172.052 / 172.126 | 41.833 / 42.930 | 3011.98 / 3090.97 | 285.04 / 289.28 | 2042.72 / 1975.92 |
| 40 ns, n=0.5 | 172.084 / 172.096 | 41.871 / 42.923 | 3014.68 / 3090.47 | 284.96 / 289.20 | 2043.20 / 1977.12 |
| 80 ns, n=1 | 150.467 / 150.476 | 35.962 / 36.625 | 2589.25 / 2637.00 | 287.44 / 292.32 | 1781.20 / 1795.20 |

| Case | Previous full L₂ | 50 µs | 250 µs | 1 ms | 2 ms | Full L₂ | Peak error | Mean and EA error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Free n=0.5 | 19.8691% | 9.3595% | 8.8398% | 9.3447% | 12.0840% | 12.8955% | 12.8730% | 2.6066% |
| 80 ns n=0.5 | 18.2957% | 0.0353% | 4.8094% | 7.2901% | 13.1171% | 13.9014% | 0.0427% | 2.5557% |
| 40 ns n=0.5 | 18.1117% | 0.0172% | 5.0671% | 7.1473% | 13.1644% | 14.0941% | 0.0068% | 2.4522% |
| 80 ns n=1 | 19.6295% | 0.0225% | 2.6551% | 7.6309% | 14.3511% | **17.4947%** | 0.0056% | 1.8109% |

Relative to 80 ns the 40 ns curve changes by 2.9254% in mini and
1.5758% in OpenCourant. These two steps do not establish convergence.
At 80 ns and n=0.5 the signed IE errors at 50, 250 and 2750 µs are
−0.0080, +1.3128 and −91.3756 J. Corresponding impulse errors are
+0.00021, −0.03481 and −2.68712 N s. At n=1 the signed IE errors
are +0.0164, +3.4928 and −30.0166 J. The last control exceeds 15%
despite the very small peak error and remains **BLOCK**.



The fraction of integrated squared force error after 50 mm is 65.92%
for free stepping, 78.80% at 80 ns and 80.76% at 40 ns. For n=1 it
is 86.11%. In that control the cumulative L₂ first exceeds 15% at
2.61 ms, after the fifth all-face reversal at 2.48664 / 2.50544 ms.

## Why the remaining error depends on the projection

Changing only the spin projection on the corrected trajectory isolates
the largest residual. For a warped quad let rᵢ be its centered local
coordinates, nᵢ the unit corner normals and A the area. Define

* C = Σ[(rᵢ·rᵢ)I − rᵢrᵢᵀ], with units of length squared.
* P = Σ[I − nᵢnᵢᵀ], dimensionless.

In `engine/source/elements/shell/coquez/`, `czcorc.F:338–361,570–580`
passes the local coordinates to `czcorp5.F:80–126,217–251,306–341`.
For warped elements its spin matrix is C + P. The force operation is
in `czproj.F:970–978,1078–1147`. Mini uses C/A + P, or equivalently
C + AP in dimensional coordinates, with reciprocal scale factors on
the rates and their conjugate forces. The distinction changes the
relative weight of angular and translational motion.

For the initial shell 1 (nodes 1, 2, 42, 41), z₁²/LM = 6.71154×10⁻⁵,
so the flat-element shortcut does not apply. Czz = 7.200967×10⁻⁵ m²,
Pzz = 0.001073559 and A = 3.600483×10⁻⁵ m². The numeric ratio Pzz/Czz
in the native matrix changes from 14.908535 in metres to 0.000014908535
in millimetres. Mini's APzz/Czz is 0.0005367793 in both systems.

### One change at a time on the corrected code

These 80 ns CPU float64 replays use the same signs and units as the
earlier sensitivity table. For the dimensional replay only, set both
`sm` and `s` in `_shell4_qeph_kernels.py` to one in a separate SI copy,
leaving all gradients, work, coefficients and contact rules unchanged.
The Gauss replay changes the positions and both sets of quadrature
weights. The committed-factor replay uses end-state yield and tangent
with the TYPE1 force weights. The current-geometry replay samples the
end of the drift for the rates.

| n | Change from production | Δz 50 µs | Δz 250 µs | L₂ 50 µs | L₂ 250 µs | L₂ 2750 µs | EA (J) | Fourth fold (µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | Unchanged | -0.000691 | -3.7112 | 0.03533 | 4.80936 | 13.90144 | 3011.98 | 2042.72 |
| 0.5 | Cancel predicted normal crossing | -0.000691 | -3.7452 | 0.03533 | 4.66234 | 13.79669 | 3014.84 | 2041.12 |
| 0.5 | Suppress small warp | -0.000685 | -3.6858 | 0.03532 | 4.81169 | 13.75619 | 3013.59 | 2043.92 |
| 0.5 | Use current geometry | -0.002748 | -3.9422 | 0.03133 | 4.95423 | 14.02019 | 3009.60 | 2045.68 |
| 0.5 | Dimensional spin metric in SI | -0.000176 | 0.3501 | 0.03082 | 0.06913 | 3.71381 | 3087.21 | 1976.88 |
| 1 | Unchanged | -0.000296 | -8.7659 | 0.02251 | 2.65511 | 17.49471 | 2589.25 | 1781.20 |
| 1 | Include shear in plastic return | 0.003988 | -107.0118 | 0.49500 | 4.17048 | 22.31252 | 2495.87 | 1796.48 |
| 1 | Gauss stations and moments | -0.014788 | -6.9425 | 0.45101 | 5.38525 | 19.20548 | 2640.19 | 1794.96 |
| 1 | Committed yield and force-weighted factors | -0.001766 | -11.0056 | 0.02052 | 2.90881 | 18.20846 | 2593.82 | 1782.88 |
| 1 | Cancel predicted normal crossing | -0.000296 | -8.6316 | 0.02251 | 2.68999 | 17.35600 | 2591.75 | 1777.84 |
| 1 | Suppress small warp | -0.000182 | -8.7324 | 0.02262 | 2.65121 | 17.66984 | 2588.07 | 1782.24 |
| 1 | Use current geometry | -0.000164 | -8.9925 | 0.01418 | 2.66585 | 18.78936 | 2589.90 | 1787.44 |
| 1 | Dimensional spin metric in SI | 0.000133 | 0.3344 | 0.01041 | 0.06806 | 3.20778 | 2642.17 | 1797.52 |

At 250 µs the SI dimensional replay moves node 10 to 2140.149 µm
(reference 2140.874 µm) and shell 1 M2 to 28.048 N (reference 28.207 N).
Over all 3,125 drifts the peak individual height difference drops from
628.713 to 2.746 µm, and the peak mean difference drops from 7.484 to
0.390 µm. Peak shell 1 xz and yz errors fall from 176.90 and 344.70 MPa
to 7.31 and 10.05 MPa. The peak M2 error drops from 219.92 to 1.78 N.
The 0.24 µs first-yield discrepancy remains 28.71 MPa. This separates
the first-yield event from the later geometric amplification.

### Changing the work unit only

`tests/m10_tube_units.py` takes the saved matched histories. In each
Starter it changes just the **second** unit row from kg-m-s to kg-mm-s.
The input values, Engine, time steps, thickness and physical loads stay
fixed. Starter warning 754 indicates the conversion. The output mass is
16.50554394146 kg. The reported added mass stays constant at the
roundoff of the initial mass sum. Forces, travel and energies are
converted back to SI before applying the same comparison integral.

| Run | Δz 250 µs (µm) | L₂ to 50 µs | To 250 µs | To 2750 µs |
|---|---:|---:|---:|---:|
| OpenCourant n=0.5 | −14.34256 | 0.0127647% | 6.2746096% | 14.2911584% |
| Mini n=0.5 | +2.43×10⁻¹¹ | 0.0000546% | 0.0000603% | 0.0000473% |
| OpenCourant n=1 | −21.07941 | 0.0214051% | 3.2550600% | 16.4798198% |
| Mini n=1 | −4.45×10⁻¹² | 0.0000539% | 0.0000683% | 0.0000488% |

The native trajectories separate before self-contact. Repeating the
native run with explicitly converted kg-mm-s input and work units
also gives 14.2912% and 16.4798% full-stroke changes. A dimensional
projection would trade away invariance to the chosen length unit.
The production code retains the normalized spin and its force transpose.
The SI-only replay diagnoses the gap. It does not qualify the n=1 control
or establish that the projection explains all residual error.


## Gates and reproduction

The regression suite enforces 2% between CPU and CUDA at the same
precision and 5% across precisions for peak, EA, mean and curve L₂.
The free-step test requires native peak, first millisecond and full L₂
within 15%, mean and EA within 10%, at most one fold difference
and fourth-fold delay within eight 10 µs bins. Both solvers must
have contact after 2 ms and final |HG/IE| ≤5%. Native late contact
requires positive compression and elastic contact energy together.
The 80 ns test also enforces the primary full curve limit. Both
exponents retain the first 625 drift checks and must have zero
self-contact and curve L₂ ≤15% through 250 µs. The separate n=1
full-stroke command below returns a nonzero status.

Use fresh directories. The tube pytest command saves all four histories and
the shared native reference. The figure and free-step qualification
reuse these arrays. Each fixed-step command writes per-cycle NPZ data,
the decks, TH and listings before returning a nonzero exit status if
the physical limits fail.

```powershell
$env:PYTHONPATH = "$PWD;$PWD\tests"
.venv\Scripts\python.exe tests/m10_precontact.py scratch/tube-front
.venv\Scripts\python.exe docs/generate_verification_figures.py --precontact-results scratch/tube-front
.venv\Scripts\python.exe -m pytest -v -s tests/test_m10_tube.py --basetemp=scratch/tube-verification
.venv\Scripts\python.exe docs/generate_verification_figures.py --tube-results scratch/tube-verification
.venv\Scripts\python.exe tests/m10_tube_trace.py scratch/tube-verification --free
.venv\Scripts\python.exe tests/m10_tube_trace.py scratch/control05 --exponent 0.5
.venv\Scripts\python.exe tests/m10_tube_trace.py scratch/control1 --exponent 1
.venv\Scripts\python.exe tests/m10_tube_trace.py scratch/control40 --exponent 0.5 --refine
.venv\Scripts\python.exe tests/m10_tube_units.py scratch/control05 scratch/mm05
.venv\Scripts\python.exe tests/m10_tube_units.py scratch/control1 scratch/mm1
```
