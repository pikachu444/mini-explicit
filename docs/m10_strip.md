# M10 curved-strip buckling and unloading

This Tier 2 case borrows the curved-column self-contact mode from NAFEMS
CGS-9. The geometry, loads and measurements are project-specific. There is
no official reference table or native strip comparison here.

## Why the impact study failed

A 5 m/s approach at each end with 0.2 g per pin excited free elastic
flexural oscillations. There was no structural damping. TYPE7 retained
its default normal damping during contact. For the original 15 mm limbs,
1.2 mm bow, 1.6 mm lip spacing and 14 mm return, the unloading force
norms were 104.432% and 48.748% relative to 104 quads. The combined
errors were 38.815% and 18.191%. The impact curve remains unconverged.

To reproduce that geometry, use the same thickness, width and material
as below. Use the upper bend control points (0, 0.8), (7, 0.8),
(14, 12) and (14, 0) in mm, sampled by arc length and mirrored about
z = 0. Guide just the end pins in x and leave rotation about y free.
Give the upper limb −5 m/s in z, multiply by cos(πu/2) along the bend
at Bézier parameter u, and reverse signs below. Use no applied loads
and run to 1.2 ms. The old reaction comparison used 50 µs impulse bins.

The CPU float64 recoil check below uses the 600–760 µs window. The bend
was refined separately after 104 quads because subdividing each limb
into 28 or 32 chords would put local neighbors inside the 0.600 mm gap.

| Quads | Chords per limb / half bend | Minimum lip distance (mm) | Time (µs) | Peak nodal force (N) |
|---:|---:|---:|---:|---:|
| 72 | 16 / 20 | 0.673416 | 688.026 | 0 |
| 88 | 20 / 24 | 0.598218 | 679.270 | 4.4331 |
| 104 | 24 / 28 | 0.596815 | 674.670 | 7.7630 |
| 106 | 24 / 29 | 0.596210 | 673.219 | 9.2523 |
| 108 | 24 / 30 | 0.596243 | 671.593 | 9.1372 |

At the original 0.5 µs step cap the two finest bends differed by 0.032 µm.
Reducing the cap to 0.125 µs on 72, 88 and 104 quads gave 0.691055,
0.598433 and 0.598682 mm and peaks of 0, 3.7952 and 3.2056 N. Spatial
and temporal dispersion shift the phase of recoil across a grazing threshold.
A 1.403 µm difference at 88 vs 104 quads changes the peak by 3.33 N
while the unloading reaction is otherwise small.

For an independent check, project each lip onto both opposite segments
in the rail plane, repeat in the reverse direction and distribute reactions
by linear weights. For distance d below gap g, set k = (Et/2)g/d and use
k(g−d) − c vₙ with the measured staggered relative speed. The damping
coefficient is 0.05√(2mK) + 0.32m max(0,−vₙ)/d, with K = kg/d on approach
and k on separation. Above the gap the force is zero. See OpenCourant
`engine/source/interfaces/int07/i7for3.F` lines 278–287, 934–980 and
1075–1116, and `starter/source/interfaces/inter3d1/i7sti3.F` lines 578–615.
Across 320, 391 and 488 samples on the original three meshes the largest
component discrepancy on the observed rail was 2.62 × 10⁻¹³ N or less.
The activation and peak changes follow the measured motion. No incorrect
contact switch or element failure was observed.

## Quasi-static load cycle

`examples/m10_strip.py` uses a 4 mm wide, 0.6 mm thick elastic polymer strip
with E = 2 GPa, ν = 0.3 and density 1,200 kg/m³. Each 5.6 mm limb starts
with a 1.2 mm sinusoidal bow. A 3 mm lateral return joins the two lips,
initially 0.9 mm apart. The two rails remain in their planes. Pins and
lips slide axially and the lip guides restrain corner rotation. The BT
quads use two thickness points and default hourglass control. All nodes
and facets belong to one frictionless self-contact TYPE7 interface with
automatic stiffness, VisS = 0.05 and a constant 0.6 mm gap.

Both ends start at rest without added mass. Equal and opposite pin loads
pass through 0, 6, 12, 6 and 0 N at 0.75 ms intervals. Two rails share
each load equally. The multiplier uses quintic smoothsteps with zero
slope and acceleration at the joins, tabulated at 1,001 points. The
step cap is 0.5 µs. The 20%, 65% and 40% load levels below refer to
the applied force at one pin.

- Check KE/IE at every accepted step from 20% on loading through 20%
  on unloading, including the approach, peak and release. The low-energy
  tails remain in the force curve and all safety and balance checks.
- Both lips must stay in contact throughout the interval above 65%
  and stay apart below 40%. Brief opening and closing near initial
  touch and release are resolved at the step clock.
- Compare applied load against upper pin travel. Split at peak travel,
  traverse each branch from its low-travel end and interpolate the first
  passage of each of 101 equally spaced common displacements on its
  bracketing step. Integrate squared errors and reference loads by
  trapezoids. Sum the integrals before taking the combined relative
  square root. Require each branch and the combined norm to pass 10%,
  and first-contact travel to agree within 5% of the finest mesh.
- Integrate the net upper pin force with each staggered kick duration
  (previous plus next step)/2 and compare against momentum at every step.
  Normalize by peak momentum with limits 10⁻¹⁰ and 10⁻⁵ in double and single
  precision. KE trails the position clock by half a step. Work uses
  Δt times the new velocity, so the residual is first order in Δt.
  With zero initial energy, use peak external work to normalize the maximum
  absolute value of KE + IE + HG − external work − signed contact work.
  The balance limit is 1%. Compute the maximum simultaneous |HG|/|IE|
  over all steps, flooring the denominator at machine epsilon times peak
  external work. The KE/IE and HG/IE limits are both 5%.

## Swept clearance

A first crossing of a simple planar section requires a vertex to reach a
nonincident segment. At every accepted step, check both rails against
all nonincident segments, pruning only with whole-trajectory bounding
boxes. Every section at fixed width interpolates between the rails.
Subtract twice the maximum projected rail difference at either step
endpoint and twice the largest rail vertex drift from the available
distance. The resulting lower bound must be positive, including for
pairs pruned at the gap. The same rail correction bounds peak p/g.
The test independently checks the device exclusion list against mesh
connectivity, zero forces away from the lips, equal and opposite contact
resultants and agreement between contact activation and measured closure.

## Measured results

Warp 1.20.1 on CPU and GeForce RTX 3060 Laptop GPU. Each row uses
the 28-quad run on the same device and precision as the refinement
reference. Force errors, energy ratios and the balance residual are
percentages. The p/g column is a fraction. CUDA atomic ordering can
affect the last digits.

| Device | Quads | Onset (mm) | Loading L₂ | Unloading L₂ | Combined L₂ | Max KE/IE | Max p/g | HG/IE | Balance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU f64 | 20 | 0.232232 | 4.7380 | 4.9723 | 4.8566 | 2.1514 | 0.00203004 | 0 | 0.09096 |
| CPU f64 | 24 | 0.232991 | 1.9693 | 2.4079 | 2.1995 | 2.2694 | 0.00204158 | 0 | 0.07769 |
| CPU f64 | 28 | 0.232628 | ref | ref | ref | 3.2532 | 0.00208537 | 0 | 0.06892 |
| CPU f32 | 20 | 0.232224 | 4.7408 | 4.9734 | 4.8585 | 2.1583 | 0.00203062 | 0 | 0.09135 |
| CPU f32 | 24 | 0.232984 | 1.9748 | 2.4131 | 2.2048 | 2.2721 | 0.00204202 | 0 | 0.07810 |
| CPU f32 | 28 | 0.232626 | ref | ref | ref | 3.2497 | 0.00208670 | 0 | 0.06938 |
| CUDA f64 | 20 | 0.232232 | 4.7380 | 4.9723 | 4.8566 | 2.1514 | 0.00203004 | 3.19e-25 | 0.09096 |
| CUDA f64 | 24 | 0.232991 | 1.9693 | 2.4079 | 2.1995 | 2.2694 | 0.00204158 | 0 | 0.07769 |
| CUDA f64 | 28 | 0.232628 | ref | ref | ref | 3.2532 | 0.00208537 | 1.82e-22 | 0.06892 |
| CUDA f32 | 20 | 0.232224 | 4.7400 | 4.9683 | 4.8555 | 2.1569 | 0.00203058 | 4.54e-07 | 0.09132 |
| CUDA f32 | 24 | 0.232984 | 1.9748 | 2.4162 | 2.2066 | 2.2722 | 0.00204207 | 0 | 0.07810 |
| CUDA f32 | 28 | 0.232626 | ref | ref | ref | 3.2493 | 0.00208675 | 2.86e-08 | 0.06938 |

All twelve runs passed the swept separation check with zero crossings,
zero direct self-contact
force and zero singular deactivations. Every pin impulse check passed.
For onset, upper-lip contact impulse, bow and peak work the replay limits
are 2% across devices at matched precision and 5% against CPU float64.
The maximum combined same-mesh curve error against CPU float64 is
0.05245%. The peak load is 12 N on all meshes. CPU float64 peak upper travel is
0.316856, 0.322637 and 0.326181 mm. The corresponding upper-lip impulses
are 3.8712, 4.0239 and 4.2041 mN·s.

Doubling the coarse cycle to 6 ms gave 0.232137 mm onset, 0.316230 mm
peak travel (0.20% change), 0.7149% peak KE/IE and 0.0449% balance
error. This rate check uses the same geometry and numerical settings.

The observer in `tests/m10_replay.py` retains every drift endpoint. It
buffers coordinates, both pin-node velocities and forces, all contact
normal forces and energy channels on the device. Each transfer covers
128 steps or the remaining tail. The initial frame precedes the first
kick. Every kick, rail clearance and energy extremum still enters the
checks. A CPU regression compares a complete batch and a partial tail
with the ordinary per-step output and energy records.

In the 2026-12-29 unfiltered suite, the three CUDA meshes together
took 74.24 s in float32 and 71.98 s in float64. The corresponding
Round 4 calls took 173.26 s and 169.72 s. All 3,214 tests passed in
4,771.37 s with 33 warnings and no skips.

Run `.venv\Scripts\python.exe -m pytest -v -s tests/test_m10_strip.py`
for the matrix. To reproduce the slower control, call
`simulate_strip(6, duration=.006)` in the test module.
Regenerate the [figure](figures/verify_m10_strip.svg) with
`.venv\Scripts\python.exe docs/generate_verification_figures.py --strip`.
