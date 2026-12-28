# Known Issues & Deferred Items

> Tracked residual findings from M3 Independent Audit Round 6 (`gpt-6.3-astra xhigh`, thread `01a29e47-1dea-70a3-a030-13cc172eeee5`) and deferred architectural debt. Nothing here is silently waived: every reproducible failure mode is recorded verbatim with its root cause and planned resolution.

## M10 closed square tube · linear hardening remains BLOCK

The primary n=0.5 case meets the 15% full force–stroke L₂ limit in
CPU float64 at free steps (12.8955%), 80 ns (13.9014%) and 40 ns
(14.0941%). The separate n=1 control reaches **17.4947%** at 80 ns.
Its cumulative error first crosses 15% at 2.61 ms. A total of 86.11%
of the squared force error occurs after 50 mm. Peak error is 0.0056%
and the mean and EA errors are 1.8109%. This control remains open.

At n=0.5 the 80 ns ring height difference at 250 µs fell from
123.565 to 3.711 µm after correcting TYPE1 force and moment weights,
elastic transverse shear and the incoming LAW2 stabilization factors.
The maximum individual difference is still 628.71 µm at node 10.
Shell 1 moments and shear remain sensitive to the trajectory.
The largest identified sensitivity is the native dimensional spin
projection in `engine/source/elements/shell/coquez/czcorp5.F:217–251`.
Substituting it in an SI replay reduces n=1 L₂ to 3.2078%. Changing
only the work length from m to mm changes the n=1 OpenCourant curve
by 16.4798% and mini by 0.0000488%. The normalized production projection
preserves unit invariance. The first-yield difference persists in the
projection replay. A unique cause for every residual remains unproven.
Local field accuracy, mesh convergence, pure edge–edge crossings and
the final 62 ns of native free stepping remain unverified.

Run `.venv\Scripts\python.exe tests/m10_tube_trace.py scratch/control1 --exponent 1`
with the environment in [the tube report](m10_tube.md). The command
writes both histories and exits nonzero on the 15% check. The main
test suite independently enforces 15% on the primary free and matched
80 ns full strokes. The short n=1 regression covers only the first
250 µs. It requests the native stop at 250.12 µs so the 250.08 µs row
is available to center the final impulse. No acceptance threshold was relaxed.

## M10 curved-strip impact · RECORD

The original free recoil at 5 m/s per pin is sensitive to elastic wave
phase near the 0.600 mm gap. The 72-quad strip stays open during recoil,
while 88 and 104 quads close again. Their combined force errors against
104 quads were 38.815% and 18.191%. The dynamic force curve remains
unqualified. Independent projection and force reconstruction reproduced
the observed recoil forces within 2.62 × 10⁻¹³ N.

The §1.8.1 quasi-static test starts from rest and applies a smooth 12 N
cycle. Its CPU float64 combined errors are 4.857% and 2.199% on 20 and
24 quads against 28. See [the impact diagnosis and separate quasi-static
measurements](m10_strip.md) for the mesh and step studies, energy checks
and reproduction commands.

## M3 Verification Baseline

Before freezing M3, the full test suite and native cross-checks passed:

- **Pytest**: `436 passed in 143.63s` (`0` failures, `0` errors, `0` skips) across CPU, CUDA (`RTX 3060 Laptop`), `float32`, and `float64`.
- **Native OpenCourant cross-checks (6/6 within 2% tolerance)**:
  - `LAW36`: IE `0.010%` / mean nominal stress `0.158%`
  - `LAW36_softening`: IE `0.148%` / mean nominal stress `0.268%` (both eroded)
  - `LAW44`: IE `0.025%` / mean nominal stress `0.333%`
  - `PLAS_ZERIL (C4=0)`: IE `0.024%` / mean nominal stress `0.271%`
  - `LAW2 + JOHNSON`: IE `0.036%` / mean nominal stress `0.097%` / initiation `1.775%` (both eroded)
  - `LAW2_cap (ICC=1)`: IE `0.010%` / mean nominal stress `0.359%`
- **R6 Regression Sweeps**: `2,886/2,886` historical parser mutations (0 silent changes), `1,152/1,152` compiled constitutive sweeps (CPU+CUDA, fp32+fp64), `104/104` historical LAW36 hidden crossings (safe status 4), `404/404` coincident-knot probes (safe status 4), `20,000` scaled-product reconstructions exact (`R5-L01` fixed), `1,800/1,800` endpoint probes (`R4-M01` fixed).

The four items below (`R6-H01`, `R6-H02`, `R6-H03`, `R6-M01`) are synthetic adversarial variants outside standard decks and historical regressions. They are documented here instead of pursuing an open-ended single-exemption ratchet. `R2-L01` was resolved in Phase C (`7fcb27f`).

---

## R6-H01 — Positional `.rad` fields still bypass validation on ambiguous rows

- **Severity**: High (synthetic adversarial input)
- **Locations**: `miniexp/io/rad/cards.py:104-120,145-151`, `miniexp/io/rad/materials.py:100-109,181-195`
- **Root cause**: `_fixed_fields` auto-guesses between fixed-width positional parsing and whitespace free-format parsing when ambiguous boundary-crossing tokens appear.

### Variant A: Invalid `ICC` accepted through a later integer-to-float junction

Minimal LAW44 rate card (252/252 invalid ICC rows accepted in R6 sweep across LAW2 and LAW44, omitted first/second rate parameters, ICC 3–9, and nine zero-field widths):

```python
row = (
    f"{5000:20d}"
    + " " * 20
    + f"{3:10d}{0:10d}"
    + "0".ljust(20)
)
```

| Parameter | Positional | Imported |
|---|---:|---:|
| `C` | `5000` | `5000` |
| `P` | Blank | `3` |
| `ICC` | `3` (unsupported) | **`1` (accepted)** |

`LAW2` exhibits the same bypass, importing `eps0_dot=3` and `ICC=1`.

### Variant B: Lone scientific-token exemption (`left_sci`) absorbs a second field

Minimal reproduction (144/144 additional scientific mutations changed values):

```python
row = "5.000000000000000E+3" + "4".ljust(20)
```

Explicit positional parsing returns `[5000.0, 4.0]`; automatic LAW44 import produces `C=5e34, P=1`.

Other verified examples:

| Card | Intended fields | Imported fields |
|---|---|---|
| `LAW2` hardening | `2e8, 1` | `2e81, 0` |
| `PLAS_ZERIL` | `.004, 1` | `4e-31, 0` |
| `/DT` | `.8, 1` | `8e-11, 0` |

The `PLAS_ZERIL` case bypasses forced-filtering rejection; the `/DT` case silently discards unsupported nonzero `Tmin`.

### Planned resolution

Compare complete positional and whitespace interpretations whenever a numeric token crosses a valid field boundary (including partial `i+f` junctions), remove the unconditional `left_sci` exemption when conflicting positional interpretations exist, or require explicit fixed-width vs free-format selection for genuinely ambiguous inputs.

---

## R6-H02 — `LAW36` jumps past verified first crossings on 2-ULP strain intervals

- **Severity**: High (synthetic adversarial multi-rate curve)
- **Locations**: `miniexp/materials/law36_bracket.py:170-192,288-302,317-325`
- **Root cause**: The `near_knots` heuristic restricts exact rate-knot displacement corrections using a `16.0 * (|tail0| + |tail1|)` cutoff, which misses crossings when a strain interval spans only a few float64 ULPs.

### Minimal reproduction

```python
r0 = 980.0
r1 = r0 + 4 * np.spacing(r0)
dt = 1e-6
a, b = r0 * dt, r1 * dt
x = [0.0, a, b, 0.004]

curves = [
    (r0, x, [540e6, 540e6, 940e6, 940e6]),
    (r1, x, [140e6, 140e6, 540e6, 540e6]),
    (1100.0, [0.0, 0.004], [1e8, 1e8]),
    (3000.0, [0.0, 0.004], [1e8, 1e8]),
]
```

Loading: `E=2e11`, `nu=0.3`, `rho=7800`, `Dzz=5000/s`, `rate_mode="plastic"`, `eps_max=0.002`, `float64`.

Independent 75-digit arithmetic gives:
- Left strain knot: `+14.252794 MPa`
- Representable midpoint: `+4.987657 MPa`
- Right strain knot: `-4.277479 MPa`
- Exact second rate knot: `+3.076923 MPa`
- First root: `u ≈ 0.769162636503` (none of the 3 representable coordinates meets tolerance; safe outcome is status `4` preserving the element).

Observed on both CPU and CUDA, linear and logarithmic rate interpolation: **status `0`, `Δep=0.0029`, `active=0`** (incorrect deletion).

A second variant at `r0=981.0`, separation `32` rate ULPs, and parallel ramps `539→939 MPa` and `139→539 MPa` shows the same failure on all 4 runs. Broader R6 sweep: `156` safe status `4`, `364` incorrect status-`0` deletions out of `520` mathematically verified early crossings.

### Planned resolution

Preserve exact rate-product displacements throughout interval merging and endpoint evaluation, remove the `16 * (|tail0| + |tail1|)` cutoff, and evaluate both strain and rate endpoints in exact mathematical order (including rate knots lying just outside a rounded strain interval).

---

## R6-H03 — Rounded `LAW36` interpolation creates false tangencies

- **Severity**: High (synthetic adversarial near-zero residual)
- **Locations**: `miniexp/materials/law36_plas_tab.py:103-109,148-158`, `miniexp/materials/law36_bracket.py:317-325`
- **Root cause**: Rounding in non-dyadic rate-weight division or strain interpolation can flip a tiny positive residual negative before `residual_64`, accepting a false tangency at `Δep = 2**-10`.

Loading for both variants: `E=2**38`, `nu=0`, `Dzz=-3072/s`, `dt=2**-20`, `rate_mode="total"`, `eps_max=0.0015`.

### Variant A: Rate-weight rounding (`4/5`)

```python
x = [0.0, 2**-10, 0.0011, 0.004]
y0 = 99999999.99999994
y1 = 478316480.0

curves = [
    (1024.0, x, [y0, y0, 1e8, 1e8]),
    (3584.0, x, [y1, y1, 1e8, 1e8]),
]
```

- Exact minimum: `+1/83886080 Pa`
- Minimum with rounded weight: `-4.87970e-9 Pa`
- Observed (CPU & CUDA): **status `0`, `Δep=0.0009765625`, `active=1`** (true later root `≈ 0.00171059308`).
- The equality check at `law36_plas_tab.py:151` cannot prove exact division because a rounded quotient multiplied by its denominator can round back to the numerator.

### Variant B: Strain interpolation rounding

```python
v = 116527958.90909089
curves = [
    (2048.0, [0.0, 0.0011, 0.0012, 0.004], [6e8, 7e8, 1e8, 1e8]),
    (4096.0, [0.0, 2**-10, 0.00099, 0.0011, 0.004], [v, v, 1e6, 1e6, 1e6]),
]
```

- Exact minimum: `+1.14793356e-8 Pa`
- Rounded residual: `-7.45058060e-9 Pa`
- Observed (CPU & CUDA): **status `0`, `Δep=2**-10`, `active=1`** (true first root `≈ 0.00183064638`).

### Planned resolution

Propagate interpolation uncertainty bounds through both strain evaluation and rate-weight division, and gate both signs of near-zero residuals (returning status `4` whenever the sign cannot be established reliably).

---

## R6-M01 — Exact logarithmic tangency unnecessarily rejected in `LAW36`

- **Severity**: Medium (conservative false rejection, safe status `4`)
- **Locations**: `miniexp/materials/law36_plas_tab.py:142-146`, `miniexp/materials/law36_bracket.py:325,354-357`
- **Root cause**: `inexact` does not exempt identical curve ordinates (`y1 == y0`), where the logarithmic interpolation weight contributes zero uncertainty.

### Minimal reproduction

Using the same loading as `R6-H03`:

```python
x = [0.0, 2**-10, 0.0011, 0.004]
y = [402653184.0, 402653184.0, 1e8, 1e8]
curves = [(2048.0, x, y), (4096.0, x, y)]
```

- Linear rate interpolation (CPU & CUDA): **status `0`**
- Logarithmic rate interpolation (CPU & CUDA): **status `4`** (unnecessary rejection)

### Planned resolution

Recognize exact equal-ordinate interpolation (`y1 == y0`) and preserve its proven exactness while keeping conservative rejection for genuinely uncertain tangencies.

---

## R2-L01 — Upward `solver.py -> io.vtk` import and `model.py` file size (Resolved in Phase C `7fcb27f`)

- **Status**: Resolved in Phase C (`7fcb27f`)
- **Severity**: Low (architecture & maintainability debt)
- **Original locations**: `miniexp/solver.py:56`, `miniexp/model.py` (`877` lines vs `<= 800`-line target)
- **Resolution**: Split `miniexp/model.py` into the Warp-free `miniexp/model/` package (`core.py`, `entities.py`, `materials.py`, `history.py`), replaced direct `io.vtk` imports in `solver.py` with the injected `OutputSink` protocol, and enforced one-way layering via AST tests in `tests/test_phase_c_infra.py`.

---

## M4-B01 — `float32` transcendental (`pow`/`log`) 1-ULP CPU/CUDA difference near failure threshold

- **Severity**: High (irreversible boundary sensitivity in `float32` only; user-selected precision trade-off)
- **Locations**: `miniexp/materials/law02_johnson_cook.py:90-98`, `miniexp/materials/failure.py:103-108`
- **Root cause**: `wp.set_module_options({"fuse_fp": False})` eliminates FMA contraction differences (0/180,000 disagreements on fixed-exponent cases and 0/60,000 on `H01` orientations). However, IEEE-754 does not require bit-identical `pow`/`log` between CPU `libm` and CUDA `libdevice`, so a 1-ULP difference in `float32` can flip `eps_p >= eps_max` for elements sitting directly on the deletion boundary.
- **Minimal reproduction** (M4 Round 2 Audit `scratch/audit_m4_r2.md`):

```python
mat = JohnsonCookMaterial(1, "steel", 7800., E=2e11, A=2e8, B=1e9, n=.318, eps_max=.003)
m = _solid(mat=mat)
m.add_inivel([3], vz=6848.166015625)
m.output = OutputRequest(t_end=1e-6, dt_max=1e-6)
```

  In `float32`: CPU gives `ep=0.002999999793` (`active=1`, `mass=1300 kg`), CUDA gives `ep=0.003000000026` (`active=0`, `mass=0 kg`). Same class affects `hex8` (357/150,000 randomized boundary cases) and `tet4` (369/150,000).
- **M10 update**: The values above describe the M4 implementation. Johnson–Cook and Zerilli–Armstrong now evaluate the hardening powers for yield and tangent in `float64` before rounding to working precision. Other transcendental operations can still differ near a failure threshold. Use the default `float64` mode when maximum numerical precision is required.

---

## M6-N01 — Shell `Iplas=1` iterative plane stress, `Iplas=0` warning, and remaining unsupported options

- **Severity**: Note (intentional formulation choice & explicit fail-fast boundaries)
- **Locations**: `miniexp/elements/_shell_common.py`, `miniexp/elements/_shell_section.py`, `miniexp/io/rad/properties.py`
- **Description**: `shell4` (`Ishell=1` BT and `Ishell=24` QEPH) and `tri3` (`/SH3N`, `Ish3n=1/2`) enforce $\sigma_{zz} = 0$ via precision-aware, scale-invariant secant iterations reusing the 3D `MaterialLawSpec` kernels, corresponding to Radioss `Iplas=1` (iterative plane stress). The stopping and hardening updates differ from the native LAW2 path, as the M10 tube demonstrates.
  - In `.rad` import, `Iplas=1` is accepted silently, `Iplas=0` emits a `UserWarning` and runs `Iplas=1` (OpenCourant defaults `Iplas=0` to non-iterative radial return `Iplas=2`), and `Iplas=2` raises `ValueError`.
  - **Implemented (M6 + M6.5)**: `Ishell=1` (`0->1`), `Ishell=24` (QEPH, default `Dn=0.015` and effective TYPE1 group `Dm=0.015`), `Ish3n=1/2` (`0->2`), `Ismstr=0/2`, `N=1..9` (`0->5`, with `N=1` membrane-only), and `/FAIL/JOHNSON` `FAILIP=0` (all-IP deletion with per-IP zero-stress latching).
  - **Explicitly rejected (`ValueError`)**: `Iplas=2`, `Ishell=12` (QBAT), `Ish3n=30/31`, `Idrill`, `Ipinch`, `Ithick`, `Ipos`, `Istrain`, `P_Thick_Fail`, `Dm != 0`, `Dn < 0`, `Dn != 0` on non-QEPH shells, degenerate 3-node `/SHELL` (`n3 == n4`), and `FAILIP=1` on multi-IP shells.

---

## M6.5-N01 — QEPH mixed-fiber `fac_m` weighting (Gauss vs OpenCourant arithmetic mean)

- **Severity**: Low / Note (Round 2 Audit P2, intentional weighting choice)
- **Location**: `miniexp/elements/_shell_section.py`
- The direct Python Gauss default weights live fibers by their surviving integration weights. A three-point section with yielding faces and an elastic center has `fac_m = 4/9`. Homogeneous TYPE1 LAW2 uses the arithmetic mean in `engine/source/materials/mat_share/mulawc.F90:2836–2845` and gives `1/3`. The reader selects TYPE1 automatically, and Python callers can specify `type1_integration=True`.
