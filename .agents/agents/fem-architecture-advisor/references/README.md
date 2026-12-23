# `fem-architecture-advisor` Knowledge Base Index

> Portable, repository-embedded reference directory shared by both Antigravity (`.agents/agents/fem-architecture-advisor/agent.md`) and Codex (`.codex/agents/fem_architecture_advisor.toml`). Drop new domain notes here so any machine or remote server with this repo clone gets the same architectural context.

## Planned / Optional Reference Notes

Add focused Markdown notes here as milestones land (keep each concise and factual):

- `elements_solid_shell.md` — `hex8` / `tet4` / `shell4` DOF layouts, rotational mass/inertia, hourglass conventions
- `contact_spatial.md` — Rigid wall LCP vs Gauss-Seidel, BVH / spatial hash broad-phase, penalty stiffness scaling
- `warp_perf.md` — Warp JIT cache behavior, compile-time drivers, CPU vs CUDA crossover measurements
- `opencourant_map.md` — Exact OpenCourant Fortran ↔ `miniexp` Python module correspondence and sign conventions

## Baseline Architectural Snapshot (post-M3, commit `6dc843c`)

- **Total `miniexp/` size**: `6,302` lines across `25` modules.
- **Test baseline**: `436/436` pytest passing (CPU + CUDA `RTX 3060 Laptop`, `float32`/`float64`, 6/6 native OpenCourant cross-checks within 2%).
- **One-way dependency contract (`AGENTS.md` §2)**:
  `precision.py -> model.py -> materials/ -> elements/ -> contact/ -> solver.py -> io/`

| Lines | Module | Notes |
|---:|---|---|
| 877 | `miniexp/model.py` | **Over 800-line guideline** (`R2-L01`); Warp-free pure Python/NumPy IR |
| 800 | `miniexp/solver.py` | **At 800-line guideline**; line 56 imports `EnergyHistory, VtkWriter` upward from `miniexp/io/vtk.py` (`R2-L01`) |
| 779 | `miniexp/elements/hex8.py` | Uniform-strain 1-pt `hex8`, Hughes-Winget Jaumann, combined FB HG |
| 375 | `miniexp/materials/law36_bracket.py` | Exact/scaled root-bracketing helper for multi-rate `LAW36` (`R6-H02`, `R6-H03`, `R6-M01`) |
| 363 | `miniexp/io/rad/starter.py` | Currently hard-rejects non-SI `/BEGIN` units (commercial unit support planned in Phase C) |
| 342 | `miniexp/io/vtk.py` | Contains both `EnergyRecord`/`EnergyHistory` (data model) and `VtkWriter` (I/O) |
| 311 | `miniexp/io/rad/cards.py` | Auto-guesses fixed vs free format on ambiguous rows (`R6-H01`) |
| 297 | `miniexp/materials/law36_plas_tab.py` | Tabulated multi-rate elasto-plasticity (`R6-H03`, `R6-M01`) |
| 255 | `miniexp/io/rad/materials.py` | Radioss material/curve/failure parsers |
| 250 | `miniexp/contact/rwall.py` | Planar rigid walls with `float64` work & impulse accounting |
| 237 | `miniexp/materials/failure.py` | Composable `FailureLawSpec` (`eps_max`, `/FAIL/JOHNSON`) |
| 192 | `miniexp/materials/law02_zerilli_armstrong.py` | Isothermal BCC Zerilli-Armstrong |
| 181 | `miniexp/materials/law44_cowper_symonds.py` | Cowper-Symonds |
| 177 | `miniexp/materials/law02_johnson_cook.py` | Johnson-Cook |
| 170 | `miniexp/materials/return_mapping.py` | Shared safeguarded Newton-Raphson J2 return mapping |
| 129 | `miniexp/precision.py` | `float32`/`float64` factory types + Warp device selection |
| 115 | `miniexp/io/rad/engine.py` | Strict engine keyword allowlist |
| 115 | `miniexp/materials/law01_elastic.py` | Linear elastic |
| 88 | `miniexp/io/rad/__init__.py` | `.rad` loader entry point |
| 78 | `miniexp/__init__.py` | Public top-level exports |
| 75 | `miniexp/elements/__init__.py` | `ElementHandler` protocol & registry |
| 37 | `miniexp/materials/base.py` | `MaterialLawSpec` contract |
| 35 | `miniexp/materials/__init__.py` | Material law registry |
| 12 | `miniexp/contact/__init__.py` | Contact package init |
| 12 | `miniexp/io/__init__.py` | I/O package init |

## Active Tracked Debts (`docs/known_issues.md`)

- **`R2-L01`** (Low, Phase C target): `solver.py:56` upward import of `EnergyHistory, VtkWriter` + `model.py` split (877 lines).
- **`R6-H01`** (High, synthetic): `io/rad/cards.py` ambiguous fixed vs free auto-guessing.
- **`R6-H02` / `R6-H03` / `R6-M01`** (High/Medium, synthetic): `law36_bracket.py` & `law36_plas_tab.py` near-knot/rounding edge cases.

## Upcoming Milestones Relevant to Architecture Review

- **Phase C**: `miniexp/resources.py` runtime memory pre-check & CPU fallback, commercial OpenRadioss/LS-DYNA unit systems & conversion, `R2-L01` cleanup, theory & architecture manuals (`docs/manual.html`).
- **M4**: `tet4` element family.
- **M5**: Hyperelastic / foam / viscoelastic laws (`LAW42`, `LAW70`, `LAW34`).
- **M6**: `shell4` with **6-DOF rotational nodes** (`rx, ry, rz`, rotational mass/inertia, shell section/thickness properties).
- **M9+**: Penalty contact, self-contact, tied constraints.
