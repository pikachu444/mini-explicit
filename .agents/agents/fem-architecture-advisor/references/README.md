# `fem-architecture-advisor` Knowledge Base Index

> Portable, repository-embedded reference directory shared by both Antigravity (`.agents/agents/fem-architecture-advisor/agent.md`) and Codex (`.codex/agents/fem_architecture_advisor.toml`). Drop new domain notes here so any machine or remote server with this repo clone gets the same architectural context.

## Planned / Optional Reference Notes

Add focused Markdown notes here as milestones land (keep each concise and factual):

- `elements_solid_shell.md` — `hex8` / `tet4` / `shell4` / `tri3` DOF layouts, rotational mass/inertia, hourglass conventions
- `contact_spatial.md` — Rigid wall LCP vs Gauss-Seidel, BVH / spatial hash broad-phase, penalty stiffness scaling
- `warp_perf.md` — Warp JIT cache behavior, compile-time drivers, CPU vs CUDA crossover measurements
- `opencourant_map.md` — Exact OpenCourant Fortran ↔ `miniexp` Python module correspondence and sign conventions

## Current Architectural Baseline (post-M7 / Pre-M8)

- **Milestones complete**: **M0–M7**
  - Elements: `hex8` (`Isolid=1, 24`), `tet4` (`Itetra4=0, 1000`), `shell4` (`Ishell=1` BT, `Ishell=24` QEPH), `tri3` (`Ish3n=1, 2`), rigid wall (`/RWALL/PLANE`).
  - Materials: `LAW1`, `LAW2` (Johnson-Cook + Zerilli-Armstrong), `LAW25` (Tsai-Wu composite shell), `LAW32` (Hill), `LAW34` / `/VISC/PRONY`, `LAW36`, `LAW42`, `LAW43` (Hill tab), `LAW44`, `LAW70`.
  - Composable failures: `none`, `fail_plastic_strain`, `fail_johnson_cook`, `fail_composite`.
  - Infrastructure: Warp-free `miniexp/model/` DAG (`material_base -> failures -> shell_materials -> materials -> entities -> core`), `miniexp/resources.py` pre-run memory planner (no silent precision downgrade), commercial OpenRadioss/LS-DYNA unit conversion (`miniexp/io/units.py`), modular `miniexp/io/rad/` package (acyclic via `_material_helpers.py`), `OutputSink` protocol (zero `solver -> io` imports), host/kernel separation protecting CUDA PTX caches, unique Warp modules with `fuse_fp=False` and `enable_backward=False`.
- **One-way dependency contract (`AGENTS.md` §2)**:
  `precision.py -> model/ -> materials/ -> elements/ -> contact/ -> resources.py -> solver.py -> io/`
  Enforced across all runtime modules (zero upward imports, zero runtime import cycles, AST decoupling guardrails) in `tests/test_phase_c_infra.py`.
- **Shared-layer decoupling (`AGENTS.md` §2)**:
  - Shared layers (`elements/`, `model/core.py`, `model/entities.py`, `solver.py`, `_solver_kernels.py`, `resources.py`, `contact/`) contain zero concrete `Material`/`FailureModel` imports/references, zero `isinstance` chains, and zero hardcoded `law_type`/`fail_type` branches.
  - `MaterialLawSpec` and `FailureLawSpec` live in `miniexp/materials/base.py`; `miniexp/materials/failure.py` imports zero `law*` modules.
- **Independent governance**: `.codex/agents/design_auditor.toml` (`gpt-6.3-astra`, `xhigh`, read-only) audits layering, coupling, capability flags/hooks, Warp invariants, file-size budgets, and AST guardrails before milestone commits.

## Resolved Historical Debts

- **`R2-L01`** (resolved in Phase C): `solver.py -> io/vtk.py` upward import eliminated via `OutputSink` + `model/history.py`; `model.py` split into `miniexp/model/` package.
- **M7 shared-layer coupling & Radioss parser cycle** (resolved pre-M8): `elements/`, `model/core.py`, `model/entities.py`, `materials/failure.py`, and `io/rad/` decoupled and guarded by AST tests.

## Active Tracked Notes (`docs/known_issues.md`)

- **`R6-H01`** (High, synthetic): `io/rad/cards.py` ambiguous fixed vs free auto-guessing.
- **`R6-H02` / `R6-H03` / `R6-M01`** (High/Medium, synthetic): `law36_bracket.py` & `law36_plas_tab.py` near-knot/rounding edge cases.

## Upcoming Milestones (M8–M13)

- **M8**: 1D structural elements (`truss`, `beam`, `spring`, 6-DOF beam kinematics & section properties; separate rotational capability from shell-only assumptions).
- **M9**: Node-to-surface penalty contact (`wp.HashGrid` / `wp.Bvh` broad phase, Coulomb friction, contact stiffness & memory scaling).
- **M10**: Self-contact (adjacency exclusion, deletion-aware active surfaces, thin-walled crush stability).
- **M11**: Tied contact (kinematic constraints, mass/inertia/BCS interactions).
- **M12**: LS-DYNA `.k` reader (format-neutral IR & unit conversion reuse, zero Radioss leakage).
- **M13**: Performance scaling (100k–1M elements on CPU/GPU, specialization-cache churn, precision profiling).
