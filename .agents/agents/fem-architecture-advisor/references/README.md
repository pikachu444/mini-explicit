# `fem-architecture-advisor` Knowledge Base Index

> Portable, repository-embedded reference directory shared by both Antigravity (`.agents/agents/fem-architecture-advisor/agent.md`) and Codex (`.codex/agents/fem_architecture_advisor.toml`). Drop new domain notes here so any machine or remote server with this repo clone gets the same architectural context.

## Planned / Optional Reference Notes

Add focused Markdown notes here as milestones land (keep each concise and factual):

- `elements_solid_shell.md` — `hex8` / `tet4` / `shell4` / `tri3` DOF layouts, rotational mass/inertia, hourglass conventions
- `contact_spatial.md` — Rigid wall LCP vs Gauss-Seidel, BVH / spatial hash broad-phase, penalty stiffness scaling
- `warp_perf.md` — Warp JIT cache behavior, compile-time drivers, CPU vs CUDA crossover measurements
- `opencourant_map.md` — Exact OpenCourant Fortran ↔ `miniexp` Python module correspondence and sign conventions

## Architectural baseline through M10

- **Milestones complete**: **M0–M10** (M9 baseline: `2,614 passed`; M10 full unfiltered run: `3,214 passed, 0 failed, 0 errors, 0 skipped`, followed by approved fast post-fix rerun: `3,012 passed` fast suite + `885 passed` targeted 8-file suite, `0 failed, 0 errors, 0 skipped`; Design & Correctness auditors both `PASS WITH NOTES` with zero P0/P1).
  - M8 introduced 1D `truss`, `beam`, and `spring` elements with polymorphic `Property` capability selection.
  - M9 introduced directed `/INTER/TYPE7` penalty contact and Coulomb friction (`fa43632`), extracted event orchestration into `miniexp/_contact_orchestrator.py` (`0742f84`), and added `docs/verification.md` with simulation-generated SVGs (`06d6e81`).
  - M10 adds `tri3`/`shell4` `/INTER/TYPE7` self-contact (`self_contact=True`), device-resident CSR direct-incidence adjacency exclusion (`excluded_csr_indptr`/`excluded_csr_indices`), `wp.vec3d` contact/load accumulators, deletion-aware friction cleanup, `separated()`/convex-Hessian optimizations, time-varying load curves with independent host preflight, overflow-safe KE, exact CSR memory accounting, plus shell correctness fixes uncovered by `dt`-matched closed-tube debugging (OpenCourant TYPE1 `Dm=0.015` membrane viscosity with `MaterialLawSpec` wave-speed hook, plane-stress secant convergence past return-map switches, TYPE1 integration/transverse-shear/plastic-stabilization fixes, deterministic QEPH corner gather with f64 force/moment accumulation, f64 LAW2 hardening/rigid-spin projection, and Hill/TYPE1 fail-fast validation). Closed square-tube native L2 is `12.60%` (f32) / `12.90%` (f64) and `13.90%` at matched 80 ns (`<= 15%` hard gates passing across CPU/CUDA × f32/f64). See `docs/verification.md` and `docs/m10_tube.md`.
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
- **Independent governance**: `.codex/agents/design_auditor.toml` (`gpt-6.3-astra`, `xhigh`, read-only) audits layering, coupling, capability flags/hooks, Warp invariants, module cohesion, and AST guardrails before milestone commits.

## Resolved Historical Debts

- **`R2-L01`** (resolved in Phase C): `solver.py -> io/vtk.py` upward import eliminated via `OutputSink` + `model/history.py`; `model.py` split into `miniexp/model/` package.
- **M7 shared-layer coupling & Radioss parser cycle** (resolved pre-M8): `elements/`, `model/core.py`, `model/entities.py`, `materials/failure.py`, and `io/rad/` decoupled and guarded by AST tests.

## Active Tracked Notes (`docs/known_issues.md`)

- **`R6-H01`** (High, synthetic): `io/rad/cards.py` ambiguous fixed vs free auto-guessing.
- **`R6-H02` / `R6-H03` / `R6-M01`** (High/Medium, synthetic): `law36_bracket.py` & `law36_plas_tab.py` near-knot/rounding edge cases.

## M10.5a implementation

- `miniexp/model/contact.py` resolves one or two passes, checks cyclic winding and builds node-to-parent-face exclusion rows. Opposite vertices of the owning solid are excluded. Other elements in the same part remain eligible.
- `miniexp/contact/symmetric.py` owns the traversals and their shared elastic potential. The signed projection in `_symmetric_projection.py` distinguishes TYPE24 shell offsets from TYPE25 interpolated gaps. Solid search depth adds no physical clearance.
- See `docs/verification.md` for measured results and open gates. Internal-face erosion, mixed element families within one contact skin, and active edge options are outside the M10.5a implementation (separate homogeneous sides, such as a solid main and shell secondary, are supported).

## M10.5b standalone shell edge contact

- Use `EdgeContact` for `/INTER/TYPE11` on the original free shell perimeters selected by `/LINE/EDGE`. With `Idel=2`, the first deleted parent disables its edge permanently. A neighbor outside the selected set can be a parent. An exposed interior seam never joins the line.
- Each nonincident pair has its own hyperbolic spring. Preserve the closest points and use the opposing edge ID for incremental friction. For doubly eligible pairs, mirror traction on both history rows and scatter force, energy and stability once. Keep activity flags binary.
- Probe all cutoffs before assembly. Remove both members of a doubly eligible pair. See `docs/theory.md` and `docs/verification.md` for the dimensionless cutoff, differences from OpenCourant and measured results.

## M10.5c shell free boundaries

- TYPE25 `Iedge=1` maps to `PenaltyContact.edge_mode=1`. For `Idel=2` refresh binary active/free flags and surviving parent properties on the device. Discard dead-edge histories. Mixed shell-solid opposition keeps signed projection. The rejected `_paired_rim()` cone loaded disjoint solids and produced positive closed-path work.
- Freeze welded sheet labels and counts at `t=0`. Integrate on the initially coarser sheet, averaging directions for equal counts. Maximize spring energy over eligible live opposing facets. A remote unloaded cut must preserve the stored energy. Check loaded deletion separately. Certify swept separation independently over the full triangle fans.
- Construct both fan centers in a common local frame. Compare each fan triangle with the strict minimum within 64 binary64 epsilons of the local diameter/distance scale. A convex planar fan has one nearest projection per source point regardless of cyclic order. Preserve distinct tied projections on a crease. Share the welded maximum of `sqrt(k) * p` within each candidate's own `sqrt(k) * tolerance`, independent of BVH order.
- Average complete elastic nodal gradients `w_i n` over the highest-ranked ties without renormalizing. Contract those gradients with the nodal velocities for normal damping. Check cancellation before using the separate unit axis for slip and separation. Reject float32 packing that reverses the separation axis even for an unloaded pair. Cap friction by the resultant normal load.
- Lower the rank of an edge or vertex projection if distance decreases along an incident source edge. Check both inward face directions and outgoing edges at endpoints before granting a rim pair priority or history. Split viscous traction among all tied eligible free-edge pairs in `edge_mask`, regardless of normal direction. Check both endpoint degrees against four slots and compare masks during float32 packing. Storage order and external renumbering must preserve overflow.
- Keep active edges on TYPE24, solid edge modes and the node-group combination unsupported. The erosion T-file `ECONTV` counter is 0.1116428 J. Independent assembled midpoint dashpot work is 0.207499085 J. See `i25for3e.F:338–355,1664–1668`, `hist2.F:315–318` and `docs/verification.md`.

## Upcoming Milestones (M11-M13)

- **M11**: TYPE24/25 accept `Irem_i2=0/1` (0 selects the default 1, which removes tied pairs). Resolve this setting from the reader into the IR before enabling `/INTER/TYPE2`. Apply bilateral surface and edge exclusions to packing, search, quadrature, stability, assembly and history. Preserve unrelated contacts and verify force transfer, inertia and boundary condition sequencing.
- **M12**: LS-DYNA `.k` reader (format-neutral IR & unit conversion reuse, zero Radioss leakage).
- **M13**: Performance scaling (100k–1M elements on CPU/GPU, specialization-cache churn, precision profiling).
