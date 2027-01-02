# AGENTS.md — mini-explicit Engineering Constitution

> Authoritative coding, architecture, numerical, and verification contract for all LLMs and contributors working on `mini-explicit`. Read this file before modifying any code.

## 1. Mission & Design Philosophy

- **Goal**: A lightweight, readable, maintainable, **general-purpose** explicit FEM solver in Python + NVIDIA Warp (`warp-lang`) targeting personal PCs (16–32 GB RAM, 6–12 GB GPU).
- **Clarity over micro-optimization**, while strictly preserving **two performance invariants**:
  1. **Device-resident hot loop**: Keep nodal/element arrays on the active device; per-cycle host readback is restricted to scalar `dt` and `status` flags.
  2. **Zero runtime branching inside element kernels**: Specialize kernels on `(elem_type, law_type, failure_type, precision)` via Warp closure capture and `functools.lru_cache`.
- **General-purpose core**: `miniexp/` must NEVER contain benchmark-specific logic, magic tolerances, or example mesh builders. Benchmark geometry/drivers live in `examples/`; verification lives in `tests/`.
- **Fail-fast honesty**: Reject unsupported Radioss keywords, options, flags, ambiguous/unknown unit tokens, or incompatible material/failure combinations explicitly with `ValueError` (or `KeyError` for unknown registry IDs). Never silently ignore unsupported fields or tune physics/hourglass parameters to pass benchmarks.
- **Zero-waiver correctness policy**: Never dismiss reproducible CPU/CUDA divergence, silent input corruption, or silent wrong-answer bugs as "unlikely in practice". Either fix them cleanly or record them explicitly in `docs/known_issues.md` with exact reproduction steps and user sign-off.

## 2. Architecture, Layering & Anti-Bloat Rules

### One-way dependency direction
```text
precision.py
  -> model/              (pure Python + NumPy IR & EnergyHistory; NEVER import warp)
    -> materials/        (constitutive laws & composable failure specs)
      -> elements/       (element formulations & stateless block handlers)
        -> contact/      (rigid walls, penalty/self/tied contact)
          -> resources.py (Warp-free estimator + live VRAM/RAM planner)
            -> solver.py (time-integration RESOL loop & OutputSink protocol; ZERO io/ imports)
              -> io/     (VTK/CSV writers, units.py & Radioss/LS-DYNA readers)
```
Lower layers must never import higher layers.

### Module cohesion & package splitting
- Keep each module focused on a single cohesive responsibility; do **not** artificially split cohesive code just to hit a numeric line count.
- When a file accumulates multiple distinct responsibilities or keyword families, split cleanly into a cohesive package (e.g., `miniexp/io/rad/{__init__,cards,starter,materials,engine}.py`). Keep re-exports clean in `__init__.py`.

### Extension contracts
- **Constitutive laws**: Implement `MaterialLawSpec` (`miniexp/materials/base.py`), register in `miniexp/materials/__init__.py`. Use optional `pack_block_params` for tabulated/CSR laws.
- **Failure models**: Implement `FailureLawSpec` (`miniexp/materials/base.py`), register in `FAILURE_FACTORIES` (`miniexp/materials/failure.py`). Failure criteria MUST remain composable with compatible plastic laws — never hardcode failure logic inside a constitutive law.
- **Element types**: Implement `ElementHandler` (`miniexp/elements/__init__.py`), register via `register_element_handler`.
- **Radioss `.rad` parsing**: Every card row MUST be parsed through the shared helpers in `miniexp/io/rad/cards.py` (`_parse_row_floats`, `_parse_row_ints`, `_parse_mixed_row`). **Never** write ad-hoc `if len(line) >= 40:` slicing inside keyword parsers.
- **Shared-layer decoupling**:
  - Shared orchestration and element layers (`miniexp/elements/*.py`, `miniexp/model/core.py`, `miniexp/model/entities.py`, `miniexp/solver.py`, `miniexp/_solver_kernels.py`, `miniexp/resources.py`, `miniexp/contact/*.py`) MUST NEVER directly import concrete constitutive law modules (`miniexp.materials.law*`) or concrete `Material`/`FailureModel` subclasses, MUST NEVER contain material/failure `isinstance` chains, and MUST NEVER branch on hardcoded `law_type`/`fail_type` string literals.
  - `miniexp/materials/failure.py` MUST NEVER import concrete constitutive law modules (`miniexp.materials.law*`); shared spec dataclasses (`MaterialLawSpec`, `FailureLawSpec`) live in `miniexp/materials/base.py`.
  - Law/failure-specific behavior in shared layers MUST be delegated via polymorphic `Material`/`FailureModel` methods (Warp-free IR) or `MaterialLawSpec`/`FailureLawSpec` capability flags and hooks (Warp/elements).
  - Concrete law/failure definitions live in `miniexp/materials/law*.py`, `miniexp/materials/failure.py`, `miniexp/model/materials.py`, `miniexp/model/shell_materials.py`, and `miniexp/model/failures.py` (with public re-exports in `__init__.py` and `miniexp/model/materials.py`). Registry/table/parser modules (`miniexp/materials/__init__.py`, `miniexp/materials/failure.py`, `miniexp/model/materials.py`, `miniexp/io/rad/`) are the only permitted places to dispatch on or map concrete law/failure names or classes across families.

## 3. Warp Kernel & Numerical Invariants

- **NEVER use `from __future__ import annotations`** in any module defining `@wp.kernel`, `@wp.func`, or `@wp.struct` (breaks Warp closure resolution).
- **Warp compilation** — Every module defining `@wp.kernel`, `@wp.func`, or `@wp.struct` must call `wp.set_module_options({"fuse_fp": False, "enable_backward": False})` at module scope. This prevents CPU/CUDA FMA divergence and disables unused adjoint code generation.
- **Kernel specialization** — Use `@wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})` on every closure, including test probes. Warp creates each unique module with independent defaults. Explicitly disable both options there and use `@wp.kernel(enable_backward=False)` on static kernels. Cache geometry and mass kernels independently of material and failure laws, retaining distinct property layouts and formulation-specific inertia. See `tests/test_phase_c_infra.py` for AST and runtime checks.
- **Dual precision (`float32` / `float64`)**: Build kernels via `Precision` factory types (`prec.wp_float`, `prec.wp_vec3`, `prec.wp_mat33`). Promote operands to `wp.float64` **before** dot products and atomic adds for all global accumulators (`energy_buf`, `ke_buf`, `mom_buf`, wall reaction impulses).
- **Units & sign conventions**:
  - Follows commercial OpenRadioss/LS-DYNA unit policy: any consistent `(mass, length, time)` system (`in_units == work_units`, e.g., `kg-m-s`, `Mg-mm-s`, `t-mm-s`, `g-mm-ms`, `kg-mm-ms`) runs with identity scaling. When `in_units != work_units`, `miniexp/io/units.py` converts Starter cards from `in_units` to `work_units` at parse time while Engine cards stay in `work_units`. Ambiguous (`ton`), wrong-case (`KG`), or unknown tokens raise `ValueError`.
  - Cauchy stress is positive in tension; pressure `p = -tr(sigma)/3` is positive in compression.
  - Any OpenCourant convention difference must be documented explicitly at the call site (e.g., `/FAIL/JOHNSON` uses `p_mean = +tr(sigma)/3` positive in tension and `D3 <= 0`).
- **Safeguarded Newton-Raphson return mapping**: Always use an unconditional upper bracket `d_ep_hi = s_eq / (3G)` so softening, saturation, or non-monotonic tables can never leave the root unbracketed.
- **Element deletion safety**:
  - Nodal `mass` and `base_point_mass` are always `wp.float64` (even during `float32` runs).
  - `status_buf` has 4 `wp.int32` slots: `[status_code, min_inverted_eid, deleted_flag, min_nonconverged_eid]`, with `STATUS_MATERIAL_NONCONVERGENCE = 4`.
  - When a failure criterion triggers on `dt_old > 0`, mark `active[e] = 0`, zero `stress[e]` and `hg_state[e, :]`, set `status_buf[2] = 1`, and return before inversion/force/dt updates.
  - On host status check (`status_buf[2] != 0`), copy `base_point_mass` into `mass`, zero `node_elem_count`, rebuild exact active nodal mass across all blocks via `reassemble_active_mass` (preventing float subtraction cancellation when a deleted heavy element shares a node with a light neighbor), and run `clamp_orphaned_mass` (setting orphaned nodes with `node_elem_count <= 0` to `base_point_mass` and flagging non-positive live-node mass).
- **Time-integration terminology (Central Difference Method / staggered half-step)**: Mathematically equivalent to leapfrog (OpenCourant `resol.F`). At Step 4b and final synchronization, velocity is stored at staggered time `t - dt_old/2`, while external load work uses `dx = dt * v_new`. Document this `O(dt)` difference wherever single-step energy ratios are interpreted.

## 4. Provenance, Docstrings & Style

- **License / Attribution**: Every new source file must start with:
  ```python
  # Copyright (C) 2026 mini-explicit contributors
  # SPDX-License-Identifier: AGPL-3.0-or-later
  ```
  Derivative physics/parser modules must cite exact OpenCourant reference file paths (e.g., `engine/source/materials/mat/mat036/sigeps36.F`).
- **Material docstrings**: Include governing equations, state variable indices (`n_state`), SI parameter table (name, description, unit), and OpenCourant source correspondence.
- **Comments**: Explain invariants, sign conventions, and *why* — not obvious syntax.
- **Type hints & dataclasses**: Pure Python modules (`model.py`, `io/`, `tests/`) should use clean dataclasses and type hints (`from __future__ import annotations` is allowed there, just never in Warp kernel files).

## 5. Environment & Operational Rules

- **OS / Shell**: Windows 11, PowerShell 5.1 — chain with `;` and check `$LASTEXITCODE` (never `&&`/`||`).
- **Python / Warp**: Use `.venv\Scripts\python.exe -m pytest` for all test runs. The commands below use pytest's default output capture. Add `-s` for live diagnostics when needed. **Never** replace `warp-lang 1.20.1+cu12` with default PyPI CUDA 13 wheels.
- **Persistent compilation cache** — Pytest respects an existing `WARP_CACHE_PATH`. Otherwise it uses the ignored repository-local `.warp_cache/` when writable and leaves Warp to select its default when unavailable. To measure cold compilation, set the variable to an empty directory and reuse it for the warm run.
- **Pytest cadence** — Use `-m host` for checks with no Warp kernel launches. Mark heavy benchmarks, long runs and large sweeps with `slow`, external OpenCourant runs with `native`, and exhaustive matrices with `nightly`. Markers may overlap. Keep CPU and CUDA, float32 and float64 enabled for fast single-element tests. Run CUDA tests serially on 6–12 GB GPUs.
  - **Tier 1 (every edit, target under 5 minutes)** — Run `.venv\Scripts\python.exe -m pytest -v tests/ -m "not slow and not native and not nightly"`. Include the full unit, kernel, parser, memory and AST suite.
  - **Tier 2 (milestone commit or merge, target under 10–15 minutes)** — Run Tier 1 and the changed milestone and affected modules with `-m "not nightly"`, including their slow and native comparisons. Keep representative CUDA parity cases. Each new CUDA slow test must run in under 120 seconds. Batch `replay()` samples with no per-step GPU-to-CPU synchronization.
  - **Tier 3 (nightly and release)** — Run `.venv\Scripts\python.exe -m pytest -v tests/ --durations=20` unfiltered, including exhaustive nightly matrices and deferred M1–M10 slow and native suites.
- **OpenCourant reference checkout**: `C:\SourceCodes\OpenCourant`. Native Windows binaries: `C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant\exec` (prepend `extlib\intelOneAPI_runtime\win64`, `extlib\hm_reader\win64`, `extlib\h3d\lib\win64` to `PATH`; set `OPENRADIOSS_PATH` and `RAD_CFG_PATH`).
- **Git hygiene**: Never commit `.venv/`, `output/`, `scratch/`, temporary `.rad`/`.vtu`/`.csv` artifacts, or Codex audit logs.

## 6. Multi-Agent Workflow

- **Roadmap progression at every milestone** — After about three distinct attempts to diagnose, correct and verify the same issue, document any unresolved result in `docs/known_issues.md` and proceed to the next milestone. Include earlier attempts across sessions. A repeated run without a changed hypothesis or fix does not count. Record exact reproduction steps, expected and observed results, attempts, affected scope and conditions for retesting. Update `docs/project_status.md`. The user authorizes deferral under §1 and continued development. Retain BLOCK and failed or missing evidence for the affected scope. Preserve decks, tolerances, verification requirements, the two-round audit cap and commit and push conditions. If later work depends on the defect, identify that dependency and continue with unaffected work.

- **Verification before commit or merge** — Follow the cadence in §5. Require Tier 2 before a milestone commit or merge and Tier 3 before release. Report failures and skips, including unavailable devices or native tools. Compare identical decks against one module-scoped OpenCourant reference per deck while retaining every solver parametrization.

- **Pre-milestone verification agreement** — Physical verification tiers describe evidence. Tier 1 covers formulation and safety, Tier 2 covers multi-element physics, and Tier 3 compares identical native decks. The pytest tiers in §5 schedule test runs, so a milestone run can include all three kinds of evidence. Before implementing a structural or contact milestone, declare its supported keyword/options, primary solver source references, 2–3 representative multi-element Tier 2 benchmarks, applicable identical-deck Tier 3 native comparisons, physical QoIs, tolerances, and BLOCK versus RECORD criteria. Preserve the declared physics and thresholds through verification. Block silent wrong answers, reproducible device divergence, conservation defects and unexplained systematic reference discrepancies. Record verified formulation differences and operating-envelope limits with reproducible evidence under §1.

- **Codex-first execution (Antigravity quota-saving default)**:
  - **Builder (`gpt-6.3-astra`, `high`, `workspace-write`)**: When Codex CLI is available, delegate OpenCourant Fortran source inspection, core/I/O/CLI/test implementation, post-audit fixes (including small multi-file edits), and milestone documentation/manual updates (`docs/*.md`, `README.md`, `docs/build_manual.py`) in consolidated batches. Builder verifies with `pytest` before returning and never commits or pushes.
  - **Independent Auditor (`gpt-6.3-astra`, `xhigh`, `-s read-only`)**: Always runs in a **brand-new thread** with zero shared context from Builder (capped at 1–2 rounds), auditing `git diff`, `AGENTS.md` compliance, numerical invariants, and running read-only adversarial probes. Pair with optional `duet` (`duet_direct`) formula/sign/dimension cross-checks when useful.
  - **Independent Design & Coupling Auditor (`.codex/agents/design_auditor.toml`, `gpt-6.3-astra`, `xhigh`, `-s read-only`)**: Runs alongside correctness auditing in a brand-new thread with zero shared context from Builder before committing milestones or architectural changes, auditing `git diff`, one-way layering, shared-layer decoupling, `isinstance` chains, `MaterialLawSpec`/`FailureLawSpec` capability flags/hooks, file cohesion, and AST guardrails.
- **Orchestrator (Antigravity — minimal-turn role)**: Owns `AGENTS.md`, concise high-level spec/prompt authoring (avoid bulk-reading OpenCourant Fortran files directly), launching Builder/Auditor, lightweight final sanity check (`git status`, `git diff --stat`, key numbers), `git commit`/`push`, and concise user reporting. Optional non-confidential advisory or drafting work may be delegated to verified external skills (`gemini-web` / `duet`).
- **Portable Architecture Advisor (`fem-architecture-advisor`)** — reserve for milestones introducing new architectural layers, protocols, or major structural refactors (do not invoke by default on routine law/element additions); aligned to the **M8–M13** roadmap (truss/beam/spring, penalty/self/tied contact, LS-DYNA `.k` reader, 100k–1M performance scaling) with 3-tier fallback across any machine or server:
  1. **Antigravity workspace**: `.agents/agents/fem-architecture-advisor/agent.md` on `Gemini Carbon (High)` (read-only).
  2. **Codex CLI**: `.codex/agents/fem_architecture_advisor.toml` on `gpt-6.3-astra` (`xhigh`, read-only).
  3. **Fallback (any host/remote server)**: Read `.agents/agents/fem-architecture-advisor/agent.md` and `.agents/agents/fem-architecture-advisor/references/README.md`, then run a read-only subagent on the strongest available reasoning model.
- **Session hygiene**: Start a fresh conversation per milestone (or run `/compact` proactively) rather than relying on late auto-compaction.
