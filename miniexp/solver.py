# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/engine/resol.F
#   - doc/ENGINE_TIME_LOOP_documentation.md
#   - engine/source/assembly/accele.F
#   - engine/source/assembly/velocity.F
#   - engine/source/assembly/displacement.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Explicit central-difference / leapfrog time-integration loop (RESOL equivalent).

Per-cycle sequence (OpenCourant RESOL):
  1. Zero nodal forces and reset dt_min_buf
  2. External concentrated loads
  3. Element block internal forces, Courant dt_min, internal/hourglass energy increments
  3a/b. Sync segment activity, assemble contact forces and limit the time step
  4. Read back scalar dt (and status flag) ONLY
  4b. Output triggers (energy history CSV, VTK .vtu/.pvd) — synchronized at exact time t
      so x, stress, plastic strain, IE, HG, W_ext, and W_rwall match with zero 1-step lag
  5. Nodal acceleration a = f / m and fixed-DOF boundary conditions
  6. Kinematic constraints (rigid walls, tied constraints)
  7. Leapfrog update: v += 0.5 * (dt_old + dt) * a; x += dt * v; accumulate external work

After the loop reaches t_end (or terminates early due to max_cycles), one final
internal-force evaluation is executed at (x(t), v(t-dt_old/2)) using dt_old
(without advancing x/v) so stress, plastic strain, internal/hourglass energy,
and inversion status strictly match final_time.

Note on velocity timing: leapfrog stores velocity at staggered time t - dt_old/2
at Step 4b and final synchronization (and advances it to t + dt/2 during Step 7).
Kinetic energy and momentum diagnostics use the stored staggered velocity (and
external work uses the exact displacement increment dx = dt * v_new).

Status codes:
  - STATUS_OK = 0 (completed normally to t_end)
  - STATUS_INVERSION = 1 (element inversion/failure; returned if abort_on_inversion=False)
  - STATUS_DT_COLLAPSE = 2 (diagnostic code recorded on solver.last_status_code before raising RuntimeError)
  - STATUS_MAX_CYCLES = 3 (early stop due to max_cycles before reaching t_end)
  - STATUS_MATERIAL_NONCONVERGENCE = 4 (failed constitutive return mapping)
  - STATUS_CONTACT_OVERFLOW = 5 (incremental friction history exhausted, raises RuntimeError)
  - STATUS_ORPHAN_CONTACT = 6 (retained master lost all mass, raises RuntimeError)
  - STATUS_CONTACT_NUMERICS = 7 (unrepresentable force, stability limit or state)
  - STATUS_CONTACT_PROJECTION = 8 (degenerate or unconverged projection)
  - STATUS_CONTACT_BVH = 9 (unrepresentable shifted bounds or query)
"""

from dataclasses import dataclass, field
from itertools import combinations
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence
import warnings

import numpy as np
import warp as wp

from miniexp._solver_kernels import _get_solver_kernels
from miniexp.contact.rwall import _walls_coupled
from miniexp.elements import get_element_handler
from miniexp.model import ElementBlock, EnergyHistory, Model, OutputRequest, RigidWall
from miniexp.model.history import get_default_output_sink_factory, register_output_sink_factory
from miniexp.precision import Precision, get_precision, select_device
from miniexp.resources import ResourcePlan, plan_execution

STATUS_OK = 0
STATUS_INVERSION = 1
STATUS_DT_COLLAPSE = 2
STATUS_MAX_CYCLES = 3
STATUS_MATERIAL_NONCONVERGENCE = 4
STATUS_CONTACT_OVERFLOW = 5
STATUS_ORPHAN_CONTACT = 6
STATUS_CONTACT_NUMERICS = 7
STATUS_CONTACT_PROJECTION = 8
STATUS_CONTACT_BVH = 9

# energy_buf (always float64) slot indices:
ENERGY_INTERNAL = 0
ENERGY_HOURGLASS = 1
ENERGY_EXTERNAL = 2
ENERGY_RWALL_NORMAL = 3
ENERGY_RWALL_FRICTION = 4
ENERGY_CONTACT_NORMAL = 5
ENERGY_CONTACT_FRICTION = 6


class OutputSink(Protocol):
    """Output writer interface injected into `Solver.run()` (keeps solver -> io one-way)."""

    def write_frame(
        self,
        step_index: int,
        time: float,
        points: np.ndarray,
        cell_blocks: Sequence[tuple[str, np.ndarray]] = (),
        point_data: Optional[Dict[str, np.ndarray]] = None,
        cell_data: Optional[Dict[str, np.ndarray]] = None,
    ) -> None: ...

    def finalize(self, history: EnergyHistory) -> tuple[Optional[Path], Optional[Path]]: ...


OutputSinkFactory = Callable[[str], OutputSink]




@dataclass
class SolverConfig:
    """Execution configuration (device, precision, memory headroom, diagnostic settings)."""

    device: str = "auto"
    precision: Optional[str] = None
    abort_on_inversion: bool = True
    energy_log_every: int = 0
    memory_buffer_frac: float = 0.15
    allow_cpu_fallback: bool = True
    check_memory: bool = True


@dataclass(frozen=True)
class ContactDeactivation:
    """Singular-gap removals on one interface, in original model numbering."""

    interface_id: int
    count: int
    node_id: int


@dataclass
class RunResult:
    """Simulation summary and independent final host snapshots.

    With non-OK status these are diagnostics. After an aborted parallel
    launch, healthy elements may already contain partial step updates.
    """

    cycles: int
    final_time: float
    device: str
    precision: str
    x: np.ndarray
    x0: np.ndarray
    v: np.ndarray
    mass: np.ndarray
    energy_history: EnergyHistory
    vtk_pvd_path: Optional[Path] = None
    energy_csv_path: Optional[Path] = None
    status_code: int = STATUS_OK
    terminated_by_max_cycles: bool = False
    reached_t_end: bool = True
    termination_reason: str = "completed"
    cell_blocks: List[tuple[str, np.ndarray]] = field(default_factory=list)
    cell_fields: Dict[str, np.ndarray] = field(default_factory=dict)
    rwall_impulses: Dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    omega: Optional[np.ndarray] = None
    contact_deactivations: list[ContactDeactivation] = field(default_factory=list)


class Solver:
    """Device-resident explicit FEM solver following OpenCourant's RESOL cycle."""

    def __init__(self, model: Model, config: Optional[SolverConfig] = None) -> None:
        model.validate()
        self.model = model
        self.config = config or SolverConfig()
        self.prec = get_precision(self.config.precision)

        out = model.output or OutputRequest(t_end=0.0)
        self.output = out
        self.num_nodes = model.num_nodes

        np_f = self.prec.np_float
        wp_f = self.prec.wp_float
        vec3_t = self.prec.wp_vec3

        bc_np = np.zeros(self.num_nodes, dtype=np.int32)
        for bc in model.bcs:
            bits = (
                (1 if bc.fix_x else 0)
                | (2 if bc.fix_y else 0)
                | (4 if bc.fix_z else 0)
                | (8 if bc.fix_rx else 0)
                | (16 if bc.fix_ry else 0)
                | (32 if bc.fix_rz else 0)
            )
            if bits:
                bc_np[bc.node_indices] |= bits
        # Build element blocks BEFORE device allocation so memory pre-check is exact.
        self.element_blocks: List[ElementBlock] = model.build_element_blocks()
        block_handlers = [get_element_handler(b.elem_type) for b in self.element_blocks]
        rotational_blocks = [b for b in self.element_blocks if b.has_rotational_dofs]
        self.has_rotational_dofs = bool(rotational_blocks)
        # A junction can rotate if any incident element supplies rotational DOFs.
        rotational_nodes = np.zeros(self.num_nodes, dtype=bool)
        for block in rotational_blocks:
            rotational_nodes[block.conn] = True
        if np.any(((bc_np & 56) != 0) & ~rotational_nodes):
            raise ValueError("Rotational boundary conditions require rotational DOFs at every selected node")
        for iv in model.initial_velocities:
            if iv.set_rot and any((iv.wx, iv.wy, iv.wz)) and not rotational_nodes[iv.node_indices].all():
                raise ValueError("Non-zero initial rotational velocity requires rotational DOFs at every selected node")

        def _estimate_block(block: ElementBlock, prec_name: str) -> int:
            h = get_element_handler(block.elem_type)
            est_prec = get_precision(prec_name)
            return h.estimate_block_bytes(block, est_prec)

        self.resource_plan: ResourcePlan = plan_execution(
            model,
            self.element_blocks,
            device=self.config.device,
            precision=self.prec.name,
            memory_buffer_frac=self.config.memory_buffer_frac,
            allow_cpu_fallback=self.config.allow_cpu_fallback,
            check_memory=self.config.check_memory,
            block_bytes_estimator=_estimate_block,
        )
        self.device = select_device(self.resource_plan.selected_device)
        self._kernels = _get_solver_kernels(self.prec)

        x0_np = np.ascontiguousarray(model.nodes, dtype=np_f)
        self._x0_host = np.array(model.nodes, dtype=np.float64, copy=True)
        v0_np = np.zeros((self.num_nodes, 3), dtype=np_f)
        for iv in model.initial_velocities:
            if iv.set_trans:
                v0_np[iv.node_indices, 0] = np_f(iv.vx)
                v0_np[iv.node_indices, 1] = np_f(iv.vy)
                v0_np[iv.node_indices, 2] = np_f(iv.vz)

        # Removing a massive element must preserve a small neighbor's contribution.
        mass_np = np.zeros(self.num_nodes, dtype=np.float64)
        for pm in model.point_masses:
            np.add.at(mass_np, pm.node_indices, pm.masses)

        # Device-resident state arrays
        self.x0 = wp.array(x0_np, dtype=vec3_t, device=self.device)
        self.x = wp.array(x0_np.copy(), dtype=vec3_t, device=self.device)
        self.v = wp.array(v0_np, dtype=vec3_t, device=self.device)
        self.a = wp.zeros(self.num_nodes, dtype=vec3_t, device=self.device)
        self.f = wp.zeros(self.num_nodes, dtype=vec3_t, device=self.device)
        self.mass = wp.array(mass_np, dtype=wp.float64, device=self.device)
        self.base_point_mass = wp.array(mass_np.copy(), dtype=wp.float64, device=self.device)
        self.node_elem_count = wp.zeros(self.num_nodes, dtype=wp.int32, device=self.device)
        self.bc_mask = wp.array(bc_np, dtype=wp.int32, device=self.device)

        # Lazily allocate 6-DOF rotational arrays only when a property requires them
        if self.has_rotational_dofs:
            w0_np = np.zeros((self.num_nodes, 3), dtype=np_f)
            for iv in model.initial_velocities:
                if iv.set_rot:
                    w0_np[iv.node_indices, 0] = np_f(iv.wx)
                    w0_np[iv.node_indices, 1] = np_f(iv.wy)
                    w0_np[iv.node_indices, 2] = np_f(iv.wz)
            self.omega: Optional[wp.array] = wp.array(w0_np, dtype=vec3_t, device=self.device)
            self.alpha: Optional[wp.array] = wp.zeros(self.num_nodes, dtype=vec3_t, device=self.device)
            self.moment: Optional[wp.array] = wp.zeros(self.num_nodes, dtype=vec3_t, device=self.device)
            self.rot_mass: Optional[wp.array] = wp.zeros(self.num_nodes, dtype=wp.float64, device=self.device)
        else:
            self.omega = None
            self.alpha = None
            self.moment = None
            self.rot_mass = None

        # Scalar buffers on device (diagnostics always float64)
        self.dt_min_buf = wp.zeros(1, dtype=wp_f, device=self.device)
        self.energy_buf = wp.zeros(7, dtype=wp.float64, device=self.device)
        self.ke_buf = wp.zeros(1, dtype=wp.float64, device=self.device)
        self.mom_buf = wp.zeros(1, dtype=wp.vec3d, device=self.device)
        # Status, minimum inverted ID, deletion flag, minimum unconverged ID.
        self.status_buf = wp.array(
            np.array([0, 2147483647, 0, 2147483647], dtype=np.int32), dtype=wp.int32, device=self.device
        )

        # Constant external loads (optional)
        load_nodes_list: List[np.ndarray] = []
        load_forces_list: List[np.ndarray] = []
        for ld in model.loads:
            if ld.node_indices.size == 0:
                continue
            load_nodes_list.append(ld.node_indices.astype(np.int32))
            fv = np.tile(np.array([ld.fx, ld.fy, ld.fz], dtype=np_f), (ld.node_indices.size, 1))
            load_forces_list.append(fv)
        if load_nodes_list:
            self._load_nodes: Optional[wp.array] = wp.array(
                np.concatenate(load_nodes_list), dtype=wp.int32, device=self.device
            )
            self._load_forces: Optional[wp.array] = wp.array(
                np.vstack(load_forces_list), dtype=vec3_t, device=self.device
            )
            self._n_loads = int(self._load_nodes.shape[0])
        else:
            self._load_nodes = None
            self._load_forces = None
            self._n_loads = 0

        # Initialize specialized element blocks with a single temporary float64 coordinate upload
        self.block_states: List[tuple[Any, Any]] = []
        if self.element_blocks:
            x0_f64_dev = wp.array(self._x0_host, dtype=wp.vec3d, device=self.device)
            for block, handler in zip(self.element_blocks, block_handlers):
                bstate = handler.init_block(block, x0_f64_dev, self.device, self.prec)
                # Optional predictors retain references to live nodal buffers,
                # including mass changes during active-element reassembly.
                bind_dynamics = getattr(handler, "bind_nodal_dynamics", None)
                if bind_dynamics is not None:
                    bind_dynamics(bstate, self.mass, self.bc_mask)
                handler.assemble_mass(
                    bstate, self.mass, self.node_elem_count, rot_mass_dev=self.rot_mass
                )
                self.block_states.append((handler, bstate))
            del x0_f64_dev

        # Check assembled mass once, including unloaded and constrained live nodes.
        mass_check = self.mass.numpy()
        if not np.all(np.isfinite(mass_check)) or not np.all(mass_check >= 0.0):
            raise ValueError("Assembled nodal masses contain non-finite or negative values")
        initial_count = self.node_elem_count.numpy() if self.block_states or model.contacts else None
        if self.block_states and np.any((initial_count > 0) & (mass_check <= 0.0)):
            raise ValueError("Live nodes must have strictly positive assembled mass")
        if self.has_rotational_dofs and self.rot_mass is not None:
            rot_check = self.rot_mass.numpy()
            if not np.all(np.isfinite(rot_check)) or not np.all(rot_check >= 0.0):
                raise ValueError("Assembled rotational inertias contain non-finite or negative values")
        if self._n_loads > 0:
            lnodes = np.concatenate(load_nodes_list)
            zero_loaded = lnodes[(mass_check[lnodes] <= 0.0) & (bc_np[lnodes] != 7)]
            if zero_loaded.size > 0:
                raise ValueError(f"Loaded node(s) have zero mass: {np.unique(zero_loaded).tolist()[:10]}")

        # Project initial velocities onto admissible free DOFs before initial KE/VTK
        wp.launch(
            self._kernels["project_bc_velocity"],
            dim=self.num_nodes,
            inputs=[self.v, self.bc_mask],
            device=self.device,
        )
        if self.has_rotational_dofs:
            wp.launch(
                self._kernels["project_bc_rot_velocity"],
                dim=self.num_nodes,
                inputs=[self.omega, self.bc_mask],
                device=self.device,
            )

        self.last_status_code: int = STATUS_OK
        self.contact_states: list[Any] = []
        self._contact_ids = model.contact_interface_ids()
        self._contact_events = sorted({
            t for spec in model.contacts for t in (spec.t_start, spec.t_stop) if 0.0 < t < out.t_end
        })
        if model.contacts:
            from miniexp.contact.penalty import PenaltyContactHandler

            self.nodal_k_contact = wp.zeros(self.num_nodes, dtype=wp.float64, device=self.device)
            self._contact_kc = wp.zeros(self.num_nodes, dtype=wp.vec2d, device=self.device)
            self._contact_horizon = wp.zeros(1, dtype=wp_f, device=self.device)
            self._wall_bounds = wp.zeros(
                self.num_nodes if model.rigid_walls else 0, dtype=wp.vec2d, device=self.device,
            )
            self.contact_normal_force = wp.zeros_like(self.f)
            self.contact_friction_force = wp.zeros_like(self.f)
            self._contact_v_start = wp.empty_like(self.v)
            self._prior_n = wp.zeros_like(self.f) if self._contact_events else self.contact_normal_force
            self._prior_t = wp.zeros_like(self.f) if self._contact_events else self.contact_friction_force
            free_massless = (mass_check <= 0) & ((bc_np & 7) != 7)
            for spec in model.contacts:
                self.contact_states.append(PenaltyContactHandler(
                    model, spec, self.element_blocks, self.block_states, self.x, self.v, self.prec,
                    initial_count, free_massless, self.status_buf,
                ))

        # Initialize rigid walls (M1) if present
        self.rwall_states: List[Any] = []
        self._rwall_v_ref: Optional[wp.array] = None
        if model.rigid_walls:
            from miniexp.contact.rwall import RigidWallHandler

            for rw in model.rigid_walls:
                self.rwall_states.append(
                    RigidWallHandler(rw, self.num_nodes, self.device, self.prec)
                )
            if len(self.rwall_states) > 1:
                self._rwall_v_ref = wp.zeros(self.num_nodes, dtype=vec3_t, device=self.device)
            for rw_i, rw_j in combinations(model.rigid_walls, 2):
                if _walls_coupled(rw_i, rw_j, bc_np):
                    warnings.warn(
                        f"Rigid walls (ids {rw_i.wall_id}, {rw_j.wall_id}) share slave nodes "
                        "with non-orthogonal global or projected normals. Sequential projection "
                        "is Gauss-Seidel order-dependent.",
                        UserWarning,
                        stacklevel=2,
                    )

    def compute_kinetic_energy(self) -> float:
        self.ke_buf.zero_()
        wp.launch(
            self._kernels["compute_kinetic_energy_f64"],
            dim=self.num_nodes,
            inputs=[self.mass, self.v, self.ke_buf],
            device=self.device,
        )
        if self.has_rotational_dofs:
            wp.launch(
                self._kernels["compute_rot_kinetic_energy_f64"],
                dim=self.num_nodes,
                inputs=[self.rot_mass, self.omega, self.ke_buf],
                device=self.device,
            )
        return float(self.ke_buf.numpy()[0])

    def compute_linear_momentum(self) -> np.ndarray:
        self.mom_buf.zero_()
        wp.launch(
            self._kernels["compute_linear_momentum_f64"],
            dim=self.num_nodes,
            inputs=[self.mass, self.v, self.mom_buf],
            device=self.device,
        )
        return np.array(self.mom_buf.numpy()[0], dtype=np.float64, copy=True)

    def _read_energies(self, initial_energy: float, cycle: int, time: float, dt: float) -> Dict[str, Any]:
        ke = self.compute_kinetic_energy()
        eb = self.energy_buf.numpy()
        return {
            "cycle": cycle,
            "time": time,
            "dt": dt,
            "kinetic_energy": ke,
            "internal_energy": float(eb[ENERGY_INTERNAL]),
            "hourglass_energy": float(eb[ENERGY_HOURGLASS]),
            "external_work": float(eb[ENERGY_EXTERNAL]),
            "initial_energy": initial_energy,
            "rwall_normal_work": float(eb[ENERGY_RWALL_NORMAL]),
            "rwall_friction_work": float(eb[ENERGY_RWALL_FRICTION]),
            "contact_normal_work": float(eb[ENERGY_CONTACT_NORMAL]),
            "contact_friction_work": float(eb[ENERGY_CONTACT_FRICTION]),
        }

    def _collect_cell_fields(self) -> Dict[str, np.ndarray]:
        if not self.block_states:
            return {}
        per_block: List[Dict[str, np.ndarray]] = []
        all_keys: set[str] = set()
        block_sizes: List[int] = []
        for handler, bstate in self.block_states:
            extracted = handler.extract_cell_fields(bstate)
            per_block.append(extracted)
            all_keys.update(extracted.keys())
            block_sizes.append(int(bstate.n_elem))

        merged: Dict[str, np.ndarray] = {}
        for k in sorted(all_keys):
            chunks: List[np.ndarray] = []
            for extracted, n_el in zip(per_block, block_sizes):
                if k in extracted:
                    chunks.append(np.asarray(extracted[k]))
                else:
                    # Fill blocks without this field (e.g., LAW1 lacking eff_plastic_strain) with 0.0
                    chunks.append(np.zeros(n_el, dtype=np.float64))
            merged[k] = np.concatenate(chunks, axis=0)
        return merged

    def _write_vtk_snapshot(self, sink: OutputSink, frame_idx: int, time: float) -> None:
        pts = np.array(self.x.numpy(), dtype=np.float64, copy=True)
        vel = np.array(self.v.numpy(), dtype=np.float64, copy=True)
        disp = pts - self._x0_host

        cell_blocks: List[tuple[str, np.ndarray]] = [
            (block.elem_type, block.conn) for block in self.element_blocks
        ]
        cell_fields = self._collect_cell_fields()

        sink.write_frame(
            step_index=frame_idx,
            time=time,
            points=pts,
            cell_blocks=cell_blocks,
            point_data={"displacement": disp, "velocity": vel},
            cell_data=cell_fields if cell_fields else None,
        )

    def _launch_internal_forces(self, dt_old: float, cfl: float) -> None:
        for handler, bstate in self.block_states:
            handler.launch_internal_forces(
                bstate, self.x, self.v, self.f, dt_old, self.dt_min_buf,
                self.energy_buf, self.status_buf, cfl,
                omega=self.omega, moment=self.moment,
            )

    def _launch_contacts(
        self, cycle: int, t: float, dt_old: float, horizon: float, *,
        event: float | None = None, dt12: float = 0.0, deleted: bool = False,
    ) -> None:
        self.nodal_k_contact.zero_()
        self._contact_kc.zero_()
        self._contact_horizon.zero_()
        self.contact_normal_force.zero_()
        self.contact_friction_force.zero_()
        if event is not None:
            self._prior_n.zero_()
            self._prior_t.zero_()

        # First assemble current pairs. The sweep then only limits dt, including
        # pairs outside the gap. It cannot apply a second force or friction update.
        for sweep in (False, True):
            if sweep:
                if horizon == 0.0:
                    break
                # Reuse acceleration and work buffers until the actual kick.
                wp.launch(
                    self._kernels["predict_contact_velocity"], dim=self.num_nodes, device=self.device,
                    inputs=[self.v, self.f, self.mass, self.bc_mask, self.dt_min_buf, wp.float64(dt_old),
                            self.prec.wp_float(horizon), self._contact_horizon, self.a, self._contact_v_start,
                            int(event is not None), self._prior_n, self._prior_t, self.contact_normal_force,
                            self.contact_friction_force, self.status_buf],
                )
                if self.rwall_states:
                    self._wall_bounds.zero_()
                    for rw in self.rwall_states:
                        rw.bound_projection(
                            self.x, self.mass, self.bc_mask, self.a, self._contact_v_start,
                            self._contact_horizon, self._wall_bounds, self.status_buf,
                        )
            for state in self.contact_states:
                state.apply(
                    cycle, t, dt_old, dt12, self._contact_horizon, deleted and not sweep,
                    self.x, self.v, self.mass, self.status_buf, self.f,
                    self.contact_normal_force, self.contact_friction_force,
                    self.nodal_k_contact, self.dt_min_buf, self.node_elem_count, self._contact_kc,
                    self.a if sweep else self.v, self._contact_v_start if sweep else self.v,
                    self.bc_mask, event, self._prior_n, self._prior_t, sweep, self._wall_bounds,
                )
            wp.launch(
                self._kernels["limit_contact_dt"], dim=self.num_nodes, device=self.device,
                inputs=[self.mass, self.nodal_k_contact, self._contact_kc, self.f,
                        self.contact_normal_force, self.contact_friction_force, self._prior_n, self._prior_t,
                        self.energy_buf, self.dt_min_buf,
                        self.prec.wp_float(self.output.cfl), self.bc_mask, self.status_buf],
            )

    def _check_status_or_raise(
        self, cycle: int, t: float, dt_old: float = 0.0, horizon: float = 0.0, *,
        event: float | None = None, dt12: float = 0.0,
    ) -> int:
        st_arr = self.status_buf.numpy()
        element_status = int(st_arr[0])
        if int(st_arr[2]) != 0:
            # Subtracting a deleted heavy element can erase a light neighbor.
            wp.copy(self.mass, self.base_point_mass)
            if self.has_rotational_dofs:
                self.rot_mass.zero_()
            self.node_elem_count.zero_()
            for handler, bstate in self.block_states:
                handler.reassemble_active_mass(
                    bstate, self.mass, self.node_elem_count, rot_mass_dev=self.rot_mass
                )
            wp.launch(
                self._kernels["clamp_orphaned_mass"],
                dim=self.num_nodes,
                inputs=[self.mass, self.base_point_mass, self.node_elem_count, self.status_buf],
                device=self.device,
            )
            if self.has_rotational_dofs:
                wp.launch(
                    self._kernels["clamp_orphaned_rot_mass"],
                    dim=self.num_nodes,
                    inputs=[self.rot_mass, self.node_elem_count],
                    device=self.device,
                )
            if self.contact_states:
                # The first narrow pass returned on the device deletion flag.
                # Recompute damping, nodal limits and history exactly once, using
                # the new masses. The element Courant minimum remains intact.
                self._launch_contacts(cycle, t, dt_old, horizon, event=event, dt12=dt12, deleted=True)
            # CUDA readback above predates the live-node mass check.
            st_arr = self.status_buf.numpy()
        st = int(st_arr[0])
        if st != STATUS_OK:
            self.last_status_code = st
            if st == STATUS_CONTACT_NUMERICS:
                raise RuntimeError(f"Nonfinite or unrepresentable contact force, stiffness, dt or state at cycle={cycle}")
            if st == STATUS_CONTACT_PROJECTION:
                raise RuntimeError(f"Degenerate or nonconverged contact projection at cycle={cycle}")
            if st == STATUS_CONTACT_BVH:
                raise RuntimeError(f"Contact BVH bounds or query outside float32 range at cycle={cycle}")
            if st == STATUS_ORPHAN_CONTACT:
                raise RuntimeError(f"Retained master contact acts on a free zero-mass node at cycle={cycle}")
            if st == STATUS_CONTACT_OVERFLOW:
                raise RuntimeError(f"More than four simultaneous incremental friction contacts on a slave at cycle={cycle}")
            if self.config.abort_on_inversion:
                context = f"cycle={cycle}, t={t:.6e}, status={st}"
                if element_status == STATUS_OK:
                    raise RuntimeError(f"Invalid nodal mass after deletion at {context}")
                cause = "Element inversion/failure"
                if st == STATUS_MATERIAL_NONCONVERGENCE:
                    cause = "Material nonconvergence"
                eid = st_arr[3] if st == STATUS_MATERIAL_NONCONVERGENCE else st_arr[1]
                raise RuntimeError(f"{cause} detected at {context}, elem_id={eid}")
        return st

    def run(self, output_sink: Optional[OutputSink] = None) -> RunResult:
        out = self.output
        t_end = float(out.t_end)
        cfl = float(out.cfl)
        if out.dt_init is not None and out.dt_max is not None:
            dt_max = float(out.dt_max)
            dt_first_cap = min(float(out.dt_init), dt_max)
        elif out.dt_max is not None:
            dt_max = float(out.dt_max)
            dt_first_cap = dt_max
        elif out.dt_init is not None:
            dt_max = float(out.dt_init)
            dt_first_cap = dt_max
        else:
            dt_max = t_end if t_end > 0.0 else 1.0
            dt_first_cap = dt_max

        max_cycles = out.max_cycles
        t_tol = 1e-12 * max(t_end, 0.0)

        history = EnergyHistory()
        vtk_writer: Optional[OutputSink] = output_sink
        if vtk_writer is None and out.output_dir is not None:
            factory = get_default_output_sink_factory()
            if factory is None:
                raise RuntimeError(
                    "No default OutputSink factory registered; import miniexp or pass output_sink="
                )
            vtk_writer = factory(out.output_dir)

        ke0 = self.compute_kinetic_energy()
        initial_energy = ke0
        history.append(
            cycle=0,
            time=0.0,
            dt=0.0,
            kinetic_energy=ke0,
            internal_energy=0.0,
            hourglass_energy=0.0,
            external_work=0.0,
            initial_energy=initial_energy,
        )

        frame_idx = 0
        last_vtk_cycle = -1
        next_vtk_t = float(out.dt_vtk) if out.dt_vtk and out.dt_vtk > 0.0 else None
        next_hist_t = float(out.dt_history) if out.dt_history and out.dt_history > 0.0 else None
        if vtk_writer is not None:
            self._write_vtk_snapshot(vtk_writer, frame_idx, 0.0)
            last_vtk_cycle = 0
            frame_idx += 1

        t = 0.0
        dt_old = 0.0
        dt12 = 0.0
        time_error = 0.0
        events = iter(self._contact_events)
        boundary = next(events, None)
        event = None
        cycle = 0
        status_code = 0
        terminated_by_max_cycles = False
        f_t = self.prec.wp_float

        z_kern = self._kernels["zero_forces_and_dt"]
        ld_kern = self._kernels["add_constant_loads"]
        lw_kern = self._kernels["accumulate_load_work"]
        acc_kern = self._kernels["compute_acceleration_and_bc"]
        lf_kern = self._kernels["leapfrog_step"]

        while t < t_end:
            if max_cycles is not None and cycle >= max_cycles:
                terminated_by_max_cycles = True
                break

            step_dt_cap = dt_first_cap if cycle == 0 else dt_max
            target = boundary if boundary is not None else t_end
            step_dt_cap = min(step_dt_cap, target - t)

            # 1. Zero nodal forces (and moments for 6-DOF) and reset scalar dt_min_buf
            wp.launch(
                z_kern,
                dim=self.num_nodes,
                inputs=[self.f, self.dt_min_buf, f_t(step_dt_cap)],
                device=self.device,
            )
            if self.has_rotational_dofs:
                wp.launch(
                    self._kernels["zero_moments"],
                    dim=self.num_nodes,
                    inputs=[self.moment],
                    device=self.device,
                )

            # 2. External loads
            if self._n_loads > 0:
                wp.launch(
                    ld_kern,
                    dim=self._n_loads,
                    inputs=[self._load_nodes, self._load_forces, self.f],
                    device=self.device,
                )

            # 3. Element block internal forces & Courant stable dt
            self._launch_internal_forces(dt_old, cfl)

            # 3a/b. Refit from the current configuration after element failure.
            if self.contact_states:
                horizon = min(step_dt_cap, t_end - t)
                self._launch_contacts(cycle, t, dt_old, horizon, event=event, dt12=dt12)

            # 4. Check deletion before reading the single final scalar dt.
            if self.block_states or self.contact_states:
                st = self._check_status_or_raise(
                    cycle, t, dt_old, min(step_dt_cap, t_end - t), event=event, dt12=dt12,
                )
                if st != 0:
                    status_code = st
                    break
                dt = float(self.dt_min_buf.numpy()[0])
                # Recover only the actual rounded cap, preserving smaller Courant steps.
                if self.prec.name == "float32" and dt == float(np.float32(step_dt_cap)):
                    dt = step_dt_cap
            else:
                dt = step_dt_cap

            # 4b. Synchronized intermediate outputs (at exact time t, BEFORE advancing x/v):
            #     element stress, plastic strain, IE, HG, x, W_ext, and W_rwall all correspond to t.
            if cycle > 0:
                record_hist = False
                if next_hist_t is not None and t >= next_hist_t - t_tol:
                    record_hist = True
                    while next_hist_t <= t + t_tol:
                        next_hist_t += float(out.dt_history)
                elif self.config.energy_log_every > 0 and (cycle % self.config.energy_log_every == 0):
                    record_hist = True

                if record_hist:
                    history.append(**self._read_energies(initial_energy, cycle, t, dt_old))

                if vtk_writer is not None and next_vtk_t is not None and t >= next_vtk_t - t_tol:
                    if t < t_end - t_tol:
                        self._write_vtk_snapshot(vtk_writer, frame_idx, t)
                        last_vtk_cycle = cycle
                        frame_idx += 1
                    while next_vtk_t <= t + t_tol:
                        next_vtk_t += float(out.dt_vtk)

            if not math.isfinite(dt) or dt < out.dt_min_abort or dt <= 0.0:
                status_code = STATUS_DT_COLLAPSE
                self.last_status_code = STATUS_DT_COLLAPSE
                raise RuntimeError(
                    f"Non-positive or collapsed time step dt={dt!r} at cycle={cycle}, t={t:.6e}"
                )
            # With positive increments, Kahan's leading error scales with
            # elapsed time. Budget two binary64 ULPs each for the sum, input
            # rounding, unit conversion and the independently rounded target.
            corrected = dt - time_error
            next_t = t + corrected
            next_error = (next_t - t) - corrected
            at_cap = dt == step_dt_cap
            landed = None
            snap = at_cap and next_t > t and 0.0 < target - next_t <= 8 * math.ulp(target)
            if dt >= target - t or next_t >= target or snap:
                # Snap the clock only. The accepted drift never exceeds the
                # horizon already checked by the device.
                next_t = target
                next_error = 0.0
                landed = boundary
            elif boundary is None and self.prec.name == "float32" and t_end - next_t < 1e-4 * dt:
                # Avoid an ill-conditioned last increment without raising the CFL step.
                dt = 0.5 * (t_end - t)
                corrected = dt - time_error
                next_t = t + corrected
                next_error = (next_t - t) - corrected
            if not next_t > t:
                self.last_status_code = STATUS_DT_COLLAPSE
                raise RuntimeError(
                    f"Time step dt={dt!r} cannot advance time t={t:.6e} within float64 precision"
                )
            dt_half = 0.5 * (dt_old + dt)
            with np.errstate(over="ignore", under="ignore"):
                device_dt = self.prec.np_float(dt)
                device_half = self.prec.np_float(dt_half)
            if (not 0.0 < device_dt < math.inf or not 0.0 < device_half < math.inf
                    or dt < out.dt_min_abort):
                self.last_status_code = STATUS_DT_COLLAPSE
                raise RuntimeError(
                    f"Collapsed or unrepresentable time step dt={dt!r}, dt_half={dt_half!r} "
                    f"in {self.prec.name} at cycle={cycle}, t={t:.6e}"
                )

            if event is not None:
                wp.launch(
                    self._kernels["assemble_window_kick"], dim=self.num_nodes, device=self.device,
                    inputs=[self.f, self.contact_normal_force, self.contact_friction_force,
                            self._prior_n, self._prior_t, f_t(dt_old / (dt + dt_old)), f_t(dt / (dt + dt_old)),
                            self.status_buf],
                )

            # 5. Nodal acceleration a = f / m and fixed-DOF BCs
            wp.launch(
                acc_kern,
                dim=self.num_nodes,
                inputs=[self.f, self.mass, self.bc_mask, self.v, self.a],
                device=self.device,
            )
            if self.has_rotational_dofs:
                wp.launch(
                    self._kernels["compute_rot_acceleration_and_bc"],
                    dim=self.num_nodes,
                    inputs=[self.moment, self.rot_mass, self.bc_mask, self.omega, self.alpha],
                    device=self.device,
                )

            # 6. Kinematic constraints (rigid walls; tied in M11)
            if self.contact_states:
                wp.copy(self._contact_v_start, self.v)
            if self._rwall_v_ref is not None:
                wp.copy(self._rwall_v_ref, self.v)
            for rw in self.rwall_states:
                rw.apply(
                    self.x,
                    self.v,
                    self.a,
                    self.mass,
                    self.bc_mask,
                    dt_half,
                    dt,
                    self.energy_buf,
                    v_ref=self._rwall_v_ref,
                )

            # 7. Leapfrog integration
            wp.launch(
                lf_kern,
                dim=self.num_nodes,
                inputs=[self.a, self.v, self.x, self.bc_mask, f_t(dt_half), f_t(dt)],
                device=self.device,
            )
            if self.has_rotational_dofs:
                wp.launch(
                    self._kernels["leapfrog_rot_step"],
                    dim=self.num_nodes,
                    inputs=[self.alpha, self.omega, self.bc_mask, f_t(dt_half)],
                    device=self.device,
                )

            # 7b. Accumulate external work consistent with actual dx = dt * v_new
            if self._n_loads > 0:
                wp.launch(
                    lw_kern,
                    dim=self._n_loads,
                    inputs=[self._load_nodes, self._load_forces, self.v, self.mass, f_t(dt), self.energy_buf],
                    device=self.device,
                )

            # 7c. Signed contact impulse work, including master reactions.
            if self.contact_states:
                wp.launch(
                    self._kernels["accumulate_contact_work"], dim=self.num_nodes, device=self.device,
                    inputs=[self.contact_normal_force, self.contact_friction_force, self.mass,
                            self._contact_v_start, self.v, f_t(dt_half), self.energy_buf, self.x, self.status_buf],
                )

            t, time_error = next_t, next_error
            event = landed
            if landed is not None:
                boundary = next(events, None)
            # resol.F:2721,3855,6503 carries the completed staggered kick
            # interval into the next force evaluation, including final sync.
            dt12 = dt_half
            dt_old = dt
            cycle += 1

        # Final synchronization pass (M1-01 fix): evaluate element stress, state,
        # internal/hourglass energy, and inversion status for the final increment dt_old
        # at final (x, v), WITHOUT advancing coordinates or velocities again.
        if cycle > 0 and (self.block_states or self.contact_states) and status_code == STATUS_OK:
            wp.launch(
                z_kern,
                dim=self.num_nodes,
                inputs=[self.f, self.dt_min_buf, f_t(dt_max)],
                device=self.device,
            )
            if self.has_rotational_dofs:
                wp.launch(
                    self._kernels["zero_moments"],
                    dim=self.num_nodes,
                    inputs=[self.moment],
                    device=self.device,
                )
            self._launch_internal_forces(dt_old, cfl)
            if self.contact_states:
                self._launch_contacts(cycle, t, dt_old, 0.0, dt12=dt12)
            st = self._check_status_or_raise(cycle, t, dt_old, dt12=dt12)
            if st != 0:
                status_code = st

        reached_t_end = t >= t_end
        if status_code == STATUS_OK and terminated_by_max_cycles and not reached_t_end:
            status_code = STATUS_MAX_CYCLES
            termination_reason = "max_cycles"
        elif status_code == STATUS_INVERSION:
            termination_reason = "element_inversion"
        elif status_code == STATUS_MATERIAL_NONCONVERGENCE:
            termination_reason = "material_nonconvergence"
        else:
            termination_reason = "completed"
        self.last_status_code = status_code

        # Record final energy sample cleanly (replace if already logged at final cycle)
        final_energies = self._read_energies(initial_energy, cycle, t, dt_old)
        if history.records and history.records[-1].cycle == cycle:
            history.records.pop()
        history.append(**final_energies)

        pvd_path: Optional[Path] = None
        csv_path: Optional[Path] = None
        if vtk_writer is not None:
            if last_vtk_cycle != cycle:
                self._write_vtk_snapshot(vtk_writer, frame_idx, t)
            pvd_path, csv_path = vtk_writer.finalize(history)

        cell_blocks = [(b.elem_type, b.conn) for b in self.element_blocks]
        cell_fields = self._collect_cell_fields()
        rwall_impulses = {
            rw.rw.wall_id: rw.get_reaction_impulses() for rw in self.rwall_states
        }

        deactivations = []
        for iid, state in zip(self._contact_ids, self.contact_states):
            count, node = state.deactivations.numpy()
            if count:
                node_id = int(self.model.node_ids[node])
                deactivations.append(ContactDeactivation(iid, int(count), node_id))
                warnings.warn(
                    f"Contact interface {iid} deactivated {count} slave node(s) at the singular "
                    f"gap cutoff, including node {node_id}", RuntimeWarning, stacklevel=2,
                )
        return RunResult(
            contact_deactivations=deactivations,
            cycles=cycle,
            final_time=t,
            device=self.device,
            precision=self.prec.name,
            x=np.array(self.x.numpy(), dtype=np.float64, copy=True),
            x0=np.array(self._x0_host, dtype=np.float64, copy=True),
            v=np.array(self.v.numpy(), dtype=np.float64, copy=True),
            mass=np.array(self.mass.numpy(), dtype=np.float64, copy=True),
            energy_history=history,
            vtk_pvd_path=pvd_path,
            energy_csv_path=csv_path,
            status_code=status_code,
            terminated_by_max_cycles=terminated_by_max_cycles,
            reached_t_end=reached_t_end,
            termination_reason=termination_reason,
            cell_blocks=cell_blocks,
            cell_fields=cell_fields,
            rwall_impulses=rwall_impulses,
            omega=(
                np.array(self.omega.numpy(), dtype=np.float64, copy=True)
                if self.omega is not None else None
            ),
        )
