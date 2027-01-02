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
  2. Sum concentrated, gravity and follower pressure loads in float64
  3. Element internal forces, Courant dt_min, internal/hourglass energy increments, resolve nodal loads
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
  - STATUS_LOAD_NUMERICS = 10 (nonfinite assembled force, translational state or external work)
  - STATUS_CONTACT_EDGE = 11 (collapsed edge or undefined contact normal)
  - STATUS_TIED_NUMERICS = 12 (nonfinite tie transfer, projected state or work)
"""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np
import warp as wp

from miniexp._contact_orchestrator import (
    ContactDeactivation, ContactSchedule, _ContactOrchestrator, raise_contact_error,
    STATUS_CONTACT_BVH, STATUS_CONTACT_NUMERICS, STATUS_CONTACT_OVERFLOW,
    STATUS_CONTACT_PROJECTION, STATUS_ORPHAN_CONTACT, STATUS_CONTACT_EDGE,
)
from miniexp._solver_kernels import STATUS_LOAD_NUMERICS, _get_solver_kernels
from miniexp.contact._tied_kernels import STATUS_TIED_NUMERICS
from miniexp.contact.penalty_tied import PenaltyTiedState
from miniexp.contact.tied import TiedState, check_tied_geometry
from miniexp.elements import get_element_handler
from miniexp.model import (
    ConcentratedLoad, Curve, ElementBlock, EnergyHistory, Model, NodeHistorySample, OutputRequest, RigidWall,
)
from miniexp.model.history import (
    PENALTY_TIED_HISTORY_SLOTS, TIED_HISTORY_SLOTS, get_default_output_sink_factory, register_output_sink_factory,
)
from miniexp._rigid_kernels import STATUS_RIGID_NUMERICS
from miniexp.rigid import RigidState
from miniexp.motion import MotionState
from miniexp.node_history import NodeRecorder
from miniexp.precision import Precision, get_precision, select_device
from miniexp.resources import ResourcePlan, plan_execution

STATUS_OK = 0
STATUS_INVERSION = 1
STATUS_DT_COLLAPSE = 2
STATUS_MAX_CYCLES = 3
STATUS_MATERIAL_NONCONVERGENCE = 4


# energy_buf (always float64) slot indices:
ENERGY_INTERNAL = 0
ENERGY_HOURGLASS = 1
ENERGY_EXTERNAL = 2
ENERGY_RWALL_NORMAL = 3
ENERGY_RWALL_FRICTION = 4
ENERGY_CONTACT_NORMAL = 5
ENERGY_CONTACT_FRICTION = 6
ENERGY_TIED_START = 7


@dataclass
class _LoadGroup:
    """Device-resident force vectors sharing one scalar multiplier per kick."""

    nodes: wp.array
    forces: wp.array
    curve: Optional[Curve]
    min_component: float


@dataclass
class _GravityGroup:
    nodes: wp.array
    acceleration: tuple[float, float, float]
    curve: Optional[Curve]


@dataclass
class _PressureGroup:
    faces: wp.array
    pressure: float
    curve: Optional[Curve]


def _scaled_component(value: float, scale: float) -> float:
    result = value * scale
    if not math.isfinite(result) or (value != 0. and scale != 0. and result == 0.):
        raise ValueError("Unrepresentable scaled gravity or pressure")
    return result


class OutputSink(Protocol):
    """Output writer injected into Solver.run().

    A sink may additionally implement write_node_history(samples, fields)
    returning a Path. The solver calls it once before finalize for requested
    nodes. Fields maps external IDs to sets of requested component names.
    Samples remain available in RunResult regardless of sink support.
    """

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
    node_history: list[NodeHistorySample] = field(default_factory=list)
    node_csv_path: Optional[Path] = None


def _next_output_time(through: float, period: float) -> float:
    """Coalesce all missed triggers, including periods below one clock ulp."""
    if not math.isfinite(through):
        return math.inf
    remaining = period - math.fmod(through, period)
    return max(through + remaining, math.nextafter(through, math.inf))


class Solver(_ContactOrchestrator):
    """Device-resident explicit FEM solver following OpenCourant's RESOL cycle."""

    def __init__(self, model: Model, config: Optional[SolverConfig] = None) -> None:
        model.validate()
        self.model = model
        self.config = config or SolverConfig()
        self.prec = get_precision(self.config.precision)

        out = model.output or OutputRequest(t_end=0.0)
        self.output = out
        self._validated_end = out.t_end
        self._started = False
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
        if model.motions:
            MotionState.mark_axes(model, bc_np)

        # Build element blocks BEFORE device allocation so memory pre-check is exact.
        self.element_blocks: List[ElementBlock] = model.build_element_blocks()
        block_handlers = [get_element_handler(b.elem_type) for b in self.element_blocks]
        rotational_blocks = [b for b in self.element_blocks if b.has_rotational_dofs]
        self.has_rotational_dofs = bool(rotational_blocks)
        # A junction can rotate if any incident element supplies rotational DOFs.
        rotational_nodes = np.zeros(self.num_nodes, dtype=bool)
        for body in model.rigid_bodies:
            rotational_nodes[body.reference] = True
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
            energy_log_every=self.config.energy_log_every,
            block_bytes_estimator=_estimate_block,
        )
        self.device = select_device(self.resource_plan.selected_device)
        self._kernels = _get_solver_kernels(self.prec)

        self._x0_host = np.array(model.nodes, dtype=np.float64, copy=True)
        x0_np = np.ascontiguousarray(self._x0_host, dtype=np_f)
        mapping = model.build_tied_mapping() if model.ties else None
        is_penalty = mapping is not None and mapping.penalty_stiffness is not None
        if mapping is not None:
            check_tied_geometry(mapping, self.element_blocks, x0_np, self._x0_host, self.prec)
        # Keep sub-ulp kicks on massive nodes visible to every velocity consumer.
        v0_np = np.zeros((self.num_nodes, 3), dtype=np.float64)
        for iv in model.initial_velocities:
            if iv.set_trans:
                v0_np[iv.node_indices] = iv.vx, iv.vy, iv.vz

        # Removing a massive element must preserve a small neighbor's contribution.
        mass_np = np.zeros(self.num_nodes, dtype=np.float64)
        for pm in model.point_masses:
            np.add.at(mass_np, pm.node_indices, pm.masses)

        # Device-resident state arrays
        self.x0 = wp.array(x0_np, dtype=vec3_t, device=self.device)
        self.x = wp.array(x0_np.copy(), dtype=vec3_t, device=self.device)
        self.v = wp.array(v0_np, dtype=wp.vec3d, device=self.device)
        self.a = wp.zeros(self.num_nodes, dtype=wp.vec3d, device=self.device)
        self.f = wp.zeros(self.num_nodes, dtype=vec3_t, device=self.device)
        self._drift_error = None
        if self.prec.name == "float32":
            # Coordinate packing is the first rounded addition. Seed its
            # residual so later sub-ulp displacements start at the input point.
            error = np.empty_like(x0_np)
            np.subtract(x0_np, self._x0_host, out=error, dtype=np.float64)
            # Rounding the residual itself can put an odd significand exactly
            # halfway to its even neighbor. Keep a zero drift bitwise fixed.
            np.nextafter(error, np.float32(0.), out=error, where=x0_np - error != x0_np)
            self._drift_error = wp.array(error, dtype=vec3_t, device=self.device)
            del error
        elif model.motions:
            # Small imposed drifts can be below one ulp even in double precision.
            self._drift_error = wp.zeros(self.num_nodes, dtype=vec3_t, device=self.device)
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
        slots = ENERGY_TIED_START
        if mapping is not None:
            slots += PENALTY_TIED_HISTORY_SLOTS if is_penalty else TIED_HISTORY_SLOTS
        self.energy_buf = wp.zeros(slots, dtype=wp.float64, device=self.device)
        self.ke_buf = wp.zeros(1, dtype=wp.float64, device=self.device)
        self.mom_buf = wp.zeros(1, dtype=wp.vec3d, device=self.device)
        # Status, minimum inverted ID, deletion flag, minimum unconverged ID.
        self.status_buf = wp.array(
            np.array([0, 2147483647, 0, 2147483647], dtype=np.int32), dtype=wp.int32, device=self.device
        )

        # Initialize specialized element blocks with a single temporary float64 coordinate upload
        self.block_states: List[tuple[Any, Any]] = []
        self._deformable_states: List[tuple[Any, Any]] = []
        rigid_nodes = {int(i) for body in model.rigid_bodies for i in body.node_indices}
        if self.element_blocks:
            x0_f64_dev = wp.array(self._x0_host, dtype=wp.vec3d, device=self.device)
            for block, handler in zip(self.element_blocks, block_handlers):
                # Section checks can reuse the source of the shared coordinate
                # upload instead of downloading the full mesh for each block.
                init_block = handler.init_block
                options = {}
                if getattr(init_block, "accepts_host_reference", False):
                    options["host_reference"] = self._x0_host
                bstate = init_block(block, x0_f64_dev, self.device, self.prec, **options)
                # Optional predictors retain references to live nodal buffers,
                # including mass changes during active-element reassembly.
                bind_dynamics = getattr(handler, "bind_nodal_dynamics", None)
                if bind_dynamics is not None:
                    bind_dynamics(bstate, self.mass, self.bc_mask)
                handler.assemble_mass(
                    bstate, self.mass, self.node_elem_count, rot_mass_dev=self.rot_mass
                )
                self.block_states.append((handler, bstate))
                # Rigid solids supply mass and contact geometry only.
                if not rigid_nodes or block.conn[0, 0] not in rigid_nodes:
                    self._deformable_states.append((handler, bstate))
            del x0_f64_dev

        # Check assembled mass once, including unloaded and constrained live nodes.
        mass_check = self.mass.numpy()
        if not np.all(np.isfinite(mass_check)) or not np.all(mass_check >= 0.0):
            raise ValueError("Assembled nodal masses contain non-finite or negative values")
        initial_count = self.node_elem_count.numpy() if self.block_states or model.contacts else None
        if self.block_states and np.any((initial_count > 0) & (mass_check <= 0.0)):
            raise ValueError("Live nodes must have strictly positive assembled mass")
        self.rigid = None
        if model.rigid_bodies:
            # CPU Warp arrays expose a zero-copy view. Keep physical member
            # masses and the massless reference intact in physical diagnostics.
            mass_check = mass_check.copy()
            self.rigid = RigidState(model, self._x0_host, mass_check, self.prec, self.device, self.element_blocks)
            refs = [b.reference for b in model.rigid_bodies]
            # The input location of a massless reference has no mechanical meaning.
            self.x0 = wp.array(self._x0_host, dtype=vec3_t, device=self.device)
            wp.copy(self.x, self.x0)
            if self._drift_error is not None and self.prec.name == "float32":
                error = self._drift_error.numpy()
                error[refs] = self._x0_host[refs].astype(np_f).astype(np.float64) - self._x0_host[refs]
                wp.copy(self._drift_error, wp.array(error, dtype=vec3_t, device=self.device))
        for motion in model.motions:
            if np.any(mass_check[motion.node_indices] <= 0.0):
                raise ValueError("Prescribed motion requires positive nodal mass")
        self._motion = MotionState(model, self.prec, self.device) if model.motions else None
        self._recorder = (
            NodeRecorder(model, self.prec, self.device, self._motion,
                         row_limit=self.resource_plan.node_history_row_limit)
            if model.node_histories else None
        )
        rot_check = None
        if self.has_rotational_dofs and self.rot_mass is not None:
            rot_check = self.rot_mass.numpy()
            if not np.all(np.isfinite(rot_check)) or not np.all(rot_check >= 0.0):
                raise ValueError("Assembled rotational inertias contain non-finite or negative values")
        # Group once so even a large node set needs just one scalar
        # interpolation per distinct time curve and no device readback.
        groups: Dict[Optional[int], List[ConcentratedLoad]] = {}
        for ld in model.loads:
            if ld.node_indices.size:
                groups.setdefault(ld.curve_id, []).append(ld)
        self._loads: List[_LoadGroup] = []
        self._gravity: list[_GravityGroup] = []
        self._pressure: list[_PressureGroup] = []
        self._external_force = None
        if groups or model.gravity_loads or model.pressure_loads:
            self._external_force = wp.empty(self.num_nodes, dtype=wp.vec3d, device=self.device)
            # Finish the mass check before allocating the larger packing buffers.
            invalid_mass = (mass_check <= 0.0) & ((bc_np & 7) != 7)
            for ld in model.loads:
                if np.any(invalid_mass[ld.node_indices]):
                    bad = ld.node_indices[invalid_mass[ld.node_indices]]
                    raise ValueError(f"Loaded node(s) have zero mass: {np.unique(bad)[:10].tolist()}")
            for gravity in model.gravity_loads:
                if np.any(invalid_mass[gravity.node_indices]):
                    raise ValueError("Gravity requires positive mass at free nodes")
                self._gravity.append(_GravityGroup(
                    wp.array(gravity.node_indices, dtype=wp.int32, device=self.device),
                    (float(gravity.ax), float(gravity.ay), float(gravity.az)), gravity.scaled_curve(model),
                ))
            for pressure in model.pressure_loads:
                if np.any(invalid_mass[pressure.faces]):
                    raise ValueError("Pressure requires positive mass at free nodes")
                self._pressure.append(_PressureGroup(
                    wp.array(pressure.faces, dtype=wp.vec4i, device=self.device),
                    float(pressure.pressure), pressure.scaled_curve(model),
                ))
            del invalid_mass
        # Atomic addition order is unspecified. Bound the absolute sum at
        # each loaded DOF, including duplicates and different time curves.
        load_bound = np.zeros((self.num_nodes, 3), dtype=np.float64) if groups else None
        for cid, loads in groups.items():
            curve = None
            if cid is not None:
                src = model.curves[cid]
                curve = Curve.from_arrays(cid, src.name, src.x, src.y)
            # Pack directly in solver precision. Only these two arrays scale
            # with the group size, and neither survives the upload.
            count = sum(ld.node_indices.size for ld in loads)
            lnodes = np.empty(count, dtype=np.int32)
            packed = np.empty((count, 3), dtype=np_f)
            start = 0
            smallest = math.inf
            with np.errstate(over="ignore", invalid="ignore"):
                peak = np_f(max(abs(curve.y.min()), abs(curve.y.max()))) if curve is not None else np_f(1.)
                for ld in loads:
                    stop = start + ld.node_indices.size
                    lnodes[start:stop] = ld.node_indices
                    for axis, value in enumerate((ld.fx, ld.fy, ld.fz)):
                        component = np_f(value)
                        if not np.isfinite(component * peak) or (value != 0. and component == 0.):
                            raise ValueError(f"ConcentratedLoad exceeds {self.prec.name} range")
                        packed[start:stop, axis] = component
                        if component != 0.:
                            magnitude = abs(float(component))
                            smallest = min(smallest, magnitude)
                            np.add.at(load_bound[:, axis], ld.node_indices, magnitude * float(peak))
                    start = stop
            self._loads.append(_LoadGroup(
                wp.array(lnodes, dtype=wp.int32, device=self.device),
                wp.array(packed, dtype=vec3_t, device=self.device),
                curve, smallest if smallest < math.inf else 1.,
            ))
            del lnodes, packed
        if load_bound is not None and load_bound.max() > np.finfo(np_f).max:
            raise ValueError(f"Overlapping concentrated loads may exceed {self.prec.name} range")
        del load_bound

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
        self.tied = None
        self.penalty_tied = None
        if is_penalty:
            self.penalty_tied = PenaltyTiedState(mapping, mass_check, self.prec, self.device)
        elif mapping is not None:
            self.tied = TiedState(mapping, mass_check, self.prec, self.device, self._x0_host, rot_check)
        self.effective_mass = self.tied.effective_mass if self.tied else self.mass
        self.effective_rot_mass = self.tied.effective_rot_mass if self.tied and mapping.rotational else self.rot_mass
        if self.rigid:
            self.effective_mass = self.rigid.effective_mass
            self.rigid.restore(self.x, self.v, self.a, self._drift_error, self.bc_mask, 0., 0., self.status_buf)
            self._check_status_or_raise(0, 0.)
        if self.tied:
            self.tied.restore(self.x, self.v, self.a, 0., self.status_buf, self.omega, self.alpha)
            self._check_status_or_raise(0, 0.)
        self._init_contacts(bc_np, mass_check, initial_count)

    def _launch_kinetic_energy(self) -> None:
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
        if self.tied:
            # Keep the full synchronized sample together for device replay.
            out = self.energy_buf[ENERGY_TIED_START:]
            out.zero_()
            wp.launch(
                self._kernels["tied_diagnostics"], dim=self.num_nodes, device=self.device,
                inputs=[self.mass, self.effective_mass, self.x, self.v, self.rot_mass, self.omega,
                        self.effective_rot_mass, out],
            )
            wp.copy(out, self.tied.work, dest_offset=7, count=1)
            wp.copy(out, self.tied.residual, dest_offset=8, count=2)
        elif self.penalty_tied:
            wp.copy(self.energy_buf, self.penalty_tied.energy, dest_offset=ENERGY_TIED_START,
                    count=PENALTY_TIED_HISTORY_SLOTS)

    def compute_kinetic_energy(self) -> float:
        self._launch_kinetic_energy()
        ke = float(self.ke_buf.numpy()[0])
        if not math.isfinite(ke):
            raise RuntimeError("Nonfinite diagnostic kinetic energy")
        return ke

    def compute_effective_kinetic_energy(self) -> float:
        """KE of the independent row-sum lumped system, at t - dt_old/2."""
        if not self.tied:
            return self.compute_kinetic_energy()
        self._launch_kinetic_energy()
        ke = float(self.energy_buf.numpy()[ENERGY_TIED_START])
        if not math.isfinite(ke):
            raise RuntimeError("Nonfinite effective kinetic energy")
        return ke

    def compute_linear_momentum(self) -> np.ndarray:
        """Physical momentum including dependent nodes at the stored half step."""
        return self._linear_momentum(self.mass)

    def compute_effective_linear_momentum(self) -> np.ndarray:
        """Momentum of the independent system without offset chord velocities."""
        if self.rigid:
            # The translation mass at the reference is an integration weight.
            return self.compute_linear_momentum()
        return self._linear_momentum(self.effective_mass)

    def _linear_momentum(self, mass: wp.array) -> np.ndarray:
        self.mom_buf.zero_()
        wp.launch(
            self._kernels["compute_linear_momentum_f64"],
            dim=self.num_nodes,
            inputs=[mass, self.v, self.mom_buf],
            device=self.device,
        )
        return np.array(self.mom_buf.numpy()[0], dtype=np.float64, copy=True)

    def _record_energies(
        self, history: EnergyHistory, initial_energy: float, cycle: int, time: float, dt: float,
    ) -> None:
        ke = self.compute_kinetic_energy()
        self._append_energies(history, initial_energy, cycle, time, dt, ke, self.energy_buf.numpy())

    @staticmethod
    def _append_energies(
        history: EnergyHistory, initial_energy: float, cycle: int, time: float, dt: float,
        ke: float, eb: np.ndarray,
    ) -> None:
        if not np.isfinite(eb).all():
            raise RuntimeError(f"Nonfinite diagnostic energy at cycle={cycle}")
        extra = tuple(map(float, eb[ENERGY_TIED_START:]))
        if len(extra) not in (0, TIED_HISTORY_SLOTS, PENALTY_TIED_HISTORY_SLOTS):
            raise RuntimeError(f"Unexpected energy buffer size at cycle={cycle}")
        history.append(
            cycle=cycle, time=time, dt=dt, kinetic_energy=ke,
            internal_energy=float(eb[ENERGY_INTERNAL]),
            hourglass_energy=float(eb[ENERGY_HOURGLASS]),
            external_work=float(eb[ENERGY_EXTERNAL]),
            initial_energy=initial_energy,
            rwall_normal_work=float(eb[ENERGY_RWALL_NORMAL]),
            rwall_friction_work=float(eb[ENERGY_RWALL_FRICTION]),
            contact_normal_work=float(eb[ENERGY_CONTACT_NORMAL]),
            contact_friction_work=float(eb[ENERGY_CONTACT_FRICTION]),
            tied=extra if len(extra) == TIED_HISTORY_SLOTS else None,
            penalty_tied=extra if len(extra) == PENALTY_TIED_HISTORY_SLOTS else None,
        )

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

    def _angular_velocity_snapshot(self) -> Optional[np.ndarray]:
        """Use body spin on independent references alongside element rotations."""
        if self.omega is None and self.rigid is None:
            return None
        result = (np.zeros((self.num_nodes, 3)) if self.omega is None
                  else np.array(self.omega.numpy(), dtype=np.float64, copy=True))
        if self.rigid:
            result[self.rigid.references] = self.rigid.omega.numpy()
        return result

    def _write_vtk_snapshot(self, sink: OutputSink, frame_idx: int, time: float) -> None:
        pts = np.array(self.x.numpy(), dtype=np.float64, copy=True)
        vel = np.array(self.v.numpy(), dtype=np.float64, copy=True)
        disp = pts - self._x0_host

        cell_blocks: List[tuple[str, np.ndarray]] = [
            (block.elem_type, block.conn) for block in self.element_blocks
        ]
        cell_fields = self._collect_cell_fields()

        point_data = {"displacement": disp, "velocity": vel}
        if self.rigid:
            point_data["angular_velocity"] = self._angular_velocity_snapshot()
        sink.write_frame(
            step_index=frame_idx,
            time=time,
            points=pts,
            cell_blocks=cell_blocks,
            point_data=point_data,
            cell_data=cell_fields if cell_fields else None,
        )

    def _assemble_nodal_forces(self, t: float, dt_old: float, cfl: float) -> None:
        """Assemble current forces before contact prediction and the kick."""
        ld_kern = self._kernels["add_loads"]
        f_t = self.prec.wp_float
        if self._external_force is not None:
            self._external_force.zero_()
        for load in self._loads:
            scale = 1.
            if load.curve is not None:
                scale = float(np.interp(t, load.curve.x, load.curve.y))
                scalar = self.prec.np_float(scale)
                if not math.isfinite(scale) or (scale != 0. and scalar == 0.):
                    raise ValueError(f"Unrepresentable load multiplier for curve_id={load.curve.curve_id} at t={t}")
                if scalar != 0. and self.prec.np_float(load.min_component) * scalar == 0.:
                    raise ValueError(f"Scaled force underflows for curve_id={load.curve.curve_id} at t={t}")
            wp.launch(
                ld_kern,
                dim=load.nodes.shape[0],
                inputs=[load.nodes, load.forces, f_t(scale), self._external_force],
                device=self.device,
            )

        # Evaluate at the kick clock, before contact prediction. Unlike the
        # previous/current average in OpenCourant gravit.F, work here uses
        # this same rounded resultant and the subsequent drift dt * v_new.
        for gravity in self._gravity:
            curve = gravity.curve
            scale = 1. if curve is None else float(np.interp(t, curve.x, curve.y))
            acceleration = wp.vec3d(*(_scaled_component(v, scale) for v in gravity.acceleration))
            wp.launch(
                self._kernels["add_gravity"], dim=len(gravity.nodes), device=self.device,
                inputs=[gravity.nodes, acceleration, self.mass, self._external_force, self.status_buf],
            )
        for pressure in self._pressure:
            curve = pressure.curve
            scale = 1. if curve is None else float(np.interp(t, curve.x, curve.y))
            value = _scaled_component(pressure.pressure, scale)
            wp.launch(
                self._kernels["add_pressure"], dim=len(pressure.faces), device=self.device,
                inputs=[pressure.faces, wp.float64(value), self.x, self._drift_error,
                        self._external_force, self.status_buf],
            )

        # 3. Element block internal forces & Courant stable dt
        self._launch_internal_forces(dt_old, cfl)
        if self._external_force is not None:
            wp.launch(
                self._kernels["resolve_loads"], dim=self.num_nodes,
                inputs=[self._external_force, self.f, self.status_buf], device=self.device,
            )
        if self.tied:
            self.tied.transfer(self.f, self.status_buf, self.moment)
        elif self.penalty_tied:
            # The spring integrates the same drift interval as the element update.
            self.penalty_tied.apply(self.x, self.v, self.f, float(self.prec.np_float(dt_old)),
                                    cfl, self.dt_min_buf, self.status_buf, self.mass)

    def _launch_internal_forces(self, dt_old: float, cfl: float) -> None:
        for handler, bstate in self._deformable_states:
            handler.launch_internal_forces(
                bstate, self.x, self.v, self.f, dt_old, self.dt_min_buf,
                self.energy_buf, self.status_buf, cfl,
                omega=self.omega, moment=self.moment,
            )

    def _check_status_or_raise(
        self, cycle: int, t: float, dt_old: float = 0.0, horizon: float = 0.0, *,
        event: float | None = None, dt12: float = 0.0,
    ) -> int:
        st_arr = self.status_buf.numpy()
        element_status = int(st_arr[0])
        if int(st_arr[2]) != 0:
            if self.tied or self.penalty_tied:
                raise RuntimeError(f"Unexpected element deletion with fixed tied mapping at cycle={cycle}")
            if self._motion or (self._recorder and self._recorder.has_fixed_reaction):
                raise RuntimeError(f"Unexpected element deletion invalidates reaction forces at cycle={cycle}")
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
            if st == STATUS_RIGID_NUMERICS:
                raise RuntimeError(
                    f"Invalid rigid state, lost geometry or contact gap precision, "
                    f"unconverged rotation or spin step above one radian at cycle={cycle}"
                )
            if st == STATUS_TIED_NUMERICS:
                raise RuntimeError(f"Invalid tied frame, unrepresentable offset or nonfinite tied state at cycle={cycle}")
            if st == STATUS_LOAD_NUMERICS:
                raise RuntimeError(f"Nonfinite assembled force, invalid pressure face, load underflow, "
                                   f"nonfinite translational state or external work at cycle={cycle} "
                                   f"(STATUS_LOAD_NUMERICS)")
            raise_contact_error(st, cycle)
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
        # Restarting the clock would replay load curves on a deformed mesh
        # and reuse constraint impulses and sample buffers from an earlier run.
        if self._motion or self._recorder or self.rigid or self._gravity or self._pressure:
            if self._started:
                raise RuntimeError("Create a new Solver to repeat this run")
            if out.t_end != self._validated_end:
                raise ValueError("t_end changed after curve validation and memory planning")
            self._started = True
        t_end = float(out.t_end)
        cfl = float(out.cfl)
        if self.tied and self.tied.finite_offset:
            # |v + omega x r|^2 <= 2 (|v|^2 + |omega|^2 |r|^2).
            # Bound the omitted translation-rotation coupling in the element
            # CFL calculation without shrinking user caps on each time step.
            cfl /= math.sqrt(2.)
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
            tied=tuple(map(float, self.energy_buf.numpy()[ENERGY_TIED_START:])) if self.tied else None,
            penalty_tied=(0., 0.) if self.penalty_tied else None,
        )

        recorder = self._recorder
        if recorder:
            recorder.record(0, 0., 0., 0., self.x, self.x0, self.v, self._drift_error)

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
        schedule = ContactSchedule(self._contact_events, t_end)
        cycle = 0
        status_code = 0
        terminated_by_max_cycles = False
        f_t = self.prec.wp_float

        z_kern = self._kernels["zero_forces_and_dt"]
        lw_kern = self._kernels["accumulate_load_work"]
        acc_kern = self._kernels["compute_acceleration_and_bc"]
        lf_kern = self._kernels["leapfrog_step"]
        # A prescribed output/event horizon is not a structural frequency.
        # Combine element and penalty rates before applying the user cap.
        uncapped = np.finfo(self.prec.np_float).max

        while t < t_end:
            if max_cycles is not None and cycle >= max_cycles:
                terminated_by_max_cycles = True
                break

            step_dt_cap = dt_first_cap if cycle == 0 else dt_max
            step_dt_cap = schedule.cap(t, step_dt_cap)
            event = schedule.event

            # 1. Zero nodal forces (and moments for 6-DOF) and reset scalar dt_min_buf
            wp.launch(
                z_kern,
                dim=self.num_nodes,
                inputs=[self.f, self.dt_min_buf, f_t(uncapped if self.penalty_tied else step_dt_cap)],
                device=self.device,
            )
            if self.has_rotational_dofs:
                wp.launch(
                    self._kernels["zero_moments"],
                    dim=self.num_nodes,
                    inputs=[self.moment],
                    device=self.device,
                )

            self._assemble_nodal_forces(t, dt_old, cfl)

            # 3a/b. Refit from the current configuration after element failure.
            if self.contact_states:
                horizon = min(step_dt_cap, t_end - t)
                self._launch_contacts(cycle, t, dt_old, horizon, event=event, dt12=dt12)

            # 4. Check deletion before reading the single final scalar dt.
            if (cycle > 0 or self.block_states or self.contact_states
                    or self._external_force is not None or self._motion or self.rigid):
                st = self._check_status_or_raise(
                    cycle, t, dt_old, min(step_dt_cap, t_end - t), event=event, dt12=dt12,
                )
                if st != 0:
                    status_code = st
                    break
            if self.block_states or self.contact_states:
                dt = float(self.dt_min_buf.numpy()[0])
                # Recover only the actual rounded cap, preserving smaller Courant steps.
                if self.penalty_tied:
                    dt = min(dt, step_dt_cap)
                elif self.prec.name == "float32" and dt == float(np.float32(step_dt_cap)):
                    dt = step_dt_cap
            else:
                dt = step_dt_cap

            # 4b. Synchronized intermediate outputs (at exact time t, BEFORE advancing x/v):
            #     element stress, plastic strain, IE, HG, x, W_ext, and W_rwall all correspond to t.
            if cycle > 0:
                record_hist = False
                if next_hist_t is not None and t >= next_hist_t - t_tol:
                    record_hist = True
                    next_hist_t = _next_output_time(t + t_tol, float(out.dt_history))
                elif self.config.energy_log_every > 0 and (cycle % self.config.energy_log_every == 0):
                    record_hist = True

                if record_hist:
                    if recorder:
                        recorder.record(cycle, t, dt_old, dt12, self.x, self.x0, self.v, self._drift_error)
                    self._record_energies(history, initial_energy, cycle, t, dt_old)

                if vtk_writer is not None and next_vtk_t is not None and t >= next_vtk_t - t_tol:
                    if t < t_end - t_tol:
                        self._write_vtk_snapshot(vtk_writer, frame_idx, t)
                        last_vtk_cycle = cycle
                        frame_idx += 1
                    next_vtk_t = _next_output_time(t + t_tol, float(out.dt_vtk))

            if not math.isfinite(dt) or dt < out.dt_min_abort or dt <= 0.0:
                status_code = STATUS_DT_COLLAPSE
                self.last_status_code = STATUS_DT_COLLAPSE
                raise RuntimeError(
                    f"Non-positive or collapsed time step dt={dt!r} at cycle={cycle}, t={t:.6e}"
                )
            step = schedule.plan_step(t, dt, step_dt_cap, self.prec)
            dt = step.dt
            if not step.time > t:
                self.last_status_code = STATUS_DT_COLLAPSE
                raise RuntimeError(
                    f"Time step dt={dt!r} cannot advance time t={t:.6e} within float64 precision"
                )
            dt_half = 0.5 * (dt_old + dt)
            with np.errstate(over="ignore", under="ignore"):
                device_dt = float(self.prec.np_float(dt))
                device_half = float(self.prec.np_float(dt_half))
            if (not 0.0 < device_dt < math.inf or not 0.0 < device_half < math.inf
                    or dt < out.dt_min_abort):
                self.last_status_code = STATUS_DT_COLLAPSE
                raise RuntimeError(
                    f"Collapsed or unrepresentable time step dt={dt!r}, dt_half={dt_half!r} "
                    f"in {self.prec.name} at cycle={cycle}, t={t:.6e}"
                )

            kick_force = self.f
            kick_kernel = acc_kern
            if event is not None:
                kick_force = self._assemble_window_kick(dt_old, dt)
                kick_kernel = _get_solver_kernels(get_precision("float64"))["compute_acceleration_and_bc"]

            event_force = kick_force if event is not None else None
            if self.rigid:
                self.rigid.transfer(self.f, self.x, self.contact_normal_force if self.contact_states else None,
                                    self.status_buf, event_force)
            if recorder:
                recorder.before_kick(self.f, dt_half, event_force)

            # 5. Nodal acceleration a = f / m and fixed-DOF BCs
            wp.launch(
                kick_kernel,
                dim=self.num_nodes,
                inputs=[kick_force, self.effective_mass, self.bc_mask, self.v, self.a],
                device=self.device,
            )
            if self.has_rotational_dofs:
                wp.launch(
                    self._kernels["compute_rot_acceleration_and_bc"],
                    dim=self.num_nodes,
                    inputs=[self.moment, self.effective_rot_mass, self.bc_mask, self.omega, self.alpha],
                    device=self.device,
                )

            # 6. Rigid walls are disjoint from the tied nodes.
            self._apply_rigid_walls(dt_half, dt)

            if self._motion:
                self._motion.apply(t, dt, dt_half, self.v, self.a, self.f, self.effective_mass,
                                   self.energy_buf, self.status_buf, event_force)

            # 7. Leapfrog integration
            wp.launch(
                lf_kern,
                dim=self.num_nodes,
                inputs=[self.a, self.v, self.x, self.bc_mask, wp.float64(dt_half), wp.float64(dt),
                        self.tied.dependent if self.tied else self.rigid.dependent if self.rigid else None,
                        self._drift_error, self.status_buf],
                device=self.device,
            )
            if self.has_rotational_dofs:
                wp.launch(
                    self._kernels["leapfrog_rot_step"],
                    dim=self.num_nodes,
                    inputs=[self.alpha, self.omega, self.bc_mask, f_t(dt_half),
                            self.tied.dependent if self.tied else None],
                    device=self.device,
                )

            if self.tied:
                # Dependent DOFs skipped the drift. Restore all three fields
                # from the independent state after acceleration and BCs.
                self.tied.restore(self.x, self.v, self.a, dt, self.status_buf, self.omega, self.alpha)

            if self.rigid:
                self.rigid.restore(self.x, self.v, self.a, self._drift_error, self.bc_mask,
                                   dt_half, dt, self.status_buf,
                                   self._external_force, self.energy_buf)
            if self._motion:
                self._motion.check_drift(self.x, self.status_buf)

            # 7b. Accumulate external work consistent with actual dx = dt * v_new
            if self._external_force is not None:
                wp.launch(
                    lw_kern,
                    dim=self.num_nodes,
                    inputs=[self._external_force, self.v, self.x, self.rigid.effective_mass if self.rigid else self.mass,
                            wp.float64(dt), self.energy_buf, self.status_buf, self.rigid.dependent if self.rigid else None],
                    device=self.device,
                )

            # 7c. Signed contact impulse work, including master reactions.
            if self.contact_states:
                self._accumulate_contact_work(dt_half)

            schedule.accept(step)
            t = step.time
            # resol.F:2721,3855,6503 carries the completed staggered kick
            # interval into the next force evaluation, including final sync.
            dt12 = dt_half
            dt_old = dt
            cycle += 1

        # Final synchronization pass (M1-01 fix): evaluate element stress, state,
        # internal/hourglass energy, and inversion status for the final increment dt_old
        # at final (x, v), WITHOUT advancing coordinates or velocities again.
        if cycle > 0 and status_code == STATUS_OK:
            for pressure in self._pressure:
                # No next kick will sample these faces. Keep the final applied
                # resultant and work intact and reuse the pending status read.
                wp.launch(
                    self._kernels["add_pressure"], dim=len(pressure.faces), device=self.device,
                    inputs=[pressure.faces, wp.float64(0.), self.x, self._drift_error, None, self.status_buf],
                )
        if cycle > 0 and (self.block_states or self.contact_states) and status_code == STATUS_OK:
            wp.launch(
                z_kern,
                dim=self.num_nodes,
                inputs=[self.f, self.dt_min_buf, f_t(uncapped if self.penalty_tied else dt_max)],
                device=self.device,
            )
            if self.has_rotational_dofs:
                wp.launch(
                    self._kernels["zero_moments"],
                    dim=self.num_nodes,
                    inputs=[self.moment],
                    device=self.device,
                )
            if self.tied or self.penalty_tied:
                # Report support reactions including applied loads at final t.
                self._assemble_nodal_forces(t, dt_old, cfl)
            else:
                self._launch_internal_forces(dt_old, cfl)
            if self.contact_states:
                self._launch_contacts(cycle, t, dt_old, 0.0, dt12=dt12)
            st = self._check_status_or_raise(cycle, t, dt_old, dt12=dt12)
            if st != 0:
                status_code = st
        elif cycle > 0 and status_code == STATUS_OK:
            # Point masses have no final internal-force pass to check the last drift.
            status_code = self._check_status_or_raise(cycle, t)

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
        if history.records and history.records[-1].cycle == cycle:
            history.records.pop()
        self._record_energies(history, initial_energy, cycle, t, dt_old)

        if recorder:
            recorder.record(cycle, t, dt_old, dt12, self.x, self.x0, self.v, self._drift_error)
        node_csv_path = None
        write_nodes = getattr(vtk_writer, "write_node_history", None)
        if recorder and write_nodes:
            node_csv_path = write_nodes(recorder.samples, recorder.fields)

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

        deactivations = self._collect_contact_deactivations()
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
            node_history=recorder.samples if recorder else [],
            node_csv_path=node_csv_path,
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
            omega=self._angular_velocity_snapshot(),
        )
