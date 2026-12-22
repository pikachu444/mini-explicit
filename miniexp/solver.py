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
  2. External concentrated loads & penalty contact forces
  3. Element block internal forces, Courant dt_min, internal/hourglass energy increments
  4. Read back scalar dt (and status flag) ONLY
  5. Nodal acceleration a = f / m and fixed-DOF boundary conditions
  6. Kinematic constraints (rigid walls, tied constraints)
  7. Leapfrog update: v += 0.5 * (dt_old + dt) * a; x += dt * v; accumulate external work
  8. Output triggers (energy history CSV, VTK .vtu/.pvd)

After the loop reaches t_end, one final internal-force evaluation is executed at
(x(t_end), v(t_end+dt/2)) using dt_old (without advancing x/v) so stress, plastic
strain, internal/hourglass energy, and inversion status strictly match t_end.

Note on velocity timing: leapfrog stores velocity at staggered time t + dt/2.
Kinetic energy and momentum diagnostics use the stored staggered velocity (and
external work uses the exact displacement increment dx = dt * v_new).
"""

from dataclasses import dataclass, field
import functools
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import warp as wp

from miniexp.elements import get_element_handler
from miniexp.io.vtk import EnergyHistory, VtkWriter
from miniexp.model import ElementBlock, Model, OutputRequest
from miniexp.precision import Precision, get_precision, select_device


@functools.lru_cache(maxsize=4)
def _get_solver_kernels(prec: Precision) -> Dict[str, Any]:
    f_t = prec.wp_float
    vec3_t = prec.wp_vec3

    @wp.kernel
    def zero_forces_and_dt(
        f: wp.array(dtype=vec3_t),
        dt_min_buf: wp.array(dtype=f_t),
        dt_max: f_t,
    ):
        tid = wp.tid()
        f[tid] = vec3_t(f_t(0.0), f_t(0.0), f_t(0.0))
        if tid == 0:
            dt_min_buf[0] = dt_max

    @wp.kernel
    def add_constant_loads(
        load_nodes: wp.array(dtype=wp.int32),
        load_forces: wp.array(dtype=vec3_t),
        f: wp.array(dtype=vec3_t),
    ):
        tid = wp.tid()
        nid = load_nodes[tid]
        wp.atomic_add(f, nid, load_forces[tid])

    @wp.kernel
    def accumulate_load_work(
        load_nodes: wp.array(dtype=wp.int32),
        load_forces: wp.array(dtype=vec3_t),
        v: wp.array(dtype=vec3_t),
        dt: f_t,
        energy_buf: wp.array(dtype=f_t),
    ):
        tid = wp.tid()
        nid = load_nodes[tid]
        dw = wp.dot(load_forces[tid], v[nid]) * dt
        wp.atomic_add(energy_buf, 2, dw)

    @wp.kernel
    def project_bc_velocity(
        v: wp.array(dtype=vec3_t),
        bc_mask: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        mask = bc_mask[tid]
        if mask == 0:
            return
        vi = v[tid]
        vx = f_t(0.0) if (mask & 1) != 0 else vi[0]
        vy = f_t(0.0) if (mask & 2) != 0 else vi[1]
        vz = f_t(0.0) if (mask & 4) != 0 else vi[2]
        v[tid] = vec3_t(vx, vy, vz)

    @wp.kernel
    def compute_acceleration_and_bc(
        f: wp.array(dtype=vec3_t),
        mass: wp.array(dtype=f_t),
        bc_mask: wp.array(dtype=wp.int32),
        v: wp.array(dtype=vec3_t),
        a: wp.array(dtype=vec3_t),
    ):
        tid = wp.tid()
        m = mass[tid]
        if m > f_t(0.0):
            inv_m = f_t(1.0) / m
            ai = f[tid] * inv_m
        else:
            ai = vec3_t(f_t(0.0), f_t(0.0), f_t(0.0))

        mask = bc_mask[tid]
        vi = v[tid]
        ax = ai[0]
        ay = ai[1]
        az = ai[2]
        vx = vi[0]
        vy = vi[1]
        vz = vi[2]
        if (mask & 1) != 0:
            ax = f_t(0.0)
            vx = f_t(0.0)
        if (mask & 2) != 0:
            ay = f_t(0.0)
            vy = f_t(0.0)
        if (mask & 4) != 0:
            az = f_t(0.0)
            vz = f_t(0.0)
        a[tid] = vec3_t(ax, ay, az)
        if mask != 0:
            v[tid] = vec3_t(vx, vy, vz)

    @wp.kernel
    def leapfrog_step(
        a: wp.array(dtype=vec3_t),
        v: wp.array(dtype=vec3_t),
        x: wp.array(dtype=vec3_t),
        bc_mask: wp.array(dtype=wp.int32),
        dt_half: f_t,
        dt: f_t,
    ):
        tid = wp.tid()
        mask = bc_mask[tid]
        vi = v[tid] + dt_half * a[tid]
        vx = vi[0]
        vy = vi[1]
        vz = vi[2]
        if (mask & 1) != 0:
            vx = f_t(0.0)
        if (mask & 2) != 0:
            vy = f_t(0.0)
        if (mask & 4) != 0:
            vz = f_t(0.0)
        v_new = vec3_t(vx, vy, vz)
        v[tid] = v_new
        x[tid] = x[tid] + dt * v_new

    # Float64 diagnostic accumulators (even during float32 simulations) to avoid drift at 1M nodes
    @wp.kernel
    def compute_kinetic_energy_f64(
        mass: wp.array(dtype=f_t),
        v: wp.array(dtype=vec3_t),
        ke_out: wp.array(dtype=wp.float64),
    ):
        tid = wp.tid()
        vi = v[tid]
        vx = wp.float64(vi[0])
        vy = wp.float64(vi[1])
        vz = wp.float64(vi[2])
        m = wp.float64(mass[tid])
        ke_i = wp.float64(0.5) * m * (vx * vx + vy * vy + vz * vz)
        wp.atomic_add(ke_out, 0, ke_i)

    @wp.kernel
    def compute_linear_momentum_f64(
        mass: wp.array(dtype=f_t),
        v: wp.array(dtype=vec3_t),
        mom_out: wp.array(dtype=wp.vec3d),
    ):
        tid = wp.tid()
        vi = v[tid]
        m = wp.float64(mass[tid])
        wp.atomic_add(
            mom_out,
            0,
            wp.vec3d(m * wp.float64(vi[0]), m * wp.float64(vi[1]), m * wp.float64(vi[2])),
        )

    return {
        "zero_forces_and_dt": zero_forces_and_dt,
        "add_constant_loads": add_constant_loads,
        "accumulate_load_work": accumulate_load_work,
        "project_bc_velocity": project_bc_velocity,
        "compute_acceleration_and_bc": compute_acceleration_and_bc,
        "leapfrog_step": leapfrog_step,
        "compute_kinetic_energy_f64": compute_kinetic_energy_f64,
        "compute_linear_momentum_f64": compute_linear_momentum_f64,
    }


@dataclass
class SolverConfig:
    """Execution configuration (device, precision, diagnostic settings)."""

    device: str = "auto"
    precision: Optional[str] = None
    abort_on_inversion: bool = True
    energy_log_every: int = 0


@dataclass
class RunResult:
    """Completed simulation summary and independent final host snapshots."""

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
    status_code: int = 0
    terminated_by_max_cycles: bool = False
    cell_blocks: List[tuple[str, np.ndarray]] = field(default_factory=list)
    cell_fields: Dict[str, np.ndarray] = field(default_factory=dict)


class Solver:
    """Device-resident explicit FEM solver following OpenCourant's RESOL cycle."""

    def __init__(self, model: Model, config: Optional[SolverConfig] = None) -> None:
        model.validate()
        self.model = model
        self.config = config or SolverConfig()
        self.prec = get_precision(self.config.precision)
        self.device = select_device(self.config.device)
        self._kernels = _get_solver_kernels(self.prec)

        out = model.output or OutputRequest(t_end=0.0)
        self.output = out
        self.num_nodes = model.num_nodes

        np_f = self.prec.np_float
        wp_f = self.prec.wp_float
        vec3_t = self.prec.wp_vec3

        x0_np = np.ascontiguousarray(model.nodes, dtype=np_f)
        self._x0_host = np.array(model.nodes, dtype=np.float64, copy=True)
        v0_np = np.zeros((self.num_nodes, 3), dtype=np_f)
        for iv in model.initial_velocities:
            v0_np[iv.node_indices, 0] = np_f(iv.vx)
            v0_np[iv.node_indices, 1] = np_f(iv.vy)
            v0_np[iv.node_indices, 2] = np_f(iv.vz)

        bc_np = np.zeros(self.num_nodes, dtype=np.int32)
        for bc in model.bcs:
            bits = (1 if bc.fix_x else 0) | (2 if bc.fix_y else 0) | (4 if bc.fix_z else 0)
            if bits:
                bc_np[bc.node_indices] |= bits

        mass_np = np.zeros(self.num_nodes, dtype=np_f)
        for pm in model.point_masses:
            np.add.at(mass_np, pm.node_indices, pm.masses.astype(np_f))

        # Device-resident state arrays
        self.x0 = wp.array(x0_np, dtype=vec3_t, device=self.device)
        self.x = wp.array(x0_np.copy(), dtype=vec3_t, device=self.device)
        self.v = wp.array(v0_np, dtype=vec3_t, device=self.device)
        self.a = wp.zeros(self.num_nodes, dtype=vec3_t, device=self.device)
        self.f = wp.zeros(self.num_nodes, dtype=vec3_t, device=self.device)
        self.mass = wp.array(mass_np, dtype=wp_f, device=self.device)
        self.bc_mask = wp.array(bc_np, dtype=wp.int32, device=self.device)

        # Scalar buffers on device (diagnostics always float64)
        self.dt_min_buf = wp.zeros(1, dtype=wp_f, device=self.device)
        # energy_buf[0] = internal energy, [1] = hourglass energy, [2] = external work
        self.energy_buf = wp.zeros(3, dtype=wp_f, device=self.device)
        self.ke_buf = wp.zeros(1, dtype=wp.float64, device=self.device)
        self.mom_buf = wp.zeros(1, dtype=wp.vec3d, device=self.device)
        # status_buf[0] = error flag (0=ok, 1=inversion), [1] = min failing global elem id
        self.status_buf = wp.array(
            np.array([0, 2147483647], dtype=np.int32), dtype=wp.int32, device=self.device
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

        # Build specialized element blocks and assemble lumped mass
        self.element_blocks: List[ElementBlock] = model.build_element_blocks()
        self.block_states: List[tuple[Any, Any]] = []
        for block in self.element_blocks:
            handler = get_element_handler(block.elem_type)
            bstate = handler.init_block(block, x0_np, self.device, self.prec)
            handler.assemble_mass(bstate, self.mass)
            self.block_states.append((handler, bstate))

        # Validate positive mass on loaded / unconstrained nodes
        if self._n_loads > 0 or not self.block_states:
            mass_check = np.array(self.mass.numpy(), dtype=np.float64, copy=True)
            if not np.all(np.isfinite(mass_check)) or np.any(mass_check < 0.0):
                raise ValueError("Assembled nodal masses contain non-finite or negative values")
            if self._n_loads > 0:
                lnodes = np.concatenate(load_nodes_list)
                zero_loaded = lnodes[(mass_check[lnodes] <= 0.0) & (bc_np[lnodes] != 7)]
                if zero_loaded.size > 0:
                    raise ValueError(
                        f"Loaded node(s) have zero mass: {np.unique(zero_loaded).tolist()[:10]}"
                    )

        # Project initial velocities onto admissible free DOFs before initial KE/VTK
        wp.launch(
            self._kernels["project_bc_velocity"],
            dim=self.num_nodes,
            inputs=[self.v, self.bc_mask],
            device=self.device,
        )

        # Initialize rigid walls (M1) if present
        self.rwall_states: List[Any] = []
        if model.rigid_walls:
            from miniexp.contact.rwall import RigidWallHandler

            for rw in model.rigid_walls:
                self.rwall_states.append(
                    RigidWallHandler(rw, self.num_nodes, self.device, self.prec)
                )

    def compute_kinetic_energy(self) -> float:
        self.ke_buf.zero_()
        wp.launch(
            self._kernels["compute_kinetic_energy_f64"],
            dim=self.num_nodes,
            inputs=[self.mass, self.v, self.ke_buf],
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
            "internal_energy": float(eb[0]),
            "hourglass_energy": float(eb[1]),
            "external_work": float(eb[2]),
            "initial_energy": initial_energy,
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

    def _write_vtk_snapshot(self, writer: VtkWriter, frame_idx: int, time: float) -> None:
        pts = np.array(self.x.numpy(), dtype=np.float64, copy=True)
        vel = np.array(self.v.numpy(), dtype=np.float64, copy=True)
        disp = pts - self._x0_host

        cell_blocks: List[tuple[str, np.ndarray]] = [
            (block.elem_type, block.conn) for block in self.element_blocks
        ]
        cell_fields = self._collect_cell_fields()

        writer.write_vtu(
            step_index=frame_idx,
            time=time,
            points=pts,
            cell_blocks=cell_blocks,
            point_data={"displacement": disp, "velocity": vel},
            cell_data=cell_fields if cell_fields else None,
        )

    def _check_status_or_raise(self, cycle: int, t: float) -> int:
        st_arr = self.status_buf.numpy()
        st = int(st_arr[0])
        if st != 0:
            if self.config.abort_on_inversion:
                bad_elem = int(st_arr[1])
                raise RuntimeError(
                    f"Element inversion/failure detected at cycle={cycle}, "
                    f"t={t:.6e}, status={st}, elem_id={bad_elem}"
                )
        return st

    def run(self) -> RunResult:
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
        vtk_writer: Optional[VtkWriter] = None
        if out.output_dir is not None:
            vtk_writer = VtkWriter(out.output_dir, prefix="step")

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
        next_vtk_t = float(out.dt_vtk) if out.dt_vtk and out.dt_vtk > 0.0 else None
        next_hist_t = float(out.dt_history) if out.dt_history and out.dt_history > 0.0 else None
        if vtk_writer is not None:
            self._write_vtk_snapshot(vtk_writer, frame_idx, 0.0)
            frame_idx += 1

        t = 0.0
        dt_old = 0.0
        cycle = 0
        status_code = 0
        terminated_by_max_cycles = False
        f_t = self.prec.wp_float

        z_kern = self._kernels["zero_forces_and_dt"]
        ld_kern = self._kernels["add_constant_loads"]
        lw_kern = self._kernels["accumulate_load_work"]
        acc_kern = self._kernels["compute_acceleration_and_bc"]
        lf_kern = self._kernels["leapfrog_step"]

        while t < t_end - t_tol:
            if max_cycles is not None and cycle >= max_cycles:
                terminated_by_max_cycles = True
                break

            step_dt_cap = dt_first_cap if cycle == 0 else dt_max

            # 1. Zero nodal forces and reset scalar dt_min_buf
            wp.launch(
                z_kern,
                dim=self.num_nodes,
                inputs=[self.f, self.dt_min_buf, f_t(step_dt_cap)],
                device=self.device,
            )

            # 2. External loads (and penalty contact forces in M9+)
            if self._n_loads > 0:
                wp.launch(
                    ld_kern,
                    dim=self._n_loads,
                    inputs=[self._load_nodes, self._load_forces, self.f],
                    device=self.device,
                )

            # 3. Element block internal forces & Courant stable dt
            for handler, bstate in self.block_states:
                handler.launch_internal_forces(
                    bstate,
                    self.x,
                    self.v,
                    self.f,
                    dt_old,
                    self.dt_min_buf,
                    self.energy_buf,
                    self.status_buf,
                    cfl,
                )

            # 4. Read back ONLY scalar dt (and status flag if elements exist)
            if self.block_states:
                dt = float(self.dt_min_buf.numpy()[0])
                st = self._check_status_or_raise(cycle, t)
                if st != 0:
                    status_code = st
                    break
            else:
                dt = step_dt_cap

            if not math.isfinite(dt) or dt < out.dt_min_abort or dt <= 0.0:
                status_code = 2
                raise RuntimeError(
                    f"Non-positive or collapsed time step dt={dt!r} at cycle={cycle}, t={t:.6e}"
                )
            if t + dt > t_end:
                dt = t_end - t
            if not (t + dt > t):
                status_code = 2
                raise RuntimeError(
                    f"Time step dt={dt!r} cannot advance time t={t:.6e} within float64 precision"
                )

            # 5. Nodal acceleration a = f / m and fixed-DOF BCs
            wp.launch(
                acc_kern,
                dim=self.num_nodes,
                inputs=[self.f, self.mass, self.bc_mask, self.v, self.a],
                device=self.device,
            )

            # 6. Kinematic constraints (rigid walls; tied in M11)
            dt_half = 0.5 * (dt_old + dt)
            for rw in self.rwall_states:
                rw.apply(self.x, self.v, self.a, self.mass, self.bc_mask, dt_half, dt, self.energy_buf)

            # 7. Leapfrog integration
            wp.launch(
                lf_kern,
                dim=self.num_nodes,
                inputs=[self.a, self.v, self.x, self.bc_mask, f_t(dt_half), f_t(dt)],
                device=self.device,
            )

            # 7b. Accumulate external work consistent with actual dx = dt * v_new
            if self._n_loads > 0:
                wp.launch(
                    lw_kern,
                    dim=self._n_loads,
                    inputs=[self._load_nodes, self._load_forces, self.v, f_t(dt), self.energy_buf],
                    device=self.device,
                )

            t += dt
            dt_old = dt
            cycle += 1

            # 8. Output triggers
            record_hist = False
            if next_hist_t is not None and t >= next_hist_t - t_tol:
                record_hist = True
                while next_hist_t <= t + t_tol:
                    next_hist_t += float(out.dt_history)
            elif self.config.energy_log_every > 0 and (cycle % self.config.energy_log_every == 0):
                record_hist = True

            if record_hist:
                history.append(**self._read_energies(initial_energy, cycle, t, dt))

            if vtk_writer is not None and next_vtk_t is not None and t >= next_vtk_t - t_tol:
                self._write_vtk_snapshot(vtk_writer, frame_idx, t)
                frame_idx += 1
                while next_vtk_t <= t + t_tol:
                    next_vtk_t += float(out.dt_vtk)

        # Final synchronization pass (M1-01 fix): evaluate element stress, state,
        # internal/hourglass energy, and inversion status for the final increment dt_old
        # at final (x, v), WITHOUT advancing coordinates or velocities again.
        if cycle > 0 and self.block_states and status_code == 0:
            wp.launch(
                z_kern,
                dim=self.num_nodes,
                inputs=[self.f, self.dt_min_buf, f_t(dt_max)],
                device=self.device,
            )
            for handler, bstate in self.block_states:
                handler.launch_internal_forces(
                    bstate,
                    self.x,
                    self.v,
                    self.f,
                    dt_old,
                    self.dt_min_buf,
                    self.energy_buf,
                    self.status_buf,
                    cfl,
                )
            st = self._check_status_or_raise(cycle, t)
            if st != 0:
                status_code = st

        # Record final energy sample (refreshing if already logged at final cycle before sync)
        final_energies = self._read_energies(initial_energy, cycle, t, dt_old)
        if history.records and history.records[-1].cycle == cycle:
            history.records[-1] = history.append(**final_energies)
            history.records.pop()  # replace cleanly
        else:
            history.append(**final_energies)

        pvd_path: Optional[Path] = None
        csv_path: Optional[Path] = None
        if vtk_writer is not None:
            if not vtk_writer._frames or abs(vtk_writer._frames[-1][0] - t) > t_tol:
                self._write_vtk_snapshot(vtk_writer, frame_idx, t)
            pvd_path = vtk_writer.write_pvd()
            csv_path = history.write_csv(Path(out.output_dir) / "energy.csv")  # type: ignore[arg-type]

        cell_blocks = [(b.elem_type, b.conn) for b in self.element_blocks]
        cell_fields = self._collect_cell_fields()

        return RunResult(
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
            cell_blocks=cell_blocks,
            cell_fields=cell_fields,
        )
