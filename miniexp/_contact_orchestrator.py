# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/engine/resol.F
#   - engine/source/constraints/general/rwall/rgwall.F
#   - engine/source/constraints/general/rwall/rgwalc.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Host scheduling and device launches for contact in the RESOL cycle."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Any, NamedTuple, Sequence
import warnings

import numpy as np
import warp as wp

from miniexp.contact.rwall import _walls_coupled
from miniexp.contact._status import STATUS_CONTACT_EDGE
from miniexp.model import ElementBlock, Model, OutputRequest
from miniexp.precision import Precision

STATUS_CONTACT_OVERFLOW = 5
STATUS_ORPHAN_CONTACT = 6
STATUS_CONTACT_NUMERICS = 7
STATUS_CONTACT_PROJECTION = 8
STATUS_CONTACT_BVH = 9


def raise_contact_error(st: int, cycle: int) -> None:
    """Contact errors are fatal regardless of the element inversion policy."""
    if st == STATUS_CONTACT_EDGE:
        raise RuntimeError(f"Collapsed contact edge or undefined edge normal at cycle={cycle}")
    if st == STATUS_CONTACT_NUMERICS:
        raise RuntimeError(f"Nonfinite or unrepresentable contact force, stiffness, dt or state at cycle={cycle}")
    if st == STATUS_CONTACT_PROJECTION:
        raise RuntimeError(f"Degenerate or nonconverged contact projection at cycle={cycle}")
    if st == STATUS_CONTACT_BVH:
        raise RuntimeError(f"Contact BVH bounds or query outside float32 range at cycle={cycle}")
    if st == STATUS_ORPHAN_CONTACT:
        raise RuntimeError(f"Retained master contact acts on a free zero-mass node at cycle={cycle}")
    if st == STATUS_CONTACT_OVERFLOW:
        raise RuntimeError(f"More than four simultaneous friction history entries on a node or edge at cycle={cycle}")


@dataclass(frozen=True)
class ContactDeactivation:
    """Singular-gap removals on one interface, in original model numbering."""

    interface_id: int
    count: int
    node_id: int
    edge_node_ids: tuple[int, int] | None = None


class _ScheduledStep(NamedTuple):
    dt: float
    time: float
    error: float
    event: float | None


class ContactSchedule:
    """Per-run compensated clock with exact landings on interior contact events."""

    def __init__(self, events: Sequence[float], t_end: float) -> None:
        self._events = iter(events)
        self._boundary = next(self._events, None)
        self._t_end = t_end
        self._error = 0.0
        self.event: float | None = None

    @property
    def _target(self) -> float:
        return self._boundary if self._boundary is not None else self._t_end

    def cap(self, t: float, dt_cap: float) -> float:
        return min(dt_cap, self._target - t)

    def plan_step(self, t: float, dt: float, step_dt_cap: float, prec: Precision) -> _ScheduledStep:
        target = self._target
        # With positive increments, Kahan's leading error scales with
        # elapsed time. Budget two binary64 ULPs each for the sum, input
        # rounding, unit conversion and the independently rounded target.
        corrected = dt - self._error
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
            landed = self._boundary
        elif self._boundary is None and prec.name == "float32" and self._t_end - next_t < 1e-4 * dt:
            # Avoid an ill-conditioned last increment without raising the CFL step.
            dt = 0.5 * (self._t_end - t)
            corrected = dt - self._error
            next_t = t + corrected
            next_error = (next_t - t) - corrected
        return _ScheduledStep(dt, next_t, next_error, landed)

    def accept(self, step: _ScheduledStep) -> None:
        # Route the split kick on the next force evaluation, including the
        # trailing half-kick for an interface that just reached its stop.
        self._error = step.error
        self.event = step.event
        if step.event is not None:
            self._boundary = next(self._events, None)


class _ContactOrchestrator:
    """Solver mixin sharing live nodal arrays, including reassembled mass."""

    # Solver supplies these before initializing any contact handlers.
    model: Model
    output: OutputRequest
    prec: Precision
    device: str
    num_nodes: int
    element_blocks: list[ElementBlock]
    block_states: list[tuple[Any, Any]]
    _kernels: dict[str, Any]
    x: wp.array
    _drift_error: wp.array | None
    v: wp.array
    a: wp.array
    f: wp.array
    mass: wp.array
    effective_mass: wp.array
    bc_mask: wp.array
    node_elem_count: wp.array
    dt_min_buf: wp.array
    energy_buf: wp.array
    status_buf: wp.array

    def _init_contacts(
        self, bc_np: np.ndarray, mass_check: np.ndarray, initial_count: np.ndarray | None,
    ) -> None:
        model = self.model
        self.contact_states: list[Any] = []
        self._contact_ids = model.contact_interface_ids()
        events: set[float] = set()
        if model.contacts:
            from miniexp.contact.penalty import PenaltyContactHandler

            self.nodal_k_contact = wp.zeros(self.num_nodes, dtype=wp.float64, device=self.device)
            self._contact_kc = wp.zeros(self.num_nodes, dtype=wp.vec2d, device=self.device)
            self._contact_horizon = wp.zeros(1, dtype=self.prec.wp_float, device=self.device)
            self._wall_bounds = wp.zeros(
                self.num_nodes if model.rigid_walls or model.rigid_bodies else 0, dtype=wp.vec2d, device=self.device,
            )
            self.contact_normal_force = wp.zeros(self.num_nodes, dtype=wp.vec3d, device=self.device)
            self.contact_friction_force = wp.zeros_like(self.contact_normal_force)
            self._contact_v_start = wp.empty_like(self.v)

            free_massless = (mass_check <= 0) & ((bc_np & 7) != 7)
            for spec in model.contacts:
                args = (
                    model, spec, self.element_blocks, self.block_states, self.x, self.v, self.prec,
                    initial_count, free_massless, self.status_buf,
                )
                if spec.symmetric:
                    from miniexp.contact.symmetric import symmetric_handler

                    state = symmetric_handler(*args, bc_mask=self.bc_mask)
                elif spec.edge_contact:
                    from miniexp.contact.edge import EdgeContactHandler

                    state = EdgeContactHandler(*args)
                else:
                    state = PenaltyContactHandler(*args)
                self.contact_states.append(state)
                # A permanently empty interface has no impulse discontinuity.
                # A single surviving direction still needs both window events.
                if not getattr(state, "fully_excluded", False):
                    events.update(t for t in (spec.t_start, spec.t_stop) if 0.0 < t < self.output.t_end)
            self._prior_n = wp.zeros_like(self.contact_normal_force) if events else self.contact_normal_force
            self._prior_t = wp.zeros_like(self.contact_friction_force) if events else self.contact_friction_force
        self._contact_events = sorted(events)

        # Initialize rigid walls (M1) if present
        self.rwall_states: list[Any] = []
        self._rwall_v_ref: wp.array | None = None
        if model.rigid_walls:
            from miniexp.contact.rwall import RigidWallHandler

            for rw in model.rigid_walls:
                self.rwall_states.append(
                    RigidWallHandler(rw, self.num_nodes, self.device, self.prec)
                )
            if len(self.rwall_states) > 1:
                self._rwall_v_ref = wp.zeros(self.num_nodes, dtype=wp.vec3d, device=self.device)
            for rw_i, rw_j in combinations(model.rigid_walls, 2):
                if _walls_coupled(rw_i, rw_j, bc_np):
                    warnings.warn(
                        f"Rigid walls (ids {rw_i.wall_id}, {rw_j.wall_id}) share slave nodes "
                        "with non-orthogonal global or projected normals. Sequential projection "
                        "is Gauss-Seidel order-dependent.",
                        UserWarning,
                        stacklevel=3,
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
                    inputs=[self.v, self.f, self.effective_mass, self.bc_mask, self.dt_min_buf, wp.float64(dt_old),
                            self.prec.wp_float(horizon), self._contact_horizon, self.a, self._contact_v_start,
                            int(event is not None), self._prior_n, self._prior_t, self.contact_normal_force,
                            self.contact_friction_force, self.status_buf],
                )
                if self.rigid:
                    self.rigid.bound_sweep(self._contact_v_start, self.a, self._wall_bounds)
                if self.rwall_states:
                    self._wall_bounds.zero_()
                    for rw in self.rwall_states:
                        rw.bound_projection(
                            self.x, self.mass, self.bc_mask, self.a, self._contact_v_start,
                            self._contact_horizon, self._wall_bounds, self.status_buf,
                            drift_error=self._drift_error,
                        )
            for state in self.contact_states:
                state.apply(
                    cycle, t, dt_old, dt12, self._contact_horizon, deleted and not sweep,
                    self.x, self.v, self.effective_mass, self.status_buf,
                    self.contact_normal_force, self.contact_friction_force,
                    self.nodal_k_contact, self.dt_min_buf, self.node_elem_count, self._contact_kc,
                    self.a if sweep else self.v, self._contact_v_start if sweep else self.v,
                    self.bc_mask, event, self._prior_n, self._prior_t, sweep, self._wall_bounds,
                )
            wp.launch(
                self._kernels["limit_contact_dt"], dim=self.num_nodes, device=self.device,
                inputs=[self.effective_mass, self.nodal_k_contact, self._contact_kc, self.f,
                        self.contact_normal_force, self.contact_friction_force, self._prior_n, self._prior_t,
                        not sweep and event is None, self.energy_buf, self.dt_min_buf,
                        self.prec.wp_float(self.output.cfl), self.bc_mask, self.status_buf],
            )

    def _assemble_window_kick(self, dt_old: float, dt: float) -> wp.array:
        # Weight both sides on the same clock as the staggered kick.
        previous = wp.float64(dt_old / (dt + dt_old))
        following = wp.float64(dt / (dt + dt_old))
        wp.launch(
            self._kernels["assemble_window_kick"], dim=self.num_nodes, device=self.device,
            inputs=[self.f, self.contact_normal_force, self.contact_friction_force,
                    self._prior_n, self._prior_t, previous, following, self.status_buf],
        )
        return self._prior_n

    def _apply_rigid_walls(self, dt_half: float, dt: float) -> None:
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
                drift_error=self._drift_error,
            )

    def _accumulate_contact_work(self, dt_half: float) -> None:
        wp.launch(
            self._kernels["accumulate_contact_work"], dim=self.num_nodes, device=self.device,
            inputs=[self.contact_normal_force, self.contact_friction_force, self.mass,
                    self._contact_v_start, self.v, wp.float64(dt_half), self.energy_buf, self.x, self.status_buf],
        )

    def _collect_contact_deactivations(self) -> list[ContactDeactivation]:
        deactivations = []
        for iid, state in zip(self._contact_ids, self.contact_states):
            if state.deactivations is None:
                continue
            count, node = state.deactivations.numpy()
            if count:
                if state.spec.edge_contact:
                    pair = tuple(int(self.model.node_ids[i]) for i in state.conn.numpy()[node])
                    deactivations.append(ContactDeactivation(iid, int(count), pair[0], pair))
                    warnings.warn(
                        f"Contact interface {iid} deactivated {count} secondary edge(s) at the "
                        f"singular gap or minimum time step cutoff, including edge {pair}",
                        RuntimeWarning, stacklevel=3,
                    )
                    continue
                node_id = int(self.model.node_ids[node])
                deactivations.append(ContactDeactivation(iid, int(count), node_id))
                warnings.warn(
                    f"Contact interface {iid} deactivated {count} slave node(s) at the singular "
                    f"gap cutoff, including node {node_id}", RuntimeWarning, stacklevel=3,
                )
        return deactivations
