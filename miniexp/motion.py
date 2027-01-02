# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant engine/source/constraints/general/impvel/fixvel.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Sparse global translation constraints on the staggered velocity grid."""

from dataclasses import dataclass
import functools
import math

import numpy as np
import warp as wp

from miniexp._solver_kernels import MOTION_SHIFT
from miniexp.elements._kernel_common import STATUS_LOAD_NUMERICS
from miniexp.model import Curve, Model
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@functools.lru_cache(maxsize=4)
def _motion_kernels(prec: Precision):
    vec = prec.wp_vec3

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def impose(
        nodes: wp.array(dtype=wp.int32), offset: int, axis: int, target: wp.float64,
        previous_target: wp.array(dtype=wp.float64),
        dt: wp.float64, kick: wp.float64, v: wp.array(dtype=wp.vec3d), a: wp.array(dtype=wp.vec3d),
        force: wp.array(dtype=vec), mass: wp.array(dtype=wp.float64),
        reaction: wp.array(dtype=wp.float64), impulse: wp.array(dtype=wp.float64),
        work: wp.array(dtype=wp.float64), energy: wp.array(dtype=wp.float64),
        status: wp.array(dtype=wp.int32),
        event_force: wp.array(dtype=wp.vec3d) = None,
    ):
        i = offset + wp.tid()
        node = nodes[i]
        velocity = v[node]
        acceleration = a[node]
        # Difference the prescribed data before rounding. A short kick
        # amplifies velocity packing errors, including at the initial state.
        imposed = (target - previous_target[i]) / kick
        # Actuator on body. Subtract the entire unconstrained force, including
        # concentrated loads whose work is already integrated separately.
        if event_force:
            applied = event_force[node][axis]
        else:
            applied = wp.float64(force[node][axis])
        r = mass[node] * imposed - applied
        j = impulse[i] + r * kick
        # Unlike fixvel.F's split, average-velocity rule, use the same drift
        # as concentrated loads. A single-step KE comparison is staggered.
        dw = r * (wp.float64(dt) * target)
        w = work[i] + dw
        if (not wp.isfinite(imposed) or not wp.isfinite(r)
                or not wp.isfinite(j) or not wp.isfinite(w)):
            wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)
            return
        acceleration[axis] = imposed
        velocity[axis] = target
        previous_target[i] = target
        a[node] = acceleration
        v[node] = velocity
        reaction[i] = r
        impulse[i] = j
        work[i] = w
        if dw != wp.float64(0.0):
            previous = wp.atomic_add(energy, 2, dw)
            if not wp.isfinite(previous + dw):
                wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def check_drift(nodes: wp.array(dtype=wp.int32), x: wp.array(dtype=vec), status: wp.array(dtype=wp.int32)):
        if not wp.isfinite(x[nodes[wp.tid()]]):
            wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)

    return impose, check_drift


def _displacement_velocity(curve: Curve, t: float, dt: float) -> float:
    """Average the piecewise constant slope over the accepted drift."""
    x, y = curve.x, curve.y
    # Endpoint unit conversion may put the last abscissa a few ulps before
    # the end time. Keep the final segment for that rounded endpoint.
    first = min(int(x.searchsorted(t, side="right")) - 1, len(x) - 2)
    last = min(int(x.searchsorted(t + dt, side="left")) - 1, len(x) - 2)

    def slope(i: int) -> float:
        return float((y[i + 1] - y[i]) / (x[i + 1] - x[i]))

    # A single segment has an exact prescribed velocity even when dt does
    # not round-trip through device precision. Feeding position roundoff
    # back through the next dt would create a fictitious inertial reaction.
    if first >= last:
        return slope(first)
    parts = []
    for i in range(first, last + 1):
        start = 0. if i == first else float(x[i]) - t
        stop = dt if i == last else float(x[i + 1]) - t
        parts.append(slope(i) * ((stop - start) / dt))
    return math.fsum(parts)


@dataclass(frozen=True)
class _Drive:
    axis: int
    kind: str
    curve: Curve
    offset: int
    count: int

    def velocity(self, t: float, dt: float, prec: Precision) -> float:
        """Sample once per group. Every selected DOF makes the same drift."""
        if self.kind == "displacement":
            requested = _displacement_velocity(self.curve, t, dt)
        else:
            requested = float(np.interp(t + 0.5 * dt, self.curve.x, self.curve.y))
        with np.errstate(over="ignore", under="ignore"):
            drift = float(prec.np_float(dt * requested))
        if not math.isfinite(drift) or (requested != 0.0 and drift == 0.0):
            raise ValueError(f"Unrepresentable motion for curve_id={self.curve.curve_id} at t={t} in {prec.name}")
        return requested


class MotionState:
    """Contiguous per-DOF reaction, cumulative impulse and cumulative work."""

    @staticmethod
    def mark_axes(model: Model, bc_mask: np.ndarray) -> None:
        for spec in model.motions:
            bc_mask[spec.node_indices] |= 1 << (MOTION_SHIFT + int(spec.axis))

    def __init__(self, model: Model, prec: Precision, device: str):
        self._device = device
        self._prec = prec
        self._impose, self._check = _motion_kernels(prec)
        self._drives: list[_Drive] = []
        self.slots: dict[tuple[int, int], int] = {}
        nodes = np.concatenate([spec.node_indices for spec in model.motions])
        for spec in model.motions:
            offset = len(self.slots)
            # The launch extent must stay paired with the uploaded indices.
            self._drives.append(_Drive(int(spec.axis), spec.kind, spec.scaled_curve(model),
                                       offset, spec.node_indices.size))
            for slot, node in enumerate(spec.node_indices, start=offset):
                self.slots[int(node), spec.axis] = slot
        self._nodes = wp.array(nodes, dtype=wp.int32, device=device)
        # Initial velocity selections may cut across drive groups. Keep
        # the same last-assignment order as the solver's initial state.
        initial = np.zeros(nodes.size, dtype=np.float64)
        for iv in model.initial_velocities:
            if iv.set_trans:
                for node in iv.node_indices:
                    for axis, value in enumerate((iv.vx, iv.vy, iv.vz)):
                        slot = self.slots.get((int(node), axis))
                        if slot is not None:
                            initial[slot] = value
        self._previous_targets = wp.array(initial, dtype=wp.float64, device=device)
        self.reaction = wp.zeros(nodes.size, dtype=wp.float64, device=device)
        self.impulse = wp.zeros(nodes.size, dtype=wp.float64, device=device)
        self.work = wp.zeros(nodes.size, dtype=wp.float64, device=device)

    def apply(
        self, t: float, dt: float, dt_half: float, v: wp.array, a: wp.array, f: wp.array,
        mass: wp.array, energy_buf: wp.array, status_buf: wp.array,
        event_force: wp.array | None = None,
    ) -> None:
        # Different axes of one node share a vector. Launching each group on
        # the same stream serializes their writes without vector atomics.
        for drive in self._drives:
            target = drive.velocity(t, dt, self._prec)
            wp.launch(
                self._impose, dim=drive.count,
                inputs=[self._nodes, drive.offset, drive.axis, wp.float64(target), self._previous_targets,
                        wp.float64(dt), wp.float64(dt_half), v, a, f, mass,
                        self.reaction, self.impulse, self.work, energy_buf, status_buf, event_force],
                device=self._device,
            )

    def check_drift(self, x: wp.array, status_buf: wp.array) -> None:
        wp.launch(self._check, dim=self._nodes.size, inputs=[self._nodes, x, status_buf], device=self._device)
