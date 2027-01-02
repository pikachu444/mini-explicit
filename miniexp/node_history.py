# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# References: OpenCourant engine/source/output/reaction_forces_th.F and
# engine/source/output/th/thnod.F. Keep force and cumulative impulse separate.

"""Sparse nodal samples at accepted drift endpoints.

The kick ending at the reported staggered velocity contributes one reaction
and one impulse even when no output is due. Sampling must never repeat a kick.
"""

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from miniexp.model import Model, NodeHistorySample
from miniexp.precision import Precision

if TYPE_CHECKING:
    from miniexp.motion import MotionState

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

_UNREQUESTED = -1
_FIXED = -2


@lru_cache(maxsize=None)
def _kernels(prec: Precision):
    vec = prec.wp_vec3

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def fixed_kick(
        index: wp.array2d(dtype=wp.int32),
        force: wp.array(dtype=vec),
        dt_half: wp.float64,
        data: wp.array2d(dtype=wp.float64),
        event_force: wp.array(dtype=wp.vec3d) = None,
    ):
        i = wp.tid()
        node = index[i, 0]
        for j in range(3):
            if index[i, 1 + j] == _FIXED:
                if event_force:
                    reaction = -event_force[node][j]
                else:
                    reaction = -wp.float64(force[node][j])
                data[i, 6 + j] = reaction
                data[i, 9 + j] += reaction * dt_half

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def gather(
        index: wp.array2d(dtype=wp.int32),
        x: wp.array(dtype=vec),
        x0: wp.array(dtype=vec),
        v: wp.array(dtype=wp.vec3d),
        drift_error: wp.array(dtype=vec),
        reaction: wp.array(dtype=wp.float64),
        impulse: wp.array(dtype=wp.float64),
        work: wp.array(dtype=wp.float64),
        data: wp.array2d(dtype=wp.float64),
    ):
        i = wp.tid()
        node = index[i, 0]
        # Subtract the packed origin before recovering sub-ulp drift.
        position = wp.vec3d(x[node]) - wp.vec3d(x0[node])
        if drift_error:
            position -= wp.vec3d(drift_error[node])
        for j in range(3):
            data[i, j] = position[j]
            data[i, 3 + j] = v[node][j]
            slot = index[i, 1 + j]
            if slot >= 0:
                data[i, 6 + j] = reaction[slot]
                data[i, 9 + j] = impulse[slot]
                data[i, 12 + j] = work[slot]

    return fixed_kick, gather


class NodeRecorder:
    """One device row per selected node, independent of model or output length."""

    def __init__(self, model: Model, prec: Precision, device: str, motion: "MotionState | None",
                 *, row_limit: int | None = None):
        nodes = np.unique(np.concatenate([r.node_indices for r in model.node_histories]))
        self._ids = model.node_ids[nodes]
        self.fields: dict[int, set[str]] = {int(i): set() for i in self._ids}
        self._device = device
        self._fixed_kick, self._gather = _kernels(prec)
        self.samples: list[NodeHistorySample] = []
        self._row_limit = row_limit
        self._origin: np.ndarray | None = None

        # The first column addresses solver state. Each axis then refers to a
        # driven slot, the fixed support accumulator, or an omitted channel.
        index = np.full((len(nodes), 4), _UNREQUESTED, dtype=np.int32)
        index[:, 0] = nodes
        slots = motion.slots if motion is not None else {}
        for request in model.node_histories:
            rows = np.searchsorted(nodes, request.node_indices)
            for node_id in self._ids[rows]:
                self.fields[int(node_id)].update(request.fields)
            for name in request.fields:
                if name.startswith("reaction_"):
                    # Validation guarantees that every other requested reaction
                    # acts on a fixed translation, never a free component.
                    j = "xyz".index(name[-1])
                    index[rows, 1 + j] = [slots.get((int(n), j), _FIXED) for n in request.node_indices]
        self.has_fixed_reaction = bool(np.any(index[:, 1:] == _FIXED))
        self._driven = (None, None, None)
        if motion is not None:
            self._driven = (motion.reaction, motion.impulse, motion.work)
        self._index = wp.array(index, dtype=wp.int32, device=device)
        self._data = wp.zeros((len(nodes), 15), dtype=wp.float64, device=device)

    def before_kick(self, f: wp.array, dt_half: float, event_force: wp.array | None = None) -> None:
        if self.has_fixed_reaction:
            wp.launch(self._fixed_kick, dim=len(self._ids), device=self._device,
                      inputs=[self._index, f, wp.float64(dt_half), self._data, event_force])

    def record(self, cycle: int, time: float, dt: float, kick_dt: float,
               x: wp.array, x0: wp.array, v: wp.array, drift_error: wp.array | None = None) -> None:
        replace = bool(self.samples and self.samples[-1].cycle == cycle)
        if not replace and self._row_limit is not None and len(self.samples) + len(self._ids) > self._row_limit:
            raise MemoryError(f"Insufficient host RAM for nodal history at cycle={cycle}, "
                              f"preflight budget permits {self._row_limit} rows")
        wp.launch(self._gather, dim=len(self._ids), device=self._device,
                  inputs=[self._index, x, x0, v, drift_error, *self._driven, self._data])
        data = self._data.numpy()
        if not np.isfinite(data).all():
            raise RuntimeError(f"Nonfinite nodal history at cycle={cycle}")
        if self._origin is None:
            # Include initial packing and compensation in the reference point.
            self._origin = data[:, :3].copy()
        if replace:
            del self.samples[-len(self._ids):]
        displacement = data[:, :3] - self._origin
        for node_id, dx, row in zip(self._ids, displacement, data, strict=True):
            self.samples.append(NodeHistorySample(
                cycle=cycle, time=time, dt=dt, kick_dt=kick_dt, node_id=int(node_id),
                displacement=tuple(dx.tolist()), velocity=tuple(row[3:6].tolist()),
                reaction=tuple(row[6:9].tolist()), impulse=tuple(row[9:12].tolist()),
                work=tuple(row[12:15].tolist()),
            ))
