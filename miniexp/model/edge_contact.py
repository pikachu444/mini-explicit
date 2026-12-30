# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derived from OpenCourant (OpenRadioss), copyright Altair Engineering Inc.,
# Siemens (2026) and OpenCourant contributors under GNU AGPL v3.

"""Shell line selection, reference penalty data and immutable parent incidence.

OpenCourant starter/source/model/sets/create_line_from_surface.F:62-71,
starter/source/model/sets/create_line_from_ext_surface_ext_all.F:91-219,
starter/source/interfaces/inter3d1/i11sti3.F:219-231,281-293,328-348,379-396,578-647,
starter/source/interfaces/inter3d1/i11coq.F:68-153,194-209,
engine/source/interfaces/int11/i11cor3.F:116-138,
engine/source/interfaces/interf/find_edge_inter.F:315-488 and
engine/source/interfaces/interf/check_edge_state.F:105-221.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import TYPE_CHECKING, ClassVar, Sequence

import numpy as np

from miniexp.model.contact import (
    ContactSurfaceSpec, _validate_contact_options, extract_surface,
)
from miniexp.model.entities import ElementBlock

if TYPE_CHECKING:
    from miniexp.model.core import Model


EDGE_HISTORY_SLOTS = 4
EMPTY_EDGE_HISTORY = -1


def uses_edge_history(spec: EdgeContact) -> bool:
    return spec.friction_coeff > 0 and spec.friction_form == "incremental"


@dataclass
class EdgeContact:
    """Hyperbolic contact between two free shell boundaries, or one against itself.

    Specify the main surface and either a secondary surface or self_contact=True.
    A positive gap_min is the full constant clearance. Zero derives the clearance
    from the two edge populations. Stiffness is per edge in force/length, so two
    identical edges give half that value before the normal law's factor of 1/2.
    Bounds apply only to the combined automatic stiffness. Times and dt_min are
    in working time units. Friction and the two damping coefficients are unitless.
    """

    surface: ContactSurfaceSpec
    secondary_surface: ContactSurfaceSpec | None = None
    self_contact: bool = False
    gap_min: float = 0.0
    stiffness_scale: float = 1.0
    stiffness: float | None = None
    stiffness_min: float = 0.0
    stiffness_max: float = math.inf
    dt_min: float = 0.0
    vis_n: float = 0.05
    vis_t: float | None = None
    friction_coeff: float = 0.0
    friction_form: str = "viscous"
    delete_segments_on_fail: bool = False
    t_start: float = 0.0
    t_stop: float = math.inf
    interface_id: int | None = None
    symmetric: ClassVar[bool] = False
    edge_contact: ClassVar[bool] = True

    @property
    def stiffness_mode(self) -> int:
        return 1 if self.stiffness is not None else 5

    def __post_init__(self) -> None:
        if self.vis_t is None:
            self.vis_t = 1.0 if self.friction_form == "viscous" and self.friction_coeff else 0.0
        self._validate_options()

    def _validate_options(self) -> None:
        _validate_contact_options(self)
        if self.self_contact != (self.secondary_surface is None):
            raise ValueError("Edge contact requires a secondary surface or self_contact=True")
        if self.stiffness_max < self.stiffness_min or self.stiffness_max == 0:
            raise ValueError("Invalid edge contact stiffness bounds")
        if self.stiffness is not None and (self.stiffness_min or self.stiffness_max < math.inf):
            raise ValueError("Absolute edge stiffness cannot use automatic bounds")
        if (isinstance(self.dt_min, bool) or not isinstance(self.dt_min, Real)
                or not 0 <= self.dt_min < math.inf):
            raise ValueError("Edge contact dt_min must be finite and nonnegative")

    def validate(self, model: Model) -> None:
        self._validate_options()
        resolve_edges(model, self)


@dataclass(frozen=True)
class ExtractedEdges:
    """One row per physical edge, ordered and oriented by external node IDs.

    Side bits 1 and 2 admit secondary and main participation respectively.
    Parent indices refer to the concatenation of the solver's element blocks.
    Both half gaps sum to the constant interface clearance.
    """

    conn: np.ndarray
    side: np.ndarray
    parent_indptr: np.ndarray
    parent_indices: np.ndarray
    active: np.ndarray
    gap: np.ndarray
    stiffness: np.ndarray


def _line(
    model: Model, spec: EdgeContact, selection: ContactSurfaceSpec,
    blocks: Sequence[ElementBlock], coordinates: np.ndarray,
) -> np.ndarray:
    surface = extract_surface(model, selection, blocks=blocks, contact=spec, coordinates=coordinates)
    # Count only perimeter incidences, excluding triangle padding and seams.
    conn = surface.conn
    face, corner = np.nonzero(conn >= 0)
    nxt = (corner + 1) % np.where(conn[face, 3] < 0, 3, 4)
    pairs = np.sort(np.column_stack((conn[face, corner], conn[face, nxt])), axis=1)
    edges, count = np.unique(pairs, axis=0, return_counts=True)
    if np.any(count > 2):
        raise ValueError("Non-manifold shell edge with more than two parents")
    if not np.any(count == 1):
        raise ValueError("Edge contact line has no free shell boundary")
    return edges[count == 1]


def _attachments(
    model: Model, spec: EdgeContact, blocks: Sequence[ElementBlock], conn: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Join line nodes to structural edges, including unselected neighbors.

    FIND_EDGE_INTER removes a line on loss of any actual perimeter edge.
    I11COQ looks up shell properties by both nodes, even across a diagonal.
    """
    def keys(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.minimum(a, b).astype(np.int64) * model.num_nodes + np.maximum(a, b)

    line = keys(conn[:, 0], conn[:, 1])
    order = np.argsort(line)
    ordered = line[order]
    parents, shells = [], []
    offset = 0
    for block in blocks:
        if block.conn.shape[1] == 2:
            if np.isin(keys(block.conn[:, 0], block.conn[:, 1]), ordered).any():
                raise ValueError("A 1D element coincident with a shell contact edge is unsupported")
            offset += len(block.conn)
            continue
        faces = next(iter(block.properties.values())).contact_surface_topology(block.elem_type)
        shell = len(faces) == 1
        if not shell and not spec.delete_segments_on_fail:
            offset += len(block.conn)
            continue
        perimeter = {tuple(sorted((a, b))) for face in faces for a, b in zip(face, face[1:] + face[:1])}
        diagonals = {(0, 2), (1, 3)} if shell and len(faces[0]) == 4 else set()
        for i, j in sorted(perimeter | diagonals):
            pair = keys(block.conn[:, i], block.conn[:, j])
            pos = np.searchsorted(ordered, pair).clip(max=len(line) - 1)
            local = np.flatnonzero(ordered[pos] == pair)
            if not len(local):
                continue
            edge = order[pos[local]]
            if (i, j) in perimeter:
                parents.append((edge, local + offset))
            if shell:
                shells.append((edge, block.part_ids[local], np.full(len(edge), len(faces[0]))))
        offset += len(block.conn)

    rows, elements = map(np.concatenate, zip(*parents))
    indptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=len(conn)), dtype=np.int64)]
    indices = elements[np.argsort(rows, kind="stable")].astype(np.int32)
    rows, parts, width = map(np.concatenate, zip(*shells))
    thickness = np.empty(len(rows))
    stiffness = np.empty(len(rows))
    for pid in np.unique(parts):
        part = model.parts[pid]
        prop = model.properties[part.property_id]
        mask = parts == pid
        t = 2.0 * prop.contact_half_thickness()
        thickness[mask] = t
        if spec.stiffness is None:
            young = model.materials[part.material_id].contact_young_modulus()
            stiffness[mask] = spec.stiffness_scale * (t * young)
        else:
            stiffness[mask] = spec.stiffness
    # I11STI3 uses the triangle result first. Within a shell family I11COQ
    # selects the thickest sheet, breaking equal-thickness ties by modulus.
    ranked = np.lexsort((-stiffness, -thickness, width, rows))
    chosen = ranked[np.r_[True, np.diff(rows[ranked]) != 0]]
    if not np.all(np.isfinite(stiffness[chosen]) & (stiffness[chosen] > 0)):
        raise ValueError("Edge stiffness must be positive and finite")
    return indptr, indices, thickness[chosen], stiffness[chosen]


def resolve_edges(
    model: Model, spec: EdgeContact, blocks: Sequence[ElementBlock] | None = None,
    coordinates: np.ndarray | None = None,
) -> ExtractedEdges:
    """Build the physical incidence used by both planning and device setup."""
    if blocks is None:
        blocks = model.build_element_blocks()
    if coordinates is None:
        coordinates = model.nodes
    if max(model.num_nodes, sum(len(b.conn) for b in blocks)) > np.iinfo(np.int32).max:
        raise ValueError("Edge contact index exceeds int32 range")
    main = _line(model, spec, spec.surface, blocks, coordinates)
    lines = [main]
    if spec.secondary_surface is not None:
        lines.append(_line(model, spec, spec.secondary_surface, blocks, coordinates))

    # Merge overlapping membership and orient each edge by external IDs.
    pairs = np.vstack(lines)
    external = model.node_ids[pairs]
    flip = external[:, 0] > external[:, 1]
    pairs[flip] = pairs[flip, ::-1]
    external[flip] = external[flip, ::-1]
    order = np.lexsort((external[:, 1], external[:, 0]))
    pairs = pairs[order]
    first = np.r_[0, np.flatnonzero(np.any(pairs[1:] != pairs[:-1], axis=1)) + 1]
    conn = pairs[first]
    if len(conn) > np.iinfo(np.int32).max:
        raise ValueError("Edge contact edge index exceeds int32 range")
    membership = np.ones(len(pairs), dtype=np.int32)
    membership[:len(main)] = 3 if spec.self_contact else 2
    side = np.bitwise_or.reduceat(membership[order], first)
    indptr, parents, thickness, stiffness = _attachments(model, spec, blocks, conn)
    clearance = spec.gap_min
    if not clearance:
        # I11STI3 averages thickness per selected edge, not per shell.
        length = np.linalg.norm(coordinates[conn[:, 0]] - coordinates[conn[:, 1]], axis=1)
        defaults = []
        for bit in (1, 2):
            selected = (side & bit) != 0
            mean = math.fsum(thickness[selected]) / np.count_nonzero(selected)
            defaults.append(min(0.5 * length[selected].min(), mean))
        clearance = np.mean(defaults)
    if not 0 < 0.5 * clearance < math.inf:
        raise ValueError("Edge contact requires a finite positive gap")
    return ExtractedEdges(
        conn, side, indptr, parents, np.ones(len(conn), dtype=np.int32),
        np.full(len(conn), 0.5 * clearance), stiffness,
    )
