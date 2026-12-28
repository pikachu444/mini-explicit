# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derived from OpenCourant (OpenRadioss), copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Format-neutral contact inputs and reference surface geometry.

OpenCourant starter/source/interfaces/inter3d1/i7sti3.F,
starter/source/interfaces/inter3d1/i4gmx3.F,
starter/source/interfaces/inter3d1/volint.F,
starter/source/interfaces/inter3d1/norma1.F,
engine/source/interfaces/int07/i7cor3.F and engine/source/interfaces/int07/i7for3.F.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import TYPE_CHECKING, Sequence

import numpy as np

from miniexp.model.entities import (
    ElementBlock, _as_checked_int32, _check_int32_id, _explicit_ids, _validate_node_indices,
)

if TYPE_CHECKING:
    from miniexp.model.core import Model


def _segments(rows: Sequence[Sequence[int]]) -> np.ndarray:
    """Normalize mixed triangles and quads to zero-based connectivity."""
    if not len(rows):
        raise ValueError("Contact surface requires at least one segment")
    if isinstance(rows, np.ndarray) and rows.ndim == 2 and rows.shape[1] in (3, 4):
        result = _as_checked_int32(rows, "Contact segment")
        if result.shape[1] == 3:
            result = np.pad(result, ((0, 0), (0, 1)), constant_values=-1)
    else:
        result = np.full((len(rows), 4), -1, dtype=np.int32)
        for i, row in enumerate(rows):
            indices = _as_checked_int32(row, "Contact segment")
            if indices.shape not in ((3,), (4,)):
                raise ValueError("Contact segments must have three or four nodes")
            result[i, :len(indices)] = indices
    keys = np.sort(result, axis=1)
    if (result[:, :3] < 0).any() or (result[:, 3] < -1).any() or (np.diff(keys) == 0).any():
        raise ValueError("Contact segments require distinct nonnegative node indices")
    if len(np.unique(keys, axis=0)) != len(result):
        raise ValueError("Duplicate contact segment")
    return result


@dataclass(frozen=True)
class ContactSurfaceSpec:
    """Select parts (all by default), explicit node-index rows or original shell IDs.

    Own immutable selections because a surface can be shared by several contacts.
    """

    part_ids: Sequence[int] | None = None
    segments: Sequence[Sequence[int]] | None = None
    shell_ids: Sequence[int] | None = None
    include_interior: bool = False

    def __post_init__(self) -> None:
        if sum(v is not None for v in (self.part_ids, self.segments, self.shell_ids)) > 1:
            raise ValueError("Contact surface must use only one selection method")
        if not isinstance(self.include_interior, bool):
            raise ValueError("include_interior must be a boolean")
        if self.include_interior and (self.segments is not None or self.shell_ids is not None):
            raise ValueError("include_interior only applies to part surfaces")
        if self.segments is not None:
            segments = _segments(self.segments)
            segments.setflags(write=False)
            object.__setattr__(self, "segments", segments)
        for field in ("part_ids", "shell_ids"):
            values = getattr(self, field)
            if values is None:
                continue
            if np.ndim(values) != 1:
                raise ValueError(f"Contact {field} must be an integer vector")
            ids = (_as_checked_int32(values, "Contact part_ids") if field == "part_ids"
                   else _explicit_ids(values, len(values), "Contact shell_ids").copy())
            if not ids.size or len(np.unique(ids)) != len(ids):
                raise ValueError("Contact surface requires a nonempty list of unique IDs")
            ids.setflags(write=False)
            object.__setattr__(self, field, ids)

    def validate(self, model: Model) -> None:
        if self.part_ids is not None:
            missing = set(self.part_ids).difference(model.parts)
            if missing:
                raise ValueError(f"Unknown contact part IDs {sorted(missing)}")
        if self.segments is not None and np.max(self.segments) >= model.num_nodes:
            raise ValueError("Contact segment node index out of bounds")


@dataclass
class PenaltyContact:
    """One directed secondary-node to main-surface interaction in working units.

    A zero gap selects a reference-geometry default. Set either the absolute
    stiffness (force/length) or a dimensionless multiplier for automatic stiffness.
    Times delimit activation, and the damping and friction coefficients are unitless.
    Omitted tangential damping defaults to one for nonzero viscous friction and
    zero otherwise. An optional interface ID identifies the original input in diagnostics.
    Initial overlap is retained and produces the corresponding contact force.
    Self-contact permits overlapping shell sets and excludes only the actual
    vertices of each facet (OpenCourant engine/source/interfaces/intsort/inter7_candidate_pairs.F90).
    """

    surface: ContactSurfaceSpec
    slave_nodes: Sequence[int]
    gap_min: float = 0.0
    stiffness_scale: float = 1.0
    stiffness: float | None = None
    vis_n: float = 0.05
    vis_t: float | None = None
    friction_coeff: float = 0.0
    penalty_law: str = "hyperbolic_gap"
    friction_form: str = "viscous"
    delete_segments_on_fail: bool = False
    initial_penetration: str = "allow"
    t_start: float = 0.0
    t_stop: float = math.inf
    symmetric: bool = False
    self_contact: bool = False
    interface_id: int | None = None

    def __post_init__(self) -> None:
        self.slave_nodes = _as_checked_int32(self.slave_nodes, "Contact slave_nodes")
        if self.vis_t is None:
            self.vis_t = 1.0 if self.friction_form == "viscous" and self.friction_coeff else 0.0
        self._validate_options()

    def _validate_options(self) -> None:
        if self.interface_id is not None and _check_int32_id(self.interface_id, "interface_id") <= 0:
            raise ValueError("Contact interface_id must be positive")
        if not isinstance(self.surface, ContactSurfaceSpec):
            raise ValueError("PenaltyContact requires a ContactSurfaceSpec")
        if self.penalty_law not in ("linear", "hyperbolic_gap"):
            raise ValueError(f"Unsupported penalty_law={self.penalty_law!r}")
        if self.friction_form not in ("viscous", "incremental"):
            raise ValueError(f"Unsupported friction_form={self.friction_form!r}")
        if self.initial_penetration != "allow":
            raise ValueError(f"Unsupported initial_penetration={self.initial_penetration!r}")
        for name in ("symmetric", "self_contact", "delete_segments_on_fail"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"Contact {name} must be a boolean")
        for name in ("gap_min", "stiffness_scale", "stiffness", "friction_coeff",
                     "vis_n", "vis_t", "t_start", "t_stop"):
            value = getattr(self, name)
            if name == "stiffness" and value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not 0 <= value or (name != "t_stop" and not math.isfinite(value))):
                raise ValueError(f"Invalid contact {name}={value!r}")
        if self.stiffness_scale == 0 or self.stiffness == 0:
            raise ValueError("Contact stiffness and stiffness_scale must be positive")
        if self.stiffness is not None and self.stiffness_scale != 1.0:
            raise ValueError("Contact stiffness and stiffness_scale cannot both be specified")
        if self.t_stop <= self.t_start:
            raise ValueError("Contact t_stop must exceed t_start")
        if (self.slave_nodes.ndim != 1 or not self.slave_nodes.size
                or len(np.unique(self.slave_nodes)) != len(self.slave_nodes)):
            raise ValueError("Contact slave_nodes must be a nonempty vector of unique indices")

    def validate(self, model: Model) -> None:
        self.slave_nodes = _as_checked_int32(self.slave_nodes, "Contact slave_nodes", copy=False)
        self._validate_options()
        if self.symmetric:
            raise ValueError("symmetric=True is unsupported")
        _validate_node_indices(self.slave_nodes, model.num_nodes, "Contact slave")
        self.surface.validate(model)
        blocks = model.build_element_blocks()
        faces = _select_faces(blocks, self.surface, self, all_parents=True)
        if self.self_contact:
            return  # _select_faces checked all owners before any deduplication.
        # Even a slave on the opposite side of a solid belongs to the same
        # parent. A per-segment incident-node exclusion cannot handle that case.
        label = "Contact" if self.interface_id is None else f"Contact {self.interface_id}"
        message = (f"{label} slave nodes overlap the master "
                   "surface or its parent elements. M10 self-contact requires "
                   "self_contact=True and shell parents")
        if np.isin(faces[:, :4], self.slave_nodes).any():
            raise ValueError(message)
        for b, block in enumerate(blocks):
            owners = np.unique(faces[faces[:, 4] == b, 5])
            if owners.size and np.isin(block.conn[owners], self.slave_nodes).any():
                raise ValueError(message)


@dataclass
class ExtractedSurface:
    """Reference segments, each owned by a block and block-local element or by neither."""

    conn: np.ndarray
    parent_block: np.ndarray
    parent_local: np.ndarray
    area: np.ndarray
    half_thickness: np.ndarray
    stiffness: np.ndarray
    gap: np.ndarray

    @property
    def node_indices(self) -> np.ndarray:
        return np.unique(self.conn[self.conn >= 0])

    def node_to_segments(self, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
        """Dense node to sorted, directly incident segment IDs, including empty rows."""
        if (isinstance(num_nodes, bool) or not isinstance(num_nodes, (int, np.integer))
                or not 0 < num_nodes <= np.iinfo(np.int32).max):
            raise ValueError("Invalid CSR node count")
        num_nodes = int(num_nodes)
        conn = _segments(self.conn)
        if len(conn) > np.iinfo(np.int32).max or conn.max() >= num_nodes:
            raise ValueError("Contact CSR index out of bounds")
        segment, vertex = np.nonzero(conn >= 0)
        node = conn[segment, vertex]
        offsets = np.empty(num_nodes + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(np.bincount(node, minlength=num_nodes), out=offsets[1:])
        indices = segment[np.argsort(node, kind="stable")].astype(np.int32)
        if offsets[-1] != len(indices) or np.any(offsets[1:] < offsets[:-1]):
            raise ValueError("Invalid contact CSR offsets")
        return offsets, indices


def _boundary_faces(faces: np.ndarray) -> np.ndarray:
    """Cancel pairs of solid faces by vertex set while retaining the original winding."""
    solid = np.flatnonzero(faces[:, 6] == 0)
    if not len(solid):
        return faces
    keys = np.sort(faces[solid, :4], axis=1)
    order = np.lexsort(keys.T)
    same = np.all(np.diff(keys[order], axis=0) == 0, axis=1)
    if np.any(same[1:] & same[:-1]):
        raise ValueError("Non-manifold contact surface with more than two solids sharing a face")
    keep = np.ones(len(faces), dtype=bool)
    keep[solid[order[:-1][same]]] = False
    keep[solid[order[1:][same]]] = False
    return faces[keep]


def _explicit_faces(
    faces: np.ndarray, segments: np.ndarray, contact: PenaltyContact | None, *, all_parents: bool,
) -> np.ndarray:
    """Join by unordered vertices, retaining all parents for overlap validation."""
    result = np.full((len(segments), 7), -1, dtype=np.int32)
    result[:, :4] = segments
    if not len(faces):
        return result
    keys = np.sort(np.vstack((faces[:, :4], segments)), axis=1)
    _, inverse = np.unique(keys, return_inverse=True, axis=0)
    owner_keys, requested = np.split(inverse.ravel(), [len(faces)])
    count = np.bincount(owner_keys, minlength=len(keys))
    if contact is not None and contact.self_contact:
        if np.any(count[requested] > 1):
            raise ValueError("Ambiguous parent for explicit self-contact segment")
        # Equal vertex sets alone admit a crossed quad. Rotation or reversal
        # of the parent cycle must preserve the opposite vertex of N1.
        quads = (segments[:, 3] >= 0) & (count[requested] == 1)
        if quads.any():
            parent = np.empty(len(keys), dtype=np.int64)
            parent[owner_keys] = np.arange(len(faces))
            cycle = faces[parent[requested[quads]], :4]
            first = np.argmax(cycle == segments[quads, :1], axis=1)
            if np.any(cycle[np.arange(len(cycle)), (first + 2) % 4] != segments[quads, 2]):
                raise ValueError("Self-contact quad does not follow its parent perimeter")
    if contact is not None and contact.delete_segments_on_fail and np.any(count[requested] > 1):
        raise ValueError("Ambiguous parent for explicit segment with contact deletion")
    if contact is not None and contact.stiffness is None:
        shell = np.bincount(owner_keys[faces[:, 6] == 1], minlength=len(keys))
        ambiguous = (shell > 1) | ((shell == 0) & (count > 1))
        if np.any(ambiguous[requested]):
            raise ValueError("Ambiguous parent for automatic contact stiffness")
    if all_parents:
        # The representative force owner can hide a slave on the opposite
        # side of another parent. Unattached faces still need a vertex check.
        return np.vstack((faces[np.isin(owner_keys, requested)], result[count[requested] == 0]))
    # Preserve requested order and winding, preferring a shell on a coated
    # solid (i7sti3.F, lines 135–138).
    owner = np.full(len(keys), -1, dtype=np.int64)
    np.maximum.at(owner, owner_keys, np.arange(len(faces)) + len(faces) * faces[:, 6].astype(np.int64))
    found = owner[requested] >= 0
    result[found, 4:] = faces[owner[requested[found]] % len(faces), 4:]
    return result


def _single_owners(faces: np.ndarray, stiffness: np.ndarray, contact: PenaltyContact) -> np.ndarray:
    """Avoid double forces on coincident /ALL or coated faces with identical vertices."""
    keys = np.sort(faces[:, :4], axis=1)
    # Shell precedes solid on a coating, per i7sti3.F:135–138. Keep the
    # first matching owner, preserving segment order for deterministic ties.
    order = np.lexsort((-faces[:, 6], *keys.T))
    repeat = np.all(np.diff(keys[order], axis=0) == 0, axis=1)
    first, following = order[:-1][repeat], order[1:][repeat]
    if contact.delete_segments_on_fail and len(first):
        raise ValueError("Ambiguous parent for shared contact segment with deletion")
    if contact.stiffness is None:
        same_kind = faces[first, 6] == faces[following, 6]
        if np.any(same_kind & (stiffness[first] != stiffness[following])):
            raise ValueError("Ambiguous automatic stiffness for shared contact segment")
    keep = np.ones(len(faces), dtype=bool)
    keep[following] = False
    return keep


def _select_faces(
    blocks: Sequence[ElementBlock], spec: ContactSurfaceSpec, contact: PenaltyContact | None,
    *, all_parents: bool = False,
) -> np.ndarray:
    # Four vertices, block index, local element index and shell flag.
    chunks = []
    for b, block in enumerate(blocks):
        prop = next(iter(block.properties.values()))
        topology = prop.contact_surface_topology(block.elem_type)
        if not topology:
            continue
        shell = len(topology) == 1
        if spec.shell_ids is not None:
            if not shell:
                continue
            local = np.flatnonzero(np.isin(block.elem_ids, spec.shell_ids))
        elif spec.part_ids is not None:
            local = np.flatnonzero(np.isin(block.part_ids, spec.part_ids))
        else:
            local = np.arange(len(block.conn))
        if not len(local):
            continue
        chunk = np.full((len(local), len(topology), 7), -1, dtype=np.int32)
        chunk[:, :, :len(topology[0])] = block.conn[local][:, topology]
        chunk[:, :, 4] = b
        chunk[:, :, 5] = local[:, None]
        chunk[:, :, 6] = shell
        chunks.append(chunk.reshape(-1, 7))
    faces = np.vstack(chunks) if chunks else np.empty((0, 7), dtype=np.int32)
    if spec.segments is not None:
        faces = _explicit_faces(faces, spec.segments, contact, all_parents=all_parents)
    if spec.shell_ids is not None and len(faces) != len(spec.shell_ids):
        raise ValueError("Unknown or non-shell element ID in contact shell_ids")
    if spec.segments is None and not spec.include_interior:
        faces = _boundary_faces(faces)
    if not len(faces):
        raise ValueError("Contact surface has no segments")
    if contact is not None and contact.self_contact:
        if np.any(faces[:, 6] != 1):
            label = "Contact" if contact.interface_id is None else f"Contact {contact.interface_id}"
            raise ValueError(f"{label}: Self-contact requires tri3 or shell4 parents (self_contact=True)")
        # Coincident triangles/quads cannot share a history or deletion owner.
        _segments(faces[:, :4])
    return faces


def _solid_volume(x: np.ndarray) -> np.ndarray:
    """Signed tet volume or hex center-Jacobian volume (OpenCourant volint.F)."""
    if x.shape[1] == 4:
        return np.linalg.det(x[:, 1:] - x[:, :1]) / 6.0
    a, b, c, d = (x[:, [6, 7, 4, 5]] - x[:, :4]).transpose(1, 0, 2)
    jac = np.stack((a + d - b - c, a + b - c - d, a + b + c + d), axis=1)
    return np.linalg.det(jac / 4.0)


def _face_geometry(
    nodes: np.ndarray, conn: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    # Repeat the last triangle vertex only for geometry, never in device connectivity.
    corners = conn.copy()
    tri = corners[:, 3] == -1
    corners[tri, 3] = corners[tri, 2]
    x = nodes[corners]
    cross = np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    if not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError("Degenerate contact segment with zero or nonfinite area")
    edges = np.linalg.norm(x - np.roll(x, 1, axis=1), axis=2)
    edges[tri, 3] = np.inf
    shortest = float(edges.min())
    if shortest <= 0:
        raise ValueError("Degenerate contact segment with zero-length edge")
    return cross, area, shortest


def extract_surface(
    model: Model, spec: ContactSurfaceSpec, *, blocks: Sequence[ElementBlock] | None = None,
    contact: PenaltyContact | None = None,
) -> ExtractedSurface:
    """Extract reference geometry and optionally resolve a contact's gap and stiffness.

    A geometry-only lookup supports node groups even on unattached segments.
    Passing the solver's blocks guarantees identical local indices for device deletion.
    """
    spec.validate(model)
    if blocks is None:
        blocks = model.build_element_blocks()
    faces = _select_faces(blocks, spec, contact)
    conn = faces[:, :4].copy()
    parent_block, parent_local = faces[:, 4].copy(), faces[:, 5].copy()
    nodes = model.nodes
    normals, area, shortest = _face_geometry(nodes, conn)
    thickness = np.zeros(len(conn))
    stiffness = np.zeros(len(conn))
    gap = np.zeros(len(conn))
    automatic = contact is not None and contact.stiffness is None
    if automatic and np.any(parent_block == -1):
        raise ValueError("Unattached contact segment requires explicit stiffness")
    for b, block in enumerate(blocks):
        rows = np.flatnonzero(parent_block == b)
        if not len(rows):
            continue
        local = parent_local[rows]
        volume = np.zeros(len(rows))
        if faces[rows[0], 6] == 0:
            # Bound temporary solid coordinates even for all six faces of a large volume mesh.
            for start in range(0, len(rows), 65536):
                chunk = slice(start, start + 65536)
                xyz = nodes[block.conn[local[chunk]]]
                volume[chunk] = _solid_volume(xyz)
                if not np.all(np.isfinite(volume[chunk]) & (volume[chunk] > 0)):
                    raise ValueError("Contact surface requires positive signed solid volume")
                if spec.segments is None:
                    # Compare centroids in local coordinates to avoid translation cancellation.
                    selected = rows[chunk]
                    size = 3 if block.elem_type == "tet4" else 4
                    face = nodes[conn[selected, :size]]
                    origin = xyz[:, :1]
                    delta = (face - origin).mean(axis=1) - (xyz - origin).mean(axis=1)
                    inward = np.einsum("ij,ij->i", delta, normals[selected]) < 0
                    flip = selected[inward]
                    conn[flip, :size] = conn[flip, :size][:, ::-1]
        part_ids = block.part_ids[local]
        for pid in np.unique(part_ids):
            indices = np.flatnonzero(part_ids == pid)
            subset = rows[indices]
            part = model.parts[pid]
            prop = block.properties[part.property_id]
            thickness[subset] = prop.contact_half_thickness()
            if automatic:
                material = block.materials[part.material_id]
                raw = prop.contact_segment_stiffness(material, area[subset], volume[indices])
                # Engine i7cor3.F:238–246 and i7for3.F:974 halve only automatic STF.
                stiffness[subset] = 0.5 * contact.stiffness_scale * raw
    if contact is not None:
        if not automatic:
            stiffness.fill(contact.stiffness)
        if not np.all(np.isfinite(stiffness) & (stiffness > 0)):
            raise ValueError("Contact segment stiffness must be positive and finite")
        if spec.segments is None and (spec.include_interior or np.any(thickness)):
            keep = _single_owners(faces, stiffness, contact)
            if not np.all(keep):
                conn, parent_block, parent_local = conn[keep], parent_block[keep], parent_local[keep]
                area, thickness, stiffness, gap = area[keep], thickness[keep], stiffness[keep], gap[keep]
        # Constant gap uses the mean full shell thickness, never an additive offset.
        shells = thickness[thickness > 0]
        default = min(2.0 * shells.mean(), 0.5 * shortest) if len(shells) else 0.1 * shortest
        gap.fill(contact.gap_min or default)
    return ExtractedSurface(conn, parent_block, parent_local, area, thickness, stiffness, gap)
