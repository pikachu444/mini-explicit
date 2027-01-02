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
Symmetric contact follows starter/source/interfaces/inter3d1/remn_self24.F,
starter/source/interfaces/inter3d1/i24sti3.F, starter/source/interfaces/inter3d1/i25sti3.F,
engine/source/interfaces/intsort/i24sto.F and engine/source/interfaces/intsort/i25sto.F.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Real
from typing import TYPE_CHECKING, Sequence

import numpy as np

from miniexp.model._contact_compat import LEGACY_FORMULATIONS
from miniexp.model._spring_exclusions import SpringLinks, resolve_spring_links
from miniexp.model.entities import (
    ElementBlock, _as_checked_int32, _check_int32_id, _explicit_ids, _validate_node_indices,
)

if TYPE_CHECKING:
    from miniexp.model.core import Model
    from miniexp.model.edge_contact import EdgeContact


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


def i24s1s2(ims1: bool, ims2: bool, iss1: bool, iss2: bool) -> bool:
    """Keep a TYPE24 pair unless both features belong to the same set (i24sto.F:224–239)."""
    return not ((ims1 and iss1) or (ims2 and iss2))


def i25s1s2(ims1: bool, ims2: bool, iss1: bool, iss2: bool) -> bool:
    """Keep a TYPE25 pair only for cross-set membership (i25sto.F:161–176)."""
    return (ims1 and iss2) or (ims2 and iss1)


def _validate_contact_options(spec: PenaltyContact | EdgeContact) -> None:
    """Check common dimensional parameters before deriving any geometry."""
    if spec.interface_id is not None and _check_int32_id(spec.interface_id, "interface_id") <= 0:
        raise ValueError("Contact interface_id must be positive")
    if not isinstance(spec.surface, ContactSurfaceSpec):
        raise ValueError(f"{type(spec).__name__} requires a ContactSurfaceSpec")
    if spec.secondary_surface is not None and not isinstance(spec.secondary_surface, ContactSurfaceSpec):
        raise ValueError("secondary_surface requires a ContactSurfaceSpec")
    if spec.friction_form not in ("viscous", "incremental"):
        raise ValueError(f"Unsupported friction_form={spec.friction_form!r}")
    for name in ("symmetric", "self_contact", "delete_segments_on_fail", "edge_contact"):
        if not isinstance(getattr(spec, name), bool):
            raise ValueError(f"Contact {name} must be a boolean")
    for name in ("gap_min", "stiffness_scale", "stiffness", "friction_coeff",
                 "vis_n", "vis_t", "t_start", "stiffness_min", "t_stop", "stiffness_max"):
        value = getattr(spec, name)
        if name == "stiffness" and value is None:
            continue
        if (isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value
                or (name not in ("t_stop", "stiffness_max") and not math.isfinite(value))):
            raise ValueError(f"Invalid contact {name}={value!r}")
    if spec.stiffness_scale == 0 or spec.stiffness == 0:
        raise ValueError("Contact stiffness and stiffness_scale must be positive")
    if spec.stiffness is not None and spec.stiffness_scale != 1.0:
        raise ValueError("Contact stiffness and stiffness_scale cannot both be specified")
    if spec.t_stop <= spec.t_start:
        raise ValueError("Contact t_stop must exceed t_start")


@dataclass
class PenaltyContact:
    """One physical penalty interface in working units.

    For reference_gap a zero gap selects a reference-geometry default. Set either the absolute
    stiffness (force/length) or a dimensionless multiplier for automatic stiffness.
    Times delimit activation, and the damping and friction coefficients are unitless.
    Omitted tangential damping defaults to one for nonzero viscous friction and
    zero otherwise. An optional interface ID identifies the original input in diagnostics.
    Initial overlap is retained and produces the corresponding contact force.
    Single-pass self-contact permits overlapping shell sets and excludes only the actual
    vertices of each facet (OpenCourant engine/source/interfaces/intsort/inter7_candidate_pairs.F90).

    The offset_surface_linear and interpolated_gap_linear formulations use linear contact.
    Give one surface with self_contact, two disjoint surfaces, or explicit slave nodes
    against the main surface.
    For the first two selections validate() derives the complete secondary set.
    edge_mode=1 enables shell free-boundary contact for the first two selections
    with interpolated_gap_linear. The default 0 uses only surface contact.
    Symmetric contact always excludes tied pairs. The reference-gap law
    cannot coexist with tied contact.
    spring_exclusion_ids lists explicit TYPE4 element IDs bridging two solid
    TYPE25 skins. Each endpoint skips the faces touching its partner until
    rupture. No other interface may load the same endpoint against its
    partner's incident faces. This opt-in policy has no implicit deck setting.
    Stiffness bounds have units of force/length, gap bounds have units of length.
    """

    surface: ContactSurfaceSpec
    slave_nodes: Sequence[int] = ()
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
    formulation: str = "reference_gap"
    secondary_surface: ContactSurfaceSpec | None = None
    stiffness_mode: int = 0
    stiffness_min: float = 0.0
    stiffness_max: float = math.inf
    gap_max_secondary: float = math.inf
    gap_max_main: float = math.inf
    gap_scale: float = 1.0
    edge_contact: bool = False
    edge_mode: int = 0
    exclude_tied_pairs: bool | None = None
    spring_exclusion_ids: Sequence[int] | None = None

    @property
    def requires_vertex_normals(self) -> bool:
        """The offset shell projection needs smoothly varying vertex normals."""
        return self.formulation == "offset_surface_linear"

    def __post_init__(self) -> None:
        if isinstance(self.formulation, str):
            self.formulation = LEGACY_FORMULATIONS.get(self.formulation, self.formulation)
        self.slave_nodes = (np.empty(0, dtype=np.int32) if np.shape(self.slave_nodes) == (0,)
                            else _as_checked_int32(self.slave_nodes, "Contact slave_nodes"))
        if self.vis_t is None:
            self.vis_t = 1.0 if self.friction_form == "viscous" and self.friction_coeff else 0.0
        if self.exclude_tied_pairs is None:
            self.exclude_tied_pairs = self.symmetric
        self._validate_options()

    def _validate_options(self) -> None:
        _validate_contact_options(self)
        if self.spring_exclusion_ids is not None:
            values = self.spring_exclusion_ids
            if np.ndim(values) != 1:
                raise ValueError("spring_exclusion_ids must be an integer vector")
            ids = _as_checked_int32(values, "spring_exclusion_ids")
            if np.any(ids < 0):
                raise ValueError("spring_exclusion_ids requires non-negative int32 IDs")
            if not ids.size or len(np.unique(ids)) != len(ids):
                raise ValueError("spring_exclusion_ids requires nonempty unique IDs")
            self.spring_exclusion_ids = tuple(map(int, ids))
            if (not self.symmetric or self.formulation != "interpolated_gap_linear"
                    or self.secondary_surface is None or self.self_contact or self.friction_coeff
                    or self.edge_mode or self.delete_segments_on_fail or self.stiffness_mode):
                raise ValueError("Spring exclusions require frictionless two-surface TYPE25 "
                                 "with stiffness_mode=0, no edge contact or segment deletion")
        if self.exclude_tied_pairs is not self.symmetric:
            raise ValueError("Only symmetric contact supports and requires exclude_tied_pairs=True")
        if self.penalty_law not in ("linear", "hyperbolic_gap"):
            raise ValueError(f"Unsupported penalty_law={self.penalty_law!r}")
        if self.initial_penetration != "allow":
            raise ValueError(f"Unsupported initial_penetration={self.initial_penetration!r}")
        allowed = ("offset_surface_linear", "interpolated_gap_linear") if self.symmetric else ("reference_gap",)
        if not isinstance(self.formulation, str) or self.formulation not in allowed:
            raise ValueError(f"Unsupported contact formulation={self.formulation!r} for symmetric={self.symmetric}")
        if self.edge_contact:
            raise ValueError("PenaltyContact does not support active edge_contact. Use standalone EdgeContact.")
        if _check_int32_id(self.edge_mode, "edge_mode") not in (0, 1):
            raise ValueError(f"Unsupported contact edge_mode={self.edge_mode}")
        if self.edge_mode:
            if not self.symmetric or self.formulation != "interpolated_gap_linear":
                raise ValueError("edge_mode=1 requires symmetric interpolated_gap_linear contact")
            if not self.self_contact and self.secondary_surface is None:
                raise ValueError("edge_mode=1 requires self-contact or two surfaces")
        if _check_int32_id(self.stiffness_mode, "stiffness_mode") not in range(6):
            raise ValueError("Unsupported contact stiffness_mode")
        for name in ("gap_scale", "gap_max_secondary", "gap_max_main"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not 0 <= value or (name == "gap_scale" and not math.isfinite(value))):
                raise ValueError(f"Invalid contact {name}={value!r}")
        if self.symmetric:
            if self.penalty_law != "linear" or self.gap_min or self.friction_form != "viscous":
                raise ValueError("Symmetric contact requires linear penalty, geometric gap and constant friction")
            if self.vis_t != (1.0 if self.friction_coeff else 0.0):
                raise ValueError("Independent tangential damping is unsupported on symmetric contact")
            if self.self_contact and self.secondary_surface is not None:
                raise ValueError("Symmetric self_contact requires a single surface")
            if self.stiffness is not None and (
                self.stiffness_mode or self.stiffness_min or self.stiffness_max < math.inf
            ):
                raise ValueError("Absolute contact stiffness cannot use automatic modes or bounds")
            if self.stiffness_max < self.stiffness_min or self.stiffness_max == 0:
                raise ValueError("Invalid contact stiffness bounds")
            if min(self.gap_scale, self.gap_max_main, self.gap_max_secondary) == 0:
                raise ValueError("Contact gap scale and limits must be positive")
            if self.formulation != "interpolated_gap_linear" and self.gap_scale != 1.0:
                raise ValueError("gap_scale requires interpolated_gap_linear")
        elif (self.secondary_surface is not None or self.stiffness_mode or self.stiffness_min
              or min(self.stiffness_max, self.gap_max_main, self.gap_max_secondary) < math.inf
              or self.gap_scale != 1.0):
            raise ValueError("Unsupported symmetric contact option on reference_gap")
        derive = self.symmetric and (self.self_contact or self.secondary_surface is not None)
        if (self.slave_nodes.ndim != 1 or (not derive and not self.slave_nodes.size)
                or len(np.unique(self.slave_nodes)) != len(self.slave_nodes)):
            raise ValueError("Contact slave_nodes must be a nonempty vector of unique indices")

    def validate(self, model: Model) -> None:
        self.slave_nodes = _as_checked_int32(self.slave_nodes, "Contact slave_nodes", copy=False)
        self._validate_options()
        _validate_node_indices(self.slave_nodes, model.num_nodes, "Contact slave")
        self.surface.validate(model)
        blocks = model.build_element_blocks()
        if self.symmetric:
            directions = resolve_contact_directions(model, self, blocks, model.nodes)
            if self.edge_mode:
                from miniexp.model.shell_edges import shell_edges

                # Each selected surface is the main side exactly once.
                for direction in directions:
                    shell_edges(direction.main)
            self.slave_nodes = directions[0].spec.slave_nodes
            return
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
    depth: np.ndarray | None = None

    @property
    def node_indices(self) -> np.ndarray:
        return np.unique(self.conn[self.conn >= 0])

    def node_to_segments(self, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
        """Dense node to sorted, directly incident segment IDs, including empty rows."""
        return _incidence(_segments(self.conn), num_nodes)

    def exclusion_csr(
        self, blocks: Sequence[ElementBlock], num_nodes: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Include opposite solid vertices (OpenCourant remn_self24.F:238–250).

        Every parent contains its facet. Shell parents therefore contribute
        exactly the direct incidence, with no part or one-ring extension.
        """
        width = max((b.conn.shape[1] for b in blocks), default=4)
        owners = np.full((len(self.conn), max(4, width)), -1, dtype=np.int32)
        owners[:, :4] = self.conn
        for b, block in enumerate(blocks):
            rows = np.flatnonzero(self.parent_block == b)
            if rows.size:
                owners[rows, :block.conn.shape[1]] = block.conn[self.parent_local[rows]]
        return _incidence(owners, num_nodes)


def _incidence(conn: np.ndarray, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    if (isinstance(num_nodes, bool) or not isinstance(num_nodes, (int, np.integer))
            or not 0 < num_nodes <= np.iinfo(np.int32).max):
        raise ValueError("Invalid CSR node count")
    num_nodes = int(num_nodes)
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


def _boundary_faces(faces: np.ndarray, erodible: np.ndarray | None = None) -> np.ndarray:
    """Cancel pairs of solid faces by vertex set while retaining the original winding."""
    solid = np.flatnonzero(faces[:, 6] == 0)
    if not len(solid):
        return faces
    keys = np.sort(faces[solid, :4], axis=1)
    order = np.lexsort(keys.T)
    same = np.all(np.diff(keys[order], axis=0) == 0, axis=1)
    if np.any(same[1:] & same[:-1]):
        raise ValueError("Non-manifold contact surface with more than two solids sharing a face")
    left, right = solid[order[:-1][same]], solid[order[1:][same]]
    # Matching vertex sets alone would cancel coincident, equally oriented
    # cells or a crossed quadrilateral. Triangles retain -1 in the final slot.
    for start in range(0, len(left), 65536):
        chunk = slice(start, start + 65536)
        a, b = faces[left[chunk], :4], faces[right[chunk], :4]
        size = np.where(a[:, 3:] < 0, 3, 4)
        anchor = (b == a[:, :1]).argmax(axis=1)[:, None]
        reverse = np.take_along_axis(b, (anchor - np.arange(4)) % size, axis=1)
        if np.any((a >= 0) & (a != reverse)):
            raise ValueError("Shared solid faces require opposite cyclic winding")
        # Device deletion deactivates existing segments only. Cancelling an
        # erodible pair here would leave no segment on the surviving solid.
        if erodible is not None and (erodible[faces[left[chunk], 4]].any()
                                     or erodible[faces[right[chunk], 4]].any()):
            raise ValueError("Contact deletion cannot expose shared solid faces after erosion")
    keep = np.ones(len(faces), dtype=bool)
    keep[left] = False
    keep[right] = False
    return faces[keep]


def _explicit_faces(
    faces: np.ndarray, segments: np.ndarray, contact: PenaltyContact | EdgeContact | None, *, all_parents: bool,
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
    if contact is not None and (contact.self_contact or contact.symmetric or contact.edge_contact):
        if np.any(count[requested] > 1):
            raise ValueError("Ambiguous parent for explicit self-contact segment or symmetric segment")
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
    blocks: Sequence[ElementBlock], spec: ContactSurfaceSpec, contact: PenaltyContact | EdgeContact | None,
    *, all_parents: bool = False, incident: np.ndarray | None = None, nodes: np.ndarray | None = None,
) -> np.ndarray:
    # Four vertices, block index, local element index and shell flag.
    chunks = []
    for b, block in enumerate(blocks):
        prop = next(iter(block.properties.values()))
        topology = prop.contact_surface_topology(block.elem_type)
        if not topology:
            if (contact is not None and contact.edge_contact and spec.part_ids is not None
                    and np.isin(block.part_ids, spec.part_ids).any()):
                raise ValueError("Edge contact requires shell parts")
            continue
        shell = len(topology) == 1
        if incident is not None:
            local = np.flatnonzero(incident[block.conn].any(axis=1))
        elif spec.shell_ids is not None:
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
        flat = chunk.reshape(-1, 7)
        if incident is not None:
            flat = flat[incident[flat[:, :len(topology[0])]].any(axis=1)]
        if not shell and nodes is not None and spec.segments is None:
            # Include cells and zero-area faces which would disappear when
            # cancelling the interior. Bound the working set of coordinates.
            for start in range(0, len(local), 65536):
                volume = _solid_volume(nodes[block.conn[local[start:start + 65536]]])
                if not np.all(np.isfinite(volume) & (volume > 0)):
                    raise ValueError("Contact surface requires positive signed solid volume")
            for start in range(0, len(flat), 65536):
                _face_geometry(nodes, flat[start:start + 65536, :4])
        chunks.append(flat)
    faces = np.vstack(chunks) if chunks else np.empty((0, 7), dtype=np.int32)
    if spec.segments is not None:
        faces = _explicit_faces(faces, spec.segments, contact, all_parents=all_parents)
    if spec.shell_ids is not None and len(faces) != len(spec.shell_ids):
        raise ValueError("Unknown or non-shell element ID in contact shell_ids")
    if spec.segments is None and not spec.include_interior:
        erodible = None
        if contact is not None and contact.delete_segments_on_fail:
            erodible = np.array([block.failure_type is not None for block in blocks], dtype=bool)
        faces = _boundary_faces(faces, erodible)
    if not len(faces) and incident is None:
        raise ValueError("Contact surface has no segments")
    if contact is not None and contact.edge_contact and np.any(faces[:, 6] != 1):
        raise ValueError("Edge contact requires shell parents on both sides")
    if contact is not None and (contact.symmetric or contact.edge_contact) and len(faces):
        if spec.include_interior:
            raise ValueError("Symmetric contact requires exterior faces, not /ALL")
        if np.any(faces[:, 6] < 0):
            raise ValueError("Symmetric contact requires a single parent for each segment")
        if np.any(faces[:, 6] != faces[0, 6]):
            raise ValueError("Mixed solid-shell contact is unsupported")
        if contact.delete_segments_on_fail and faces[0, 6] == 0:
            raise ValueError("Symmetric contact deletion supports only single-parent shells")
        _segments(faces[:, :4])
    elif contact is not None and contact.self_contact:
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
    contact: PenaltyContact | EdgeContact | None = None, coordinates: np.ndarray | None = None,
) -> ExtractedSurface:
    """Extract reference geometry and optionally resolve a contact's gap and stiffness.

    A geometry-only lookup supports node groups even on unattached segments.
    Passing the solver's blocks guarantees identical local indices for device deletion.
    Setup can share one snapshot of model.nodes across both sides of the interface.
    """
    spec.validate(model)
    if blocks is None:
        blocks = model.build_element_blocks()
    if coordinates is None:
        coordinates = model.nodes
    faces = _select_faces(blocks, spec, contact, nodes=coordinates)
    return _geometry(model, blocks, spec, contact, faces, coordinates)


def _geometry(
    model: Model, blocks: Sequence[ElementBlock], spec: ContactSurfaceSpec,
    contact: PenaltyContact | EdgeContact | None, faces: np.ndarray, nodes: np.ndarray,
) -> ExtractedSurface:
    conn = faces[:, :4].copy()
    parent_block, parent_local = faces[:, 4].copy(), faces[:, 5].copy()
    normals, area, shortest = _face_geometry(nodes, conn)
    thickness = np.zeros(len(conn))
    stiffness = np.zeros(len(conn))
    gap = np.zeros(len(conn))
    depth = np.zeros(len(conn))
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
                check_winding = isinstance(contact, PenaltyContact) and contact.spring_exclusion_ids is not None
                if spec.segments is None or check_winding:
                    # Compare centroids in local coordinates to avoid translation cancellation.
                    selected = rows[chunk]
                    size = 3 if block.elem_type == "tet4" else 4
                    face = nodes[conn[selected, :size]]
                    origin = xyz[:, :1]
                    delta = (face - origin).mean(axis=1) - (xyz - origin).mean(axis=1)
                    orientation = np.einsum("ij,ij->i", delta, normals[selected])
                    if not np.all(np.isfinite(orientation) & (orientation != 0)):
                        raise ValueError("Degenerate solid face has no outward normal")
                    flip = selected[orientation < 0]
                    if spec.segments is not None and flip.size:
                        raise ValueError("Spring exclusions require outward solid face winding on both surfaces")
                    conn[flip, :size] = conn[flip, :size][:, ::-1]
            # V/A is a local depth for swept bounds, never a solid contact gap.
            depth[rows] = volume / area[rows]
            if automatic and contact.symmetric and block.elem_type == "tet4":
                # OpenCourant starter/source/interfaces/inter3d1/i24sti3.F:1197–1210
                # and i25sti3.F:875–887 call VOLINT on eight slots. For the
                # collapsed brick (a,a,b,b,d,c,c,d), the center Jacobian gives
                # |det(b-a,c-a,d-a)|/4 instead of the geometric tetrahedron's /6.
                # Preserve true volume for sign, mass and search depth above.
                volume *= 1.5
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
                # TYPE7 halves automatic stiffness here. For TYPE11/24/25 the
                # engine halves only after combining both *raw* stiffnesses.
                factor = 1.0 if contact.symmetric or contact.edge_contact else 0.5
                stiffness[subset] = factor * contact.stiffness_scale * raw
    if contact is not None:
        if not automatic:
            stiffness.fill(contact.stiffness)
        if not np.all(np.isfinite(stiffness) & (stiffness > 0)):
            raise ValueError("Contact segment stiffness must be positive and finite")
        if contact.symmetric or contact.edge_contact:
            gap[:] = thickness
            return ExtractedSurface(conn, parent_block, parent_local, area, thickness, stiffness, gap, depth)
        if spec.segments is None and (spec.include_interior or np.any(thickness)):
            keep = _single_owners(faces, stiffness, contact)
            if not np.all(keep):
                conn, parent_block, parent_local = conn[keep], parent_block[keep], parent_local[keep]
                area, thickness, stiffness, gap = area[keep], thickness[keep], stiffness[keep], gap[keep]
                depth = depth[keep]
        # Constant gap uses the mean full shell thickness, never an additive offset.
        shells = thickness[thickness > 0]
        default = min(2.0 * shells.mean(), 0.5 * shortest) if len(shells) else 0.1 * shortest
        gap.fill(contact.gap_min or default)
    return ExtractedSurface(conn, parent_block, parent_local, area, thickness, stiffness, gap, depth)


def secondary_geometry(
    model: Model, spec: PenaltyContact, blocks: Sequence[ElementBlock],
    *, coordinates: np.ndarray | None = None,
) -> ExtractedSurface | None:
    """Find the facets contributing secondary nodal thickness and orientation.

    A standalone node group does not imply a second traversal. Exclude unrelated
    elements before extracting its incident exterior, including on mixed models.
    """
    if spec.self_contact or spec.secondary_surface is not None:
        selection = spec.surface if spec.self_contact else spec.secondary_surface
        return extract_surface(model, selection, blocks=blocks, contact=spec, coordinates=coordinates)
    if coordinates is None:
        coordinates = model.nodes
    incident = np.zeros(model.num_nodes, dtype=bool)
    incident[spec.slave_nodes] = True
    selection = ContactSurfaceSpec()
    faces = _select_faces(blocks, selection, spec, incident=incident, nodes=coordinates)
    return _geometry(model, blocks, selection, spec, faces, coordinates) if len(faces) else None


def _validate_incidence(
    blocks: Sequence[ElementBlock], nodes: np.ndarray, num_nodes: int,
    surface: ExtractedSurface | None, *, paired: bool, deletion: bool, links: SpringLinks | None = None,
) -> None:
    """Reject missing nodal producers even when the selected skin looks valid.

    OpenCourant starter/source/interfaces/inter3d1/i24sti3.F:176-265 and
    i25sti3.F:209-316 include incident shells and line sections in nodal gaps.
    Shell refresh can use the facet CSR only if every incident shell is selected
    and no solid can keep a detached vertex live (engine/source/interfaces/interf/
    chkstfn3.F:679-713 and check_nodal_state.F:79-100).
    """
    selected = np.zeros(num_nodes, dtype=bool)
    selected[nodes] = True
    attached = np.zeros(num_nodes, dtype=bool) if paired else None
    for b, block in enumerate(blocks):
        if block.elem_type in ("hex8", "tet4") and not (paired or deletion):
            continue
        incident = np.flatnonzero(selected[block.conn].any(axis=1))
        if not len(incident):
            continue
        if links is not None and b == links.block and np.isin(incident, links.local).all():
            continue
        if block.elem_type in ("shell4", "tri3"):
            if surface is None or not np.isin(
                incident, surface.parent_local[surface.parent_block == b],
            ).all():
                raise ValueError("Symmetric contact node has an unselected incident shell")
        elif block.elem_type not in ("hex8", "tet4"):
            raise ValueError(f"Symmetric contact does not support incident {block.elem_type} elements")
        elif deletion:
            raise ValueError("Symmetric contact deletion supports only single-parent shells")
        if paired:
            attached[block.conn[incident]] = True
    if paired and not attached[nodes].all():
        raise ValueError("Pair stiffness requires each secondary node to have an incident surface element")


def secondary_stiffness(
    model: Model, spec: PenaltyContact, blocks: Sequence[ElementBlock],
    *, coordinates: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble the equivalent nodal stiffness of a resolved traversal.

    OpenCourant starter/source/elements/solid/solide/sbulk3.F:90-101,126-145,
    elements/shell/coque/cinmas.F:1744-1753, elements/sh3n/coque3n/c3inmas.F:1554-1562,
    elements/initia/spmd_msin.F:237-244,434-442,630-636 and initia.F:1771.
    interfaces/inter3d1/asstifi.F:46-50 combines the volume-weighted bulk
    term with mean E*t. interfaces/interf1/inintr1.F:86-97 dispatches to
    interfaces/inter3d1/i24stslav.F:60-68 and i25stslav.F:54-62 for scaling.
    """
    nodes = spec.slave_nodes
    if spec.stiffness_mode < 2:
        return np.ones(len(nodes))

    stiffness = _nodal_stiffness(model, nodes, blocks, coordinates=coordinates)
    stiffness *= spec.stiffness_scale
    if not np.all(np.isfinite(stiffness) & (stiffness > 0)):
        raise ValueError("Secondary nodal stiffness must be positive and finite")
    return stiffness


def _nodal_stiffness(
    model: Model, nodes: np.ndarray, blocks: Sequence[ElementBlock],
    *, coordinates: np.ndarray | None = None,
) -> np.ndarray:
    """Unscaled STIFINT for distinct nodes, starter/source/interfaces/inter3d1/asstifi.F."""
    # All incident elements contribute, even if no face reaches the exterior.
    # Use true tet volume here, not the collapsed-brick VOLINT segment volume.
    index = np.full(model.num_nodes, -1, dtype=np.int32)
    index[nodes] = np.arange(len(nodes), dtype=np.int32)
    volume, bulk_volume, et, count = np.zeros((4, len(nodes)))
    for block in blocks:
        for start in range(0, len(block.conn), 65536):
            rows = slice(start, start + 65536)
            local = index[block.conn[rows]]
            incident = np.flatnonzero((local >= 0).any(axis=1))
            part_ids = block.part_ids[rows][incident]
            for pid in np.unique(part_ids):
                selected = incident[part_ids == pid]
                part = model.parts[pid]
                material = block.materials[part.material_id]
                element, corner = np.nonzero(local[selected] >= 0)
                node = local[selected[element], corner]
                if block.elem_type in ("hex8", "tet4"):
                    if coordinates is None:
                        coordinates = model.nodes
                    share = _solid_volume(coordinates[block.conn[rows][selected]]) / local.shape[1]
                    if not np.all(np.isfinite(share) & (share > 0)):
                        raise ValueError("Contact stiffness requires positive signed solid volume")
                    np.add.at(volume, node, share[element])
                    bulk = material.contact_bulk_modulus()
                    if not np.isfinite(bulk) or bulk <= 0:
                        raise ValueError("Solid contact bulk modulus must be positive and finite")
                    np.add.at(bulk_volume, node, bulk * share[element])
                else:
                    prop = block.properties[part.property_id]
                    np.add.at(et, node, material.contact_young_modulus() * (2 * prop.contact_half_thickness()))
                    np.add.at(count, node, 1.)
    stiffness = bulk_volume / np.maximum(1.e-30, volume) * np.cbrt(2 * volume)
    stiffness += et / np.maximum(1., count)
    return stiffness


@dataclass(frozen=True)
class ContactDirection:
    """Reference geometry for one traversal, shared with its reverse during setup."""

    spec: PenaltyContact
    main: ExtractedSurface
    secondary: ExtractedSurface | None
    pair_exclusions: tuple[np.ndarray, np.ndarray] | None = None
    fully_excluded: bool = False
    spring_owners: tuple[int, np.ndarray] | None = None


def _tied_exclusions(
    direction: ContactDirection, blocks: Sequence[ElementBlock], count: int,
    secondary: np.ndarray, main: np.ndarray,
) -> ContactDirection:
    """Filter tied pairs without changing the incidence used for opposition and normals.

    OpenCourant starter/source/interfaces/inter3d1/i7remnode.F:985-1015,1294-1337
    links every corner, even at zero interpolation weight. The edge analogue
    (starter/source/interfaces/int25/i25remlin.F:719-790) has no eligible links
    for solid-only ties because only shell parents generate free edges.
    """
    data, nodes = direction.main, direction.spec.slave_nodes
    dependent = np.zeros(count + 1, dtype=bool)  # padding -1 remains false
    dependent[secondary] = True
    dependent_faces = dependent[data.conn].any(axis=1)
    if not dependent[nodes].any() and not dependent_faces.any():
        return direction

    # Join the two orientations of the tie graph with direct facet incidence.
    # Parent exclusions also include opposite solid vertices, which must not
    # propagate through a tie. Flat int64 keys keep duplicates out of the CSR.
    row, col = np.nonzero(main >= 0)
    a, b = secondary[row], main[row, col]
    source, target = np.concatenate((a, b)), np.concatenate((b, a))
    ptr, ids = data.node_to_segments(count)
    degree = ptr[target + 1] - ptr[target]
    starts = np.cumsum(degree) - degree
    slots = np.arange(degree.sum(), dtype=np.int64) + np.repeat(ptr[target] - starts, degree)
    size = len(data.conn)
    keys = np.repeat(source.astype(np.int64), degree) * size + ids[slots]
    ptr, ids = data.exclusion_csr(blocks, count)
    parent = np.repeat(np.arange(count, dtype=np.int64), np.diff(ptr)) * size + ids
    source, facet = np.divmod(np.union1d(parent, keys), size)
    ptr = np.empty(count + 1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(np.bincount(source, minlength=count), out=ptr[1:])

    # A distinct penalty load on a dependent DOF would need a second force,
    # damping and stiffness transfer before the sweep. Prove every such pair
    # is excluded, without enumerating the full node x facet product.
    touched = nodes[dependent[nodes]]
    active = np.zeros(count, dtype=bool)
    active[nodes] = True
    covered = np.bincount(facet[active[source]], minlength=size)
    if (np.any(ptr[touched + 1] - ptr[touched] != size)
            or np.any(covered[dependent_faces] != len(nodes))):
        raise ValueError("Unsupported penalty overlap on a dependent tied node")
    return replace(direction, pair_exclusions=(ptr, facet.astype(np.int32)),
                   fully_excluded=bool(np.all(covered == len(nodes))))


def contact_directions(
    model: Model, spec: PenaltyContact, blocks: Sequence[ElementBlock],
) -> tuple[PenaltyContact, ...]:
    """Resolve traversal memberships without retaining the reference surfaces."""
    if not spec.symmetric:
        return (spec,)
    return tuple(d.spec for d in resolve_contact_directions(model, spec, blocks, model.nodes))


def _validate_spring_ownership(
    model: Model, blocks: Sequence[ElementBlock], links: SpringLinks,
    skins: tuple[ExtractedSurface, ExtractedSurface],
) -> None:
    """Keep each attachment under one contact law, also during preflight."""
    ids = blocks[links.block].elem_ids[links.local]
    claimed = np.zeros(len(ids), dtype=bool)
    for other in model.contacts:
        if other.edge_contact:
            continue  # Shell edges cannot own a solid face.
        if other.symmetric:
            # Incidence validation already rejects unlisted incident springs.
            if other.spring_exclusion_ids is not None:
                overlap = np.isin(ids, other.spring_exclusion_ids)
                if (claimed & overlap).any():
                    raise ValueError("Duplicate spring exclusion across contact interfaces")
                claimed |= overlap
            continue
        # A one-way interface has no spring incidence check. Match endpoints
        # in either order, independent of facet winding or set selection.
        attached = np.isin(links.endpoints, other.slave_nodes)
        if attached.any():
            partners = links.endpoints[:, ::-1][attached]
            faces = _select_faces(blocks, other.surface, other)
            if np.isin(faces[:, :4], partners).any():
                raise ValueError("Additional contact overlaps a spring exclusion")
            # A triangle can cover the opposite half of a managed quad yet
            # omit the very corner that identifies the partner. Compare the
            # remaining three vertices independently of cyclic order.
            triangles = faces[faces[:, 3] < 0, :3]
            if len(triangles):
                for skin in skins:
                    quads = skin.conn[skin.conn[:, 3] >= 0]
                    attached_corner = np.isin(quads, partners)
                    single = attached_corner.sum(axis=1) == 1
                    opposite = quads[single][~attached_corner[single]].reshape(-1, 3)
                    if not len(opposite):
                        continue
                    keys = np.sort(np.vstack((triangles, opposite)), axis=1)
                    _, inverse = np.unique(keys, axis=0, return_inverse=True)
                    requested, protected = np.split(inverse.ravel(), [len(triangles)])
                    if np.isin(requested, protected).any():
                        raise ValueError("Additional contact overlaps a spring exclusion")


def resolve_contact_directions(
    model: Model, spec: PenaltyContact, blocks: Sequence[ElementBlock], coordinates: np.ndarray,
) -> tuple[ContactDirection, ...]:
    """Resolve one traversal per admitted side of a physical interface.

    A two-surface traversal contains only secondary nodes of one set and
    main facets of the other, so membership is constant over each launch.
    """
    main = extract_surface(model, spec.surface, blocks=blocks, contact=spec, coordinates=coordinates)
    if not spec.symmetric:
        return (ContactDirection(spec, main, None),)
    secondary = main if spec.self_contact else secondary_geometry(model, spec, blocks, coordinates=coordinates)
    if spec.self_contact or spec.secondary_surface is not None:
        nodes = secondary.node_indices
        if len(spec.slave_nodes) and not np.array_equal(np.sort(spec.slave_nodes), nodes):
            raise ValueError("Explicit slave nodes disagree with the selected secondary surface")
        spec = replace(spec, slave_nodes=nodes)
    links = None
    if spec.spring_exclusion_ids is not None:
        links = resolve_spring_links(model, blocks, spec.spring_exclusion_ids, main, secondary, coordinates)
        _validate_spring_ownership(model, blocks, links, (main, secondary))
    _validate_incidence(blocks, spec.slave_nodes, model.num_nodes, secondary,
                        paired=spec.stiffness_mode >= 2, deletion=spec.delete_segments_on_fail, links=links)
    if model.ties:
        if spec.exclude_tied_pairs is not True:
            raise ValueError("Symmetric contact with ties requires exclude_tied_pairs=True")
        mapping = model.build_tied_mapping()

    def filtered(direction: ContactDirection) -> ContactDirection:
        if links is not None:
            ptr, ids, owners = links.exclusions(direction.main, model.num_nodes)
            return replace(direction, pair_exclusions=(ptr, ids), spring_owners=(links.block, owners))
        if not model.ties:
            return direction
        return _tied_exclusions(direction, blocks, model.num_nodes, mapping.secondary, mapping.main)

    forward = filtered(ContactDirection(spec, main, secondary))
    if spec.self_contact:
        return (forward,)
    main_nodes = main.node_indices
    if np.isin(spec.slave_nodes, main_nodes).any():
        raise ValueError("Symmetric contact requires disjoint sets, overlapping nodes are unsupported")
    _validate_incidence(blocks, main_nodes, model.num_nodes, main,
                        paired=spec.secondary_surface is not None and spec.stiffness_mode >= 2,
                        deletion=spec.delete_segments_on_fail, links=links)
    if spec.secondary_surface is None:
        return (forward,)
    # Gap limits belong to traversal roles (i24sti3.F:262-265,731-766 and
    # i25sti3.F:309-316,1218), so only the selected geometry changes sides.
    reverse = replace(spec, surface=spec.secondary_surface, secondary_surface=spec.surface,
                      slave_nodes=main_nodes)
    keep = i24s1s2 if spec.formulation == "offset_surface_linear" else i25s1s2
    backward = filtered(ContactDirection(reverse, secondary, main))
    return tuple(direction for direction, on_first in ((forward, False), (backward, True))
                 if keep(on_first, not on_first, not on_first, on_first))
