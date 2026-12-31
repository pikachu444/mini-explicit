# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derived from OpenCourant (OpenRadioss), copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Permanent solid or shell constraints in the reference configuration.

OpenCourant starter/source/interfaces/inter3d1/i2buc1.F, i2dst3.F, i2tid3.F,
starter/source/interfaces/inter3d1/i7lin3.F
and engine/source/interfaces/interf/i2for3.F, i2vit3.F. For non-extrapolated coordinates
the mass and force shape functions coincide. Triangles collapse corners 3 and 4.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .contact import ContactSurfaceSpec, _nodal_stiffness, _select_faces, _solid_volume
from .entities import ElementBlock, _as_checked_int32, _check_int32_id, _validate_node_indices

if TYPE_CHECKING:
    from .core import Model


@dataclass(frozen=True)
class TiePenalty:
    """Spotflag 25 dimensionless Stfac, Visc and Istf after default resolution."""

    stiffness_scale: float = 1.
    damping_ratio: float = .05
    stiffness_mode: int = 2

    def __post_init__(self) -> None:
        for field, name in (("stiffness_scale", "Stfac"), ("damping_ratio", "Visc")):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"TYPE2 penalty {name} must be a real number")
            try:
                value = float(value)
            except OverflowError as exc:
                raise ValueError(f"TYPE2 penalty {name} outside float64 range") from exc
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"TYPE2 penalty {name} must be positive and finite")
            object.__setattr__(self, field, value)
        if _check_int32_id(self.stiffness_mode, "TYPE2 Istf") not in range(1, 6):
            raise ValueError("TYPE2 penalty Istf must be in 1..5")


@dataclass(frozen=True)
class TiedContact:
    """Tie solid translations at zero offset or six shell degrees of freedom.

    Node indices are zero-based. The search length is in working units, with
    zero selecting the RMS edge length. Shell offsets require a strictly
    larger explicit length. Penalty ties require zero-offset hex8 faces
    and allow relative velocity. No extrapolation or release is allowed.
    """

    secondary_nodes: Sequence[int]
    main: ContactSurfaceSpec
    dsearch: float = 0.0
    interface_id: int | None = None
    penalty: TiePenalty | None = None

    def __post_init__(self) -> None:
        ids = _as_checked_int32(self.secondary_nodes, "Tied secondary")
        if ids.ndim != 1 or not ids.size or ids.min() < 0 or len(np.unique(ids)) != len(ids):
            raise ValueError("Tied secondary requires a nonempty vector of distinct node indices")
        if not isinstance(self.main, ContactSurfaceSpec) or self.main.segments is None:
            raise ValueError("Tied contact requires explicit main segments")
        if (isinstance(self.dsearch, bool) or not isinstance(self.dsearch, Real)
                or not math.isfinite(self.dsearch) or self.dsearch < 0):
            raise ValueError("Tied dsearch must be a finite nonnegative length")
        if self.interface_id is not None and _check_int32_id(self.interface_id, "interface_id") <= 0:
            raise ValueError("Tied interface ID must be positive")
        if self.penalty is not None and not isinstance(self.penalty, TiePenalty):
            raise ValueError("Tied penalty must be a TiePenalty")
        ids.setflags(write=False)
        object.__setattr__(self, "secondary_nodes", ids)


@dataclass(frozen=True)
class TiedMapping:
    """One row per permanent constraint, ordered by interface then node.

    Facet IDs are one-based within the input surface. Parent block and local
    indices are zero-based. A triangle ends in (-1, zero weight). Offsets are
    initial global radius vectors from the projected point to the secondary.
    """

    secondary: np.ndarray
    main: np.ndarray
    weights: np.ndarray
    facet_ids: np.ndarray
    st: np.ndarray
    parent_block: np.ndarray
    parent_local: np.ndarray
    initial_position: np.ndarray
    search_lengths: np.ndarray
    rotational: bool
    offsets: np.ndarray
    shell_cells: np.ndarray
    penalty_stiffness: np.ndarray | None = None  # force / length
    penalty_viscosity: np.ndarray | None = None  # dimensionless Visc, before mass assembly

    @property
    def mass_weights(self) -> np.ndarray | None:
        return self.weights if self.penalty_stiffness is None else None


# Allow roundoff in a local affine solve, never a mesh-scale capture gap.
_EPS = 64 * np.finfo(np.float64).eps


def validate_shell_corners(cells_xyz: np.ndarray) -> None:
    """Check every signed corner Jacobian against the independent diagonal normal."""
    normal = np.cross(cells_xyz[:, 2] - cells_xyz[:, 0], cells_xyz[:, 3] - cells_xyz[:, 1])
    for k in range(4):
        a = cells_xyz[:, (k + 1) % 4] - cells_xyz[:, k]
        b = cells_xyz[:, k - 1] - cells_xyz[:, k]
        signed = np.einsum("ij,ij->i", np.cross(a, b), normal)
        if not np.all(np.isfinite(signed) & (signed > 0)):
            raise ValueError("Tied shell corner has collapsed or inverted")


def _exterior(
    model: Model, blocks: list[ElementBlock], secondary: np.ndarray, xyz: np.ndarray,
) -> tuple[dict[tuple[int, ...], np.ndarray], np.ndarray]:
    incident = np.zeros(model.num_nodes, dtype=bool)
    incident[secondary] = True
    for tie in model.ties:
        tie.main.validate(model)
        conn = tie.main.segments
        incident[conn[conn >= 0]] = True
    solid = False
    shells = []
    for block in blocks:
        if block.failure_type is not None:
            raise ValueError("Tied contact does not support element deletion")
        local = np.flatnonzero(incident[block.conn].any(axis=1))
        if not local.size:
            continue
        if block.elem_type == "shell4" and block.has_rotational_dofs:
            shells.append(block.conn[local])
            for start in range(0, len(local), 65536):
                validate_shell_corners(xyz[shells[-1][start:start + 65536]])
            continue
        if block.elem_type not in ("hex8", "tet4"):
            raise ValueError("Tied nodes require 3-DOF solids or shell4 elements")
        solid = True
        for start in range(0, len(local), 65536):
            cells = xyz[block.conn[local[start:start + 65536]]]
            if block.elem_type == "hex8":
                # Center volume may stay positive with a vanished edge.
                # Check both four-node rings and their four connecting edges
                # exactly, within each cell, before any precision conversion.
                rings = cells.reshape(-1, 2, 4, 3)
                if (np.any(np.all(rings[:, 0] == rings[:, 1], axis=-1))
                        or np.any(np.all(rings == np.roll(rings, 1, axis=2), axis=-1))):
                    raise ValueError("Tied parent has a zero-length hex8 edge")
            volume = _solid_volume(cells)
            if not np.all(np.isfinite(volume) & (volume > 0)):
                raise ValueError("Tied parent requires positive signed volume")
    if shells and solid:
        raise ValueError("Unsupported mixed solid and shell ties")
    if shells and model.contacts:
        raise ValueError("Rotational tied contact cannot overlap a penalty interface")
    faces = _select_faces(blocks, ContactSurfaceSpec(), None, incident=incident)
    if not np.isin(secondary, faces[:, :4]).all():
        raise ValueError("Tied secondary must belong to a supported exterior")
    owners = {tuple(sorted(face[:4])): face for face in faces}
    if len(owners) != len(faces):
        raise ValueError("Ambiguous tied surface parent")
    return owners, np.vstack(shells) if shells else np.empty((0, 4), dtype=np.int32)


def _project(delta: np.ndarray, basis: np.ndarray, triangle: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """Affine inverse of the centroid fan, exact on triangles and parallelograms."""
    uv, _, rank, _ = np.linalg.lstsq(basis, delta, rcond=None)
    if rank != 2:
        raise ValueError("Degenerate tied main face")
    if np.max(np.abs(delta - basis @ uv)) > _EPS * np.max(np.abs(basis)):
        return None
    if np.any(uv < -_EPS) or np.any(uv > 1 + _EPS):
        return None
    # Remove only solve roundoff at corners. A nominally zero weight must
    # not couple a remote velocity or a very large mass across a shared edge.
    uv[np.abs(uv) <= _EPS] = 0.
    uv[np.abs(uv - 1) <= _EPS] = 1.
    u, v = uv
    if triangle:
        if u + v > 1 + _EPS:
            return None
        a = 1 - u - v
        w = np.array([0. if a <= _EPS else a, u, v, 0.])
        s = (w[1] - w[0]) / (w[0] + w[1]) if v < 1 - _EPS else 0.
    else:
        w = np.array([(1-u)*(1-v), u*(1-v), u*v, (1-u)*v])
        s = 2*u - 1
    return w / w.sum(), np.array([s, 2*v - 1])


def _boundary_distance(point: np.ndarray, vertices: np.ndarray, edge: np.ndarray) -> float:
    """I2BAR3/I7LIN3 rank outside projections by distance to the finite perimeter."""
    delta = vertices - point
    fraction = np.einsum("ij,ij->i", delta, edge) / np.einsum("ij,ij->i", edge, edge)
    nearest = delta - np.clip(fraction, 0., 1.)[:, None] * edge
    distances = np.linalg.norm(nearest, axis=1)
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite tied shell boundary distance")
    return float(distances.min())


def _map_surface(
    tie: TiedContact, out: TiedMapping, start: int, xyz: np.ndarray,
    owners: dict[tuple[int, ...], np.ndarray],
) -> None:
    conn = tie.main.segments
    corners = conn.copy()
    triangle = corners[:, 3] < 0
    corners[triangle, 3] = corners[triangle, 2]
    x = xyz[corners]
    edge = x - np.roll(x, 1, axis=1)
    # I2BUC1 counts the repeated triangle corner as a zero-length fourth edge.
    distance = float(tie.dsearch or np.sqrt(np.mean(np.sum(edge**2, axis=2))))
    if not math.isfinite(distance * distance) or distance * distance == 0:
        raise ValueError("Tied dsearch squared outside representable range")
    basis = np.stack((x[:, 1] - x[:, 0], x[:, 3] - x[:, 0]), axis=-1)
    tol = _EPS * np.max(np.abs(basis), axis=(1, 2))
    skew = (x[:, 2] - x[:, 1]) - basis[:, :, 1]
    if np.any(~triangle & (np.max(np.abs(skew), axis=1) > tol)):
        raise ValueError("Tied main quads must be planar parallelograms")
    if not np.isfinite(basis).all() or np.any(np.linalg.matrix_rank(basis) != 2):
        raise ValueError("Degenerate tied main face")
    parents = []
    for row in conn:
        face = owners.get(tuple(sorted(row)))
        if face is None or face[6] != int(out.rotational):
            raise ValueError("Tied main face requires a single compatible exterior parent")
        if row[3] >= 0 and face[(list(face[:4]).index(row[0])+2) % 4] != row[2]:
            raise ValueError("Tied main quad must follow parent perimeter")
        parents.append(face[4:6])
    # Only shells with an explicit search length admit normal offsets.
    # Project in the local affine plane without extending the face perimeter.
    margin = tol[:, None]
    if out.rotational:
        normal = np.cross(basis[:, :, 0], basis[:, :, 1])
        length = np.linalg.norm(normal, axis=1)
        if not np.all(np.isfinite(length) & (length > 0)):
            raise ValueError("Degenerate tied shell normal")
        normal /= length[:, None]
        # Include edge and corner candidates even when their normal foot
        # is outside. An unsupported winner must not expose a farther face.
        margin = margin + tie.dsearch
    lo, hi = x.min(axis=1) - margin, x.max(axis=1) + margin
    for i, node in enumerate(tie.secondary_nodes, start):
        point = xyz[node]
        selected = None
        nearest_outside = math.inf
        for j in np.flatnonzero(np.all((lo <= point) & (point <= hi), axis=1)):
            delta = point - x[j, 0]
            if out.rotational:
                gap = np.dot(delta, normal[j])
                if abs(gap) <= tol[j]:
                    gap = 0.
                # A rigid rotation can round a boundary point just inside.
                # Require positive clearance beyond local projection roundoff.
                elif tie.dsearch - abs(gap) <= max(tol[j], _EPS * abs(gap)):
                    continue
                offset = gap * normal[j]
                delta -= offset
            result = _project(delta, basis[j], triangle[j])
            if result is None:
                if out.rotational and tie.dsearch:
                    nearest_outside = min(nearest_outside, _boundary_distance(point, x[j], edge[j]))
                continue
            weights, st = result
            support = {n: w for n, w in zip(conn[j], weights) if w > _EPS}
            if selected is not None:
                # INIEND and I2FOR25 use all four corners, including those
                # with H=0, for stiffness, damping and moment equilibrium.
                if tie.penalty is not None:
                    raise ValueError(f"Ambiguous penalty tie facet for secondary index {node}")
                if support.keys() != selected.keys() or any(abs(w - selected[n]) > _EPS for n, w in support.items()):
                    raise ValueError(f"Ambiguous tied projection for secondary index {node}")
                # Equivalent edge or corner. I2DST3 prefers smaller max(|S|, |T|).
                if np.max(np.abs(st)) >= np.max(np.abs(out.st[i])):
                    continue
            selected = support
            out.main[i], out.weights[i], out.st[i] = conn[j], weights, st
            out.parent_block[i], out.parent_local[i] = parents[j]
            out.facet_ids[i] = j + 1
            out.search_lengths[i] = distance
            if out.rotational:
                out.offsets[i] = offset
        if selected is None:
            if out.rotational:
                raise ValueError(f"No tied shell projection within explicit dsearch for secondary index {node}")
            raise ValueError(f"No zero-offset tied projection for secondary index {node}")
        # On exact distance ties I2DST3 prefers smaller max(|S|, |T|),
        # so an in-face point wins over an extrapolated one.
        if nearest_outside < np.linalg.norm(out.offsets[i]):
            raise ValueError(f"Nearest tied projection requires extrapolation for secondary index {node}")


def _check_sides(out: TiedMapping, blocks: list[ElementBlock], xyz: np.ndarray) -> None:
    """All secondary incident cells must lie outside the selected main plane."""
    origin = xyz[out.main[:, 0]]
    normal = np.cross(xyz[out.main[:, 1]] - origin, xyz[out.main[:, 2]] - origin)
    length = np.linalg.norm(normal, axis=1)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError("Degenerate tied face normal")
    normal /= length[:, None]
    index = np.full(len(xyz), -1, dtype=np.int32)
    index[out.secondary] = np.arange(len(out.secondary))
    for b, block in enumerate(blocks):
        rows = np.flatnonzero(out.parent_block == b)
        if rows.size:
            cell = block.conn[out.parent_local[rows]]
            inward = (xyz[cell] - origin[rows, None]).mean(axis=1)
            sign = np.sign(np.sum(inward * normal[rows], axis=1))
            if np.any(sign == 0):
                raise ValueError("Degenerate tied parent orientation")
            normal[rows] *= -sign[:, None]
    for block in blocks:
        element, corner = np.nonzero(index[block.conn] >= 0)
        for start in range(0, len(element), 65536):
            chunk = slice(start, start + 65536)
            cells = block.conn[element[chunk]]
            rows = index[block.conn[element[chunk], corner[chunk]]]
            delta = xyz[cells] - origin[rows, None]
            side = np.einsum("ijk,ik->ij", delta, normal[rows])
            if np.any(side.min(axis=1) < -_EPS * np.max(np.abs(delta), axis=(1, 2))):
                raise ValueError("Tied secondary solid overlaps the main side")


def _validate_constraints(model: Model, out: TiedMapping) -> None:
    secondary = out.secondary
    main = np.unique(out.main[out.main >= 0])
    if np.intersect1d(secondary, main).size:
        raise ValueError("Tied contact cannot form chains or cycles")
    if out.penalty_stiffness is not None:
        nodes = np.r_[secondary, main]
        for bc in model.bcs:
            if any((bc.fix_x, bc.fix_y, bc.fix_z, bc.fix_rx, bc.fix_ry, bc.fix_rz)) and np.intersect1d(
                bc.node_indices, nodes,
            ).size:
                raise ValueError("TYPE2 penalty cannot have boundary conditions on tied nodes")
        return
    for wall in model.rigid_walls:
        if wall.node_indices is None or np.intersect1d(wall.node_indices, np.r_[secondary, main]).size:
            raise ValueError("Rigid wall overlaps tied nodes")
    velocity = np.zeros((model.num_nodes, 6 if out.rotational else 3))
    for iv in model.initial_velocities:
        if iv.set_trans:
            velocity[iv.node_indices, :3] = iv.vx, iv.vy, iv.vz
        if out.rotational and iv.set_rot:
            velocity[iv.node_indices, 3:] = iv.wx, iv.wy, iv.wz
    for bc in model.bcs:
        fixed = np.array([bc.fix_x, bc.fix_y, bc.fix_z], dtype=bool)
        if out.rotational:
            fixed = np.r_[fixed, bc.fix_rx, bc.fix_ry, bc.fix_rz]
        if any(fixed) and np.intersect1d(bc.node_indices, secondary).size:
            raise ValueError("Boundary condition on tied secondary")
        if velocity[np.intersect1d(bc.node_indices, main)][:, fixed].any():
            raise ValueError("Initial velocity conflicts with tied main boundary condition")
    terms = out.weights[:, :, None] * velocity[np.maximum(out.main, 0)]
    expected = terms.sum(axis=1)
    scale = np.abs(terms).sum(axis=1)
    if out.rotational:
        # I2ROT3 adds omega x r after I2VIT3N. Bound cancellation in each
        # cross-product component by the sum of both absolute products.
        expected[:, :3] += np.cross(expected[:, 3:], out.offsets)
        arm = np.abs(out.offsets)
        spin = scale[:, 3:]
        for j in range(3):
            a, b = (j + 1) % 3, (j + 2) % 3
            scale[:, j] += spin[:, a] * arm[:, b] + spin[:, b] * arm[:, a]
    if np.any(np.abs(velocity[secondary] - expected) > _EPS * scale):
        raise ValueError("Incompatible initial velocity on tied secondary")


def _assemble_penalty(model: Model, blocks: list[ElementBlock], out: TiedMapping) -> None:
    """OpenCourant starter/source/interfaces/inter3d1/iniend.F:229-259.

    Average over all four main corners, including those with zero interpolation
    weight. Apply Stfac once after combining the two unscaled stiffnesses.
    """
    nodes = np.unique(np.r_[out.secondary, out.main.ravel()])
    nodal = _nodal_stiffness(model, nodes, blocks)
    if not np.all(np.isfinite(nodal) & (nodal > 0)):
        raise ValueError("TYPE2 penalty nodal stiffness must be positive and finite")
    main = (nodal[np.searchsorted(nodes, out.main)] * .25).sum(axis=1)
    secondary = nodal[np.searchsorted(nodes, out.secondary)]
    start = 0
    for tie in model.ties:
        penalty = tie.penalty
        rows = slice(start, start + len(tie.secondary_nodes))
        a, b = main[rows], secondary[rows]
        if penalty.stiffness_mode == 1:
            k = a
        elif penalty.stiffness_mode == 2:
            k = .5 * a + .5 * b
        elif penalty.stiffness_mode == 3:
            k = np.maximum(a, b)
        elif penalty.stiffness_mode == 4:
            k = np.minimum(a, b)
        else:
            # ab/(a+b) without overflowing the intermediate product.
            low, high = np.minimum(a, b), np.maximum(a, b)
            k = low / (1. + low / high)
        with np.errstate(over="ignore"):
            out.penalty_stiffness[rows] = k * penalty.stiffness_scale
        out.penalty_viscosity[rows] = penalty.damping_ratio
        start = rows.stop
    if not np.all(np.isfinite(out.penalty_stiffness) & (out.penalty_stiffness > 0)):
        raise ValueError("TYPE2 penalty stiffness must be positive and finite")


def build_tied_mapping(model: Model) -> TiedMapping:
    """Resolve and check the complete constraint graph before device allocation."""
    for tie in model.ties:
        _validate_node_indices(tie.secondary_nodes, model.num_nodes, "Tied secondary")
    secondary = (np.concatenate([tie.secondary_nodes for tie in model.ties]) if model.ties
                 else np.empty(0, dtype=np.int32))
    size = len(secondary)
    if len(np.unique(secondary)) != size:
        raise ValueError("Duplicate tied secondary")
    xyz = model.nodes
    shell_cells = np.empty((0, 4), dtype=np.int32)
    penalty = any(tie.penalty is not None for tie in model.ties)
    if size:
        if penalty and any(tie.penalty is None for tie in model.ties):
            raise ValueError("Cannot mix kinematic and penalty TYPE2 ties")
        if penalty and (model.contacts or model.rigid_walls):
            raise ValueError("TYPE2 penalty does not support other contacts or rigid walls")
        if any(not c.symmetric for c in model.contacts):
            raise ValueError("Tied contact only supports symmetric penalty interfaces")
        blocks = model.build_element_blocks()
        if penalty and any(block.elem_type != "hex8" for block in blocks):
            raise ValueError("TYPE2 penalty requires hex8 elements")
        owners, shell_cells = _exterior(model, blocks, secondary, xyz)
    out = TiedMapping(
        secondary, np.empty((size, 4), np.int32), np.empty((size, 4)), np.empty(size, np.int32),
        np.empty((size, 2)), np.empty(size, np.int32), np.empty(size, np.int32), xyz[secondary], np.empty(size),
        bool(len(shell_cells)), np.zeros((size, 3)), shell_cells,
        np.empty(size) if penalty else None, np.empty(size) if penalty else None,
    )
    if size:
        start = 0
        for tie in model.ties:
            _map_surface(tie, out, start, xyz, owners)
            start += len(tie.secondary_nodes)
        _validate_constraints(model, out)
        if not out.rotational:
            _check_sides(out, blocks, xyz)
        if penalty:
            _assemble_penalty(model, blocks, out)
    return out
