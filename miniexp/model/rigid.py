# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant starter/source/constraints/general/rbody/inirby.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Disjoint 3D bodies with a massless reference relocated to the centroid."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

from .contact import PenaltyContact, extract_surface
from .entities import _check_int32_id, _validate_node_indices
from .motion import RequestError

if TYPE_CHECKING:
    from .core import Model


@dataclass(frozen=True)
class RigidBody:
    """Local node indices. The reference is independent of the mass carriers."""

    body_id: int
    reference: int
    node_indices: np.ndarray


def _check_constraints(model: Model, body: RigidBody) -> None:
    ref, members = body.reference, body.node_indices
    fixed = np.zeros(6, dtype=bool)
    for bc in model.bcs:
        if np.intersect1d(bc.node_indices, members).size:
            raise ValueError("BCS on a dependent rigid node")
        if ref in bc.node_indices:
            axes = np.array((bc.fix_x, bc.fix_y, bc.fix_z, bc.fix_rx, bc.fix_ry, bc.fix_rz))
            if np.count_nonzero(bc.node_indices == ref) > 1 or np.any(fixed & axes):
                raise ValueError("duplicate constraint on a rigid reference")
            fixed |= axes
    if fixed[3:].any() and not fixed[3:].all():
        raise ValueError("rigid rotation must be entirely free or entirely fixed")
    driven = np.zeros(3, dtype=bool)
    for spec in model.motions:
        if np.intersect1d(spec.node_indices, members).size:
            raise ValueError("motion on a dependent rigid node")
        if ref in spec.node_indices:
            driven[spec.axis] = True
    if not fixed[3:].all() and (fixed[:3].any() or driven.any()):
        raise ValueError("reference translations require all rotations fixed")
    for iv in model.initial_velocities:
        if np.intersect1d(iv.node_indices, members).size:
            raise ValueError("initial velocity must select the rigid reference")
        if ref in iv.node_indices and np.any(fixed & np.array([iv.vx, iv.vy, iv.vz, iv.wx, iv.wy, iv.wz], bool)):
            raise ValueError("initial velocity conflicts with fixed rigid axes")
    if model.contacts and (not fixed[3:].all() or not (fixed[:3] | driven).all() or driven.sum() > 1):
        raise ValueError("reference-gap contact tool requires fixed rotations and at most one driven axis, all others fixed")


def validate_rigid_bodies(model: Model) -> None:
    if not model.rigid_bodies:
        return
    if model.ties or model.rigid_walls or model.failures or any(
        model._resolve_material_failure(m) is not None for m in model.materials.values()
    ) or any(p.has_deletion_limits for p in model.properties.values()):
        raise ValueError("RigidBody does not support ties, walls or element failure")
    if model.contacts and len(model.rigid_bodies) != 1:
        raise ValueError("reference-gap contact supports one rigid tool")
    owner = np.zeros(model.num_nodes, dtype=np.int32)
    ids = set()
    refs = set()
    for i, body in enumerate(model.rigid_bodies):
        try:
            bid = _check_int32_id(body.body_id, "body_id")
            ref = _check_int32_id(body.reference, "reference")
            members = body.node_indices
            _validate_node_indices(members, model.num_nodes, "RigidBody")
            if bid <= 0 or bid in ids:
                raise ValueError("expected unique positive rigid body ID")
            if ref < 0 or ref >= model.num_nodes or ref in members:
                raise ValueError("invalid or dependent reference node")
            if members.size < 3 or np.unique(members).size != members.size:
                raise ValueError("expected at least three distinct members without duplicates")
            if owner[ref] or owner[members].any() or refs.intersection(members) or ref in refs:
                raise ValueError("overlapping rigid bodies")
            ids.add(bid)
            refs.add(ref)
            owner[members] = bid
            _check_constraints(model, body)
        except ValueError as exc:
            raise RequestError("rigid body", i, str(exc)) from exc

    for mesh in model.element_meshes:
        attached = owner[mesh.conn]
        for i, body in enumerate(model.rigid_bodies):
            if body.reference in mesh.conn:
                raise RequestError("rigid body", i, "RigidBody reference must be isolated from elements")
        if attached.any() and (mesh.elem_type != "hex8" or (attached != attached[:, :1]).any()):
            i = next(i for i, spec in enumerate(model.rigid_bodies) if spec.body_id in attached)
            raise RequestError("rigid body", i, "RigidBody requires complete hex8 elements with no shared deformable nodes")
    for mass in model.point_masses:
        if refs.intersection(mass.node_indices):
            i = next(i for i, body in enumerate(model.rigid_bodies) if body.reference in mass.node_indices)
            raise RequestError("rigid body", i, "RigidBody reference must be massless")
    for contact in model.contacts:
        if (not isinstance(contact, PenaltyContact) or contact.symmetric or contact.self_contact
                or contact.formulation != "reference_gap" or contact.friction_coeff or contact.vis_t
                or contact.edge_contact or not contact.slave_nodes.size
                or not owner[contact.slave_nodes].all()):
            raise ValueError("RigidBody supports frictionless reference-gap contact with rigid secondary nodes only")
        main = extract_surface(model, contact.surface).node_indices
        if owner[main].any() or refs.intersection(main):
            raise ValueError("RigidBody cannot own reference-gap contact main nodes")
    if model.contacts:
        for spec in model.motions:
            if not refs.issuperset(spec.node_indices):
                raise ValueError("reference-gap contact motion requires rigid reference")
        for request in model.node_histories:
            if any(f.startswith("reaction_") for f in request.fields) and not refs.issuperset(request.node_indices):
                raise ValueError("reference-gap contact reactions require rigid reference")


def minimum_solid_scales(model: Model, coordinates: np.ndarray) -> np.ndarray:
    """Tightest physical length at the eight quadrature points per rigid group.

    Use the same natural-coordinate gradients as
    miniexp/elements/_hex8_kernels.py:compute_vol_and_b. A length threshold
    tied only to tool radius misses thin, remote cells in a massive assembly.
    """
    signs = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    owner = np.full(model.num_nodes, -1, np.int32)
    for i, body in enumerate(model.rigid_bodies):
        owner[body.node_indices] = i
    scale = np.full(len(model.rigid_bodies), np.inf)
    for mesh in model.element_meshes:
        if mesh.elem_type != "hex8":
            continue
        for first in range(0, len(mesh.conn), 2048):
            rows = mesh.conn[first:first + 2048]
            bodies = owner[rows[:, 0]]
            rigid = bodies >= 0
            if not rigid.any():
                continue
            points = coordinates[rows[rigid]]
            local = points - points[:, :1]
            for gp in signs / np.sqrt(3.):
                factor = 1. + signs * gp
                gradient = signs * np.roll(factor, 1, axis=1) * np.roll(factor, -1, axis=1) / 8.
                jac = local.transpose(0, 2, 1) @ gradient
                minimum = np.linalg.svd(jac, compute_uv=False)[:, -1]
                if np.any(np.linalg.det(jac) <= 0.) or not np.isfinite(minimum).all():
                    raise ValueError("Invalid rigid solid geometry")
                np.minimum.at(scale, bodies[rigid], minimum)
    return scale


def mass_properties(nodes: np.ndarray, masses: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute lumped mass, centroid and full inertia via the parallel axis theorem."""
    total = float(np.sum(masses))
    if not np.all(masses > 0.) or not np.isfinite(total):
        raise ValueError("RigidBody members require finite positive assembled masses")
    local = nodes - nodes[0]
    offset = (masses / total) @ local
    # Recenter on the nearest particle. Compensated first moments keep an
    # exactly central particle central under symmetric cancellation. Small
    # real arms still contribute to geometry and the full inertia tensor.
    anchor = nodes[np.argmin(np.linalg.norm(local - offset, axis=1))]
    local = nodes - anchor
    offset = np.array([math.fsum(column) for column in (local * (masses / total)[:, None]).T])
    center = anchor + offset
    # Form arms before restoring the large global origin. Otherwise a
    # rounded-away centroid offset introduces a fictitious parallel-axis term.
    arms = local - offset
    second = (arms.T * masses) @ arms
    inertia = np.trace(second) * np.eye(3) - second
    if not np.isfinite(inertia).all():
        raise ValueError("RigidBody has non-finite inertia")
    principal = np.linalg.eigvalsh(inertia)
    # Ispher=2 can modify near-singular principal values in inirby.F.
    if principal[0] <= 0.001 * principal[-1]:
        raise ValueError("RigidBody singular or near-singular inertia")
    return total, center, inertia, arms
