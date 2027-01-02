# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant starter/source/constraints/general/rbody/inirby.F,
# engine/source/constraints/general/rbody/rgbodfp.F, rgbodv.F and rbycor.F.
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Rigid-body assembly following the element and point-mass assembly pass."""

import numpy as np
import warp as wp

from miniexp._rigid_kernels import contact_precision_kernel, rigid_kernels, rotate
from miniexp.model import ElementBlock, Model
from miniexp.model.contact import extract_surface
from miniexp.model.rigid import mass_properties, minimum_solid_scales
from miniexp.precision import Precision


def _contact_resolution(model: Model, blocks: list[ElementBlock], xyz: np.ndarray,
                        prec: Precision) -> tuple[np.ndarray, np.ndarray]:
    """Preserve at least 11 bits across each gap in moving coordinates.

    A pair has two independently rounded endpoints. One ulp on each side
    can otherwise mask the closing distance, even for exact rigid translation.
    Fixed axes only need the initial packing test.
    """
    fixed = np.zeros(model.num_nodes, np.int32)
    for bc in model.bcs:
        fixed[bc.node_indices] |= int(bc.fix_x) | int(bc.fix_y) << 1 | int(bc.fix_z) << 2
    for body in model.rigid_bodies:
        fixed[body.node_indices] = fixed[body.reference]
    selections = []
    limits = []
    for spec in model.contacts:
        main = extract_surface(model, spec.surface, blocks=blocks, contact=spec, coordinates=xyz)
        nodes = np.r_[main.node_indices, spec.slave_nodes]
        axes = 7 ^ fixed[nodes]
        point = xyz[nodes]
        packed = point.astype(prec.np_float).astype(np.float64)
        budget = float(main.gap.min()) / 2048.
        limit = budget / np.finfo(prec.np_float).eps
        # eps*abs(x) bounds one ulp throughout the current binade. Check
        # actual roundoff too, including every immobile component.
        moving = (axes[:, None] & (1 << np.arange(3))) != 0
        if np.any(np.abs(packed - point) > budget) or np.any(moving & (np.abs(packed) > limit)):
            raise ValueError(f"Rigid contact gap cannot be represented accurately in {prec.name}")
        selections.append(np.column_stack((nodes, axes)))
        limits.append(np.full(len(nodes), limit))
    return np.vstack(selections), np.concatenate(limits)


class RigidState:
    """Nodal masses remain physical for KE, momentum and secondary stiffness.

    Only the translation kick and the imposed-motion reaction see total mass
    at the centroid. Force and moment channels refer to the most recent kick
    about kick_center, before the drift. Inertia is stored in material axes.
    """

    def __init__(self, model: Model, coordinates: np.ndarray, masses: np.ndarray,
                 prec: Precision, device: str, blocks: list[ElementBlock]):
        # Retain all but seven mantissa bits on the shortest local length.
        # This permits translated origins while keeping the perturbation of
        # each Gauss Jacobian below its smallest singular value.
        relative = 128. * np.finfo(prec.np_float).eps
        limits = minimum_solid_scales(model, coordinates)
        bodies = model.rigid_bodies
        nb = len(bodies)
        self._gather, self._specimen, self._restore, self._bound = rigid_kernels(prec)
        refs = np.array([b.reference for b in bodies], np.int32)
        counts = np.array([b.node_indices.size for b in bodies], np.int32)
        nodes = np.concatenate([b.node_indices for b in bodies])
        dependent = np.zeros(model.num_nodes, np.int32)
        dependent[nodes] = 1
        mass = np.empty(nb, np.float64)
        inertia = np.empty((nb, 3, 3), np.float64)
        spin = np.zeros((nb, 3), np.float64)
        arms = np.empty((len(nodes), 3))
        start = 0
        for b, spec in enumerate(bodies):
            members = spec.node_indices
            ref = spec.reference
            mass[b], coordinates[ref], inertia[b], local = mass_properties(coordinates[members], masses[members])
            arms[start:start + len(local)] = local
            start += len(local)
            packed = coordinates[np.r_[ref, members]].astype(prec.np_float).astype(np.float64)
            residual = (packed[1:] - packed[0]) - local
            radii = np.linalg.norm(local, axis=1)
            limits[b] = relative * min(limits[b], radii[radii > 0.].min())
            if np.any(np.linalg.norm(residual, axis=1) > limits[b]):
                raise ValueError(f"Rigid body {spec.body_id} centroid or geometry not representable in {prec.name}")
            masses[ref] = mass[b]
            for iv in model.initial_velocities:
                if iv.set_rot and ref in iv.node_indices:
                    spin[b] = iv.wx, iv.wy, iv.wz
        indices = np.repeat(np.arange(nb, dtype=np.int32), counts)
        momentum = np.einsum("bij,bj->bi", inertia, spin)
        inverse = np.linalg.inv(inertia)
        if not (np.isfinite(momentum).all() and np.isfinite(inverse).all()
                and np.isfinite(coordinates[refs].astype(prec.np_float)).all()):
            raise ValueError("Unrepresentable rigid body state")
        self.references = refs
        self._refs = wp.array(refs, dtype=wp.int32, device=device)
        self._nodes = wp.array(nodes, dtype=wp.int32, device=device)
        self._owners = wp.array(indices, dtype=wp.int32, device=device)
        self._offsets = wp.array(np.r_[0, counts.cumsum()], dtype=wp.int32, device=device)
        self._resolution = wp.array(limits, dtype=wp.float64, device=device)
        self._arms = wp.array(arms, dtype=wp.vec3d, device=device)
        self.dependent = wp.array(dependent, dtype=wp.int32, device=device)
        self.effective_mass = wp.array(masses, dtype=wp.float64, device=device)
        self.mass = wp.array(mass, dtype=wp.float64, device=device)
        self.center = wp.array(coordinates[refs], dtype=wp.vec3d, device=device)
        self.kick_center = wp.clone(self.center)
        self.omega = wp.array(spin, dtype=wp.vec3d, device=device)
        self.angular_momentum = wp.array(momentum, dtype=wp.vec3d, device=device)
        self.inertia = wp.array(inertia, dtype=wp.mat33d, device=device)
        self._inverse = wp.array(inverse, dtype=wp.mat33d, device=device)
        self.orientation = wp.array(np.tile(np.eye(3), (nb, 1, 1)), dtype=wp.mat33d, device=device)
        self._previous = wp.empty_like(self.orientation) if any(ld.node_indices.size for ld in model.loads) else None
        self.force = wp.zeros_like(self.center)
        self.torque = wp.zeros_like(self.center)
        self.contact_force = wp.zeros_like(self.center)
        self.contact_torque = wp.zeros_like(self.center)
        self.specimen_force = wp.zeros_like(self.center)
        self.specimen_torque = wp.zeros_like(self.center)

        # One driven axis per tool. The full range of each curve bounds every
        # accepted midpoint velocity or secant, even across a reversal.
        speed = np.zeros(3)
        self._check_gap = None
        if model.contacts:
            group, limit = _contact_resolution(model, blocks, coordinates, prec)
            self._gap_nodes = wp.array(group, dtype=wp.vec2i, device=device)
            self._gap_limit = wp.array(limit, dtype=wp.float64, device=device)
            self._check_gap = contact_precision_kernel(prec)
            for motion in model.motions:
                curve = motion.scaled_curve(model)
                values = curve.y if motion.kind == "velocity" else np.diff(curve.y) / np.diff(curve.x)
                speed[motion.axis] = np.max(np.abs(values))
            if not np.isfinite(speed.astype(prec.np_float)).all():
                raise ValueError("rigid body contact speed cannot be represented")
        # The driven axis is unique. Include the rounded target in the bound.
        self._speed = wp.float64(max(speed.max(), float(speed.astype(prec.np_float).max())))

    def bound_sweep(self, start: wp.array, predicted: wp.array, bounds: wp.array) -> None:
        wp.launch(self._bound, dim=len(self._nodes), device=self._nodes.device,
                  inputs=[self._nodes, self._speed, start, predicted, bounds])

    def transfer(self, f: wp.array, x: wp.array, normal: wp.array | None, status: wp.array) -> None:
        wp.launch(self._gather, dim=len(self._refs), device=x.device, inputs=[
            self._refs, self._offsets, self._nodes, self._arms, self.orientation, self.center,
            self.kick_center, f, self.force, self.torque, normal, self.contact_force, self.contact_torque, status,
        ])
        if normal is not None:
            self.specimen_force.zero_()
            self.specimen_torque.zero_()
            wp.launch(self._specimen, dim=len(x), device=x.device, inputs=[
                self.dependent, x, normal, self.kick_center, self.specimen_force, self.specimen_torque,
            ])

    def restore(self, x: wp.array, v: wp.array, a: wp.array, residual: wp.array | None,
                mask: wp.array, kick: float, dt: float, status: wp.array,
                external: wp.array | None = None, energy: wp.array | None = None) -> None:
        if dt:
            wp.launch(rotate, dim=len(self._refs), device=x.device, inputs=[
                self._refs, mask, self._inverse, self.orientation, self._previous, self.torque, self.angular_momentum,
                self.omega, wp.float64(kick), wp.float64(dt), status,
            ])
        wp.launch(self._restore, dim=len(self._nodes), device=x.device, inputs=[
            self._refs, self._owners, self._nodes, self._arms, self.orientation, self.omega,
            x, v, a, residual, self.center, wp.float64(kick), wp.float64(dt), self._resolution,
            self._previous, external, energy, status,
        ])
        if self._check_gap:
            wp.launch(self._check_gap, dim=len(self._gap_nodes), device=x.device,
                      inputs=[self._gap_nodes, self._gap_limit, x, status])
