# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/interfaces/interf/i2for3.F (I2FOR3N, I2MOM3N)
# and engine/source/interfaces/interf/i2vit3.F (I2VIT3N, I2ROT3).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.
"""Device-resident solid and shell ties with a fixed interpolation matrix H."""

from __future__ import annotations

import numpy as np
import warp as wp

from miniexp.contact._tied_kernels import tied_kernels
from miniexp.contact._tied_rotation import rotational_tied_kernels
from miniexp.model import ElementBlock, TiedMapping
from miniexp.model.contact import _solid_volume
from miniexp.model.tied import validate_shell_corners
from miniexp.precision import Precision


def _arm_tolerance(prec: Precision) -> float:
    # Four weighted position terms, the arm addition and subtraction, and
    # the norm must fit the working precision relative to the lever length.
    return 10. * prec.eps


def check_tied_geometry(
    mapping: TiedMapping, blocks: list[ElementBlock], coordinates: np.ndarray, reference: np.ndarray,
    prec: Precision,
) -> None:
    """A valid double-precision projection can collapse at a large origin."""
    if mapping.rotational and np.any(mapping.offsets):
        # A normal offset representable along z at setup may rotate into an
        # unresolvable x or y direction. Bound half a storage ulp per axis
        # over the sphere swept by the arm, including negative origins.
        foot = np.einsum("ij,ijk->ik", mapping.weights, coordinates[mapping.main])
        radius = np.hypot.reduce(mapping.offsets, axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            edge = (np.abs(foot) + radius[:, None]).astype(coordinates.dtype)
            half_ulp = .5 * np.spacing(edge).astype(np.float64)
            error = np.hypot.reduce(half_ulp, axis=1)
        if np.any((radius > 0.) & (~np.isfinite(error) | (error > _arm_tolerance(prec) * radius))):
            raise ValueError(f"Tied offset rotation is not representable in {prec.name} at this origin")
    if coordinates.dtype == np.float64:
        return
    xyz = coordinates.astype(np.float64)
    involved = np.zeros(len(xyz), dtype=bool)
    main = np.where(mapping.main < 0, mapping.main[:, :1], mapping.main)
    involved[main] = True
    involved[mapping.secondary] = True
    if not np.isfinite(xyz[involved]).all():
        raise ValueError("Nonfinite tied coordinates after float32 packing")
    face = xyz[main]
    original = reference[main]
    basis = np.stack((face[:, 1] - face[:, 0], face[:, 2] - face[:, 0]), axis=1)
    normal = np.cross(original[:, 1] - original[:, 0], original[:, 2] - original[:, 0])
    cross = np.cross(basis[:, 0], basis[:, 1])
    if np.any(np.einsum("ij,ij->i", normal, cross) <= 0.):
        raise ValueError("Tied face collapsed after float32 packing")
    quad = mapping.main[:, 3] >= 0
    # The first three points can remain independent while the fourth
    # coincides with the first. Test both halves and the affine identity.
    other = np.cross(basis[:, 1], face[:, 3] - face[:, 0])
    if np.any(quad & (np.einsum("ij,ij->i", normal, other) <= 0.)):
        raise ValueError("Tied face collapsed after float32 packing")
    closure = (face[:, 2] - face[:, 3]) - basis[:, 0]
    scale = np.max(np.abs(basis), axis=(1, 2))
    tol = 8 * np.finfo(np.float32).eps * scale
    if np.any(quad & (np.max(np.abs(closure), axis=1) > tol)):
        raise ValueError("Tied parallelogram lost after float32 packing")
    foot = np.einsum("ij,ijk->ik", mapping.weights, face)
    projected = foot + mapping.offsets
    # Bound the local error of the four weighted terms, independently of
    # global origin. A larger discrepancy changes the reference offset.
    if np.any(np.max(np.abs(xyz[mapping.secondary] - projected), axis=1) > tol):
        raise ValueError("Tied offset lost after float32 packing")
    if mapping.rotational:
        packed_arm = projected.astype(np.float32).astype(np.float64) - foot
        lost = np.einsum("ij,ij->i", packed_arm, mapping.offsets) <= 0.
        if np.any(lost & np.any(mapping.offsets != 0., axis=1)):
            raise ValueError("Nonzero tied offset collapsed after float32 packing")
    # Only kinematic ties replace secondary positions. Penalty cells retain
    # the independently packed coordinates, even at a zero initial gap.
    if mapping.penalty_stiffness is None:
        xyz[mapping.secondary] = projected.astype(np.float32)
    if mapping.rotational:
        for start in range(0, len(mapping.shell_cells), 65536):
            conn = mapping.shell_cells[start:start + 65536]
            packed = xyz[conn]
            validate_shell_corners(packed)
            # Preserve the reference orientation even if rounding flips the
            # whole panel and each individual corner remains convex.
            initial = reference[conn]
            local = np.cross(packed[:, 2] - packed[:, 0], packed[:, 3] - packed[:, 1])
            ref = np.cross(initial[:, 2] - initial[:, 0], initial[:, 3] - initial[:, 1])
            if np.any(np.einsum("ij,ij->i", local, ref) <= 0.):
                raise ValueError("Tied shell reversed after float32 packing")
        return
    for block in blocks:
        cells = np.flatnonzero(involved[block.conn].any(axis=1))
        for start in range(0, len(cells), 65536):
            conn = block.conn[cells[start:start + 65536]]
            packed = xyz[conn]
            volume = _solid_volume(packed)
            if not np.all(np.isfinite(volume) & (volume > 0.)):
                raise ValueError("Tied cell collapsed or inverted after float32 packing")
            # Volume at the cell center alone cannot detect a collapsed edge.
            if packed.shape[1] == 4:
                i, j = np.triu_indices(4, 1)
            else:
                i = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3]
                j = [1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7]
            delta = packed[:, j] - packed[:, i]
            original_delta = reference[conn[:, j]] - reference[conn[:, i]]
            if np.any(np.einsum("ijk,ijk->ij", original_delta, delta) <= 0.):
                raise ValueError("Tied edge collapsed or reversed after float32 packing")


class TiedState:
    """Own fixed H, its transpose and independent lumped masses.

    Within the supported non-extrapolated envelope CRST and CSTS_BIS give
    identical nonnegative weights. Jensen's inequality bounds the consistent
    projected mass by the row-sum lumping for zero offsets. Finite offsets
    need the additional bound in Solver.run. Active contact stiffness on
    dependents is rejected.
    """

    def __init__(self, mapping: TiedMapping, mass: np.ndarray, prec: Precision, device: str,
                 reference: np.ndarray, inertia: np.ndarray | None) -> None:
        self.mapping = mapping
        self.device = device
        self._collect, self._distribute, self._restore = tied_kernels(prec)
        secondary = mapping.secondary
        self.count = len(secondary)
        if 4 * self.count > np.iinfo(np.int32).max:
            raise ValueError("Tied mapping exceeds int32 transpose capacity")
        # Redirect the zero-weight triangle pad to a valid main node.
        main = np.where(mapping.main < 0, mapping.main[:, :1], mapping.main)
        slots = np.argsort(main.ravel(), kind="stable").astype(np.int32)
        offsets = np.empty(len(mass) + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(np.bincount(main.ravel(), minlength=len(mass)), out=offsets[1:])
        dependent = np.zeros(len(mass), dtype=np.int32)
        dependent[secondary] = 1
        effective = mass.copy()
        effective[secondary] = 0.
        np.add.at(effective, main, mapping.weights * mass[secondary, None])
        if not np.isfinite(effective).all() or np.any(effective[main] <= 0.):
            raise ValueError("Invalid effective mass after tied transfer")

        self.secondary = wp.array(secondary, dtype=wp.int32, device=device)
        self.main = wp.array(main, dtype=wp.int32, device=device)
        self.weights = wp.array(mapping.weights, dtype=wp.float64, device=device)
        self.offsets = wp.array(offsets, dtype=wp.int32, device=device)
        self.slots = wp.array(slots, dtype=wp.int32, device=device)
        self.dependent = wp.array(dependent, dtype=wp.int32, device=device)
        self.effective_mass = wp.array(effective, dtype=wp.float64, device=device)
        self.saved = wp.zeros(self.count, dtype=wp.vec3d, device=device)
        self.work = wp.zeros(1, dtype=wp.float64, device=device)
        self.residual = wp.zeros(2, dtype=wp.float64, device=device)
        self.finite_offset = bool(np.any(mapping.offsets))
        if mapping.rotational:
            self.arm_tolerance = wp.float64(_arm_tolerance(prec))
            if inertia is None or np.any(inertia[main] <= 0.) or np.any(inertia[secondary] <= 0.):
                raise ValueError("Tied shells require positive rotational inertia on both sides")
            # The scalar inertia follows I2MOM3N. The exact parallel-axis
            # tensor and translational-rotational cross terms are not present.
            radius2 = np.einsum("ij,ij->i", mapping.offsets, mapping.offsets)
            carried = inertia[secondary] + mass[secondary] * radius2
            adjusted = inertia.copy()
            adjusted[secondary] = 0.
            np.add.at(adjusted, main, mapping.weights * carried[:, None])
            if not np.isfinite(adjusted).all():
                raise ValueError("Invalid effective rotational inertia after tied transfer")
            self.effective_rot_mass = wp.array(adjusted, dtype=wp.float64, device=device)
            self.saved_moment = wp.zeros(self.count, dtype=wp.vec3d, device=device)
            self.initial_arm = wp.array(mapping.offsets, dtype=wp.vec3d, device=device)
            self.arm = wp.clone(self.initial_arm)
            face = reference[main]
            normal = np.cross(face[:, 1] - face[:, 0], face[:, 3] - face[:, 0])
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            self.normal = wp.array(normal, dtype=wp.vec3d, device=device)
            identity = np.zeros((self.count, 4))
            identity[:, 3] = 1.
            self.rotation = wp.array(identity, dtype=wp.quatd, device=device)
            self.shell_cells = wp.array(mapping.shell_cells, dtype=wp.int32, device=device)
            cell = reference[mapping.shell_cells]
            directors = np.cross(cell[:, 2] - cell[:, 0], cell[:, 3] - cell[:, 1])
            directors /= np.linalg.norm(directors, axis=1)[:, None]
            self.shell_directors = wp.array(directors, dtype=wp.vec3d, device=device)
            self._collect_moment, self._rotate, self._check_corners = rotational_tied_kernels(prec)

    def transfer(self, force: wp.array, status: wp.array, moment: wp.array | None = None) -> None:
        if self.mapping.rotational and moment is None:
            raise ValueError("Rotational tied transfer requires nodal moments")
        wp.launch(self._collect, dim=self.count, device=self.device,
                  inputs=[self.secondary, force, self.saved])
        wp.launch(self._distribute, dim=len(force), device=self.device,
                  inputs=[self.offsets, self.slots, self.weights, self.saved, force, status])
        if self.mapping.rotational:
            wp.launch(self._collect_moment, dim=self.count, device=self.device,
                      inputs=[self.secondary, self.arm, self.saved, moment, self.saved_moment])
            wp.launch(self._distribute, dim=len(force), device=self.device,
                      inputs=[self.offsets, self.slots, self.weights, self.saved_moment, moment, status])

    def restore(self, x: wp.array, v: wp.array, a: wp.array, dt: float, status: wp.array,
                omega: wp.array | None = None, alpha: wp.array | None = None) -> None:
        inputs = [self.secondary, self.main, self.weights, self.saved, x, v, a,
                  wp.float64(dt), self.work, self.residual, status]
        kernel = self._restore
        if self.mapping.rotational:
            if omega is None or alpha is None:
                raise ValueError("Rotational tied motion requires angular velocity and acceleration")
            kernel = self._rotate
            inputs.extend([omega, alpha, self.initial_arm, self.arm, self.rotation, self.normal,
                           self.saved_moment, self.arm_tolerance])
        wp.launch(kernel, dim=self.count, device=self.device, inputs=inputs)
        if self.mapping.rotational:
            wp.launch(self._check_corners, dim=len(self.shell_cells), device=self.device,
                      inputs=[self.shell_cells, x, omega, wp.float64(dt), self.shell_directors, status])
