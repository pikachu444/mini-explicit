# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/interfaces/interf/i2for25.F.
"""Device state for independent, initially coincident solid penalty ties."""

from __future__ import annotations

import numpy as np
import warp as wp

from miniexp.contact._penalty_tied import penalty_tied_kernels
from miniexp.model import TiedMapping
from miniexp.precision import Precision


class PenaltyTiedState:
    """Keep a local spring extension for each tie and no condensed masses."""

    def __init__(self, mapping: TiedMapping, mass: np.ndarray, prec: Precision, device: str) -> None:
        self.mapping = mapping
        self.device = device
        self._assemble, self._add, self._limit = penalty_tied_kernels(prec)
        secondary, main = mapping.secondary, mapping.main
        self.count = len(secondary)
        if (mapping.rotational or np.any(main < 0) or np.any(mapping.offsets)
                or mapping.penalty_stiffness is None or mapping.penalty_viscosity is None):
            raise ValueError("Penalty ties require zero-offset solid quadrilaterals")
        # I2FOR25 includes all four corners even on a corner projection.
        masses = np.column_stack((mass[secondary], mass[main])).astype(np.float64)
        if not np.isfinite(masses).all() or np.any(masses <= 0.):
            raise ValueError("Penalty ties require positive finite nodal mass")
        k = mapping.penalty_stiffness
        visc = mapping.penalty_viscosity
        with np.errstate(all="ignore"):
            harmonic = 1. / np.sum(1. / masses, axis=1)
            damping = visc * np.sqrt(2. * k * harmonic)
            stabilized = k * (visc + np.hypot(1., visc))**2
        if any(not np.isfinite(p).all() or np.any(p <= 0.) for p in (k, damping, stabilized)):
            raise ValueError("Invalid penalty tie stiffness or damping")
        self.secondary = wp.array(secondary, dtype=wp.int32, device=device)
        self.main = wp.array(main, dtype=wp.int32, device=device)
        self.weights = wp.array(mapping.weights, dtype=wp.float64, device=device)
        self.stiffness = wp.array(k, dtype=wp.float64, device=device)
        self.damping = wp.array(damping, dtype=wp.float64, device=device)
        self.stabilized = wp.array(stabilized, dtype=wp.float64, device=device)
        self.displacement = wp.zeros(self.count, dtype=wp.vec3d, device=device)
        self.force = wp.zeros(len(mass), dtype=wp.vec3d, device=device)
        self.nodal_stiffness = wp.zeros(len(mass), dtype=wp.float64, device=device)
        self.bound = wp.zeros(len(mass), dtype=wp.vec2d, device=device)
        self.energy = wp.zeros(2, dtype=wp.float64, device=device)
        self.peak_rate = wp.zeros(1, dtype=wp.float64, device=device)

    def apply(self, x: wp.array, v: wp.array, f: wp.array, dt_old: float, cfl: float,
              dt_min_buf: wp.array, status_buf: wp.array, mass: wp.array) -> None:
        """Evaluate once at each force clock, including t=0 and final synchronization."""
        self.force.zero_()
        self.nodal_stiffness.zero_()
        self.bound.zero_()
        self.peak_rate.zero_()
        self.energy[:1].zero_()  # Retain cumulative dashpot work in slot 1.
        wp.launch(self._assemble, dim=self.count, device=self.device,
                  inputs=[self.secondary, self.main, self.weights, self.stiffness,
                          self.damping, self.stabilized, self.displacement, x, v,
                          mass, wp.float64(dt_old), self.force, self.nodal_stiffness, self.bound,
                          self.energy, status_buf])
        wp.launch(self._add, dim=len(f), device=self.device,
                  inputs=[self.force, self.nodal_stiffness, self.bound, mass, f,
                          self.peak_rate, status_buf])
        wp.launch(self._limit, dim=1, device=self.device,
                  inputs=[self.peak_rate, wp.float64(cfl), dt_min_buf, status_buf])
