# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Strict TYPE11 cutoff and force law at the last representable distances."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import math

import numpy as np
import pytest

from m105b_helpers import config, crossed, launch
from miniexp import ElasticMaterial, Model, ShellProperty, Solver, SolverConfig
from miniexp.io.units import resolve_unit_scale


def _check_response(
    solver: Solver, gap: float, distance: float, half_pair: float, threshold: Fraction,
) -> tuple[float, float]:
    # Use the exact binary inputs in working units. The subtraction of two
    # rounded penetration lengths would lose bits before this comparison.
    g, d = Fraction(gap), Fraction(distance)
    ratio = (10 * d - g) / (9 * g)
    launch(solver)
    state = solver.contact_states[0]
    assert state.deactivations.numpy()[0] == int(ratio <= threshold)
    force = solver.contact_normal_force.numpy()[4:, 2].sum()
    energy = state.elastic_energy.numpy().item()
    tangent = solver.nodal_k_contact.numpy()[4:].sum() / 2.
    if ratio <= threshold:
        assert force == energy == tangent == 0.
    else:
        r = float(ratio)
        expected = [
            half_pair * float((g - d) / ratio),
            half_pair * float((9 * g / 10)**2) * (r - 1. - math.log(r)),
            half_pair / r**2,
        ]
        np.testing.assert_allclose([force, energy, tangent], expected, rtol=1.e-12, atol=0.)
    return force, energy


def test_exact_cutoff_and_adjacent_distances(config: SolverConfig) -> None:
    # Choose g = 10*n*2^-k, d = (n+9)*2^-k. Both lengths, their
    # half-gaps and the exact cutoff distance fit the active mantissa.
    scalar = np.dtype(config.precision).type
    n, unit = (2000, 2.**-17) if scalar == np.float32 else (10**10, 2.**-40)
    gap = 10 * n * unit
    boundary = (n + 9) * unit
    threshold = Fraction(1, n)
    assert (10 * Fraction(boundary) - Fraction(gap)) / (9 * Fraction(gap)) == threshold
    for offset in (-1, 0, 1):
        distance = boundary + offset * float(np.spacing(scalar(boundary)))
        solver = Solver(crossed(distance=distance, gap_min=gap), config)
        _check_response(solver, gap, distance, 6., threshold)


def test_oblique_cutoff_equality_under_endpoint_reversal(config: SolverConfig) -> None:
    n, q = (2000, 2.**-20) if config.precision == "float32" else (10**10, 2.**-43)
    v = np.array([4., 0., -3.]) / 8.
    z = np.array([3., 0., 4.]) * ((n + 9) * q)
    # z is normal to both edges, with exact length 5*(n+9)*q.
    for first, second in ((5, 6), (6, 5)):
        model = crossed(self_contact=True, distance=0., gap_min=50 * n * q)
        model._node_ids = np.array([first, second, 7, 8, 1, 2, 3, 4])
        lower, upper = model._nodes
        lower[:] = [-9*v, 5*v, 5*v, -9*v]
        lower[2:, 2] -= 2.
        upper[:] += z
        solver = Solver(model, config)
        launch(solver)
        assert solver.contact_states[0].deactivations.numpy()[0] == 2
        np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)


def test_binary64_cutoff_survives_unit_conversion(device: str) -> None:
    gap, distance = 1.0000018271051487e-7, 1.0000018280051508e-8
    source = crossed(distance=distance, gap_min=gap)
    cfg = SolverConfig(device=device, precision="float64", allow_cpu_fallback=False)
    responses = []
    for units in (("kg", "m", "s"), ("kg", "km", "s"), ("Mg", "mm", "s"), ("g", "mm", "ms")):
        scale = resolve_unit_scale(source.units, units)
        model = Model()
        model.units = units
        model.output = replace(source.output, t_end=scale.time)
        model.add_property(ShellProperty(1, thickness=.125 * scale.length, n_ipts=2))
        for pid, xyz in enumerate(np.split(source.nodes, 2), 1):
            young = source.materials[pid].E * scale.stress
            model.add_material(ElasticMaterial(pid, "panel", 8. * scale.density, E=young, nu=.25))
            model.add_part(source.parts[pid])
            model.add_elements("shell4", pid, [model.add_nodes(xyz * scale.length)])
        model.add_contact(replace(source.contacts[0], gap_min=gap * scale.length))
        force, energy = _check_response(
            Solver(model, cfg), gap * scale.length, distance * scale.length,
            6. * scale.stiffness, Fraction(1, 10**10),
        )
        assert force > 0. and energy > 0.
        responses.append([force / scale.force, energy / scale.energy])
    # Scaling the two binary64 inputs to km independently changes the
    # rational residual by 5.37e-8 relative. Each response above is checked
    # against its own exact input, including the amplified force error.
    np.testing.assert_allclose(responses, [responses[0]] * 4, rtol=1.e-7, atol=0.)
