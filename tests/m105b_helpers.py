# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small shell fixtures for isolated contact launches, in kg, m and s."""

from __future__ import annotations

import numpy as np
import pytest

from miniexp import (
    ContactSurfaceSpec, EdgeContact, ElasticMaterial, Model, OutputRequest, Part,
    ShellProperty, Solver, SolverConfig, STATUS_OK,
)


@pytest.fixture(params=["float32", "float64"])
def config(request: pytest.FixtureRequest, device: str) -> SolverConfig:
    return SolverConfig(device=device, precision=request.param, allow_cpu_fallback=False)


def tol(config: SolverConfig) -> float:
    return 1.e-5 if config.precision == "float32" else 1.e-10


def crossed(
    *, distance: float = .09375, self_contact: bool = False,
    swap: bool = False, **options,
) -> Model:
    """Two 2 m square flanges with a single closest point inside edges 01 and 45.

    Both faces recede from the closest points. No node lies within a gap of
    the opposite face. The two non-midpoint weights exercise both orientations.
    """
    model = Model()
    model.output = OutputRequest(t_end=1., cfl=1.)
    model.add_property(ShellProperty(1, thickness=.125, n_ipts=2))
    d = distance
    lower = [(-.5, 0., 0.), (1.5, 0., 0.), (1.5, 0., -2.), (-.5, 0., -2.)]
    upper = [(0., -1.5, d), (0., .5, d), (0., .5, d + 2.), (0., -1.5, d + 2.)]
    for pid, young, points in ((1, 128., lower), (2, 384., upper)):
        model.add_material(ElasticMaterial(pid, "flange", 8., E=young, nu=.25))
        model.add_part(Part(pid, "flange", pid, 1))
        model.add_elements("shell4", pid, [model.add_nodes(points)])
    main, secondary = (2, 1) if swap else (1, 2)
    options.setdefault("vis_n", 0.)
    options.update(
        surface=ContactSurfaceSpec(part_ids=[1, 2] if self_contact else [main]),
        secondary_surface=None if self_contact else ContactSurfaceSpec(part_ids=[secondary]),
        self_contact=self_contact,
    )
    options.setdefault("gap_min", .125)
    model.add_contact(EdgeContact(**options))
    return model


def launch(solver: Solver, cycle: int = 0, dt: float = 0., horizon: float = 0.) -> None:
    """Exercise the same force, sweep and stability assembly as the solver."""
    solver.f.zero_()
    solver.dt_min_buf.fill_(1.e4)
    solver._launch_contacts(cycle, cycle * dt, dt, horizon, dt12=dt)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    for field in (solver.f, solver.contact_normal_force, solver.contact_friction_force,
                  solver.nodal_k_contact, solver._contact_kc, solver.dt_min_buf):
        assert np.isfinite(field.numpy()).all()
