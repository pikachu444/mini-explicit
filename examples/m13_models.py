# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed SI inputs for the M13 scaling runs."""

import numpy as np

from examples.bench_scaling import _build_box_model
from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part,
    PenaltyContact, ShellProperty, SolidProperty,
)

END_TIME = 1.0e-6


def _quads(grid: np.ndarray) -> np.ndarray:
    """Wind every XY layer toward +Z, keeping corresponding cells aligned."""
    return np.stack((grid[..., :-1, :-1], grid[..., :-1, 1:],
                     grid[..., 1:, 1:], grid[..., 1:, :-1]), axis=-1).reshape(-1, 4)


def _mixed(n: int) -> Model:
    """An eight-layer substrate with a bonded shell skin and a driven tool."""
    model = Model(title=f"M13 coated slab {n}x{n}")
    model.add_material(ElasticMaterial(mat_id=1, name="Al", rho=2700., E=70.e9, nu=.33))
    model.add_property(SolidProperty(1, isolid=24))
    model.add_property(ShellProperty(2, thickness=.2e-3, ishell=1, n_ipts=5))
    model.add_part(Part(1, "substrate", 1, 1))
    model.add_part(Part(2, "skin", 1, 2))
    model.add_part(Part(3, "tool", 1, 1))

    def add_bricks(part: int, layers: int, offset_mm: tuple[float, float, float]) -> np.ndarray:
        z, y, x = np.indices((layers + 1, n + 1, n + 1), dtype=np.int32)
        points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        grid = model.add_nodes((points + offset_mm) * 1.e-3).reshape(z.shape)
        model.add_elements("hex8", part, np.column_stack((_quads(grid[:-1]), _quads(grid[1:]))))
        return grid

    slab = add_bricks(1, 8, (0., 0., 0.))
    model.add_bc(slab[0].ravel(), fix_x=True, fix_y=True, fix_z=True)
    model.add_elements("shell4", 2, _quads(slab[-1]))

    # Start 1 µm outside the contact gap. The inset secondary nodes project
    # to individual face centers, away from the TYPE7 shared-edge ambiguity.
    tool = add_bricks(3, 1, (.5, .5, 8.101))
    center = (n + 1) * .5e-3
    ref = model.add_node(center, center, 8.601e-3)
    model.add_rigid_body(1, ref, tool.ravel())
    model.add_bc([ref], fix_x=True, fix_y=True, fix_rx=True, fix_ry=True, fix_rz=True)
    model.add_inivel([ref], vz=-10.)
    model.add_curve(1, [0., END_TIME], [-10., -10.])
    model.add_motion([ref], 2, 1, kind="velocity")
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[2]),
        slave_nodes=tool[0, 1:-1, 1:-1].ravel(), gap_min=.1e-3,
    ))
    model.output = OutputRequest(t_end=END_TIME, cfl=.5, max_cycles=1000)
    return model


def build_model(case: str) -> Model:
    """Build one fixed workload without selecting a device or running a solver."""
    if case == "mixed":
        return _mixed(100)
    if case == "basic":
        model = _build_box_model(100, 100, 100, cycles=1000)
        model.output = OutputRequest(t_end=END_TIME, cfl=.9, max_cycles=1000)
        return model
    raise ValueError(f"Unknown M13 case {case!r}")
