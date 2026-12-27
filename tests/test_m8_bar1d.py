# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/elements/spring/r1def3.F
# OpenCourant engine/source/elements/truss/tdefo3.F
# OpenCourant engine/source/elements/beam/pdefo3.F
# OpenCourant engine/source/elements/beam/pcurv3.F

"""Block input checks and independent time-domain measurements for M8."""

from dataclasses import replace

import numpy as np
import pytest

from miniexp import (
    STATUS_OK, BeamProperty, ElasticMaterial, Model, OutputRequest, Part, Solver,
    ShellProperty, SolidProperty, SolverConfig, SpringBeamProperty, SpringProperty, TrussProperty,
)
from miniexp.elements import get_element_handler
from miniexp.precision import get_precision

pytestmark = pytest.mark.parametrize("precision", ["float32", "float64"])


@pytest.mark.host
@pytest.mark.parametrize("family,prop", [
    ("truss", TrussProperty(1, area=1)),
    ("beam", BeamProperty(1, area=1, ixx=2, iyy=1, izz=1)),
    ("spring", SpringProperty(1, mass=1, k=1)),
    ("spring", SpringBeamProperty(1, mass=1, inertia=1)),
    ("hex8", SolidProperty(1)), ("tet4", SolidProperty(1)),
    ("shell4", ShellProperty(1, thickness=1)), ("tri3", ShellProperty(1, thickness=1)),
])
def test_direct_handler_rejects_invalid_block_indices(family, prop, precision: str) -> None:
    handler = get_element_handler(family)
    model = Model()
    nodes = model.add_nodes(np.zeros((2 * handler.nodes_per_elem, 3)))
    if prop.requires_material:
        model.add_material(ElasticMaterial(1, "test", 1, E=1))
    model.add_property(prop)
    model.add_part(Part(1, family, 1 if prop.requires_material else None, 1))
    model.add_elements(family, 1, nodes.reshape(2, -1))
    block, = model.build_element_blocks()

    def reject(field, value, match=None):
        with pytest.raises(ValueError, match=match or field):
            handler.init_block(replace(block, **{field: value}), model.nodes, "cpu", get_precision(precision))

    for field in ("elem_ids", "part_ids", "mat_ids", "prop_ids"):
        ids = getattr(block, field)
        for bad in (ids[:1], ids[:, None], ids + .5, ids.astype(bool), ids.astype(np.int64) + 2**32):
            reject(field, bad)
    reject("conn", block.conn[:, :-1])
    reject("orientations", np.zeros((1, 3)))
    reject("properties", {1.1: prop}, "prop_id")
    reject("properties", {1: replace(prop, prop_id=1.0)}, "prop_id")
    if prop.requires_material:
        reject("materials", {True: block.materials[1]}, "mat_id")


class _TipHistory:
    """Sample signed displacement at actual output times, including adaptive steps."""

    def __init__(self, axis: int) -> None:
        self.axis = axis
        self.times: list[float] = []
        self.values: list[float] = []

    def write_frame(self, step_index, time, points, cell_blocks, point_data, cell_data) -> None:
        self.times.append(time)
        self.values.append(point_data["displacement"][-1, self.axis])

    def finalize(self, history):
        return None, None

    def crossing(self, *, rising: bool) -> float:
        y = np.asarray(self.values) * (1 if rising else -1)
        i, = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
        return self.times[i] - y[i] * (self.times[i+1] - self.times[i]) / (y[i+1] - y[i])


@pytest.mark.parametrize("zeta", [0.0, 0.12])
def test_spring_mass_period(device: str, precision: str, zeta: float) -> None:
    """Free vibration from an initial velocity, with one spring endpoint fixed."""
    spring_mass, tip_mass, k = 1.0, 1.5, 200.0
    mass = tip_mass + spring_mass / 2
    omega = np.sqrt(k / mass)
    period = 2 * np.pi / (omega * np.sqrt(1 - zeta**2))
    c = 2 * zeta * mass * omega
    m = Model("spring oscillator")
    m.add_nodes([[0, 0, 0], [1, 0, 0]])
    m.add_property(SpringProperty(1, mass=spring_mass, k=k, c=c))
    m.add_part(Part(1, "spring", None, 1))
    m.add_elements("spring", 1, [[0, 1]])
    m.add_bc([0], fix_x=True, fix_y=True, fix_z=True)
    m.add_point_mass([1], tip_mass)
    m.add_inivel([1], vx=1.0)
    dt = 2 * np.pi / (256 * omega)
    m.output = OutputRequest(t_end=360 * dt, dt_max=dt, dt_vtk=2 * dt, dt_history=dt)
    tip = _TipHistory(axis=0)
    result = Solver(m, SolverConfig(device=device, precision=precision)).run(tip)
    assert result.status_code == STATUS_OK and result.reached_t_end
    measured = tip.crossing(rising=True)
    error = abs(measured / period - 1)
    print(f"[M8 spring {device}/{precision} zeta={zeta}] T={measured:.9g} s error={error:.7%}")
    assert error < 0.005
    if zeta:
        # Compare the envelope at successive positive maxima, a damped period apart.
        before = np.asarray(tip.times) < measured
        x = np.asarray(tip.values)
        decay = x[~before].max() / x[before].max()
        assert decay == pytest.approx(np.exp(-zeta * omega * period), rel=0.01)
    # Center IE at the staggered KE time t-dt/2. The elastic phase error
    # is then O(dt^2), while explicit damping still contributes O(c*dt/m).
    records = result.energy_history.records
    ie = np.array([r.internal_energy for r in records])
    ke = np.array([r.kinetic_energy for r in records])
    total = ke[1:] + 0.5 * (ie[1:] + ie[:-1])
    np.testing.assert_allclose(total, 0.5 * mass, rtol=5e-4 + c*dt/mass)


def _elastic_line(kind: str, n: int, length: float, prop: TrussProperty | BeamProperty,
                  young: float, rho: float) -> Model:
    model = Model(kind)
    x = np.linspace(0, length, n + 1)
    nodes = model.add_nodes(np.column_stack((x, np.zeros((n + 1, 2)))))
    model.add_material(ElasticMaterial(1, "aluminium", rho, E=young, nu=0.3))
    model.add_property(prop)
    model.add_part(Part(1, kind, 1, prop.prop_id))
    model.add_elements(kind, 1, np.column_stack((nodes[:-1], nodes[1:])))
    return model


def test_truss_impact_wave_speed(device: str, precision: str) -> None:
    """Locate the half-amplitude stress front before reflection at the free end."""
    n, length, young, rho = 200, 1.0, 70e9, 2700.0
    speed = np.sqrt(young / rho)
    impact = 5.0
    m = _elastic_line("truss", n, length, TrussProperty(1, area=1e-4), young, rho)
    m.add_bc([0], fix_x=True)
    m.add_inivel(np.arange(1, n + 1), vx=-impact)
    m.output = OutputRequest(t_end=0.6 * length / speed, cfl=0.8)
    result = Solver(m, SolverConfig(device=device, precision=precision)).run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    jump = -rho * speed * impact
    stress = result.cell_fields["axial_stress"] / jump
    assert stress[:n//4].mean() == pytest.approx(1.0, rel=0.02)
    i = np.flatnonzero(stress >= 0.5)[-1]
    assert i < n - 1
    fraction = (0.5 - stress[i]) / (stress[i+1] - stress[i])
    front = (i + 0.5 + fraction) * length / n
    measured = front / result.final_time
    error = abs(measured / speed - 1)
    print(f"[M8 truss {device}/{precision}] c={measured:.9g} m/s error={error:.7%}")
    assert error < 0.02


@pytest.mark.slow
def test_beam_cantilever_first_frequency(device: str, precision: str) -> None:
    """Excite the first Euler-Bernoulli mode of a 20-element slender cantilever."""
    n, length, side, young, rho = 20, 1.0, 0.05, 70e9, 2700.0
    area, inertia = side**2, side**4 / 12
    beta = 1.875104068711961
    expected = beta**2 / (2 * np.pi * length**2) * np.sqrt(young * inertia / (rho * area))
    prop = BeamProperty(1, area=area, iyy=inertia, izz=inertia, ixx=2 * inertia, dm=0, df=0)
    m = _elastic_line("beam", n, length, prop, young, rho)
    m.add_bc([0], fix_x=True, fix_y=True, fix_z=True, fix_rx=True, fix_ry=True, fix_rz=True)
    # Seed both transverse velocity and its slope so the shear branch starts at rest
    # in the continuum limit. The free-end speed is 0.1 m/s.
    b = (np.cosh(beta) + np.cos(beta)) / (np.sinh(beta) + np.sin(beta))
    for i in range(1, n + 1):
        s = beta * i / n
        shape = np.cosh(s) - np.cos(s) - b * (np.sinh(s) - np.sin(s))
        slope = (np.sinh(s) + np.sin(s) - b * (np.cosh(s) - np.cos(s))) * beta / length
        m.add_inivel([i], vy=0.05 * shape, wz=0.05 * slope)
    m.output = OutputRequest(t_end=0.65 / expected, dt_vtk=0.01 / expected, cfl=0.8)
    tip = _TipHistory(axis=1)
    result = Solver(m, SolverConfig(device=device, precision=precision)).run(tip)
    assert result.status_code == STATUS_OK and result.reached_t_end
    measured = 0.5 / tip.crossing(rising=False)
    error = abs(measured / expected - 1)
    print(f"[M8 cantilever {device}/{precision}] f1={measured:.9g} Hz error={error:.7%}")
    assert error < 0.02


def test_shared_beam_truss_node_can_rotate(device: str, precision: str) -> None:
    m = _elastic_line("truss", 1, 1, TrussProperty(1, area=1), 100, 1)
    m.add_node(2, 0, 0)
    m.add_property(BeamProperty(2, area=1, ixx=1, iyy=1, izz=1))
    m.add_part(Part(2, "beam", 1, 2))
    m.add_elements("beam", 2, [[1, 2]])
    m.add_bc([1], fix_rx=True)
    m.add_inivel([0], wz=0)
    m.add_inivel([1], wx=3, wz=7)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    np.testing.assert_array_equal(solver.omega.numpy()[1], [0, 0, 7])
    assert solver.rot_mass.numpy()[0] == 0 < solver.rot_mass.numpy()[1]


def test_spring4_mixed_linear_and_tabulated_blocks(device: str, precision: str) -> None:
    """Linear and tabulated TYPE4 parts split into distinct formulation=4 blocks and solve identically."""
    k = 100.0
    m = Model("mixed_spring4")
    m.add_nodes([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    m.add_property(SpringProperty(1, mass=2.0, k=k))
    m.add_property(SpringProperty(2, mass=2.0, force_curve=(np.array([0.0, 1.0]), np.array([0.0, k]))))
    m.add_part(Part(1, "lin", None, 1))
    m.add_part(Part(2, "tab", None, 2))
    m.add_elements("spring", 1, [[0, 1]])
    m.add_elements("spring", 2, [[2, 3]])
    m.add_bc([0, 2], fix_x=True, fix_y=True, fix_z=True)
    m.add_bc([1, 3], fix_y=True, fix_z=True)
    m.add_inivel([1, 3], vx=0.1)
    m.output = OutputRequest(t_end=0.5, cfl=0.5)
    blocks = m.build_element_blocks()
    assert len(blocks) == 2 and all(b.formulation == 4 for b in blocks)
    res = Solver(m, SolverConfig(device=device, precision=precision)).run()
    assert res.status_code == STATUS_OK and res.reached_t_end
    tol = 1e-12 if precision == "float64" else 1e-5
    assert res.x[1, 0] == pytest.approx(res.x[3, 0], rel=tol, abs=tol)
    assert res.cell_fields["axial_force"][0] == pytest.approx(res.cell_fields["axial_force"][1], rel=tol, abs=tol)
