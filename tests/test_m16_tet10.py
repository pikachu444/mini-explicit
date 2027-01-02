# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenCourant starter/source/elements/solid/solide10/s10mass3.F
and engine/source/elements/solid/solide10/s10forc3.F."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from miniexp import (
    STATUS_INVERSION, STATUS_OK, ElasticMaterial, Model, OutputRequest, Part,
    SolidProperty, Solver, SolverConfig, estimate_model_memory,
)
from miniexp.io.rad import load_rad
from miniexp.model.properties import TET10_OUTPUT_BATCH
from miniexp.resources import DeviceMemoryInfo, HostMemoryInfo, plan_execution

VERTICES = np.vstack([np.zeros(3), np.eye(3)])
EDGES = np.array([(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)])


def _solid(corners: np.ndarray = VERTICES) -> Model:
    model = Model()
    model.add_nodes(np.vstack([corners, corners[EDGES].mean(axis=1)]))
    model.add_material(ElasticMaterial(1, "linear", 6., E=3., nu=0.))
    model.add_property(SolidProperty(1, isolid=1, itetra10=1000, q1_quad=0., q2_lin=0.))
    model.add_part(Part(1, "tet", 1, 1))
    model.add_elements("tet10", 1, np.arange(10).reshape(1, 10), elem_ids=[71])
    return model


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_slender_affine_shear(device: str, precision: str) -> None:
    model = _solid(np.array([[0., 0., 0.], [1., 0., 1.], [0., 1., 1.], [1., 1., 2.+1./128.]]))
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    velocity = np.zeros_like(model.nodes)
    velocity[:, 0] = model.nodes[:, 2]
    solver.v.assign(velocity.astype(precision))
    dt = 1.e-6
    solver._launch_internal_forces(dt, .8)
    assert solver.status_buf.numpy()[0] == 0
    target = np.zeros((3, 3))
    target[0, 2] = target[2, 0] = 1.
    stress = solver.block_states[0][1].stress.numpy()
    error = np.max(np.abs(stress / (1.5 * dt) - target))
    print(f"tet10 slender shear {device} {precision} normalized stress error {error:.9g}")
    assert error <= (1.e-4 if precision == "float32" else 1.e-9)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_mass_and_quadratic_field(device: str, precision: str) -> None:
    model = _solid()
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    handler, block = solver.block_states[0]
    np.testing.assert_allclose(solver.mass.numpy(), [1./32]*4 + [7./48]*6, rtol=1.e-14)
    velocity = np.zeros_like(model.nodes)
    velocity[:, 0] = model.nodes[:, 0]**2
    solver.v.assign(velocity.astype(precision))
    solver.dt_min_buf.fill_(1.e10)
    dt = .001
    solver._launch_internal_forces(dt, .8)
    assert solver.status_buf.numpy()[0] == 0
    rel = 1.e-10 if precision == "float64" else 1.e-5
    beta = (5.-np.sqrt(5.))/20.
    x = np.array([beta, 1.-3.*beta, beta, beta])
    expected = 6.*dt*x/(1.-dt*x)
    stress = block.stress.numpy()
    np.testing.assert_allclose(stress[:, 0, 0], expected, rtol=rel)
    fields = handler.extract_cell_fields(block)
    np.testing.assert_allclose(fields["pressure"], [-expected.mean()/3.], rtol=rel)
    np.testing.assert_allclose(fields["von_mises"], [expected.max()], rtol=rel)
    assert np.linalg.norm(solver.f.numpy().sum(axis=0)) < rel*dt


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_reject_inversion_before_commit(device: str, precision: str) -> None:
    cfg = SolverConfig(device=device, precision=precision)
    with pytest.raises(ValueError, match="element ID 71"):
        Solver(_solid(VERTICES[[0, 2, 1, 3]]), cfg)
    solver = Solver(_solid(), cfg)
    _, block = solver.block_states[0]
    # Edge 1-2 bends back near vertex 2. The corner tetrahedron remains
    # positive and the first quadrature point would accumulate work.
    x = solver.x.numpy().copy()
    x[4, 0] = 1.1
    solver.x.assign(x)
    solver.v.assign(x)
    solver._launch_internal_forces(.001, .8)
    assert tuple(solver.status_buf.numpy()[:2]) == (STATUS_INVERSION, 71)
    assert not np.any(solver.f.numpy())
    assert not np.any(solver.energy_buf.numpy())
    assert not np.any(block.stress.numpy())


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("shape", ["zero", "negative", "interior", "midpoint"])
def test_inversion_between_quadrature_points(device: str, precision: str, shape: str) -> None:
    solver = Solver(_solid(), SolverConfig(device=device, precision=precision))
    original = solver.x.numpy().copy()
    folded = original.copy()
    if shape in ("zero", "negative"):
        # det J at vertex 2 is 1 - 4*(x_5 - .5), while all four
        # quadrature points have positive determinants.
        folded[4, 0] = .75 if shape == "zero" else .8
    else:
        # On the 1-2 edge det J = (1 - 3.5*r)*(1 - 2.5*r),
        # negative between 2/7 and 2/5, positive at every node and IP.
        folded[5, 1] = -.375
        folded[8, 2] = -.125
    if shape == "midpoint":
        solver.v.assign(2.*(original - folded))
    else:
        solver.x.assign(folded)
    solver._launch_internal_forces(1., .8)
    assert tuple(solver.status_buf.numpy()[:2]) == (STATUS_INVERSION, 71)
    assert not np.any(solver.f.numpy())
    assert not np.any(solver.energy_buf.numpy())
    assert not np.any(solver.block_states[0][1].stress.numpy())


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_viscosity_compression(device: str, precision: str) -> None:
    model = _solid()
    qa, qb = 1.1, .05
    model.properties[1].q1_quad = qa
    model.properties[1].q2_lin = qb
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    solver.v.assign(-model.nodes.astype(precision))
    solver._launch_internal_forces(0., .8)
    assert solver.status_buf.numpy()[0] == 0
    # At the first kick only bulk pressure contributes. The dilation
    # virtual work is 3*p*V with V=1/6 and four equal subvolumes.
    compression = 3.*np.cbrt(1./24.)
    pressure = 6.*compression*(qa**2*compression + qb*np.sqrt(3./6.))
    relative = 1.e-10 if precision == "float64" else 1.e-5
    assert np.sum(solver.f.numpy()*model.nodes) == pytest.approx(.5*pressure, rel=relative)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_mixed_memory_mass_rebuild_and_vtk(tmp_path: Path, device: str, precision: str) -> None:
    model = _solid()
    model.add_nodes([[0., 0., -1.]])
    model.add_elements("tet4", 1, [[0, 2, 1, 10]], elem_ids=[72])
    model.add_inivel([4], vx=1.)
    model.output = OutputRequest(t_end=1.e-4, output_dir=str(tmp_path))
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    size = np.dtype(precision).itemsize
    scratch = 10 * (4 + 4 + 24) if size == 4 else 0
    fixed = (31 + 6) * size + 8 + size + 4
    expected = 64 + 4 * 11 * size + 3 * size + fixed + scratch
    tet10, tet4 = solver.element_blocks
    assert tet10.estimate_block_bytes(size) == expected
    total = expected + tet4.estimate_block_bytes(size)
    assert solver.resource_plan.estimate.element_bytes == total
    assert estimate_model_memory(model, solver.element_blocks, precision).element_bytes == total
    result = solver.run()
    assert result.status_code == STATUS_OK and result.vtk_pvd_path
    data = ET.parse(max(result.vtk_pvd_path.parent.glob("*.vtu")))
    for name, values in (("types", [24, 10]), ("offsets", [10, 14]),
                         ("connectivity", [*range(10), 0, 2, 1, 10])):
        raw = data.findtext(f".//DataArray[@Name='{name}']")
        np.testing.assert_array_equal(np.fromstring(raw, sep=" "), values)
    assert result.cell_fields["von_mises"].shape == (2,)
    assert result.cell_fields["von_mises"][0] > 0.
    solver.mass.zero_()
    solver.node_elem_count.zero_()
    solver.block_states[1][1].active.zero_()
    for handler, block in solver.block_states:
        handler.reassemble_active_mass(block, solver.mass, solver.node_elem_count)
    np.testing.assert_allclose(solver.mass.numpy(), [1./32]*4 + [7./48]*6 + [0.], rtol=1.e-14)
    np.testing.assert_array_equal(solver.node_elem_count.numpy(), [1]*10 + [0])


@pytest.mark.host
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_output_peak_is_bounded_and_reserved(precision: str) -> None:
    model = _solid()
    model.add_elements("tet10", 1, np.tile(np.arange(10), (TET10_OUTPUT_BATCH, 1)))
    blocks = model.build_element_blocks()
    estimate = estimate_model_memory(model, blocks, precision)
    n = TET10_OUTPUT_BATCH + 1
    assert estimate.host_bytes == estimate.host_cell_output_bytes
    assert estimate.host_bytes >= n*40 + TET10_OUTPUT_BATCH*4*4*9*8
    # The next complete block keeps its two scalar outputs and active mask,
    # while temporary pointwise tensors use the same sequential workspace.
    doubled = estimate_model_memory(model, blocks + blocks, precision)
    assert doubled.host_bytes - estimate.host_bytes == 40*n
    gpu = DeviceMemoryInfo("cuda:0", "test", True, 2**30, 2**30)
    limit = estimate.host_bytes - 1
    with pytest.raises(MemoryError, match="Insufficient host RAM"):
        plan_execution(model, blocks, device="cuda:0", precision=precision, memory_buffer_frac=0.,
                       _host_mem_override=HostMemoryInfo(limit, limit), _device_mem_override=gpu)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_output_batch_boundary(device: str, precision: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from miniexp.elements import tet10
    from miniexp.precision import get_precision

    n = TET10_OUTPUT_BATCH + 1
    model = _solid()
    model.add_elements("tet10", 1, np.tile(np.arange(10), (n - 1, 1)))
    block, = model.build_element_blocks()
    handler = tet10.Tet10Handler()
    state = handler.init_block(block, model.nodes, device, get_precision(precision))
    samples = np.arange(4*n, dtype=precision)
    stress = np.zeros((4*n, 3, 3), dtype=precision)
    stress[:, 0, 0] = samples
    state.stress.assign(stress)
    sizes = []
    original = tet10.solid_stress_invariants

    def observe(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sizes.append(len(batch))
        return original(batch)

    monkeypatch.setattr(tet10, "solid_stress_invariants", observe)
    fields = handler.extract_cell_fields(state)
    assert sizes == [4*TET10_OUTPUT_BATCH, 4]
    np.testing.assert_allclose(fields["von_mises"], samples[3::4])
    np.testing.assert_allclose(fields["pressure"], -samples.reshape(n, 4).mean(axis=1, dtype=float)/3.)
    np.testing.assert_array_equal(fields["active"], np.ones(n, dtype=np.int32))


@pytest.mark.host
@pytest.mark.parametrize("invalid", ["order", "property", "pressure"])
def test_unsupported(invalid: str) -> None:
    model = _solid()
    if invalid == "order":
        model.element_meshes[0].conn[0, 4:6] = [5, 4]
    elif invalid == "property":
        model.properties[1].itetra10 = 2
    else:
        model.add_pressure([[0, 1, 2, 2]], 1.)
    with pytest.raises(ValueError, match="tet10"):
        model.validate()


@pytest.mark.host
def test_rad_units_and_rows(tmp_path: Path) -> None:
    path = tmp_path / "tet10.rad"
    coords = _solid().nodes
    nodes = "\n".join(f"{i} {x} {y} {z}" for i, (x, y, z) in enumerate(1000.*coords, 1))
    deck = (
        "/BEGIN\nsolid\n2024 0\nMg mm s\nkg m s\n"
        "/PART/1\nsolid\n1 1\n/PROP/SOLID/1\nsolid\n1 2 0 0 1000 0 1000\n"
        "/MAT/LAW1/1\nlinear\n6.e-12\n3.e-6 0\n/NODE\n"
        f"{nodes}\n/TETRA10/1\n71\n1 2 3 4 5 6 7 8 9 10\n/END\n"
    )
    path.write_text(deck, encoding="ascii")
    model = load_rad(path)
    np.testing.assert_allclose(model.nodes, coords)
    assert model.materials[1].rho == pytest.approx(6.)
    assert model.materials[1].E == pytest.approx(3.)
    np.testing.assert_array_equal(model.element_meshes[0].conn, [np.arange(10)])
    prop = model.properties[1]
    assert (prop.q1_quad, prop.q2_lin) == (1.1, .05)
    for row, expected in (("0 0", (1.1, .05)), ("1.8 0", (1.8, .05)), ("0 .07", (1.1, .07))):
        shared = deck.replace("/MAT/", row + "\n/MAT/").replace("/END", "/TETRA4/1\n72 1 2 3 4\n/END")
        path.write_text(shared, encoding="ascii")
        prop = load_rad(path).properties[1]
        assert (prop.q1_quad, prop.q2_lin) == expected
    for old, new in (("9 10", "9"), ("71\n", ""), ("9 10", "9 10 11"),
                     ("0 1000 0", "0 3 0"), ("1 2 0 0", "1 0 0 0")):
        path.write_text(deck.replace(old, new), encoding="ascii")
        with pytest.raises(ValueError):
            load_rad(path)
