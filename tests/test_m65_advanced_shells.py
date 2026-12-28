# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/elements/sh3n/coque3n/c3curv3.F and c3fint3.F
# OpenCourant engine/source/elements/shell/coquez/czdef.F and czfintn.F
# OpenCourant starter/source/properties/shell/hm_read_prop01.F
# OpenCourant engine/source/elements/sh3n/coquedk/cncoef3.F

"""M6.5 C0 triangles and physical hourglass shell verification."""

from functools import cache

import numpy as np
import pytest
import warp as wp

from miniexp import (
    STATUS_OK, ElasticMaterial, JohnsonCookFailure, JohnsonCookMaterial, Model, OutputRequest, Part,
    PlasticStrainFailure, ShellProperty, Solver, SolverConfig, SolidProperty,
)
from miniexp.io.rad import load_rad
from miniexp.io.units import resolve_unit_scale
from test_m6_shell4 import (
    OC_ROOT, _NativeShell, _TipSink, _build_plate_mesh, _native_shell_comparison, _run_native_shell,
    _split_triangles, _write_shell_rad_deck,
)

FORMULATIONS = pytest.mark.parametrize("kind", ["tri3", "qeph"])
PRECISIONS = pytest.mark.parametrize("prec", ["float64", "float32"])


def _model(kind, coords, quads, *, ish3n=2, nu=0.3, material=None, **props):
    m = Model(kind)
    m.add_nodes(coords)
    m.add_material(material or ElasticMaterial(1, "Al", 2700.0, E=70e9, nu=nu))
    m.add_property(ShellProperty(1, thickness=0.01, ishell=24 if kind == "qeph" else 1,
                                 ish3n=ish3n, **props))
    m.add_part(Part(1, "plate", 1, 1))
    if kind == "tri3":
        m.add_elements("tri3", 1, _split_triangles(quads))
    else:
        m.add_elements("shell4", 1, quads)
    m.output = OutputRequest(t_end=2e-4, cfl=0.6)
    return m


@pytest.mark.slow
@FORMULATIONS
@PRECISIONS
def test_cantilever(device, prec, kind):
    length, width, t = 0.2, 0.04, 0.01
    inertia = width * t**3 / 12
    expected = 10 * length**3 / (3 * 70e9 * inertia)
    f1 = 1.875104068711961**2 / (2*np.pi*length**2) * np.sqrt(70e9*inertia/(2700*width*t))
    x, q, fixed, tip = _build_plate_mesh(length, width, 10, 2)
    m = _model(kind, x, q, nu=0.0)
    m.add_bc(fixed, fix_x=True, fix_y=True, fix_z=True, fix_rx=True, fix_ry=True, fix_rz=True)
    for node, load in zip(tip, (2.5, 5.0, 2.5)):
        m.add_load([int(node)], fz=load)
    m.output = OutputRequest(t_end=1.15/f1, dt_vtk=1/(160*f1), cfl=0.8)
    sink = _TipSink(tip)
    res = Solver(m, SolverConfig(device=device, precision=prec)).run(output_sink=sink)
    assert res.status_code == STATUS_OK and res.reached_t_end
    ts, z = np.array(sink.times), np.array(sink.tip_z)
    period = 2 * ts[z.argmax()]
    mask = ts <= period
    disp = np.trapezoid(z[mask], ts[mask]) / ts[mask][-1]
    de, fe = abs(disp/expected - 1), abs(1/(period*f1) - 1)
    rec = res.energy_history.records[-1]
    ratio = rec.hourglass_energy / rec.internal_energy
    print(f"[{kind} cantilever {device}/{prec}] w={disp:.9e} f1={1/period:.6f} "
          f"errors={de:.7%},{fe:.7%} HG/IE={ratio:.8e}")
    assert de < 0.05 and fe < 0.05
    assert 0 <= ratio < 0.01
    if kind == "tri3":
        assert ratio == 0


@pytest.fixture(scope="module")
def native_shell(tmp_path_factory: pytest.TempPathFactory):
    """Run each selected deck once per module, independent of Warp device and precision."""
    @cache
    def reference(*, ishell: int, triangles: bool = False, cylindrical: bool = False) -> _NativeShell:
        return _run_native_shell(tmp_path_factory.mktemp("shell_oc"), ishell=ishell,
                                 triangles=triangles, cylindrical=cylindrical)

    return reference


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.skipif(not (OC_ROOT / "exec" / "starter_win64.exe").exists()
                    or not (OC_ROOT / "exec" / "engine_win64.exe").exists(),
                    reason="OpenCourant binary unavailable")
@FORMULATIONS
@PRECISIONS
def test_native(native_shell, device, prec, kind):
    ref = native_shell(ishell=24 if kind == "qeph" else 1, triangles=kind == "tri3", cylindrical=kind == "qeph")
    _native_shell_comparison(ref, device=device, precision=prec)

    if kind == "qeph":
        _native_shell_comparison(native_shell(ishell=24), device=device, precision=prec)


def _evaluate(solver, x, v, w, dt):
    """Place x exactly at the midpoint of a single increment."""
    for attr, values in (("x", x + 0.5*dt*v), ("v", v), ("omega", w)):
        setattr(solver, attr, wp.array(values, dtype=solver.prec.wp_vec3, device=solver.device))
    solver.f.zero_()
    solver.moment.zero_()
    solver.dt_min_buf.fill_(1e20)
    solver._launch_internal_forces(dt_old=dt, cfl=0.6)
    assert solver._check_status_or_raise(1, dt) == STATUS_OK
    return solver.f.numpy().astype(float), solver.moment.numpy().astype(float)


@PRECISIONS
def test_free_equilateral_default_cfl(device, prec):
    m = Model("free equilateral")
    m.add_nodes([[0., 0., 0.], [0.1, 0., 0.], [0.05, np.sqrt(3)*0.05, 0.]])
    m.add_material(ElasticMaterial(1, "Al", 2700., E=70e9, nu=0.))
    m.add_property(ShellProperty(1, thickness=0.01, n_ipts=5, ish3n=2))
    m.add_part(Part(1, "plate", 1, 1))
    m.add_elements("tri3", 1, [[0, 1, 2]])
    m.add_inivel([0], vz=0.001)
    m.output = OutputRequest(t_end=3e-4, cfl=0.9)
    result = Solver(m, SolverConfig(device=device, precision=prec, energy_log_every=1)).run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    history = result.energy_history.records
    ratio = np.array([r.total_energy / history[0].kinetic_energy for r in history])
    print(f"[free triangle {device}/{prec}] dt={history[1].dt:.12g} "
          f"E/E0={ratio[-1]:.12g} peak={ratio.max():.12g} max|v|={abs(result.v).max():.12g}")
    # KE lags IE by half a step. Near the stability limit their O(dt)
    # sampling offset causes large bounded oscillations in the raw sum.
    assert 0 < ratio.min() and ratio.max() < 3.0
    assert ratio[-1] == pytest.approx(1.0, abs=0.02)


def _plastic_square(device, prec):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    material = JohnsonCookMaterial(1, "Al", 2700., E=70e9, nu=0.3, A=150e6, B=0.)
    model = _model("qeph", x, q, material=material, hm=0., hf=0., hr=0.)
    mode = np.zeros_like(x)
    mode[q[0], 0] = [1., -1., 1., -1.]
    return Solver(model, SolverConfig(device=device, precision=prec)), x, mode


@PRECISIONS
def test_plastic_hourglass_cfl(device, prec):
    # Apply the same prescribed rates at a fixed midpoint geometry. After
    # yielding, the perfect-plastic tangent must freeze both HG increments.
    histories = []
    # The remaining four columns are transverse shear, which stays elastic.
    columns = [0, 1, 2, 3, 6, 7, 8, 9]
    for cfl in (0.6, 0.15):
        sol, x, mode = _plastic_square(device, prec)
        sol.dt_min_buf.fill_(1.e20)
        sol._launch_internal_forces(dt_old=0., cfl=cfl)
        step = float(sol.dt_min_buf.numpy()[0])
        block = sol.block_states[0][1]
        w = np.roll(mode, 1, axis=1)
        _evaluate(sol, x, 2.*mode, 100.*w, 1.e-5)
        initial = block.hg_state.numpy()[:, columns]
        assert initial[0, 0] > 0 and initial[0, 2] > 0
        _evaluate(sol, x, 500.*x, 0.*w, 1.e-5)
        assert np.all(block.state.numpy()[:, 0] > 0.)
        elapsed = 0.
        while elapsed < 2.e-5:
            dt = min(step, 2.e-5 - elapsed)
            _evaluate(sol, x, 100.*x + 2.*mode, 100.*w, dt)
            elapsed += dt
        final = block.hg_state.numpy()[:, columns]
        print(f"[QEPH {device}/{prec} CFL={cfl}] dt={step:.8g}, HG={final[0, [0, 2]]}")
        histories.append(final)
        np.testing.assert_allclose(final, initial, rtol=1.e-6, atol=0.)
    np.testing.assert_allclose(*histories, rtol=1.e-6, atol=0.)


@PRECISIONS
@pytest.mark.parametrize("bending", [False, True], ids=["membrane", "bending"])
def test_hourglass_elastic_unloading(device, prec, bending):
    sol, x, mode = _plastic_square(device, prec)
    # For this square the active eta pair is (s, -nu*s). In bending
    # CZFINTN weights the equivalent stress by 5*t/16 before comparison.
    a11 = 70e9 / (1. - 0.3**2)
    limit = 150e6 / (0.85 * np.sqrt(1. + 0.3 + 0.3**2))
    if bending:
        limit *= 16. / (5. * 0.01)
    dt = 1.e-5
    speed = limit * 0.1 / (2. * a11 * dt)
    v, w = (0.*mode, np.roll(mode, 1, axis=1)) if bending else (mode, 0.*mode)
    measured = []
    # Remain above yield even after reversal. A yield check alone would
    # incorrectly reduce the final unloading increment by a factor of 1000.
    for fraction in (0.995, 10., -0.003):
        _evaluate(sol, x, v*speed*fraction, w*speed*fraction, dt)
        measured.append(sol.block_states[0][1].hg_state.numpy()[0, 2 if bending else 0] / limit)
    tol = 2.e-6 if prec == "float32" else 1.e-11
    np.testing.assert_allclose(measured, [0.995, 1.005, 1.002], rtol=tol)


@PRECISIONS
def test_qeph_global_yield_at_zero_centroid_stress(device, prec):
    sol, x, mode = _plastic_square(device, prec)
    mat = sol.block_states[0][1].block.materials[1]
    dt, amplitude = 1e-5, 0.3e-3
    v = amplitude / dt * mode
    _evaluate(sol, x, v, 0*x, dt)
    physical, viscous = sol.energy_buf.numpy()[:2]
    # CZFINTN: saturated membrane reduction EH1=0.999, square K=4t*A11/3.
    elastic = 0.5 * (4*0.01/3) * mat.E/(1-mat.nu**2) * amplitude**2
    print(f"[QEPH global yield {device}/{prec}] work={physical:.12g} J")
    assert not sol.block_states[0][1].stress.numpy().any()
    assert viscous == 0 and physical < 0.1
    assert physical == pytest.approx(0.001*elastic, rel=1e-10 if prec == "float64" else 1e-4)


@PRECISIONS
@pytest.mark.parametrize("kind", ["bt", "qeph", "tri3"])
def test_single_fiber_membrane_only(device, prec, kind):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    sol = Solver(_model(kind, x, q, n_ipts=1), SolverConfig(device=device, precision=prec))
    w = np.zeros_like(x)
    w[:, 1] = 1.
    f, moment = _evaluate(sol, x, 0*x, w, 1e-6)
    assert not f.any() and not moment.any()
    assert not sol.energy_buf.numpy()[:2].any()
    if kind != "tri3":
        # Independently excite the transverse and rotational HG modes.
        v = np.zeros_like(x)
        v[q[0], 2] = [10., -10., 10., -10.]
        w[q[0], 1] = [1., -1., 1., -1.]
        f, moment = _evaluate(sol, x, v, w, 1e-5)
        assert not f.any() and not moment.any()
        assert not sol.block_states[0][1].hg_state.numpy().any()
        assert not sol.energy_buf.numpy()[:2].any()


@PRECISIONS
def test_warped_qeph_rigid_motion(device, prec):
    x, q, _, _ = _build_plate_mesh(0.12, 0.09, 1, 1)
    x[3] += [0.013, -0.009, 0.022]
    sol = Solver(_model("qeph", x, q), SolverConfig(device=device, precision=prec))
    w = np.tile([20., -30., 40.], (4, 1))
    v = np.cross(w, x - x.mean(axis=0)) + [10., -5., 3.]
    dt = 1.e-6
    f, moment = _evaluate(sol, x, v, w, dt)
    b = sol.block_states[0][1]
    # Stress is a direct strain diagnostic for LAW1. Bending HG columns
    # carry stress per length and the other columns carry stress.
    stress_scale = 70e9 * dt * np.linalg.norm(w[0])
    glass = b.hg_state.numpy().astype(float)
    glass[:, [2, 3, 8, 9]] *= 0.12
    tol = 1.e-12 if prec == "float64" else 5.e-6
    assert np.max(abs(b.stress.numpy())) < tol*stress_scale
    assert np.max(abs(glass)) < tol*stress_scale
    assert np.max(abs(f)) < tol*stress_scale*0.01*0.12
    assert np.max(abs(moment)) < tol*stress_scale*0.01*0.12**2
    assert np.max(abs(sol.energy_buf.numpy()[:2])) < tol**2*stress_scale**2/70e9*0.01*0.12**2


@PRECISIONS
@pytest.mark.parametrize("ish3n", [1, 2])
def test_tri_patch(device, prec, ish3n):
    x, q, _, _ = _build_plate_mesh(1, 1, 2, 2)
    x[4, :2] = [0.53, 0.48]
    dt, nu = 1e-7, 0.3
    for shear in (False, True):
        m = _model("tri3", x, q, ish3n=ish3n)
        sol = Solver(m, SolverConfig(device=device, precision=prec))
        v = x[:, [1, 0, 2]] if shear else x * [1, -nu, 0]
        f, _ = _evaluate(sol, x, v, np.zeros_like(x), dt)
        handler, b = sol.block_states[0]
        sig = b.stress.numpy().astype(float)
        scale = 70e9 * dt
        vm = np.sqrt(3)*scale/(1+nu) if shear else scale
        tol = 1e-11 if prec == "float64" else 2e-6
        assert np.max(abs(sig[:, 2, 2])) / scale < tol
        assert np.max(abs(np.trace(sig, axis1=1, axis2=2)/scale - (0 if shear else 1))) < tol
        assert np.max(abs(handler.extract_cell_fields(b)["von_mises"]/vm - 1)) < tol
        assert np.linalg.norm(f[4]) / (scale * 0.01) < 1e-6
        assert b.hg_state.shape == (8, 0) and sol.energy_buf.numpy()[1] == 0


@PRECISIONS
@pytest.mark.parametrize("ish3n", [1, 2])
def test_tri_spin(device, prec, ish3n):
    x, q, _, _ = _build_plate_mesh(0.2, 0.2, 2, 2)
    m = _model("tri3", x, q, ish3n=ish3n)
    w = np.tile([20., -30., 40.], (len(x), 1))
    v = np.cross(w, x - x.mean(axis=0)) + [10., -5., 3.]
    for i, (u, r) in enumerate(zip(v, w)):
        m.add_inivel([i], vx=u[0], vy=u[1], vz=u[2], wx=r[0], wy=r[1], wz=r[2])
    cfg = SolverConfig(device=device, precision=prec)
    res = Solver(m, cfg).run()
    assert res.status_code == STATUS_OK
    first, last = res.energy_history.records[0], res.energy_history.records[-1]
    assert abs(last.kinetic_energy/first.kinetic_energy - 1) < 1e-3
    assert abs(last.internal_energy/first.kinetic_energy) < 1e-4
    sol = Solver(m, cfg)
    # Successive Cayley rotations have exactly skew midpoint velocity gradients.
    dt = 1e-6
    spin = np.array([[0., -40., -30.], [40., 0., -20.], [30., 20., 0.]])
    for _ in range(4):
        mid = np.linalg.solve(np.eye(3) - 0.5*dt*spin, x.T).T
        v = mid @ spin.T
        f, torque = _evaluate(sol, mid, v, w, dt)
        x = mid + 0.5*dt*v
        tol = 1e-11 if prec == "float64" else 5e-6
        scale = 70e9 * dt * np.linalg.norm(w[0])
        assert np.max(abs(sol.block_states[0][1].stress.numpy())) < tol*scale
        assert np.max(abs(f)) < tol*scale*0.01*0.2
        assert np.max(abs(torque)) < tol*scale*0.01*0.2**2


@FORMULATIONS
@PRECISIONS
def test_bending_latch_and_deletion(device, prec, kind):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    mat = JohnsonCookMaterial(1, "Al", 2700., E=70e9, nu=0.3, A=150e6, B=100e6, n=0.3)
    m = _model(kind, x, q, material=mat)
    m.add_failure(PlasticStrainFailure(fail_id=1, mat_id=1, eps_p_max=0.0001))
    m.add_point_mass([0], 0.125)
    sol = Solver(m, SolverConfig(device=device, precision=prec))
    handler, b = sol.block_states[0]
    dt = 1e-5
    # Quadratic deflection and matching rotations give uniform curvature.
    w, v = np.zeros_like(x), np.zeros_like(x)
    w[:, 1] = 1e5 * x[:, 0]
    v[:, 2] = -0.5 * x[:, 0] * w[:, 1]
    _evaluate(sol, x, v, w, dt)
    fields = handler.extract_cell_fields(b)
    assert np.all(fields["eff_plastic_strain"] > 1e-4)
    assert np.all(fields["damage"] == 1)
    failed = b.fail_state.numpy()[:, 0].copy() == 1
    assert np.all(failed.reshape(-1, 5)[:, [0, 4]])
    assert not np.any(failed.reshape(-1, 5)[:, 2])
    assert np.all(b.active.numpy() == 1)
    _evaluate(sol, x, -0.01*v, -0.01*w, dt)
    assert np.all(b.stress.numpy()[failed] == 0)
    assert np.all(b.fail_state.numpy()[failed, 0] == 1)
    if kind == "qeph":
        assert b.hg_state.shape == (1, 12)
        b.hg_state.fill_(1.0)  # catch stale columns even on a constant-curvature patch
    _evaluate(sol, x, x * [2000, 0, 0], 0*w, dt)
    assert not b.active.numpy().any()
    assert not b.stress.numpy().any() and not b.hg_state.numpy().any()
    assert not sol.rot_mass.numpy().any() and not sol.node_elem_count.numpy().any()
    np.testing.assert_array_equal(sol.mass.numpy(), [0.125, 0, 0, 0])


@PRECISIONS
def test_hourglass_stiffness(device, prec):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    dt, speed = 1e-5, 2.0
    w = np.zeros_like(x)
    w[q[0], 1] = speed * np.array([1., -1., 1., -1.])
    # CZFINTN on a square: generalized bending stiffness A11*t^3/9.
    k = 70e9/(1 - 0.3**2) * 0.01**3 / 9
    for kind in ("bt", "qeph"):
        m = _model(kind, x, q, hm=0., hf=0., hr=0.)
        sol = Solver(m, SolverConfig(device=device, precision=prec))
        f, torque = _evaluate(sol, x, 0*x, w, dt)
        ie, hg = sol.energy_buf.numpy()[:2]
        assert hg == 0 and not f.any()
        if kind == "bt":
            assert ie == 0 and not torque.any()
        else:
            tol = 1e-11 if prec == "float64" else 2e-6
            assert ie == pytest.approx(0.5*k*(dt*speed)**2, rel=tol)
            np.testing.assert_allclose(torque[:, 1], -k*dt*w[:, 1]/4, rtol=tol)


@PRECISIONS
@pytest.mark.parametrize("warped", [False, True])
@FORMULATIONS
def test_virtual_power_and_equilibrium(device, prec, kind, warped):
    x, q, _, _ = _build_plate_mesh(0.12, 0.09, 1, 1)
    x[3, :2] += [0.013, -0.009]
    if warped:
        x[3, 2] = 0.022
    m = _model(kind, x, q, hm=0., hf=0., hr=0., ish3n=1)
    sol = Solver(m, SolverConfig(device=device, precision=prec))
    rng = np.random.default_rng(65)
    w = rng.normal(size=x.shape) * 20
    v = rng.normal(size=x.shape)
    dt = 1.e-6
    _evaluate(sol, x, v, w, dt)
    # Re-evaluate frozen resultants at the same geometry as the strain operator.
    f, torque = _evaluate(sol, x, v, w, 0.)
    tol = 1e-11 if prec == "float64" else 3e-6
    scale = np.linalg.norm(f)
    assert scale > 0 and np.linalg.norm(f.sum(axis=0)) < tol*scale
    assert np.linalg.norm((np.cross(x, f) + torque).sum(axis=0)) < tol*scale*0.12
    if kind == "qeph":
        nodes = x[q[0]]
        normals = np.cross(np.roll(nodes, -1, axis=0)-nodes, np.roll(nodes, 1, axis=0)-nodes)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        assert np.max(abs(np.sum(normals * torque[q[0]], axis=1))) < tol*scale*0.12
        assert np.linalg.norm(sol.block_states[0][1].hg_state.numpy()) > 0
    power = -np.sum(f*v + torque*w)
    assert power > 0
    assert abs(2*sol.energy_buf.numpy()[0] / (power*dt) - 1) < tol


@pytest.mark.slow
@PRECISIONS
def test_warped_energy(device, prec):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    x[q[0], 2] = [0.01, -0.01, 0.01, -0.01]
    m = _model("qeph", x, q)
    for i, speed in zip(q[0], (1., -1., 1., -1.)):
        m.add_inivel([int(i)], vz=speed)
    # KE is staggered by half a step. Resolve the high-frequency alternating
    # mode sufficiently to bound the O(dt) sampling error throughout the run.
    m.output = OutputRequest(t_end=3e-4, cfl=0.01)
    res = Solver(m, SolverConfig(device=device, precision=prec, energy_log_every=1)).run()
    assert res.status_code == STATUS_OK
    samples = res.energy_history.records
    e0 = samples[0].kinetic_energy
    error = max(abs(r.total_energy/e0 - 1) for r in samples)
    print(f"[warped {device}/{prec}] max energy drift={error:.8%} "
          f"peak IE/E0={max(r.internal_energy for r in samples)/e0:.8%}")
    assert max(r.internal_energy for r in samples) > 0.5*e0
    assert 0 < samples[-1].hourglass_energy < e0 and error < 0.01


SI = ("kg", "m", "s")
GMM, KGMM = ("g", "mm", "ms"), ("kg", "mm", "ms")


@pytest.mark.host
def test_import_shell_damping(tmp_path):
    def read(ishell, dn, dm=0., h=(0.01, 0.01, 0.01)):
        sp, _ = _write_shell_rad_deck(tmp_path, "damping", SI, SI, ishell=ishell, iplas=1)
        lines = sp.read_text().splitlines()
        lines[lines.index("/PROP/SHELL/1")+3] = "".join(f"{v:20.6f}" for v in (*h, dm, dn))
        sp.write_text("\n".join(lines)+"\n")
        p = load_rad(sp).properties[1]
        assert p.dm == (.015 if ishell == 24 else 0.)
        return p.hm, p.hf, p.hr

    assert read(24, 0.) == (0.015,)*3
    assert read(24, 0.03, h=(0., 0., 0.)) == (0.03,)*3
    with pytest.warns(UserWarning, match="QEPH ignores Hm/Hf/Hr.*Dn"):
        assert read(24, 0., h=(0., 0.02, 0.01)) == (0.015,)*3
    assert read(1, 0., h=(0.02, 0., 0.04)) == (0.02, 0.01, 0.04)
    for ishell, dn, dm in [(1, 0.03, 0.), (0, 0.03, 0.), (24, -0.01, 0.), (24, 0., 0.03)]:
        with pytest.raises(ValueError, match="Unsupported shell damping"):
            read(ishell, dn, dm)


@pytest.mark.host
@FORMULATIONS
def test_fractional_quadrature_rejected(kind):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    with pytest.raises(ValueError, match="n_ipts"):
        _model(kind, x, q, n_ipts=1.9).validate()


@pytest.mark.slow
@pytest.mark.parametrize("kind,ish3n,iplas", [("tri3", 1, 0), ("tri3", 2, 1), ("qeph", 0, 1)])
@PRECISIONS
def test_units(tmp_path, device, prec, kind, ish3n, iplas):
    ref = None
    worst = 0.0
    for i, (src, dst) in enumerate(((SI, SI), (GMM, GMM), (KGMM, KGMM), (SI, ("Mg", "mm", "s")))):
        sp, ep = _write_shell_rad_deck(tmp_path, f"unit{i}", src, dst, ish3n=ish3n,
                                       triangles=kind == "tri3", ishell=24 if kind == "qeph" else 0,
                                       iplas=iplas)
        m = load_rad(sp, ep)
        prop = m.properties[1]
        assert prop.ish3n == (ish3n or 2) and prop.iplas == 1
        assert prop.ishell == (24 if kind == "qeph" else 1)
        result = Solver(m, SolverConfig(device=device, precision=prec)).run()
        assert result.status_code == STATUS_OK
        scale = resolve_unit_scale(dst, SI)
        rec = result.energy_history.records[-1]
        values = [(result.x-result.x0)*scale.length, result.v*scale.velocity,
                  result.cell_fields["von_mises"]*scale.stress, rec.internal_energy*scale.energy,
                  rec.kinetic_energy*scale.energy, rec.hourglass_energy*scale.energy]
        if ref is None:
            ref, cycles = values, result.cycles
            assert rec.internal_energy > 0 and rec.kinetic_energy > 0
            continue
        assert result.cycles == cycles
        for actual, expected in zip(values, ref):
            magnitude = np.max(np.abs(expected))
            if magnitude == 0:
                assert not np.any(actual)
            else:
                worst = max(worst, np.max(np.abs(actual - expected))/magnitude)
    print(f"[units {kind} {ish3n} {device}/{prec}] max relative error={worst:.9e}")
    # Coordinate subtraction amplifies float32 roundoff by L/|displacement|.
    assert worst < (1e-11 if prec == "float64" else 5e-4)


def test_sh3n_rejections(tmp_path):
    for ish3n, iplas, error in [(30, 0, "Ish3n=30"), (31, 0, "Ish3n=31"), (1, 2, "Iplas=2")]:
        sp, _ = _write_shell_rad_deck(tmp_path, "bad", SI, SI, triangles=True, ish3n=ish3n, iplas=iplas)
        with pytest.raises(ValueError, match=error):
            load_rad(sp)
    sp0, _ = _write_shell_rad_deck(tmp_path, "warn0", SI, SI, triangles=True, ish3n=2, iplas=0)
    with pytest.warns(UserWarning, match="Iplas=0"):
        m0 = load_rad(sp0)
    assert m0.properties[1].iplas == 1
    sp1, _ = _write_shell_rad_deck(tmp_path, "nowarn1", SI, SI, triangles=True, ish3n=2, iplas=1)
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        load_rad(sp1)
    assert not any("Iplas=0" in str(w.message) for w in caught)
    sp, _ = _write_shell_rad_deck(tmp_path, "bad", SI, SI, triangles=True)
    original = sp.read_text()
    sp.write_text(original.replace(f"{1:10d}{1:10d}{2:10d}{5:10d}", f"{1:10d}{1:10d}{2:10d}{2:10d}"))
    with pytest.raises(ValueError, match="Degenerate /SH3N"):
        load_rad(sp)
    failure = "/FAIL/JOHNSON/1\n0.1 0.1 -1.5 0.0 0.0\n1.0 0 0 0.0\n         1\n"
    sp.write_text(original.replace("/NODE\n", failure + "/NODE\n", 1))
    with pytest.raises(ValueError, match="FAILIP=1.*SH3N"):
        load_rad(sp)
    x, q, _, _ = _build_plate_mesh(1, 1, 1, 1)
    x[:, 1] = 0
    with pytest.raises(ValueError, match="degenerate"):
        Solver(_model("tri3", x, q), SolverConfig(device="cpu"))


@PRECISIONS
def test_mixed_formulations(device, prec):
    x, q, _, _ = _build_plate_mesh(0.4, 0.1, 4, 1)
    m = Model("mixed")
    m.add_nodes(np.vstack((x, x[:2]+[0, 0, 0.1], x[5:7]+[0, 0, 0.1])))
    m.add_material(ElasticMaterial(1, "Al", 2700., E=70e9, nu=0.3))
    for i in range(4):
        m.add_property(ShellProperty(i+1, thickness=0.01, ishell=24 if i == 1 else 1,
                                     ish3n=1 if i == 2 else 2))
        m.add_part(Part(i+1, "shell", 1, i+1))
        if i < 2:
            m.add_elements("shell4", i+1, q[i:i+1])
        else:
            m.add_elements("tri3", i+1, _split_triangles(q[i:i+1]))
    m.add_property(SolidProperty(5))
    m.add_part(Part(5, "solid", 1, 5))
    m.add_elements("hex8", 5, [[0, 1, 6, 5, 10, 11, 13, 12]])
    m.add_elements("tet4", 5, [[1, 2, 6, 11]])
    m.output = OutputRequest(t_end=2e-6, cfl=0.6)
    m.add_inivel([4, 9], vz=1.0)
    m.validate()
    sol = Solver(m, SolverConfig(device=device, precision=prec))
    assert [(b.elem_type, b.formulation) for b in sol.element_blocks] == [
        ("shell4", 1), ("shell4", 24), ("tri3", 1), ("tri3", 2), ("hex8", 0), ("tet4", 0),
    ]
    assert [bs.hg_state.shape[1] for _, bs in sol.block_states[:4]] == [5, 12, 0, 0]
    res = sol.run()
    assert res.status_code == STATUS_OK and np.all(res.mass > 0)
    assert res.energy_history.records[-1].internal_energy > 0


@PRECISIONS
def test_warping_curvature(device, prec):
    # A saddle with alternating height z under equal biaxial strain rate
    # develops k_xy = 8*z*rate/A from the final three terms of CZDEF.
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    x[q[0], 2] = [0.01, -0.01, 0.01, -0.01]
    sol = Solver(_model("qeph", x, q), SolverConfig(device=device, precision=prec))
    _evaluate(sol, x, x*[1., 1., 0.], 0*x, 1.e-5)
    zeta, _ = np.polynomial.legendre.leggauss(5)
    expected = (70e9/2.6)*0.005*zeta*(8*0.01/0.1**2)*1.e-5
    measured = sol.block_states[0][1].stress.numpy()[:, 0, 1]
    error = np.max(abs(measured-expected))/np.max(abs(expected))
    assert error < (1e-11 if prec == "float64" else 1e-5)


@pytest.mark.parametrize("ish3n", [1, 2])
def test_mixed_spin_shear(device, ish3n):
    x, q, _, _ = _build_plate_mesh(1, 1, 1, 1)
    m = _model("tri3", x, q, ish3n=ish3n, nu=0.)
    sol = Solver(m, SolverConfig(device=device, precision="float64"))
    dt = 1e-4
    grad = np.array([[2., 5.], [0., -1.]])
    v = np.column_stack((x[:, :2] @ grad.T, np.zeros(len(x))))
    f, _ = _evaluate(sol, x, v, 0*x, dt)

    def polar(a):
        u, _, vt = np.linalg.svd(a)
        return u @ vt

    # Independent global-coordinate reference. The first edge stays
    # horizontal here, so the current local components are also global.
    old, cur = np.eye(2) - 0.5*dt*grad, np.eye(2) + 0.5*dt*grad
    to_cur = polar(cur)
    if ish3n == 2:
        total = polar(cur @ np.linalg.inv(old))
        to_mid = polar(np.linalg.inv(old))
        to_cur = polar(np.eye(2) + total @ (to_cur @ to_mid).T) @ to_cur
    expected = to_cur @ (70e9*dt*(grad+grad.T)/2) @ to_cur.T
    sig = sol.block_states[0][1].stress.numpy()[0]
    np.testing.assert_allclose(sig[:2, :2], expected, rtol=1e-12)
    assert np.linalg.norm(f) > 0


@FORMULATIONS
def test_plastic_hold_does_not_repeat_damage(device, kind):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    mat = JohnsonCookMaterial(1, "Al", 2700., E=70e9, nu=0.3, A=150e6, B=100e6, n=0.3)
    m = _model(kind, x, q, material=mat)
    m.add_failure(JohnsonCookFailure(fail_id=1, mat_id=1, D1=0.1))
    sol = Solver(m, SolverConfig(device=device, precision="float64"))
    _evaluate(sol, x, x*[500, 0, 0], 0*x, 1e-5)
    b = sol.block_states[0][1]
    damage = b.fail_state.numpy().copy()
    assert np.all((damage > 0) & (damage < 1))
    _evaluate(sol, x, 0*x, 0*x, 1e-5)
    np.testing.assert_allclose(b.fail_state.numpy(), damage, rtol=1e-9)


@FORMULATIONS
def test_mass_timestep_and_mixed_quadrature(device, kind):
    x, q, _, _ = _build_plate_mesh(0.12, 0.09, 2, 1)
    m = Model(kind)
    m.add_nodes(x)
    m.add_material(ElasticMaterial(1, "Al", 2700., E=70e9, nu=0.3))
    for i, count in enumerate((3, 9)):
        m.add_property(ShellProperty(i+1, thickness=0.01, ishell=24, n_ipts=count))
        m.add_part(Part(i+1, "plate", 1, i+1))
        if kind == "tri3":
            m.add_elements("tri3", i+1, q[i:i+1, :3])
        else:
            m.add_elements("shell4", i+1, q[i:i+1])
    m.output = OutputRequest(t_end=1e-5)
    sol = Solver(m, SolverConfig(device=device, precision="float64"))
    (handler, b), = sol.block_states
    assert b.max_ipts == 9
    area = 0.06*0.09 * (0.5 if kind == "tri3" else 1.)
    inertia = 0.01**2/12 + area*(2/9 if kind == "tri3" else 1/12)
    mass = sol.mass.numpy()
    assert mass.sum() == pytest.approx(2*2700*0.01*area, rel=1e-13)
    np.testing.assert_allclose(sol.rot_mass.numpy(), mass*inertia, rtol=1e-13)
    _evaluate(sol, x, 0*x, 0*x, 0.)
    c = np.sqrt(70e9*0.7/(2700*1.3*0.4))
    dt = 0.6*0.06*0.09/np.hypot(0.06, 0.09)/c
    step = sol.dt_min_buf.numpy()[0]
    if kind == "tri3":
        # The coupled eigenvalue bound can be tighter than the altitude cap.
        assert 0 < step <= dt*(1+1e-13)
    else:
        # The default QEPH Dn=.01 reduces the Courant limit even at Dm=0.
        assert step == pytest.approx(dt*(np.sqrt(1. + .01**2) - .01), rel=1e-13)
    _evaluate(sol, x, x*[1, -0.3, 0], 0*x, 1e-6)
    np.testing.assert_allclose(handler.extract_cell_fields(b)["pressure"], -70e3/3, rtol=1e-11)
