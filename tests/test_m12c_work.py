# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M12c force and energy clocks for the original and all-facet punch.

OpenCourant engine/source/constraints/general/impvel/fixvel.F:195,372-376,831-834
and engine/source/output/th/hist2.F:315-327. The T01 contact bucket can
vanish on separation even if i7for3.F applied a viscous traction.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from m10_replay import ReplaySolver
from m12c_control import summed_trace
from m12c_trajectory import compare_storage
from test_m12b_indent import TOOL_MASS, Trace, _mini, _peak, _residuals
from test_m12b_native import EDGES, Metrics, _metrics, indentation


def _strokes(t: np.ndarray, cumulative: np.ndarray) -> np.ndarray:
    return np.diff(np.interp(EDGES, t, cumulative))


def _sum(increments: np.ndarray) -> np.ndarray:
    return np.r_[0., np.cumsum(increments)]


@dataclass
class Budget:
    reported: float
    drift: float
    centered: float


def _budget(label: str, a: Trace, hg: np.ndarray, kinetic: np.ndarray,
            interface: np.ndarray) -> Budget:
    """Close the work identity with the physical impulse, including startup."""
    t, v = a.time, a.velocity
    midpoint = .5 * (t[:-1] + t[1:])
    target = np.interp(midpoint, np.array([0., 10., 23., 43., 56., 66., 70.]) * 1.e-6,
                       [0., -10., -10., 10., 10., 0., 0.])
    np.testing.assert_allclose(v[1:], target, atol=2.e-4)
    vbar = .5 * (v[:-1] + v[1:])
    drive = np.diff(a.impulse)
    contact = np.diff(a.contact_impulse)
    inertia = TOOL_MASS * np.diff(v)
    dz = np.diff(a.displacement)
    drift = _sum(a.force[1:] * dz)
    centered = _sum(drive * vbar)
    inertial = _sum(inertia / a.kick[1:] * dz)
    punch_ke = .5 * TOOL_MASS * v**2
    np.testing.assert_allclose(_sum(inertia * vbar), punch_ke, atol=1.e-12)
    np.testing.assert_allclose(centered, punch_ke - _sum(contact * vbar),
                               atol=.002 * _peak(a.work), rtol=0.)
    phase = _sum(a.force[1:] * v[1:] * a.kick[1:]) - centered
    width = _sum(a.force[1:] * v[1:] * (np.diff(t) - a.kick[1:]))
    output = drift - centered - phase - width
    assert _peak(output) <= .002 * _peak(a.work)
    assert _peak(a.balance) <= .05 * _peak(a.work)
    assert _peak(a.impulse + a.contact_impulse - TOOL_MASS * v) <= .002 * _peak(a.impulse)
    values = dict(drive=a.impulse, contact=a.contact_impulse, reported=a.work,
                  drift=drift, centered=centered, inertia_drift=inertial,
                  phase=phase, width=width, output=output, internal=a.internal,
                  kinetic=kinetic, hg=hg, interface=interface, deficit=-a.balance)
    print(label, "steps", len(t) - 1, "peak N", _peak(a.force), _peak(a.contact),
          "peak displacement integration error J", _peak(output))
    for name, y in values.items():
        first, second = _strokes(t, y)
        print(f"{name} {first:.9g} {second:.9g} net={first+second:.9g}")
    return Budget(*[float(np.interp(EDGES[-1], t, y)) for y in (a.work, drift, centered)])


def _native_budget(folder: Path) -> Budget:
    with (folder / "xpullT01.csv").open(encoding="ascii") as file:
        names = next(csv.reader(file))
        data = dict(zip(names, np.loadtxt(file, delimiter=",").T, strict=True))
    t, dt = data["time"], data["TIME STEP"]
    z, v, r = (y for key, y in data.items() if key.startswith("punch "))
    impulse = np.r_[0., r[:-1]]
    contact = TOOL_MASS * v - impulse
    kick = .5 * (dt[:-1] + np.r_[0., dt[:-2]])
    force = np.diff(impulse) / kick
    work = data["EXTERNAL WORK"]
    # The next reaction kick is already in REACZ. fixvel adds the first
    # half of its power integral now and postpones the rest until the next row.
    power = force * .5 * (v[1:] + v[:-1])
    prediction = np.cumsum(kick * power)[:-1] + .5 * dt[:-2] * power[1:]
    error = _peak(prediction - work[1:-1])
    print("peak native output reconstruction error J", error)
    assert error < 1.e-5
    kinetic = data["KINETIC ENERGY"] + data["ROTATION ENERGY"]
    hg, interface = data["HOURGLASS ENERGY"], data["CONTACT ENERGY"]
    internal = data["INTERNAL ENERGY"]
    mechanical = kinetic + hg + internal
    trace = Trace(t, z, v, np.r_[0., force], impulse, work, np.r_[0., np.diff(contact) / kick],
                  internal, mechanical, mechanical + interface - work, contact, np.r_[0., kick])
    return _budget("native", trace, hg, kinetic, interface)


_SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                   [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])


def _geometry(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrated trilinear shape gradients from the volume derivative."""
    signs = _SIGNS
    gradient = np.zeros_like(x)
    for point in signs / np.sqrt(3.):
        factors = 1. + signs * point
        deriv = signs * np.roll(factors, 1, axis=1) * np.roll(factors, 2, axis=1) / 8.
        jac = deriv.T @ x
        cofactor = np.cross(jac[..., [1, 2, 0], :], jac[..., [2, 0, 1], :])
        gradient += deriv @ cofactor
    # V is homogeneous of degree three in the coordinates.
    volume = (x * gradient).sum(axis=(-1, -2)) / 3.
    assert np.all(volume > 0.)
    return volume, gradient / volume[..., None, None]


def _element_work(solver: ReplaySolver, frames: list[tuple[float, tuple[np.ndarray, ...]]]) -> np.ndarray:
    """Integrate only the current batch. Its initial state closes the preceding batch."""
    times, group = zip(*frames, strict=True)
    dt = np.diff(times)
    (_, slab), = solver._deformable_states
    conn = slab.conn.numpy()
    ref = slab.vol0.numpy()
    mat, prop = solver.model.materials[1], solver.model.properties[1]
    speed = np.sqrt(mat.E * (1.-mat.nu) / ((1.+mat.nu) * (1.-2.*mat.nu) * mat.rho))
    modes = np.array([[1, 1, -1, -1, -1, -1, 1, 1], [1, -1, -1, 1, -1, 1, 1, -1],
                      [1, -1, 1, -1, 1, -1, 1, -1], [-1, 1, -1, 1, 1, -1, 1, -1]])
    pos, vel, stress, forces = (np.stack(rows) for rows in zip(*group, strict=True))
    x, v = pos[1:, conn], vel[1:, conn]
    # Strain uses the midpoint, while the force and characteristic
    # lengths use the committed configuration.
    _, mid = _geometry(x - .5 * dt[:, None, None, None] * v)
    vol, grad = _geometry(x)
    compression = np.maximum(0., -(v * mid).sum(axis=(-1, -2)))
    length = 1. / np.sqrt(2. * (grad**2).sum(axis=(-1, -2)))
    u = compression * length
    q = mat.rho * ref * u * (prop.q1_quad * u + prop.q2_lin * speed)
    bulk = dt * (q * compression).sum(axis=1)
    gamma = modes - (modes @ x) @ grad.swapaxes(-2, -1)
    rate2 = ((gamma @ v)**2).sum(axis=(-1, -2))
    visc = .25 * prop.hg_visc * mat.rho * ref * speed / np.cbrt(vol)
    damping = dt * (visc * rate2).sum(axis=1)

    # Corotation preserves isotropic complementary energy and each modal
    # force norm. Hold V and each FB stiffness at this step's value when
    # taking differences, since both change with the slab geometry.
    density = ((1.+mat.nu) * (stress**2).sum(axis=(-1,-2))
               - mat.nu * np.trace(stress, axis1=-2, axis2=-1)**2) / (2. * mat.E)
    elastic = (vol * np.diff(density, axis=0)).sum(axis=1)
    basis = .5 * _SIGNS.T @ grad
    area = np.cross(basis[..., [1, 2, 0], :], basis[..., [2, 0, 1], :])
    lengths = vol[..., None] * np.linalg.norm(area, axis=-1)
    lengths = np.concatenate((lengths, np.cbrt(vol)[..., None]), axis=-1)
    k = prop.hg_stiff * mat.E / (24. * (1. + mat.nu)) * lengths
    norms = (forces.reshape(len(group), len(ref), 4, 3)**2).sum(axis=-1)
    stiffness = (np.diff(norms, axis=0) / (2. * k)).sum(axis=(-1, -2))
    return np.column_stack((bulk, damping, elastic, stiffness))


def _check_element_work(a: Trace, hg: np.ndarray, batches: list[np.ndarray]) -> None:
    bulk, damping, elastic, stiffness = np.concatenate(batches).T
    for name, increments, response, total in (("bulk", bulk, elastic, a.internal),
                                              ("HG", damping, stiffness, hg)):
        dissipated = _sum(increments)
        stored = _sum(response)
        np.testing.assert_allclose(stored + dissipated, total, atol=1.e-8, rtol=0.)
        assert np.min(increments) >= 0. and stored.min() >= -1.e-8
        print(name, "viscous J / stiffness work J at reversal and end",
              np.interp(EDGES[1:], a.time, dissipated), np.interp(EDGES[1:], a.time, stored))


def _run(folder: Path, cfl: float, device: str, precision: str, summed: bool,
         reference: Metrics) -> Budget:
    """Keep the M12b replay and capture extra fields in the same batches."""
    replay = ReplaySolver.replay
    detailed = device == "cpu" and precision == "float64"
    batches = []
    histories = []

    def capture(solver, observe, **fields):
        frames = []

        def sample(time, positions, speeds, stress, modes, **values):
            frames.append((time, (positions, speeds, stress, modes)))
            if len(frames) == ReplaySolver.batch_size + 1:
                batches.append(_element_work(solver, frames))
                # Detach the overlap row from the previous batch before reuse.
                frames[:] = [(time, tuple(field.copy() for field in frames[-1][1]))]
            observe(time, **values)

        if detailed:
            (_, slab), = solver._deformable_states
            fields.update(positions=solver.x, speeds=solver.v, stress=slab.stress,
                          modes=slab.hg_state.flatten())
        result = replay(solver, sample if detailed else observe, **fields)
        if len(frames) > 1:
            batches.append(_element_work(solver, frames))
        frames.clear()
        histories.append(result.energy_history.records)
        return result

    runner = summed_trace if summed else _mini.__wrapped__
    with patch.object(ReplaySolver, "replay", capture):
        a = runner(folder, cfl, device, precision)
    records, = histories
    assert max(_residuals(a)) <= .05
    hg = np.array([r.hourglass_energy for r in records])
    kinetic = np.array([r.kinetic_energy for r in records])
    interface = -np.array([r.contact_normal_work for r in records])
    result = _budget("sum" if summed else "owner", a, hg, kinetic, interface)
    if detailed:
        _check_element_work(a, hg, batches)
    actual = _metrics(a.time, a.impulse, a.contact_impulse, a.work, a.force, a.contact)
    for name in ("drive_impulse", "contact_impulse", "work"):
        expected = getattr(reference, name)
        np.testing.assert_allclose(getattr(actual, name), expected, atol=.10 * _peak(expected), rtol=0.)
    np.testing.assert_allclose(actual.peak_force, reference.peak_force, rtol=.15, atol=0.)
    return result


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_work_clocks(indentation: tuple[Path, float, Metrics], device: str, precision: str) -> None:
    """An accounting regression. Physical qualification is separate in docs/m12c.md."""
    folder, cfl, reference = indentation
    print(device, precision, cfl)
    native = _native_budget(folder)
    owner, summed = (_run(folder, cfl, device, precision, flag, reference) for flag in (False, True))
    if device == "cpu" and precision == "float64":
        # A no-op split would silently invalidate the causal comparison.
        assert abs(owner.reported - summed.reported) > 1.e-8
    gap = owner.reported - native.reported
    terms = dict(owner_clock=owner.reported-owner.centered,
                 ownership=owner.centered-summed.centered,
                 unresolved=summed.centered-native.centered,
                 native_clock=native.centered-native.reported)
    print("reported gap J", gap, terms)
    assert sum(terms.values()) == pytest.approx(gap, abs=1.e-12)


@pytest.mark.native
@pytest.mark.slow
def test_contact_storage_on_native_trajectory(indentation: tuple[Path, float, Metrics]) -> None:
    folder, _, _ = indentation
    compare_storage(folder)
