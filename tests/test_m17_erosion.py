# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Free tensile separation, OpenCourant engine/source/materials/mat/mat028/sigeps28.F.

The constant-cap coupon is synthetic. The free interface transmits a
nonzero impulse before the thin layer fails. Only the survivor contributes
to the following Courant step. Both part skins are selected from the start.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from miniexp import (
    ContactSurfaceSpec, HoneycombFailure, HoneycombMaterial, Model, OutputRequest, Part,
    PenaltyContact, SolidProperty, Solver, SolverConfig, STATUS_OK,
)
from miniexp.model.contact import extract_surface


_FACE = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
_H = .125
_LIMIT = .01
_SPEED = 10.
_RHO = 100.
_E = 1.e6
_GAP = .01
_CLEARANCE = .00125


def _base(height: float) -> Model:
    model = Model("Free LAW28 tensile coupon")
    model.add_nodes([(x, y, z) for z in (0., height) for x, y in _FACE])
    model.add_property(SolidProperty(1, isolid=1, aligned_orthotropic=True, hg_visc=0., hg_stiff=0.))
    model.add_material(HoneycombMaterial(1, "base", _RHO, E=_E, cap=1.e4))
    model.add_part(Part(1, "base", 1, 1))
    model.add_elements("hex8", 1, [range(8)], elem_ids=[31])
    model.output = OutputRequest(t_end=.001, cfl=.07)
    return model


def _coupon(point_mass: float) -> Model:
    model = _base(1.)
    model.add_nodes([(x, y, 1. + _H) for x, y in _FACE])
    model.add_material(HoneycombMaterial(2, "skin", _RHO, E=_E, cap=1.e4))
    model.add_failure(HoneycombFailure(1, 2, limits=(0., 0., _LIMIT, 0., 0., 0.)))
    model.add_part(Part(2, "skin", 2, 1))
    model.add_elements("hex8", 2, [range(4, 12)], elem_ids=[79])
    model.add_inivel(range(8, 12), vz=_SPEED)
    if point_mass:
        model.add_point_mass(range(8, 12), point_mass)

    # The inactive top face would enter the probe gap on the rupture step.
    probe = model.add_node(.5, .5, 1. + _H + _GAP + _CLEARANCE)
    model.add_point_mass([probe], 1.)
    for part in (1, 2):
        model.add_contact(PenaltyContact(
            surface=ContactSurfaceSpec(part_ids=[part]), slave_nodes=[probe],
            stiffness=1.e5, gap_min=_GAP, delete_segments_on_fail=True,
        ))
    return model


@pytest.mark.host
def test_shared_all_has_no_unique_deletion_owner() -> None:
    model = _coupon(0.)
    both = ContactSurfaceSpec(part_ids=[1, 2], include_interior=True)
    with pytest.raises(ValueError, match="Ambiguous parent for shared contact segment"):
        extract_surface(model, both, contact=replace(model.contacts[0], surface=both))


@pytest.mark.host
def test_merged_exterior_cannot_track_newly_exposed_solid_face() -> None:
    model = _coupon(0.)
    both = ContactSurfaceSpec(part_ids=[1, 2])
    merged = replace(model.contacts[0], surface=both)
    model.contacts[:] = [merged]
    with pytest.raises(ValueError, match="cannot expose shared solid faces"):
        model.validate()
    with pytest.raises(ValueError, match="cannot expose shared solid faces"):
        extract_surface(model, both, contact=merged)
    model.failures.clear()
    model.validate()
    assert len(extract_surface(model, both, contact=merged).conn) == 10


def _check_skin(solver: Solver, x: np.ndarray) -> None:
    survivor, removed = (state.surface for state in solver.contact_states)
    np.testing.assert_array_equal(removed.seg_active.numpy(), np.zeros(6))
    live = survivor.conn.numpy()[survivor.seg_active.numpy().astype(bool)]
    # Reconstruct all six planes independently of the facet numbering.
    expected = {frozenset(np.flatnonzero(axis == side))
                for axis in solver.model.nodes[:8].T for side in (0., 1.)}
    assert len(live) == 6
    assert {frozenset(face) for face in live} == expected
    interface, = (x[face] for face in live if min(face) == 4)
    assert np.cross(interface[1] - interface[0], interface[2] - interface[0])[2] > 0.


@pytest.mark.parametrize("point_mass", [0., 1.])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_free_tensile_deletion(device: str, precision: str, point_mass: float) -> None:
    tol = 1.e-4 if precision == "float32" else 1.e-9
    config = SolverConfig(device=device, precision=precision, energy_log_every=1, allow_cpu_fallback=False)
    solver = Solver(_coupon(point_mass), config)
    base, skin = (state for _, state in solver.block_states)
    for block, n_fail in ((base, 0), (skin, 1)):
        assert (block.n_state, block.n_fail_state) == (12, n_fail)
        used = sum(array.capacity for name, array in vars(block).items()
                   if name != "_x0_init" and isinstance(array, wp.array))
        assert used <= block.block.estimate_block_bytes(np.dtype(precision).itemsize)
    before = solver.mass.numpy().copy()
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    initial, loaded, broken, after = result.energy_history.records[:4]

    # First drift is force free. During the next kick the unit-area skin
    # loads the shared nodes in tension and decelerates the outer nodes.
    dz = _SPEED * loaded.dt
    eps = dz / (_H + .5 * dz)
    impulse = _E * eps * .5 * (loaded.dt + broken.dt)
    moving_mass = .5 * _H * _RHO + 4. * point_mass
    v_top = _SPEED - impulse / moving_mass
    v_shared = impulse / (.5 * _RHO * (1. + _H))
    opening = (v_top - v_shared) * broken.dt
    rupture = eps + opening / (_H + dz + .5 * opening)
    assert eps < _LIMIT < rupture
    assert dz < _CLEARANCE < dz + v_top * broken.dt
    np.testing.assert_array_equal(base.elem_ids.numpy(), [31])
    np.testing.assert_array_equal(skin.elem_ids.numpy(), [79])
    np.testing.assert_array_equal(result.cell_fields["active"], [1, 0])
    np.testing.assert_array_equal(skin.fail_state.numpy(), [[1.]])
    assert skin.state.numpy()[0, 2] == pytest.approx(rupture, rel=tol)
    np.testing.assert_array_equal(skin.stress.numpy(), 0.)
    np.testing.assert_array_equal(skin.hg_state.numpy(), 0.)
    np.testing.assert_array_equal(result.v[-1], 0.)
    _check_skin(solver, result.x)

    np.testing.assert_array_equal(solver.node_elem_count.numpy(), [1] * 8 + [0] * 5)
    np.testing.assert_allclose(result.mass, [_RHO / 8.] * 8 + [point_mass] * 4 + [1.], rtol=1.e-12)
    np.testing.assert_allclose(before - result.mass, [0.] * 4 + [_RHO * _H / 8.] * 8 + [0.], rtol=1.e-12)
    removed_p = .5 * _RHO * _H * (v_top + v_shared)
    np.testing.assert_allclose(solver.compute_linear_momentum() + [0., 0., removed_p],
                               [0., 0., moving_mass * _SPEED], rtol=0., atol=tol * moving_mass * _SPEED)

    # KE uses the incoming half-step velocities. The eroded cell keeps its
    # previously integrated work in cumulative IE, with no rupture increment
    # or separate fracture-energy term. The survivor now stores elastic work.
    removed_ke = .25 * _RHO * _H * (v_top**2 + v_shared**2)
    before_ke = .5 * moving_mass * v_top**2 + .25 * _RHO * (1. + _H) * v_shared**2
    assert initial.kinetic_energy == pytest.approx(.5 * moving_mass * _SPEED**2, rel=tol)
    assert broken.kinetic_energy + removed_ke == pytest.approx(before_ke, rel=tol)
    work = .5 * _E * eps**2 * (_H + dz)
    stretch = v_shared * broken.dt
    base_work = .5 * _E * (stretch / (1. + .5 * stretch))**2 * (1. + stretch)
    assert loaded.internal_energy == pytest.approx(work, rel=tol)
    assert broken.internal_energy == pytest.approx(work + base_work, rel=tol)

    # At the same clock an intact twin has identical incoming velocities.
    # Only the broken cell skips the clipped midpoint stress work. Disable
    # the probe on the twin, since the missing face would otherwise load it.
    intact = _coupon(point_mass)
    intact.contacts.clear()
    intact.failures.clear()
    intact.output = replace(intact.output, t_end=broken.time)
    twin = Solver(intact, config).run()
    assert twin.status_code == STATUS_OK and twin.reached_t_end and twin.cycles == 2
    intact_end = twin.energy_history.records[-1]
    assert intact_end.kinetic_energy == pytest.approx(before_ke, rel=tol)
    omitted = .5 * (_E * eps + 1.e4) * (rupture - eps) * (_H + dz + opening)
    assert intact_end.internal_energy - broken.internal_energy == pytest.approx(omitted, rel=tol)

    # The kinetic change over the kick is exactly J dot mean half-step
    # relative velocity. IE spans two whole drifts instead. Their mismatch
    # is already present in the intact twin and vanishes with refinement.
    kick_loss = impulse * .5 * (_SPEED + v_top - v_shared)
    intact_residual = intact_end.total_energy - initial.total_energy
    assert intact_residual == pytest.approx(work + omitted + base_work - kick_loss, rel=tol)
    residual = broken.total_energy + removed_ke - initial.total_energy
    assert residual == pytest.approx(intact_residual - omitted, rel=tol)
    control = Solver(_base(1. + stretch), config).run()
    assert control.status_code == STATUS_OK and control.reached_t_end
    assert after.dt > 2. * broken.dt
    assert after.dt == pytest.approx(control.energy_history.records[1].dt, rel=tol)
    print(f"LAW28 {device} {precision} point={point_mass:g} kg/node t={broken.time:.9g} s "
          f"strain={rupture:.9g} IE_before={loaded.internal_energy:.9g} J "
          f"removed_p={removed_p:.9g} kg m/s removed_KE={removed_ke:.9g} J "
          f"intact_residual={intact_residual:.9g} omitted={omitted:.9g} residual={residual:.9g} J "
          f"dt={broken.dt:.9g}->{after.dt:.9g} s")


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_rupture_energy_refinement(device: str, precision: str) -> None:
    """Separate time truncation from any finite fracture-energy parameter."""
    config = SolverConfig(device=device, precision=precision, energy_log_every=1, allow_cpu_fallback=False)
    # True strain e implies current volume H exp(e) for this unit-area cell.
    # The tensile cap is reached exactly at the strain limit.
    critical_work = _E * _H * (_LIMIT * np.exp(_LIMIT) - np.expm1(_LIMIT))
    for refinement in (1, 64):
        model = _coupon(0.)
        model.contacts.clear()
        model.output = OutputRequest(t_end=.0002, cfl=.07 / refinement)
        broken = Solver(model, config).run()
        assert broken.status_code == STATUS_OK and broken.reached_t_end
        np.testing.assert_array_equal(broken.cell_fields["active"], [1, 0])
        records = broken.energy_history.records
        # Removal of the moving outer face causes the sole large KE drop.
        event, = (b for a, b in zip(records, records[1:])
                  if a.kinetic_energy - b.kinetic_energy > .5 * records[0].kinetic_energy)
        model.failures.clear()
        model.output = replace(model.output, t_end=event.time)
        twin = Solver(model, config).run()
        assert twin.status_code == STATUS_OK and twin.reached_t_end and twin.cycles == event.cycle
        velocities = twin.v[4:12].astype(np.float64)
        removed_ke = .5 * (_RHO * _H / 8.) * np.sum(velocities**2)
        residual = event.total_energy + removed_ke - records[0].total_energy
        intact = twin.energy_history.records[-1]
        intact_residual = intact.total_energy - records[0].total_energy
        skipped = intact.internal_energy - event.internal_energy
        assert skipped > 0.
        tol = 1.e-4 if precision == "float32" else 1.e-9
        assert residual == pytest.approx(intact_residual - skipped, abs=tol * critical_work)
        # The base stores a small but nonzero amount of elastic work at the
        # event. Its motion through this drift is identical in both runs.
        height = np.mean(twin.x[4:8, 2].astype(np.float64) - twin.x[:4, 2])
        strain = np.log(height)
        base_work = _E * (strain * height - np.expm1(strain))
        errors = np.abs([residual, intact_residual, skipped, event.internal_energy - base_work - critical_work])
        print(f"LAW28 {device} {precision} refinement={refinement} cycle={event.cycle} "
              f"IE={event.internal_energy:.9g} J base={base_work:.9g} J limit={critical_work:.9g} J "
              f"residual={residual:.9g} intact={intact_residual:.9g} skipped={skipped:.9g} J")
        if refinement == 1:
            coarse = errors
        else:
            assert np.all(errors < coarse)
            assert np.all(errors < .03 * critical_work)
