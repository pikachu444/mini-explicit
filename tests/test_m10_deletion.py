# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Folded shell erosion with two independently traceable rows of TYPE7 pairs.

OpenCourant engine/source/interfaces/interf/init_nodal_state.F,
engine/source/interfaces/interf/check_surface_state.F,
engine/source/interfaces/interf/check_nodal_state.F and
engine/source/interfaces/int07/i7for3.F (incremental friction and damping).
BT shell work references engine/source/elements/shell/coque/cforc3.F and
engine/source/elements/shell/coque/shell_force_assembly_kernel.cu.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, EnergyHistory, JohnsonCookMaterial, Model, OutputRequest,
    Part, PenaltyContact, ShellProperty, Solver, SolverConfig, STATUS_OK,
)


# Secondary nodes are staggered half a cell relative to the opposite arm.
# They act on opposite long edges, so no secondary also carries a reaction.
_SECONDARY = np.array([18, 16, 14, 12, 1, 3, 5, 7])
_TARGET = np.array([0, 1, 2, 3, 9, 8, 7, 6])
_DT = 1.e-4


def _folded_strip(delete: bool) -> Model:
    m = Model("TYPE7 folded strip with sequential tensile failure")
    profile = [(x, 0.) for x in range(5)] + [(x, .09375) for x in (4., 3.5, 2.5, 1.5, .5, -.5)]
    nodes = m.add_nodes([(x, y, z) for x, z in profile for y in (-1., 1.)])
    conn = [[i, i+2, i+3, i+1] for i in range(0, 20, 2)]
    m.add_material(JohnsonCookMaterial(1, "failing arm", 1024., E=1.e5, A=100., eps_max=.001))
    m.add_material(ElasticMaterial(2, "return arm", 1024., E=1.e5, nu=.3))
    m.add_property(ShellProperty(1, thickness=.0625, n_ipts=2))
    m.add_part(Part(1, "lower", 1, 1))
    m.add_part(Part(2, "fold and upper", 2, 1))
    m.add_elements("shell4", 1, conn[:4])
    m.add_elements("shell4", 2, conn[4:])
    # Point masses make Idel=0 retained contact well-defined after failure.
    m.add_point_mass(nodes[:10], .5)
    # A single free transverse DOF gives a mass-dependent normal damping
    # signal at node 7 when its left-hand neighbour finally fails.
    m.add_bc(nodes, fix_y=True, fix_rx=True, fix_ry=True, fix_rz=True)
    m.add_bc(nodes[nodes != 7], fix_z=True)
    for i, speed in enumerate((-7., -3., -1.)):
        m.add_inivel(nodes[2*i:2*i+2], vx=speed)
    m.add_inivel([7], vz=-.125)
    m.add_inivel(nodes[10:], vx=.5)
    m.add_contact(PenaltyContact(
        ContactSurfaceSpec(part_ids=[1, 2]), _SECONDARY.copy(), self_contact=True,
        gap_min=.125, stiffness=1024., friction_coeff=.5, friction_form="incremental",
        delete_segments_on_fail=delete,
    ))
    m.output = OutputRequest(t_end=28 * _DT, dt_max=_DT)
    return m


class _DeletionProbe(Solver):
    """Readback only in the test, including the normally invisible skipped pass."""

    def __init__(self, delete: bool, device: str, precision: str) -> None:
        super().__init__(_folded_strip(delete), SolverConfig(
            device=device, precision=precision, allow_cpu_fallback=False, energy_log_every=1,
        ))
        self.delete = delete
        self.tol = 1.e-5 if precision == "float32" else 1.e-10
        self.skipped: list[int] = []
        self.replayed: list[int] = []
        self.slip_force = np.zeros(8)
        self.work = np.zeros(2)
        self.max_work_error = 0.
        self.kicks = 0
        self.live = np.ones(10, dtype=bool)
        self.conn = np.vstack([b.conn for b in self.element_blocks])
        self.area = np.array([2.] * 4 + [.1875, 1.] + [2.] * 4)
        self.edges = np.vstack((self.conn[_TARGET[:4], :2], self.conn[_TARGET[4:], 2:]))

        # Replay the actual trajectory without erosion. Isolate each shell's
        # work with a one-hot active mask, retaining independent history at
        # every integration point through the instant of stress release.
        model = _folded_strip(delete)
        model.contacts.clear()
        model.materials[1].eps_max = 0.
        self.reference = Solver(model, self.config)
        self.isolated = [
            (handler, replace(block, active=wp.array(mask, dtype=wp.int32, device=self.device)))
            for handler, block in self.reference.block_states
            for mask in np.eye(block.n_elem, dtype=np.int32)
        ]
        self.increments = wp.zeros((len(self.conn), 2), dtype=wp.float64, device=self.device)
        self.shell_work = np.zeros((len(self.conn), 2))
        self.work_history: list[np.ndarray] = []
        self.before_ke: list[float] = []
        self.lost_ke: list[float] = []
        self.released: list[tuple[float, float]] = []

    def _stored_energy(self, e: int, hg: np.ndarray) -> tuple[float, float]:
        # Isotropic elastic unloading at both equal-weight Gauss points.
        # Use the non-eroding trial stress and the last accepted HG springs.
        mat = self.model.materials[1]
        prop = self.model.properties[1]
        x = self.x.numpy()[self.conn[e]].astype(float)
        area = .5 * np.linalg.norm(np.cross(x[2] - x[0], x[3] - x[1]))
        block = self.reference.block_states[0][1]
        stress = block.stress.numpy().reshape(-1, 2, 3, 3)[e].astype(float)
        trace = np.trace(stress, axis1=1, axis2=2)
        density = ((1 + mat.nu) * (stress**2).sum(axis=(1, 2)) - mat.nu * trace**2) / (2 * mat.E)
        # BT membrane and transverse modes. All rotations are constrained.
        h = prop.thickness
        km = prop.hm * mat.E * h / (12 * (1 + mat.nu))
        kb = prop.hf * mat.E * h**3 / (12 * (1 + mat.nu) * area)
        np.testing.assert_array_equal(hg[3:], 0.)
        return area * h * density.mean(), .5 * ((hg[:2] @ hg[:2]) / km + hg[2]**2 / kb)

    def _launch_internal_forces(self, dt_old: float, cfl: float) -> None:
        super()._launch_internal_forces(dt_old, cfl)
        ref = self.reference
        active = np.concatenate([b.active.numpy() for _, b in self.block_states]).astype(bool)
        lost = np.flatnonzero(self.live & ~active)
        if lost.size:
            prior_hg = ref.block_states[0][1].hg_state.numpy()[lost[0]].astype(float)
        self.increments.zero_()
        ref.f.zero_()
        ref.moment.zero_()
        for e in np.flatnonzero(self.live):
            handler, block = self.isolated[e]
            handler.launch_internal_forces(
                block, self.x, self.v, ref.f, dt_old, ref.dt_min_buf, self.increments[int(e)],
                ref.status_buf, cfl, omega=self.omega, moment=ref.moment,
            )
        assert ref.status_buf.numpy()[0] == STATUS_OK
        if lost.size:
            self.released.append(self._stored_energy(lost[0], prior_hg))
        increments = self.increments.numpy().copy()
        # _shell_section.add_deletion_work accepts the last constitutive
        # increment. BT releases the section before updating hourglass modes.
        increments[~active, 1] = 0.
        self.shell_work += increments
        self.work_history.append(self.shell_work.copy())

    def check_energy(self, history: EnergyHistory) -> None:
        records = history.records
        work = np.array(self.work_history)
        # Each reduction sums at most 10 shells over 28 increments in f64.
        roundoff = len(work) * len(self.conn) * np.finfo(float).eps
        np.testing.assert_allclose(
            [(r.internal_energy, r.hourglass_energy) for r in records],
            work.sum(axis=1), rtol=roundoff,
        )
        initial = records[0].kinetic_energy
        for e, cycle in enumerate(self.replayed):
            rec = records[cycle]
            assert rec.cycle == cycle
            removed = work[cycle, e]
            assert removed[0] > work[cycle - 1, e, 0] > 0.
            elastic, spring = self.released[e]
            assert 0. < elastic < removed[0] and 0. <= spring <= removed[1]
            np.testing.assert_array_equal(np.diff(work[cycle:, e], axis=0), 0.)
            # Compare both sides of the mass rebuild at one staggered velocity.
            # The global ledger retains accepted IE (including plastic work)
            # and HG, so only lost KE is missing from its reported balance.
            prior_ke = sum(self.lost_ke[:e])
            contact = rec.contact_normal_work + rec.contact_friction_work
            before = self.before_ke[e] + work[cycle, e:].sum() - contact
            after = rec.kinetic_energy + work[cycle, e + 1:].sum() - contact
            np.testing.assert_allclose(before - after, self.lost_ke[e] + removed.sum(),
                                       rtol=0., atol=roundoff * initial)
            restored = before + prior_ke + work[cycle, :e].sum()
            reported = initial * rec.energy_balance_ratio + prior_ke + self.lost_ke[e]
            np.testing.assert_allclose(reported, restored, rtol=roundoff)
            print(f"cycle {cycle}: removed KE {self.lost_ke[e]:.10g} J, "
                  f"IE {removed[0]:.10g} J, HG {removed[1]:.10g} J, "
                  f"stored elastic {elastic:.10g} J, HG spring {spring:.10g} J, "
                  f"restored balance error {restored / initial - 1.:.8g}")

    def _launch_contacts(self, cycle: int, t: float, dt_old: float, horizon: float,
                         *, event: float | None = None, dt12: float = 0., deleted: bool = False) -> None:
        state = self.contact_states[0]
        pending = self.status_buf.numpy()[2] != 0
        if pending:
            unchanged = (self.f, self.energy_buf, state.slot_seg_id, state.slot_ft, state.slot_side)
            before = [a.numpy().copy() for a in unchanged]
        super()._launch_contacts(cycle, t, dt_old, horizon, event=event, dt12=dt12, deleted=deleted)
        if pending:
            self.skipped.append(cycle)
            self.before_ke.append(self.compute_kinetic_energy())
            for a, old in zip(unchanged, before):
                np.testing.assert_array_equal(a.numpy(), old)
            for a in (self.contact_normal_force, self.contact_friction_force, self.nodal_k_contact):
                np.testing.assert_array_equal(a.numpy(), 0.)
            return

        active = np.concatenate([b.active.numpy() for _, b in self.block_states]).astype(bool)
        if deleted:
            self.replayed.append(cycle)
            lost = np.flatnonzero(active != self.live)
            np.testing.assert_array_equal(lost, [len(self.replayed) - 1])
            assert not active[lost[0]]
            speed = self.v.numpy()[self.conn[lost[0]]].astype(float)
            lost_lump = 1024. * .0625 * self.area[lost[0]] / 4.
            self.lost_ke.append(.5 * lost_lump * np.sum(speed**2))
            block = self.block_states[0][1]
            np.testing.assert_array_equal(block.stress.numpy().reshape(4, 2, 3, 3)[lost], 0.)
            np.testing.assert_array_equal(block.hg_state.numpy()[lost], 0.)
            self.live = active
        np.testing.assert_array_equal(active, self.live)
        self._check_reassembly()
        self._check_pairs(dt12, dt_old)

    def _check_reassembly(self) -> None:
        # BT nodal inertia from cinmas.F. The reference dimensions and
        # density give binary-exact translational masses in both precisions.
        mass = np.zeros(self.num_nodes)
        mass[:10] = .5
        inertia = np.zeros_like(mass)
        for row, area in zip(self.conn[self.live], self.area[self.live]):
            lump = 1024. * .0625 * area / 4.
            mass[row] += lump
            inertia[row] += lump * (.0625**2 / 12 + area / 9)
        count = np.bincount(self.conn[self.live].ravel(), minlength=self.num_nodes)
        np.testing.assert_array_equal(self.mass.numpy(), mass)
        np.testing.assert_allclose(self.rot_mass.numpy(), inertia, rtol=1.e-14)
        np.testing.assert_array_equal(self.node_elem_count.numpy(), count)
        state = self.contact_states[0]
        surface = state.surface
        present = self.live if self.delete else np.ones_like(self.live)
        np.testing.assert_array_equal(surface.seg_active.numpy(), present)
        orphan = (count[_SECONDARY] == 0) & self.delete
        np.testing.assert_array_equal(state.slave_nodes.numpy(), np.where(orphan, -1, _SECONDARY))
        # CSR retains even the deleted segment ids. Only the active mask
        # changes, including on the newly exposed edge at each event.
        offsets = surface.excluded_csr_indptr.numpy()
        ids = surface.excluded_csr_indices.numpy()
        for node in range(self.num_nodes):
            expected = np.flatnonzero((self.conn == node).any(axis=1))
            np.testing.assert_array_equal(ids[offsets[node]:offsets[node+1]], expected)

    def _check_pairs(self, dt12: float, dt_old: float) -> None:
        state = self.contact_states[0]
        loaded = np.tile(self.live[:4], 2) if self.delete else np.ones(8, dtype=bool)
        x = self.x.numpy().astype(float)
        v = self.v.numpy().astype(float)
        left, right = self.edges.T
        # Check that the discarded edges would still be loaded if retained.
        u = (x[_SECONDARY, 0] - x[left, 0]) / (x[right, 0] - x[left, 0])
        assert np.all((u > 0.) & (u < 1.))
        self.edge_fraction = u
        dz = x[_SECONDARY, 2] - x[left, 2]
        distance = abs(dz)
        assert np.all((distance > 0.) & (distance < .125))
        velocity = v[_SECONDARY] - v[left] - u[:, None] * (v[right] - v[left])
        vn = velocity[:, 2] * np.sign(dz)
        assert np.all(vn >= 0.)
        secant = 1024. * .125 / distance
        damping = .05 * np.sqrt(2. * self.mass.numpy()[_SECONDARY] * secant)
        fn = secant * (.125 - distance) - damping * vn
        self.slip_force -= 1024. * dt12 * velocity[:, 0]
        self.slip_force = np.clip(self.slip_force, -.5 * abs(fn), .5 * abs(fn))
        self.slip_force[~loaded] = 0.
        self.normal_force = np.where(loaded, fn * np.sign(dz), 0.)
        stiffness = secant * .125 / distance
        if dt_old:
            stiffness += damping / dt_old
        np.testing.assert_allclose(self.nodal_k_contact.numpy()[_SECONDARY],
                                   np.where(loaded, stiffness, 0.), rtol=self.tol)
        normal = self.contact_normal_force.numpy()[_SECONDARY]
        tangent = self.contact_friction_force.numpy()[_SECONDARY]
        np.testing.assert_array_equal(normal[~loaded], 0.)
        np.testing.assert_array_equal(tangent[~loaded], 0.)
        np.testing.assert_allclose(normal[:, 2], self.normal_force, rtol=self.tol)
        np.testing.assert_allclose(tangent[:, 0], self.slip_force, atol=self.tol, rtol=self.tol)
        slots = state.slot_seg_id.numpy()
        np.testing.assert_array_equal(slots[:, 0], np.where(loaded, _TARGET, -1))
        np.testing.assert_array_equal(slots[:, 1:], -1)
        np.testing.assert_array_equal(state.slot_ft.numpy()[slots < 0], 0.)
        np.testing.assert_array_equal(state.slot_side.numpy()[slots < 0], 0)
        np.testing.assert_allclose(state.slot_ft.numpy()[:, 0, 0], self.slip_force,
                                   atol=self.tol, rtol=self.tol)

    def _accumulate_contact_work(self, dt_half: float) -> None:
        # Sum one impulse per surviving pair against relative midpoint
        # velocities, independently of the nodal work reduction.
        before = self._contact_v_start.numpy().astype(float)
        after = self.v.numpy().astype(float)
        mid = .5 * (before + after)
        left, right = self.edges.T
        relative = mid[_SECONDARY] - mid[left] - self.edge_fraction[:, None] * (mid[right] - mid[left])
        self.work[0] += dt_half * (self.normal_force @ relative[:, 2])
        self.work[1] += dt_half * (self.slip_force @ relative[:, 0])
        super()._accumulate_contact_work(dt_half)
        self.kicks += 1
        measured = self.energy_buf.numpy()[5:7]
        self.max_work_error = max(self.max_work_error, np.max(abs(measured - self.work)))
        np.testing.assert_allclose(measured, self.work, rtol=self.tol, atol=1.e-14)


@pytest.mark.parametrize("delete", [False, True], ids=["Idel0", "Idel2"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_chained_self_contact_deletion(
    device: str, precision: str, delete: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    solver = _DeletionProbe(delete, device, precision)
    state = solver.contact_states[0]
    tree = state.surface.bvh
    rebuild = tree.rebuild
    rebuilt = []

    def observe_rebuild() -> None:
        # The next narrow pass repacks the row. Check stale history before
        # that pass could hide a missing invalidation during the rebuild.
        rebuilt.append(solver.skipped[-1])
        loaded = np.tile(np.arange(4) >= len(rebuilt), 2) if delete else np.ones(8, dtype=bool)
        np.testing.assert_array_equal(state.slot_seg_id.numpy()[:, 0], np.where(loaded, _TARGET, -1))
        np.testing.assert_array_equal(state.slot_ft.numpy()[~loaded], 0.)
        np.testing.assert_array_equal(state.slot_side.numpy()[~loaded], 0)
        assert np.all(state.slot_ft.numpy()[loaded, 0, 0] != 0.)
        rebuild()

    monkeypatch.setattr(tree, "rebuild", observe_rebuild)
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end and not result.contact_deactivations
    # Use the same event-by-event active set on CPU/CUDA and in both precisions.
    assert solver.skipped == rebuilt == solver.replayed == [5, 10, 20]
    assert solver.kicks == result.cycles
    solver.check_energy(result.energy_history)
    # Initial gap compression unloads as node 7 moves away from the upper arm.
    assert min(solver.lost_ke) > 0 and solver.work[0] > 0 and solver.work[1] < 0
    print(f"[{device} {precision} Idel={2 if delete else 0}] cycles {solver.replayed}, "
          f"removed KE {sum(solver.lost_ke):.9g} J, normal/friction work {solver.work} J, "
          f"max work error {solver.max_work_error:.6g} J")
