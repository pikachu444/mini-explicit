# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bending patch, OpenCourant engine/source/interfaces/interf/i2for3.F."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from examples.m9_contact import grid
from m10_replay import ReplaySolver
from m11_bending_deck import T1
from miniexp import ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, SolidProperty, SolverConfig
from miniexp.model import TiedContact


def solid(continuous: bool, *, nx: int = 10, nz: int = 2, left: int = 2, right: int = 4) -> Model:
    """Hex8 cantilever with distributed tip traction and a midspan cut."""
    model = Model("solid bending")
    model.add_material(ElasticMaterial(1, "elastic", 2700., E=70.e9, nu=0.))
    model.add_property(SolidProperty(1))
    spans = [(0, nx, right)] if continuous else [(0, nx//2, left), (nx//2, nx, right)]
    for part, (start, end, ny) in enumerate(spans, 1):
        model.add_part(Part(part, "beam", 1, 1))
        xyz, cells = grid(np.linspace(0., .2, nx+1)[start:end+1], np.linspace(0., .04, ny+1),
                          np.linspace(-.005, .005, nz+1))
        nodes = model.add_nodes(xyz)
        model.add_elements("hex8", part, nodes[cells])
        if part == 1:
            model.add_bc(nodes[xyz[:, 0] == 0.], fix_x=True, fix_y=True, fix_z=True)
            faces = cells[:, [1, 2, 6, 5]]
            main = nodes[faces[xyz[faces[:, 0], 0] == .1]]
        else:
            model.add_tie(TiedContact(nodes[xyz[:, 0] == .1], ContactSurfaceSpec(segments=main)))
    faces = cells[:, [1, 2, 6, 5]]
    tip, count = np.unique(nodes[faces[xyz[faces[:, 0], 0] == .2]], return_counts=True)
    for multiple in np.unique(count):
        model.add_load(tip[count == multiple], fz=10. * multiple / count.sum(), curve_id=1)
    phase = np.linspace(0., 1., 201)
    model.add_curve(1, phase * 4*T1, .5 * (1. - np.cos(np.pi * phase)))
    model.output = OutputRequest(5*T1, cfl=.8)
    return model


def measure(model: Model, device: str, precision: str, *, sample_end: float | None = None,
            diagnostics: bool = False) -> dict[str, float]:
    """Mean over the last half period with moments about current axes."""
    model.output = replace(model.output, dt_history=None, output_dir=None)
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    shell = solver.has_rotational_dofs
    (_, block), = solver.block_states
    xyz = model.nodes
    root, tip = np.isclose(xyz[:, 0], 0.), np.isclose(xyz[:, 0], .2)
    seam = np.isclose(xyz[:, 0], .1)
    if solver.tied:
        seam[solver.tied.mapping.secondary] = False
    distance = np.abs(xyz[block.block.conn, 0].mean(axis=1) - .1)
    adjacent = np.isclose(distance, distance.min())
    # Elastic complementary energy at nu=0, integrated over the first layer
    # of cells either side of the joint. Hourglass work is tracked separately.
    if shell:
        # TYPE1 samples the two surfaces and three equally spaced interior
        # fibers. Simpson integration is exact for elastic linear bending
        # stress squared, including the coupling to a membrane load.
        assert model.properties[1].type1_integration and block.max_ipts == 5
        weights = np.outer(block.area0.numpy(), np.array([1., 4., 2., 4., 1.]) * (.01 / 12.))
    else:
        weights = block.vol0.numpy()[:, None]
    weights = (weights * adjacent[:, None]).ravel()
    fields = dict(x=solver.x, f=solver.f, stress=block.stress)
    if shell:
        fields.update(omega=solver.omega, moment=solver.moment)
    if solver.tied:
        fields["saved"] = solver.tied.saved
        if shell:
            fields.update(couple=solver.tied.saved_moment, arm=solver.tied.arm)
    loads = np.zeros_like(xyz)
    for load in model.loads:
        loads[load.node_indices] += [load.fx, load.fy, load.fz]
    last = angle = 0.
    samples = []

    def moment(arm: np.ndarray, force: np.ndarray) -> float:
        return (arm[:, 2] @ force[:, 0]) - (arm[:, 0] @ force[:, 2])

    def observe(t: float, x: np.ndarray, f: np.ndarray, stress: np.ndarray, **state: np.ndarray) -> None:
        nonlocal last, angle
        if shell:
            angle += (t - last) * state["omega"][tip, 1].mean(dtype=float)
            last = t
        if t < 4.49*T1:
            return
        x = x.astype(float)
        if shell:
            reaction = -state["moment"][root, 1].sum(dtype=float)
        else:
            reaction = -moment(x[root], f[root])
            z = xyz[tip, 2]
            angle = (x[tip, 0] - xyz[tip, 0]) @ z / (z @ z)
        origin = x[seam].mean(axis=0)
        joint = 0.
        if solver.tied:
            arms = x[solver.tied.mapping.secondary] - origin
            if shell:
                arms -= state["arm"]
                joint = state["couple"][:, 1].sum(dtype=float)
            joint += moment(arms, state["saved"])
        energy = weights @ (stress.astype(float)**2).sum(axis=(1, 2)) / (2. * 70.e9)
        samples.append((t, (x[tip, 2] - xyz[tip, 2]).mean(), angle, reaction, joint,
                        -moment(x[tip], loads[tip]), moment(x[tip] - origin, loads[tip]), energy))

    result = solver.replay(observe, **fields)
    assert result.status_code == 0 and result.reached_t_end
    assert np.isfinite(samples).all()
    t, *values = np.array(samples).T
    end = t[-1] if sample_end is None else sample_end
    assert t[0] < 4.5*T1 < end <= t[-1]
    clock = np.r_[4.5*T1, t[(t > 4.5*T1) & (t < end)], end]
    keys = ("displacement", "rotation", "root", "joint", "applied_root", "applied_joint", "energy")
    metrics = {name: float(np.trapezoid(np.interp(clock, t, value), clock) / np.ptp(clock))
               for name, value in zip(keys, values, strict=True)}
    records = result.energy_history.records
    metrics["kinetic"] = max(r.kinetic_energy / r.internal_energy for r in records if r.time >= 4.5*T1)
    metrics["hg_ratio"] = records[-1].hourglass_energy / records[-1].internal_energy
    metrics["cycles"] = result.cycles
    if diagnostics:
        # The final drift may be clipped to the stop clock. The energy
        # balance uses half-step KE and full-step external work (O(dt)).
        metrics["dt"] = min(r.dt for r in records[1:-1])
        metrics["internal"] = float(np.interp(end, [r.time for r in records],
                                              [r.internal_energy for r in records]))
        metrics["balance"] = max(abs(r.total_energy / r.external_work)
                                 for r in records if 4.5*T1 <= r.time <= end)
        metrics["artificial"] = max(abs(r.hourglass_energy) for r in records)
    return metrics
