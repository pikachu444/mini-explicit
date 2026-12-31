# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""SI axial patch and pulse for OpenCourant engine/source/interfaces/interf/i2for3.F."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from examples.m105a_contact import _tetrahedra
from examples.m9_contact import grid
from m10_replay import ReplaySolver
from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, SolidProperty, SolverConfig,
)
from miniexp.model import TiedContact


def bar(case: str, element: str = "hex8", ratio: int = 2, h: float | None = None,
        topology: str = "tied") -> Model:
    """Monolithic, matching or nonmatching prismatic bar with exact tributary loads."""
    wave = case == "wave"
    h = h or (.005 if wave else .025)
    model = Model(case)
    model.add_material(ElasticMaterial(1, "elastic", 1000., E=1.e9, nu=0.))
    model.add_property(SolidProperty(1))
    parts = [(0., 1., ratio)] if topology == "continuous" else [
        (0., .5, ratio if topology == "matching" else 1), (.5, 1., ratio),
    ]
    for part, (a, b, n) in enumerate(parts, 1):
        model.add_part(Part(part, f"bar {part}", 1, 1))
        side = np.linspace(0., .1, n + 1)
        axis = np.linspace(a, b, round((b - a) / h) + 1)
        # Reindex the common grid to make z vary fastest. Keep the local
        # brick axes x,y,z and the same 1-6 surface diagonal for either side.
        xyz, cells = grid(side, side, axis)
        ids = model.add_nodes(xyz[:, ::-1])
        bricks = ids[cells[:, [0, 4, 7, 3, 1, 5, 6, 2]]]
        model.add_elements(element, part, _tetrahedra(bricks) if element == "tet4" else bricks)
        if part == 1:
            left = bricks[:n*n, [0, 3, 7, 4]]
            main = bricks[-n*n:, [1, 2, 6, 5]]
        else:
            if element == "tet4":
                main = np.vstack((main[:, [0, 1, 2]], main[:, [0, 2, 3]]))
            model.add_tie(TiedContact(ids[:(n+1)**2], ContactSurfaceSpec(segments=main), interface_id=1))
    faces = left if wave else bricks[-n*n:, [1, 2, 6, 5]]
    if element == "tet4":
        faces = np.vstack((faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]))
    nodes, count = np.unique(faces, return_counts=True)
    for multiplicity in np.unique(count):
        model.add_load(nodes[count == multiplicity], fx=1000. * multiplicity / faces.size, curve_id=1)
    if not wave:
        model.add_bc(np.unique(left), fix_x=True)
    phase = np.linspace(0., 1., 201)
    model.add_curve(1, phase * (.0004 if wave else .01),
                    .5 * (1. - np.cos((2 if wave else 1) * np.pi * phase)))
    model.output = (OutputRequest(.0011, cfl=.35, dt_max=2.e-6) if wave
                    else OutputRequest(.012, cfl=.4))
    return model


def measure(model: Model, case: str, device: str, precision: str, *,
            sample_end: float | None = None) -> dict[str, float]:
    """Batch synchronized states, using a common endpoint for native histories.

    The wave clock is the staggered velocity time, the tension clock the
    synchronized force/displacement time.
    """
    model.output = replace(model.output, dt_history=None, output_dir=None)
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    x0 = model.nodes[:, 0]
    left, right = x0 == 0., x0 == 1.
    upstream, downstream = np.isclose(x0, .25), np.isclose(x0, .75)
    samples = []
    wave = case == "wave"
    fields = dict(v=solver.v)
    if not wave:
        fields.update(f=solver.f, x=solver.x)
        (_, block), = solver.block_states
        fields["stress"] = block.stress
        centers = x0[block.block.conn].mean(axis=1)
        center = (centers > .25) & (centers < .75)
        weights = block.vol0.numpy().astype(float)

    def observe(t: float, v: np.ndarray, **state: np.ndarray) -> None:
        if wave:
            samples.append((t, v[upstream, 0].mean(dtype=float), v[downstream, 0].mean(dtype=float)))
        else:
            sigma = state["stress"][:, 0, 0].astype(float)
            samples.append((t, v[right, 0].mean(dtype=float), state["f"][left, 0].sum(dtype=float),
                            state["x"][right, 0].mean(dtype=float) - 1.,
                            np.average(sigma, weights=weights), sigma[center].std(), sigma[center].mean()))

    result = solver.replay(observe, **fields)
    assert result.status_code == 0 and result.reached_t_end
    assert np.isfinite(samples).all()
    records = result.energy_history.records
    if wave:
        t, before, after = np.array(samples).T
        assert max(r.dt for r in records) <= np.nextafter(2.e-6, np.inf)
        t -= .5 * np.array([r.dt for r in records])
        end = t[-1] if sample_end is None else sample_end
        assert .00109 < end <= t[-1]
        clock = np.r_[.00055, t[(t > .00055) & (t < end)], end]
        speed = np.interp(clock, t, after)
        # For a right-going elastic wave, power = rho*c*A*v^2. The free-end
        # reflection first reaches the second station at 1.25 ms.
        impedance = 1000. * 1000. * .01
        metrics = dict(arrival=clock[speed.argmax()], amplitude=speed.max(),
                       energy=impedance * np.trapezoid(speed**2, clock),
                       reflection=np.abs(before[t >= .00075]).max(),
                       balance=max(abs(r.total_energy) for r in records))
    else:
        t, velocity, reaction, disp, stress, sd, avg = np.array(samples).T
        integrated = np.cumsum(velocity * np.diff(t, prepend=0.))
        hold = t >= .01
        # Use the physical duration of each sample, not a count of variable
        # Courant steps. Interpolate to the exact end of the prescribed ramp.
        end = t[-1] if sample_end is None else sample_end
        assert .01198 < end <= t[-1]
        clock = np.r_[.01, t[(t > .01) & (t < end)], end]

        def mean(values: np.ndarray) -> float:
            return np.trapezoid(np.interp(clock, t, values), clock) / np.ptp(clock)

        metrics = dict(reaction=mean(reaction), displacement=mean(disp),
                       integrated=mean(integrated), stress=mean(stress),
                       cv=np.max(sd[hold] / avg[hold]),
                       kinetic=max(r.kinetic_energy / r.internal_energy for r in records if r.time >= .01))
    if model.ties:
        assert all(r.effective_kinetic_energy is not None for r in records)
        metrics["effective_balance"] = max(abs(r.effective_balance_error) for r in records)
        mapping = solver.tied.mapping
        projected = (mapping.weights[:, :, None] * result.x[np.maximum(mapping.main, 0)]).sum(axis=1)
        end_error = np.linalg.norm(result.x[mapping.secondary] - projected, axis=1).max()
        metrics.update(residual=max(solver.tied.residual.numpy()[0], end_error), work=solver.tied.work.numpy()[0],
                       mass=abs(solver.effective_mass.numpy().sum() / result.mass.sum() - 1.))
    return {key: float(value) for key, value in metrics.items()}
