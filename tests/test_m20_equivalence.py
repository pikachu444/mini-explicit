# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Full-duration paired inputs for the same solver. No LS-DYNA run is implied."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from miniexp import Model, Solver, SolverConfig, STATUS_OK
from miniexp.io.dyna import load_k
from miniexp.io.rad import load_rad


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DECKS = ("taylor_bar/taylor_bar", "m12_tension/impvel/xpull")
SI = ("kg", "m", "s")


def _pair(deck: str) -> tuple[Model, Model]:
    path = EXAMPLES / deck
    return (load_rad(path.with_name(path.name + "_0000.rad")),
            load_k(path.with_suffix(".k"), in_units=SI))


def _same_fields(rad: object, keyword: object) -> None:
    assert type(rad) is type(keyword)
    for f in fields(rad):
        # The HEX8 decks contain neither four- nor ten-node tetrahedra.
        if f.name not in ("name", "itetra4", "itetra10"):
            np.testing.assert_equal(getattr(keyword, f.name), getattr(rad, f.name), err_msg=f.name)


@pytest.mark.host
@pytest.mark.parametrize("deck", DECKS)
def test_physical_input(deck: str) -> None:
    rad, keyword = _pair(deck)
    assert rad.units == keyword.units == rad.source_units == keyword.source_units == SI
    np.testing.assert_array_equal(keyword.node_ids, rad.node_ids)
    np.testing.assert_array_equal(keyword.nodes, rad.nodes)
    for name in ("parts", "properties", "materials", "curves"):
        left, right = getattr(rad, name), getattr(keyword, name)
        assert left.keys() == right.keys()
        for key in left:
            _same_fields(left[key], right[key])
    for name in ("element_meshes", "initial_velocities", "rigid_walls", "bcs", "motions"):
        for a, b in zip(getattr(rad, name), getattr(keyword, name), strict=True):
            _same_fields(a, b)
    assert rad.output == keyword.output
    for a, b in zip(rad.node_histories, keyword.node_histories, strict=True):
        np.testing.assert_array_equal(a.node_indices, b.node_indices)
        assert set(a.fields) <= set(b.fields)


@pytest.mark.host
def test_missing_motion_vid(tmp_path: Path) -> None:
    """OpenCourant Starter rejected the five-field diagnostic row with error 137."""
    lines = (EXAMPLES / DECKS[1]).with_suffix(".k").read_text(encoding="ascii").splitlines()
    index = lines.index("*BOUNDARY_PRESCRIBED_MOTION_SET") + 1
    assert lines[index] == "2,1,0,1,1,0"
    lines[index] = "2,1,0,1,1"
    bad = tmp_path / "missing_vid.k"
    bad.write_text("\n".join(lines) + "\n", encoding="ascii")
    with pytest.raises(ValueError, match=rf"missing_vid\.k:{index + 1}:"):
        load_k(bad, in_units=SI)


class _Frames:
    """Read cumulative wall impulse at scheduled animation frames only."""

    def __init__(self, solver: Solver) -> None:
        self.solver = solver
        self.time: list[float] = []
        self.displacement: list[np.ndarray] = []
        self.impulse: list[np.ndarray] = []

    def write_frame(self, time: float, point_data: dict[str, np.ndarray], **kwargs: object) -> None:
        self.time.append(time)
        self.displacement.append(point_data["displacement"])
        if self.solver.rwall_states:
            wall, = self.solver.rwall_states
            normal, friction = wall.get_reaction_impulses()
            self.impulse.append(normal + friction)

    def finalize(self, history: object) -> tuple[None, None]:
        return None, None


def _trace(model: Model, config: SolverConfig) -> dict[str, np.ndarray]:
    solver = Solver(model, config)
    frames = _Frames(solver)
    result = solver.run(output_sink=frames)
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert result.final_time == model.output.t_end
    mass = result.mass
    assert np.all(mass > 0)
    r = model.nodes - np.average(model.nodes, axis=0, weights=mass)
    second = r.T @ (mass[:, None] * r)
    energies = result.energy_history.records
    for clock, period in ((frames.time, model.output.dt_vtk),
                          ([s.time for s in energies], model.output.dt_history)):
        assert len(clock) == 1 + round(model.output.t_end / period)
        assert clock[0] == 0. and clock[-1] == result.final_time and np.all(np.diff(clock) > 0)
    trace = {
        "nodal mass": mass,
        "total mass": np.asarray(mass.sum()),
        "centroidal inertia": np.trace(second) * np.eye(3) - second,
        "frame time": np.asarray(frames.time),
        "displacement": np.asarray(frames.displacement),
        "energy time": np.array([s.time for s in energies]),
    }
    for field in ("kinetic_energy", "internal_energy", "hourglass_energy",
                  "external_work", "rwall_normal_work", "total_energy"):
        trace[field] = np.array([getattr(s, field) for s in energies])
    if model.rigid_walls:
        impulse = np.asarray(frames.impulse)
        dt = np.diff(frames.time)
        assert np.any(impulse)
        trace["wall impulse"] = impulse
        trace["interval mean wall reaction"] = np.diff(impulse, axis=0) / dt[:, None]
    else:
        nodes = sorted(result.node_history, key=lambda s: (s.cycle, s.node_id))
        assert len(nodes) == 8 * len(energies)
        trace["node time"] = np.array([s.time for s in nodes])
        trace["node ID"] = np.array([s.node_id for s in nodes])
        for field in ("displacement", "velocity", "reaction", "impulse"):
            trace["axial " + field] = np.array([getattr(s, field)[0] for s in nodes])
        assert np.any(trace["axial reaction"])
    return trace


@pytest.mark.slow
@pytest.mark.parametrize("deck", DECKS)
@pytest.mark.parametrize("precision", ("float32", "float64"))
def test_paired_histories(deck: str, device: str, precision: str) -> None:
    config = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    rad, keyword = (_trace(model, config) for model in _pair(deck))
    assert rad.keys() == keyword.keys()
    tolerance = 1e-5 if precision == "float32" else 1e-10
    discrepancies = []
    for name, reference in rad.items():
        actual = keyword[name]
        assert actual.shape == reference.shape, name
        assert np.isfinite(reference).all() and np.isfinite(actual).all(), name
        peak = np.max(np.abs(reference))
        error = np.max(np.abs(actual - reference))
        limit = 0. if name == "node ID" else tolerance * peak
        if error > limit:
            discrepancies.append(f"{name}: max error {error:.9g}, peak {peak:.9g}, limit {limit:.9g}")
    print(f"{deck} {device} {precision} mass={rad['total mass']:.12g} "
          f"inertia={rad['centroidal inertia'].diagonal()} "
          f"frames={len(rad['frame time'])} energies={len(rad['energy time'])}")
    assert not discrepancies, "\n".join(discrepancies)
