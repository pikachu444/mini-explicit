# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CGS-3-derived plane-strain Hertz line contact in kg, m, s.

The circular nose and rigid backing form a project benchmark inspired by
NAFEMS R0081. The load is applied only to the remote cut plane.
For the linear, nonadhesive interface see OpenCourant
engine/source/interfaces/int24/i24for3.F and
engine/source/interfaces/int25/i25for3.F.
"""

from dataclasses import dataclass
from math import pi, sqrt
from typing import Any

import numpy as np
import warp as wp

from examples.m9_contact import grid
from miniexp import (
    STATUS_OK, ContactSurfaceSpec, ElasticMaterial, EnergyHistory, Model,
    OutputRequest, Part, PenaltyContact, SolidProperty, Solver, SolverConfig,
)

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


RADIUS, YOUNG, NU, DENSITY = .1, 1.e8, .25, 1000.
LINE_LOAD = 3200. * pi / 3.    # N/m, giving a/R = 0.02 in the Hertz limit
E_STAR = YOUNG / (1. - NU**2)  # the foundation has no compliant DOFs
HALF_WIDTH = sqrt(4. * LINE_LOAD * RADIUS / (pi * E_STAR))
PEAK = 2. * LINE_LOAD / (pi * HALF_WIDTH)
DEPTH = 8. * HALF_WIDTH
TRANSIT = DEPTH / sqrt(YOUNG * (1. - NU) / (DENSITY * (1. + NU) * (1. - 2. * NU)))
# The narrow contact footprint is much more compliant than a loaded plane.
# A 40-transit ramp left KE/IE above 23% at 20% load on the eight-cell mesh.
RAMP, HOLD = 80. * TRANSIT, 16. * TRANSIT


def _graded_axis(resolution: int) -> np.ndarray:
    """Uniform through two contact half-widths, then grade out to the cut."""
    h = HALF_WIDTH / resolution
    steps = np.arange(1, 2 * resolution + 1) * h
    increments = h * 1.18 ** np.arange(1, 50)
    n = np.searchsorted(increments.cumsum(), DEPTH - steps[-1]) + 1
    tail = increments[:n].cumsum()
    return np.r_[0., steps, steps[-1] + (DEPTH - steps[-1]) * tail / tail[-1]]


def hertz_model(formulation: str, resolution: int = 12) -> tuple[Model, np.ndarray]:
    """Return the model and both rows of cylinder nodes on the contact arc."""
    if resolution < 4 or resolution % 2:
        raise ValueError("Use an even number of at least four cells per Hertz half-width")
    model = Model("CGS-3-derived Hertz line contact")
    model.add_material(ElasticMaterial(1, "elastic", DENSITY, E=YOUNG, nu=NU))
    model.add_property(SolidProperty(1))
    model.add_part(Part(1, "cylinder", 1, 1))
    model.add_part(Part(2, "rigid backing", 1, 1))

    z = _graded_axis(resolution)
    x = np.r_[-z[:0:-1], z]
    pitch = HALF_WIDTH / resolution
    xyz, conn = grid(x, [0., pitch], z)
    # Avoid cancellation in R - sqrt(R^2 - x^2). The cut face stays flat.
    sag = xyz[:, 0]**2 / (RADIUS + np.sqrt(RADIUS**2 - xyz[:, 0]**2))
    xyz[:, 2] += sag * (1. - xyz[:, 2] / DEPTH)
    nose = model.add_nodes(xyz)
    model.add_elements("hex8", 1, nose[conn])
    model.add_bc(nose, fix_y=True)
    model.add_bc(nose[xyz[:, 0] == 0.], fix_x=True)
    center = len(x) // 2
    lo, hi = center - 2 * resolution, center + 2 * resolution
    contact = nose[conn[lo:hi, :4]][:, [0, 3, 2, 1]]
    arc = nose.reshape(len(z), 2, len(x))[0, :, lo:hi + 1]

    # A half-pitch stagger keeps projections away from shared facet edges
    # in the loaded region, including as the cylinder deforms laterally.
    base_x = pitch * (np.arange(-2 * resolution - 1, 2 * resolution + 1) + .5)
    xyz, bed = grid(base_x, [0., pitch], [-pitch, 0.])
    base = model.add_nodes(xyz)
    model.add_elements("hex8", 2, base[bed])
    model.add_bc(base, True, True, True)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=base[bed[:, 4:]]),
        secondary_surface=ContactSurfaceSpec(segments=contact),
        symmetric=True, formulation=formulation, penalty_law="linear",
    ))

    # Integrate uniform top pressure over each tributary strip. The section
    # is one cell wide in y, hence each row receives half the applied load.
    top = nose.reshape(len(z), 2, len(x))[-1]
    load = LINE_LOAD * pitch / np.ptp(x)
    t = np.linspace(0., 1., 101)
    model.add_curve(1, RAMP * t, t**3 * (10. + t * (-15. + 6. * t)))
    for pair, width in zip(top.T, .5 * np.diff(x, prepend=x[0]) + .5 * np.diff(x, append=x[-1])):
        model.add_load(pair, fz=-.5 * load * width, curve_id=1)
    model.output = OutputRequest(t_end=RAMP + HOLD, dt_history=TRANSIT / 4.)
    return model, arc


@dataclass(frozen=True)
class HertzResult:
    x: np.ndarray
    pressure: np.ndarray
    reference: np.ndarray
    half_width: float
    analytic_width: float
    analytic_peak: float
    reaction_error: float
    width_error: float
    peak_error: float
    profile_error: float
    hg_fraction: float
    hg_history_max: float
    kinetic_ratio: float
    penetration_ratio: float
    balance_error: float
    onset: np.ndarray
    cycles: int


@wp.kernel(enable_backward=False)
def _track_penetration(
    x: wp.array(dtype=Any), arc: wp.array(dtype=wp.int32), peak: wp.array(dtype=wp.float64),
):
    # The fixed bed lies at z=0. Both rows of the arc are checked separately.
    wp.atomic_max(peak, 0, -wp.float64(x[arc[wp.tid()]][2]))


class _PressureSolver(Solver):
    """Sample only the requested history frames, on the solver's force clock."""

    def __init__(self, model: Model, config: SolverConfig, arc: np.ndarray) -> None:
        super().__init__(model, config)
        self.arc = wp.array(arc.ravel(), dtype=wp.int32, device=self.device)
        self.peak = wp.zeros(1, dtype=wp.float64, device=self.device)
        # Both surface rows lie in the first horizontal layer. Keep the
        # sample strips on device until the last history frame.
        rows = int(np.ceil(model.output.t_end / model.output.dt_history)) + 1
        shape = (rows, int(arc.max()) + 1)
        self.strips = wp.empty(shape, dtype=wp.vec3d, device=self.device)
        self.positions = wp.empty(shape, dtype=self.x.dtype, device=self.device)

    def _launch_internal_forces(self, dt_old: float, cfl: float) -> None:
        super()._launch_internal_forces(dt_old, cfl)
        # Every drift endpoint including final synchronization, one read at end.
        wp.launch(_track_penetration, dim=len(self.arc), device=self.device, inputs=[self.x, self.arc, self.peak])

    def _record_energies(
        self, history: EnergyHistory, initial_energy: float, cycle: int, time: float, dt: float,
    ) -> None:
        super()._record_energies(history, initial_energy, cycle, time, dt)
        count = self.strips.shape[1]
        offset = (len(history.records) - 2) * count  # initial energy has no force evaluation
        wp.copy(self.strips, self.contact_normal_force, dest_offset=offset, count=count)
        wp.copy(self.positions, self.x, dest_offset=offset, count=count)


def run_hertz(
    formulation: str, device: str = "cpu", precision: str = "float64", resolution: int = 12,
) -> HertzResult:
    """Measure the pressure distribution and the order of contact activation."""
    model, arc = hertz_model(formulation, resolution)
    cfg = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    solver = _PressureSolver(model, cfg, arc)
    result = solver.run()
    if result.status_code != STATUS_OK or not result.reached_t_end:
        raise RuntimeError(f"Hertz solve terminated at {result.final_time}: {result.termination_reason}")
    records = result.energy_history.records[1:]
    time = np.array([r.time for r in records])
    strips = solver.strips.numpy()[:len(time), arc, 2].sum(axis=1)
    # Use current projected area and a common full-load interval. Pressure
    # integrates to the vertical resultant of the two directional passes.
    positions = solver.positions.numpy()[:len(time), arc].mean(axis=1, dtype=float)
    hold = time >= RAMP
    # Trapezoidal weights accommodate the variable Courant step and the
    # clipped last increment at the end of the hold.
    t = time[hold]
    weights = .5 * (np.diff(t, prepend=t[0]) + np.diff(t, append=t[-1]))
    profile = np.average(positions[hold], axis=0, weights=weights)
    x, z = profile[:, 0], profile[:, 2]
    area = np.gradient(x) * (HALF_WIDTH / resolution)
    force = np.average(strips[hold], axis=0, weights=weights)
    pressure = force / area
    reference = PEAK * np.sqrt(np.maximum(0., 1. - (x / HALF_WIDTH)**2))
    # Measure the two signed-clearance zeroes independently of the force
    # distribution. Interpolated reactions can extend past the actual foot.
    crossings = np.flatnonzero(np.diff(z < 0.))
    if len(crossings) != 2 or z[len(z) // 2] >= 0.:
        raise RuntimeError("Expected a single central contact footprint")
    edges = x[crossings] - z[crossings] * np.diff(x)[crossings] / np.diff(z)[crossings]
    width = .5 * (edges[1] - edges[0])
    threshold = .001 * PEAK
    stations = np.rint(np.arange(4) * resolution / 4).astype(int)
    indices = len(x) // 2 + np.array([[-1], [1]]) * stations
    loads = strips[:, indices] / area[indices]
    onset = np.min(np.where(loads > threshold, time[:, None, None], np.inf), axis=0)
    hg = np.array([abs(r.hourglass_energy) / r.internal_energy for r in records])
    # Use the same load-bearing interval as CGS-1. KE trails position by
    # half a step, while work uses dt * v_new. With zero initial energy the
    # O(dt) balance residual is normalized by the peak applied work.
    loaded = np.interp(time, model.curves[1].x, model.curves[1].y) >= .2
    ke = np.array([r.kinetic_energy for r in records])[loaded]
    ie = np.array([r.internal_energy for r in records])[loaded]
    work = max(r.external_work for r in records)
    if work <= 0. or np.any(ie <= 0.) or result.energy_history.records[0].total_energy != 0.:
        raise RuntimeError("Invalid energy reference for Hertz contact")
    balance = max(abs(r.total_energy - r.contact_normal_work - r.contact_friction_work) for r in records)
    return HertzResult(
        x, pressure, reference, width, HALF_WIDTH, PEAK,
        abs(force.sum() / (LINE_LOAD * HALF_WIDTH / resolution) - 1.),
        abs(width / HALF_WIDTH - 1.), abs(pressure.max() / PEAK - 1.),
        float(np.linalg.norm(pressure - reference) / np.linalg.norm(reference)),
        float(hg[hold].max()), float(hg.max()), float(np.max(ke / ie)),
        float(solver.peak.numpy()[0]) / (HALF_WIDTH / resolution), balance / work, onset, result.cycles,
    )
