# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Identical TYPE25 crossed-strip impact and independent axial reduction.

OpenCourant starter/source/interfaces/inter3d1/i25sti3.F:1068-1116,
starter/source/interfaces/inter3d1/i25sti_edg.F:101-136,
engine/source/interfaces/int25/i25cor3e.F:220-221,378-495,
engine/source/interfaces/int25/i25for3e.F:272-295,338-355,466-480,1663-1689,
engine/source/interfaces/int25/i25asse.F:71-89,378-413,451-491 and
engine/source/output/th/hist2.F:315-318.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import pytest

from miniexp import SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad
from m10_replay import ReplaySolver
from test_m7_native import ROOT, _floats, _ints, _native
from test_m105a_native import FRAME, _animations
from test_m105b_native import (
    CLEARANCE, LIMITS, MASS, NU, SPEED, THICKNESS, YOUNG, _deck as _strip_deck,
    _integral, _native_boundary, _points,
)

pytestmark = pytest.mark.native
STOP = .0008
VISC = .05


def _deck() -> tuple[str, str]:
    """Keep the guided LAW1 strips from TYPE11. Replace only interface and stop."""
    starter, engine = _strip_deck()
    f, i, blank = _floats, _ints, " " * 10
    cards = [
        "/INTER/TYPE25/1", "impact", i(5, 6, 5, 0, 0, 0) + blank + i(1000, 1, 0),
        i(0) + blank + f(0, 0, 0, 0), f(0, 0) + i(0, 0) + f(0, 0),
        f(1, 0, 0, 0, 0), 2*blank + i(1, 1000) + f(VISC) + i(0) + blank + f(0),
        i(0, 0) + f(0) + blank + i(0) + f(0) + blank + i(0), "/END", "",
    ]
    lines = engine.splitlines()
    lines[1] = f(STOP)
    return starter.split("/LINE/EDGE/7\n")[0] + "\n".join(cards), "\n".join(lines) + "\n"


@lru_cache
def _axial(native: bool) -> dict[str, float]:
    """Predict each convention independently of measured forces and clocks.

    Symmetry leaves three row displacements on one strip. Lateral guides
    enforce zero transverse strain under plane stress, giving Et/(1-nu²) per
    square. Each contact point interpolates two lip masses of M/8. The
    reduced mass is M/16. Integrate only the pulse from analytical onset.
    """
    axial = YOUNG * THICKNESS / (1. - NU**2)
    k = YOUNG * THICKNESS / 4.  # series combination followed by the half factor
    c = VISC * np.sqrt(2. * k * MASS / 16.)
    mass = MASS * np.array([.25, .5, .25])
    u, v = np.zeros(3), np.full(3, -SPEED)
    # I25COR3E shifts only the main free edge by its half-thickness here.
    onset = (CLEARANCE + (.5 * THICKNESS if native else 0.)) / (2. * SPEED)
    dt = .02e-6
    peak = duration = 0.
    for step in range(5000):
        p = -2. * u[0]
        force = 0.
        if p > 0.:
            duration = step * dt
            spring = k * p - 2. * c * v[0]
            # Only this independent reference includes IBM>=0 local assembly.
            force = 2. * spring if native else max(0., spring)
            peak = max(peak, force)
        a, b = axial * np.diff(u)
        v += dt * np.array([a + force, b - a, -b]) / mass
        u += dt * v
    assert u[0] > 0. and 0. < duration < 5000 * dt
    velocity = np.dot(v, mass) / MASS
    return dict(onset=onset, separation=onset + duration, peak=peak,
                velocity=velocity, impulse=MASS * (SPEED + velocity))


@dataclass(frozen=True)
class Reference:
    folder: Path
    time: np.ndarray
    force: np.ndarray
    metrics: dict[str, float]
    raw_balance: float
    assembly_balance: float


def collect_reference(folder: Path) -> Reference:
    _, vtk, _ = _native(folder, *_deck())
    (folder / "last.vtk").write_text(vtk, encoding="ascii")
    return read_reference(folder)


def read_reference(folder: Path) -> Reference:
    """Reuse one retained native solve across all devices and figure generation."""
    for j, deck in enumerate(_deck()):
        assert (folder / f"xpull_{j:04d}.rad").read_text() == deck
    starter = (folder / "xpull_0000.out").read_text(errors="replace")
    engine = (folder / "xpull_0001.out").read_text(errors="replace")
    assert "NORMAL TERMINATION" in starter and "NORMAL TERMINATION" in engine
    assert "Double Precision Version" in engine and "DE-ACTIVATED FROM INTERFACE" not in engine
    assert re.search(r"NUMBER OF SPMD DOMAINS +1\s*$", engine, re.M)
    assert re.search(r"CONTACT TYPES .*\s2\s*$", starter, re.M)
    assert re.search(r"ZERO GAP FOR SECONDARY SHELL ON FREE EDGE[. ]+1000\s*$", starter, re.M)
    for field, value in (("EDGE FLAG", 1), ("STIFFNESS FORMULATION", 5), ("STIFFNESS FACTOR", 1),
                         ("GAP SCALE FACTOR", 1), ("FRICTION FACTOR", 0), ("CRITICAL DAMPING FACTOR", VISC)):
        assert float(re.search(rf"^ +{field}[. ]+(\S+)", starter, re.M)[1]) == value
    rows = list(csv.DictReader((folder / "xpullT01.csv").read_text(encoding="latin1").splitlines()))

    def column(name: str) -> np.ndarray:
        return np.array([float(row[name]) for row in rows])

    th = column("time")
    assert np.all(np.diff(th) > 0.) and th[-1] > .99 * STOP
    np.testing.assert_allclose(column("MASS"), 2. * MASS)
    assert np.max(np.abs(column("Z-MOMENTUM"))) < 1.e-8 * MASS * SPEED
    elastic = column("ELASTIC CONTACT ENERGY")
    active = th[elastic > 0.]
    assert 0. < active[0] < active[-1] < .8 * STOP
    # I25FOR3E books elastic and viscous work once. I25ASSE loads both
    # endpoints twice on this domain. Retain the raw error alongside the
    # diagnostic reconstruction, including all intermediate T-file samples.
    mech = column("KINETIC ENERGY") + column("INTERNAL ENERGY") + column("HOURGLASS ENERGY")
    assert mech[0] == pytest.approx(MASS * SPEED**2)
    interface = column("CONTACT ENERGY")
    # Despite the label, HIST2 exports ECONTV here. For I25FOR3E, IVIS2=1
    # accumulates normal dashpot work in ECONTV even at zero Coulomb friction.
    viscous = column("FRICTIONAL CONTACT ENERGY")
    assert viscous[-1] > 0.
    np.testing.assert_allclose(interface, elastic + viscous, rtol=2.e-6)
    raw = np.max(np.abs((mech + interface) / mech[0] - 1.))
    assembled = np.max(np.abs((mech + 2. * interface) / mech[0] - 1.))
    assert assembled < .02 and assembled < raw
    vtk = (folder / "last.vtk").read_text()
    assert len(_native_boundary(vtk)) == 12
    time, z = _animations(folder, vtk, _points())
    assert time[-1] > .99 * STOP
    # The common animation format stores binary32 coordinates. Recover force
    # from mass-weighted COM acceleration over a +/- 4 us local quadratic.
    rows_z = z.reshape(len(time), 2, 3, 2).mean(axis=3)
    # A shifted spring engages at a physical lip spacing of h/2. Even
    # allowing for first-impact penetration subtraction and frame spacing,
    # the storage must agree with this geometry to within one cycle's travel.
    observed = np.sqrt(2. * elastic.max() / (YOUNG * THICKNESS / 4.))
    spacing = (rows_z[:, 0, 0] - rows_z[:, 1, 0]).min()
    assert spacing > 0. and abs(observed + spacing - THICKNESS / 2.) < 2. * SPEED * column("TIME STEP").max()
    com = .5 * (rows_z[:, 0] - rows_z[:, 1]) @ np.array([.25, .5, .25])
    force = np.zeros_like(time)
    for j in range(4, len(time) - 4):
        w = slice(j - 4, j + 5)
        tau = (time[w] - time[j]) / FRAME
        force[j] = 2. * MASS * np.polyfit(tau, com[w] - com[j], 2)[0] / FRAME**2
    free = time > .8 * STOP
    velocity = np.polyfit(time[free], com[free], 1)[0]
    impulse = MASS * (velocity + SPEED)
    assert velocity > 0. and _integral(time, force) == pytest.approx(impulse, rel=.005)
    return Reference(folder, time, force, dict(onset=active[0], separation=active[-1],
                     impulse=impulse, velocity=velocity, peak=force.max()), raw, assembled)


def compare_reference(ref: Reference, device: str, precision: str) -> dict[str, float | np.ndarray]:
    model = load_rad(ref.folder / "xpull_0000.rad", ref.folder / "xpull_0001.rad")
    spec, = model.contacts
    assert spec.edge_mode == 1 and spec.formulation == "interpolated_gap_linear"
    assert (spec.stiffness_mode, spec.stiffness_scale, spec.vis_n, spec.friction_coeff) == (5, 1., VISC, 0.)
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    samples = []

    def observe(time: float, force: np.ndarray, elastic: np.ndarray, x: np.ndarray) -> None:
        spacing = x[:2, 2].mean() - x[6:8, 2].mean()
        samples.append((time, force[:6, 2].sum(), elastic.item(), spacing))

    run = solver.replay(observe, force=solver.contact_normal_force,
                        elastic=solver.contact_states[0].elastic_energy, x=solver.x)
    assert run.reached_t_end and run.status_code == STATUS_OK and not run.contact_deactivations
    assert run.final_time == pytest.approx(STOP)
    t, force, elastic, spacing = np.asarray(samples).T
    predicted = np.sqrt(2. * elastic / (YOUNG * THICKNESS / 4.))
    atol = 1.e-5 if precision == "float32" else 1.e-10
    np.testing.assert_allclose(predicted, np.maximum(0., THICKNESS - spacing), atol=atol * THICKNESS)
    assert spacing.min() >= .7 * THICKNESS
    active = t[elastic > 0.]
    assert 0. < active[0] < active[-1] < .8 * STOP and force[-1] == 0.
    # The staggered velocity represents COM velocity throughout free flight.
    velocity = np.average(run.v[:6, 2], weights=run.mass[:6])
    impulse = _integral(t, force)
    assert velocity > 0. and impulse == pytest.approx(MASS * (velocity + SPEED), rel=.001)
    mini = dict(onset=active[0], separation=active[-1], impulse=impulse, velocity=velocity, peak=force.max())
    balance = max(abs(r.energy_balance_ratio - 1.) for r in run.energy_history.records)
    print(f"[TYPE25 {device} {precision}] max balance error OC raw={ref.raw_balance:.7%}, "
          f"OC assembly diagnostic={ref.assembly_balance:.7%}, mini={balance:.7%}")
    assert balance <= .02
    metrics = {}
    for name, limit in LIMITS.items():
        native = ref.metrics[name]
        error = abs(mini[name] / native - 1.)
        metrics["native_" + name] = native
        metrics["mini_" + name] = mini[name]
        metrics[name + "_error"] = error
        print(f"[TYPE25 {device} {precision}] {name} OC={native:.10g} mini={mini[name]:.10g} "
              f"raw error={error:.6%} limit={limit:.0%} axial OC={_axial(True)[name]:.10g} "
              f"axial mini={_axial(False)[name]:.10g}")
    return dict(time=ref.time, native_force=ref.force, mini_force=np.interp(ref.time, t, force),
                mini_balance=balance, **metrics)


@pytest.fixture(scope="module")
def native_crossed(tmp_path_factory: pytest.TempPathFactory) -> Reference:
    if not all((ROOT / "exec" / f"{name}_win64.exe").is_file()
               for name in ("starter", "engine", "th_to_csv", "anim_to_vtk")):
        pytest.skip("OpenCourant solver or output converter unavailable")
    return collect_reference(tmp_path_factory.mktemp("native_crossed") / "xpull")


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_crossed(native_crossed: Reference, device: str, precision: str) -> None:
    q = compare_reference(native_crossed, device, precision)
    for name, limit in LIMITS.items():
        # Raw impulse and rebound retain their gates. An inset and doubled
        # assembly can only explain timing and peak if *both* solvers match
        # their independent axial prediction within two frames and 3%.
        if name in ("impulse", "velocity"):
            assert q[name + "_error"] <= limit
        for prefix, native in (("native_", True), ("mini_", False)):
            expected = _axial(native)[name]
            if name in ("onset", "separation"):
                assert abs(q[prefix + name] - expected) < 2. * FRAME
            else:
                assert q[prefix + name] == pytest.approx(expected, rel=.03)
        verdict = "PASS" if q[name + "_error"] <= limit else "RECORD"
        print(f"[TYPE25 {verdict}] {name} raw={q[name + '_error']:.6%} limit={limit:.0%}")
