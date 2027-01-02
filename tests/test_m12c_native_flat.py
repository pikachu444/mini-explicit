# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed slab, prescribed punch and one TYPE7 secondary per identical deck.

OpenCourant engine/source/interfaces/int07/{i7cor3.F,i7for3.F},
engine/source/constraints/general/impvel/fixvel.F and
engine/source/output/{reaction_forces_th.F,th/thnod.F}.
"""

from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from test_m7_native import ROOT, _ints, _native
from test_m12b_indent import DECKS, REVERSAL, TOOL_MASS, _mini, _peak, _residuals
from test_m12b_native import Metrics, _metrics


def _fixed_starter(node: int | None) -> str:
    starter = (DECKS / "indent_0000.rad").read_text(encoding="ascii")
    head, rest = starter.split("/GRNOD/NODE/5\nbottom\n")
    secondary, tail = rest.split("/SURF/SEG/6\n")
    if node is not None:
        secondary = _ints(node) + "\n"
    surface, rest = tail.split("/GRNOD/NODE/8\nfixed base\n")
    _, body = rest.split("/RBODY/1\n")
    fixed = "\n".join(_ints(*range(i, min(i + 10, 193))) for i in range(85, 193, 10))
    return (head.replace("\nindent\n", "\nxpull\n")
            + f"/GRNOD/NODE/5\nbottom\n{secondary}/SURF/SEG/6\n{surface}"
            + f"/GRNOD/NODE/8\nfixed base\n{fixed}\n/RBODY/1\n{body}")


def _check_full_stroke(starter: str, z: np.ndarray, velocity: np.ndarray, kick: np.ndarray,
                       contact: np.ndarray, work: np.ndarray) -> None:
    """Resolve the native actuator work into elastic quadrature and damping.

    i7for3.F:934–980,1075–1116 adds viscosity to the force without
    incrementing ECONTDT on this untied default branch. hist2.F:299–329
    therefore cannot supply the damping integral from ECONTD.
    """
    rows = starter.split("/NODE\n")[1].splitlines()[:21]
    x, y, height = np.array([row.split()[1:] for row in rows], dtype=float).T
    # 8 mm tool bricks distribute 1/8 of their mass at each corner.
    # Only the central x and y lines coincide with internal segment edges.
    mass = 2700. * .008**3 / 8 * np.where(y == 0., 2, 1) * np.where(abs(x) == .024, 1, 2)
    count = np.where(x == 0., 2, 1) * np.where(y == 0., 2, 1)
    gap = .001
    # Half the bulk modulus times A²/V of the 10 × 12 × 10 mm slab brick.
    k = .5 * 70.e9 / (3 * (1 - 2 * .33)) * .012
    d = height + z[:-1, None]
    assert np.all(d > 0.)
    v = velocity[:-1, None]
    factor = gap / d
    c = .05 * np.sqrt(2 * mass * k * factor * np.where(v < 0., factor, 1.))
    c += .32 * mass * np.maximum(0., -v) / d
    damping = np.sum(-c * v * (d < gap) * count, axis=1)
    elastic = np.sum(k * factor * np.maximum(0., gap - d) * count, axis=1)
    measured = np.diff(contact) / kick
    assert _peak(measured - damping - elastic) <= .002 * _peak(measured)
    # The kick midpoint rule cancels inertia exactly for a rest-to-rest stroke.
    assert velocity[0] == velocity[-1] == 0.
    travel = -.5 * (velocity[:-1] + velocity[1:]) * kick
    viscous_work, elastic_work = damping @ travel, elastic @ travel
    print(f"full fixed slab J: external={work[-1]} damping={viscous_work}"
          f" elastic quadrature={elastic_work} measured={measured @ travel}")
    assert viscous_work > 0.
    assert abs(work[-1] - viscous_work - elastic_work) <= .03
    assert abs(work[-1] - measured @ travel) <= .03


def _reference(folder: Path, node: int | None) -> Metrics:
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    engine = (DECKS / "indent_0001.rad").read_text(encoding="ascii").replace("/RUN/indent/", "/RUN/xpull/")
    starter = _fixed_starter(node)
    raw, _, cycles = _native(folder, starter, engine)
    names = next(csv.reader([raw.splitlines()[0].decode("ascii")]))
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    assert np.isfinite(data).all()

    def column(name: str) -> np.ndarray:
        return data[:, names.index(name)]

    t, dt = column("time"), column("TIME STEP")
    assert cycles >= len(t) - 1 and t[-1] <= 70.e-6 <= t[-1] + dt[-1]
    np.testing.assert_allclose(np.diff(t), dt[:-1], atol=1.e-10)
    z, velocity, reaction = data[:, [j for j, name in enumerate(names) if name.startswith("punch ")]].T
    assert np.interp(REVERSAL, t, z) == pytest.approx(-.00023, rel=.002)
    assert abs(z[-1]) <= .002 * .00023
    # REACZ contains the next kick already. Remove punch inertia before
    # comparing the contribution of each facet to the contact resultant.
    drive = np.r_[0., reaction[:-1]]
    contact = TOOL_MASS * velocity - drive
    kick = .5 * (dt[:-1] + np.r_[0., dt[:-2]])
    assert drive[1] == pytest.approx(-TOOL_MASS * 1.e6 * kick[0], rel=1.e-5)
    energy = sum(column(name) for name in ("INTERNAL ENERGY", "KINETIC ENERGY", "ROTATION ENERGY",
                                           "CONTACT ENERGY", "HOURGLASS ENERGY"))
    work = column("EXTERNAL WORK")
    assert _peak(energy - work) <= .05 * _peak(work)
    if node is None:
        assert _peak(column("DAMPING CONTACT ENERGY ")) == 0.
        _check_full_stroke(starter, z, velocity, kick, contact, work)
    return _metrics(t, drive, contact, work, np.diff(drive) / kick, np.diff(contact) / kick)


@pytest.mark.native
@pytest.mark.slow
def test_native_fixed_damping(tmp_path: Path) -> None:
    _reference(tmp_path / "full", None)


@pytest.fixture(scope="module", params=[(3, 1), (4, 2), (11, 4)])
def fixed_case(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
               ) -> tuple[Path, int, Metrics]:
    node, count = request.param
    folder = tmp_path_factory.mktemp(f"fixed{node}") / "common"
    return folder, count, _reference(folder, node)


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_fixed_slab(fixed_case: tuple[Path, int, Metrics], device: str, precision: str) -> None:
    """Check native per-facet summation separately from flat-plane qualification."""
    folder, count, native = fixed_case
    run = _mini(folder, .1, device, precision)
    assert max(_residuals(run)) <= .05
    # The slab is immobile. At these exact projections all incident facets
    # have identical stiffness, distance, normal and relative velocity.
    # Scale contact alone. The actuator accelerates only one punch.
    contact = run.contact * count
    drive = run.force - (count - 1) * run.contact
    impulse = run.impulse - (count - 1) * run.contact_impulse
    work = np.r_[0., np.cumsum(drive[1:] * np.diff(run.displacement))]
    prediction = _metrics(run.time, impulse, count * run.contact_impulse, work, drive, contact)
    print(f"{device} {precision} facets={count} native={native} prediction={prediction}"
          f" native/mini contact peak={native.peak_force[1] / _peak(run.contact):.7g}")
    for channel in ("drive_impulse", "contact_impulse", "work"):
        reference = getattr(native, channel)
        np.testing.assert_allclose(getattr(prediction, channel), reference, rtol=0.,
                                   atol=.10 * _peak(reference), err_msg=channel)
    np.testing.assert_allclose(prediction.peak_force, native.peak_force, rtol=.15, atol=0.)
