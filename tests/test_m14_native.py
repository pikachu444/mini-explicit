# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shell translation, rotation and impact under identical OpenCourant inputs.

OpenCourant engine/source/loads/general/grav/gravit.F and
engine/source/loads/general/force.F90, with wall work from
engine/source/constraints/general/rwall/rgwalp.F.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from miniexp import Solver, SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _floats as f, _ints as i, _native

pytestmark = [pytest.mark.native, pytest.mark.skipif(
    not (ROOT / "exec/starter_win64.exe").is_file(), reason="OpenCourant binary unavailable",
)]
H, RHO, THICKNESS = .05, 8000., .001
MASS = 2 * H**2 * RHO * THICKNESS
G, GAP, STOP = 1000., 50e-6, .5e-3
OMEGA = 400.


def _deck(case: str) -> tuple[str, str]:
    units = "                  kg                   m                   s"
    b = " " * 10
    faces = [i(1, 1, 2, 4, 3), i(2, 3, 4, 6, 5)]
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "plate", i(1, 1), "/MAT/LAW1/1", "steel", f(RHO), f(210e9, .3),
        "/PROP/TYPE1/1", "shell", i(1, 2, 0, 0), f(.01, .01, .01, 0, 0),
        i(1) + b + f(THICKNESS, 5/6) + b + i(0, 1),
        "/NODE", *(i(n+1) + f((n%2)*H, (n//2)*H, GAP) for n in range(6)),
        "/SHELL/1", *faces, "/GRNOD/NODE/1", "plate", i(1, 2, 3, 4, 5, 6),
        "/TH/NODE/1", "plate", "        VX        VZ" if case == "rotating" else "        VZ",
        *(i(n, 0) for n in range(1, 7)),
        "/FUNCT/1", "constant", f(0, 1), f(.001, 1),
    ]
    if case in ("pressure", "rotating"):
        rows += ["/SURF/SEG/2", "plate", *faces, "/PLOAD/1", "downward",
                 i(2, 1, 0, 0, 0, 0) + f(1, -G*RHO*THICKNESS)]
    else:
        # Y x Z of the supplied skew gives local X along negative global Z.
        rows += ["/SKEW/FIX/1", "local", f(0, 0, 0), f(0, 1, 0), f(1, 0, 0),
                 "/GRAV/1", "downward", i(1) + "         X" + i(1, 0, 1) + b + f(1, G)]
    if case == "rotating":
        # Spin about the plate centreline parallel to Y. The initial X
        # momentum is zero, so follower rotation alone generates its impulse.
        rows += ["/GRNOD/NODE/3", "left", i(1, 3, 5), "/GRNOD/NODE/4", "right", i(2, 4, 6),
                 "/INIVEL/TRA/1", "left", f(0, 0, OMEGA*H/2) + i(3),
                 "/INIVEL/TRA/2", "right", f(0, 0, -OMEGA*H/2) + i(4),
                 "/INIVEL/ROT/3", "spin", f(0, OMEGA, 0) + i(1)]
    if case == "impact":
        rows += ["/RWALL/PLANE/1", "ground", i(0, 0, 1, 0), f(0, 0, 0),
                 f(0, 0, 0), f(0, 0, 1)]
    engine = ["/RUN/xpull/1", f(STOP), "/TFILE", f(.2e-6), "/ANIM/DT", f(0, .1e-3),
              "/DT", f(.05, 0), "/PRINT/1", "/END", ""]
    return "\n".join([*rows, "/END", ""]), "\n".join(engine)


@pytest.fixture(scope="module", params=("fall", "impact", "pressure", "rotating"))
def reference(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
              ) -> tuple[Path, dict[str, np.ndarray]]:
    folder = tmp_path_factory.mktemp("m14") / request.param
    raw, _, cycles = _native(folder, *_deck(request.param))
    rows = list(csv.DictReader(raw.decode("latin1").splitlines()))
    fields = ("time", "TIME STEP", "MASS", "X-MOMENTUM", "Z-MOMENTUM",
              "EXTERNAL WORK", "KINETIC ENERGY", "ROTATION ENERGY")
    data = {key: np.array([float(row[key]) for row in rows]) for key in fields}
    t = data["time"]
    assert np.isfinite(list(data.values())).all() and cycles >= len(t) - 1
    assert t[0] == 0. and np.all(np.diff(t) > 0.) and 0 <= STOP - t[-1] <= data["TIME STEP"][-1]
    np.testing.assert_allclose(data["MASS"], MASS)
    return folder, data


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_plate(reference: tuple[Path, dict[str, np.ndarray]], device: str, precision: str) -> None:
    folder, data = reference
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    result = Solver(model, SolverConfig(device=device, precision=precision,
                                        allow_cpu_fallback=False)).run()
    assert result.status_code == STATUS_OK and result.reached_t_end and result.final_time == STOP
    assert result.mass.sum() == pytest.approx(MASS)
    energy = result.energy_history.records
    t = np.array([r.time for r in energy])
    assert t[0] == 0. and t[-1] == STOP and np.all(np.diff(t) > 0.)
    vx, vz = [], []
    for n in range(1, 7):
        samples = [s for s in result.node_history if s.node_id == n]
        np.testing.assert_array_equal([s.time for s in samples], t)
        if folder.name == "rotating":
            vx.append([s.velocity[0] for s in samples])
        vz.append([s.velocity[2] for s in samples])
    p = result.mass @ np.asarray(vz)
    # OpenCourant books wall dissipation in WFEXT. Compare the same sum,
    # retaining the separate gravity work for the displacement check.
    work = np.array([r.external_work + r.rwall_normal_work for r in energy])
    kinetic = np.array([r.kinetic_energy for r in energy])
    ref_t = data["time"]
    ref_p = data["Z-MOMENTUM"]
    # Sample halfway through the run (still in free flight), then at the
    # final native output. KE and momentum have an O(dt) offset because
    # mini stores v(t-dt/2), whereas work uses dx=dt*v_new.
    clock = np.array([STOP/2, ref_t[-1]])
    if folder.name == "rotating":
        px = result.mass @ np.asarray(vx)
        native_x = np.interp(clock, ref_t, data["X-MOMENTUM"])
        mini_x = np.interp(clock, t, px)
        print("aligned Px, native/mini", native_x, mini_x)
        # For a small rigid rotation, Px/(M*g*t) approaches -omega*t/2.
        # Require a resolvable transverse response in both samples.
        assert np.all(native_x < -.04 * MASS * G * clock)
        assert np.all(np.abs(mini_x - native_x) <= .01 * MASS * G * clock)
        np.testing.assert_allclose(mini_x, native_x, rtol=.01, atol=0.)
    # mini includes shell rotary inertia in KE. Native T-file exports it
    # separately, even at t=0 for the imposed initial angular velocity.
    ref_kinetic = data["KINETIC ENERGY"] + data["ROTATION ENERGY"]
    assert kinetic[0] == pytest.approx(ref_kinetic[0], rel=.01)
    for field, values, native in [("Pz", p, ref_p), ("work", work, data["EXTERNAL WORK"]),
                                  ("KE", kinetic, ref_kinetic)]:
        observed = np.interp(clock, t, values)
        expected = np.interp(clock, ref_t, native)
        scale = np.maximum(np.abs(expected), abs(expected[0]))
        print(f"{folder.name} {device} {precision} {field} max aligned relative error "
              f"{np.max(np.abs(observed - expected) / scale):.7%}")
        assert np.all(np.abs(observed - expected) <= .01 * scale), (field, observed, expected)
    assert np.interp(clock[0], t, p) == pytest.approx(-MASS * G * clock[0], rel=.01)
    print(folder.name, device, precision, "t, p, W (native/mini)",
          (ref_t[-1], ref_p[-1], data["EXTERNAL WORK"][-1]), (t[-1], p[-1], work[-1]))
    if folder.name == "impact":
        # First abrupt loss of downward momentum distinguishes interception
        # from later support impulses. Native impulse follows from balance.
        onset = t[np.flatnonzero(np.diff(p) > MASS * G * STOP / 4)[0] + 1]
        ref_onset = ref_t[np.flatnonzero(np.diff(ref_p) > MASS * G * STOP / 4)[0] + 1]
        assert onset == pytest.approx(ref_onset, rel=.02)
        assert onset == pytest.approx(np.sqrt(2 * GAP / G), rel=.02)
        impulse = result.rwall_impulses[1][0][2]
        ref_impulse = ref_p[-1] + MASS * G * ref_t[-1]
        # Compare the direct accumulated reaction over the entire run,
        # including the sub-cycle difference in end times above.
        print("onset and impulse (native/mini)", (ref_onset, ref_impulse), (onset, impulse))
        assert impulse == pytest.approx(ref_impulse, rel=.01)
        assert energy[-1].external_work == pytest.approx(MASS * G * GAP, rel=.01)
