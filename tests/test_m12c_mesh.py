# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Spatial and temporal sensitivity of the M12b indentation experiment.

Keep the punch discretization and secondary set, slab envelope, gap and
material fixed. OpenCourant starter/source/interfaces/inter3d1/i7sti3.F:442
sets the main stiffness from the local mesh. The factor of one half in
engine/source/interfaces/int07/i7for3.F:974 gives k = K A²/(2 V).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import test_m12b_indent as indent
from m12c_control import sum_facets
from miniexp.io.rad import load_rad
from miniexp.model.contact import extract_surface
from test_m7_native import _floats, _ints
from test_m12b_native import _metrics


def _remesh(factor: int, dx_mm: float, dy_mm: float) -> str:
    """Move interior grid lines only, preserving both exterior faces per axis."""
    original = (indent.DECKS / "indent_0000.rad").read_text(encoding="ascii").splitlines()
    nx, ny, nz = 8 * factor, 2 * factor, 3 * factor
    x = np.linspace(-40., 40., nx + 1)
    y = np.linspace(-12., 12., ny + 1)
    z = np.linspace(-30., 0., nz + 1)
    x[1:-1] += dx_mm
    y[1:-1] += dy_mm
    assert np.all(np.diff(x) > 0.) and np.all(np.diff(y) > 0.)
    n = (nz + 1) * (ny + 1) * (nx + 1)
    ids = np.arange(85, 85 + n).reshape(nz + 1, ny + 1, nx + 1)
    ids[ids >= 193] += 1  # Preserve the punch reference and history node.
    nodes = [_ints(ids[k, j, i]) + _floats(x[i] / 1000, y[j] / 1000, z[k] / 1000)
             for k, j, i in np.ndindex(ids.shape)]

    def face(k: int, j: int, i: int) -> list[int]:
        return [ids[k, j, i], ids[k, j, i+1], ids[k, j+1, i+1], ids[k, j+1, i]]

    bricks = [_ints(e, *face(k, j, i), *face(k+1, j, i))
              for e, (k, j, i) in enumerate(np.ndindex(nz, ny, nx), 37)]
    top = [_ints(s, *face(nz, j, i)) for s, (j, i) in enumerate(np.ndindex(ny, nx), 1)]
    bottom = ids[0].ravel()
    fixed = [_ints(*bottom[i:i+10]) for i in range(0, len(bottom), 10)]
    deck = original.copy()
    deck[deck.index("/NODE")+85:deck.index("/BRICK/1")-1] = nodes
    deck[deck.index("/BRICK/2")+1:deck.index("/GRNOD/PART/1")] = bricks
    deck[deck.index("/SURF/SEG/6")+2:deck.index("/GRNOD/NODE/7")] = top
    deck[deck.index("/GRNOD/NODE/8")+2:deck.index("/RBODY/1")] = fixed
    if factor == 1 and dx_mm == dy_mm == 0.:
        assert deck == original
    return "\n".join(deck) + "\n"


@pytest.mark.slow
@pytest.mark.parametrize("summed", [False, True], ids=["owner", "sum"])
@pytest.mark.parametrize(("factor", "dx_mm", "dy_mm", "dt_ns"), [
    (1, 0., 0., 10), (1, 1., 0., 10), (1, 1., 1., 10),
    # The finest mesh activates the contact time-step limit below 10 ns.
    (2, 0., 0., 5), (4, 0., 0., 5),
    (1, 0., 0., 20), (1, 0., 0., 5),
])
def test_slab_sensitivity(tmp_path: Path, factor: int, dx_mm: float, dy_mm: float, dt_ns: int,
                          summed: bool) -> None:
    """Measure mesh sensitivity on common physical clocks."""
    starter = tmp_path / "indent_0000.rad"
    starter.write_text(_remesh(factor, dx_mm, dy_mm), encoding="ascii")
    model = load_rad(starter, indent.DECKS / "indent_0001.rad")
    contact, = model.contacts
    surface = extract_surface(model, contact.surface, contact=contact)
    assert len(surface.conn) == 16 * factor**2
    # x-only translation changes the two end columns outside the punch
    # footprint. All contact candidates retain their original stiffness.
    # Translating y on the two-row mesh necessarily changes both row widths.
    x = model.nodes[surface.conn, 0]
    footprint = (x.min(axis=1) <= .025) & (x.max(axis=1) >= -.025)
    k = surface.stiffness[footprint]
    if dy_mm == 0.:
        bulk = 70.e9 / (3. * (1. - 2. * .33))
        np.testing.assert_allclose(k, .5 * bulk * .012 / factor, rtol=1.e-10)
    if summed:
        sum_facets(model)
    dt = dt_ns * 1.e-9
    model.output.dt_max = dt
    # Reuse the complete transfer, inertia, position and work checks. Bypass
    # the baseline trace cache because it has no mesh or step-cap key.
    with patch.object(indent, "load_rad", return_value=model):
        trace = indent._mini.__wrapped__(indent.DECKS, .1, "cpu", "float64")
    np.testing.assert_allclose(np.diff(trace.time), dt, rtol=1.e-8, atol=0.)
    drift, balance = indent._residuals(trace)
    assert drift <= .05 and balance <= .05
    metrics = _metrics(trace.time, trace.impulse, trace.contact_impulse, trace.work,
                       trace.force, trace.contact)
    print(f"slab {factor=} {dx_mm=} {dy_mm=} {dt_ns=} {summed=} "
          f"footprint_k_N_m=[{k.min():.7g},{k.max():.7g}] "
          f"{metrics} net_J={metrics.work.sum():.8g} balance={balance:.7g}")
