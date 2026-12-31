# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenCourant starter/source/interfaces/int02/hm_read_inter_type02.F shell cantilever."""

from __future__ import annotations

import numpy as np

from test_m7_native import _floats as f, _ints as i

T1 = .00486309


def bending_deck(offset: float = 0., continuous: bool = False, *, matching: bool = False) -> tuple[str, str]:
    """SI LAW1 shell cantilever, with a tied joint or a continuous reference."""
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/MAT/LAW1/1", "elastic", f(2700), f(70e9, 0),
        "/PROP/TYPE1/1", "shell", i(1, 2, 0, 0), f(.01, .01, .01, 0, 0),
        i(5) + " "*10 + f(.01, 5/6) + " "*10 + i(0, 1),
        "/PART/1", "beam", i(1, 1),
    ]
    if not continuous:
        rows += ["/PART/2", "right", i(1, 1)]
    rows += ["/NODE"]
    shells = []
    node = eid = 1
    left = 4 if matching or continuous else 2
    parts = [(0, 10, 4, 0.)] if continuous else [(0, 5, left, 0.), (5, 10, 4, offset)]
    for part, (first, last, ny, z) in enumerate(parts, 1):
        a = node
        for x in range(first, last + 1):
            for y in range(ny + 1):
                rows.append(i(node) + f(.02*x, .04*y/ny, z))
                node += 1
        shells.append(f"/SHELL/{part}")
        for x in range(last - first):
            for y in range(ny):
                j = a + x*(ny + 1) + y
                shells.append(i(eid, j, j+ny+1, j+ny+2, j+1))
                eid += 1
    rows += shells
    if not continuous:
        edge = 5*(left+1)+1
        rows += [
            "/GRNOD/NODE/1", "secondary", i(*range(a, a+5)),
            "/SURF/SEG/6", "main",
            *(i(j-edge+1, j-left-1, j, j+1, j-left) for j in range(edge, edge+left)),
            "/INTER/TYPE2/1", "joint", i(1, 6, 0, 0, 0, 0, 0, 0) + f(.005 if offset else 0),
        ]
    rows += [
        "/GRNOD/NODE/2", "support", i(*range(1, left+2)),
        "/BCS/1", "clamped", "   111 111" + i(0, 2),
        "/GRNOD/NODE/3", "corners", i(node-5, node-1),
        "/GRNOD/NODE/4", "interior", i(node-4, node-3, node-2),
        "/FUNCT/1", "half cosine",
        *(f(4*T1*t, .5*(1-np.cos(np.pi*t))) for t in np.linspace(0, 1, 201)),
        f(5*T1, 1),
    ]
    for group, weight in ((3, .125), (4, .25)):
        for axis, load in ([("Z", 10), ("X", 100)] if offset else [("Z", 10)]):
            lid = group + (10 if axis == "X" else 0)
            rows += [f"/CLOAD/{lid}", "tip", i(1) + f"{axis:>10}" + i(0, 0, group)
                     + " "*10 + f(1, load*weight)]
    rows.append("/END")
    engine = ["/RUN/xpull/1", f(5*T1), "/TFILE", f(1.e-5), "/ANIM/DT", f(0, 2*T1),
              "/DT", f(.8, 0), "/PRINT/100", "/END"]
    return "\n".join(rows)+"\n", "\n".join(engine)+"\n"
