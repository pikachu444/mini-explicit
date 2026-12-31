# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared SI decks for the TYPE2 patch and acoustic pulse.

OpenCourant starter/source/interfaces/{int02/hm_read_inter_type02,inter3d1/i2tid3}.F
and engine/source/output/th/thnod.F.
"""

from __future__ import annotations

import numpy as np

from test_m7_native import _floats as f, _ints as i


def bar_deck(case: str) -> tuple[str, str, str]:
    """Return common input files and separate native-only output requests."""
    wave = case == "wave"
    n = 100 if wave else 20
    stop = .0011 if wave else .012
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "left", i(1, 1), "/PART/2", "right", i(1, 1),
        "/MAT/LAW1/1", "elastic", f(1000), f(1e9, 0),
        "/PROP/SOLID/1", "solid", i(1, 2, 0, 0, 0, 0, 1000), f(1.5, .06), "", "",
        "/NODE",
    ]
    elements = []
    node = eid = 1
    for part, k in ((1, 1), (2, 2)):
        a, b = node, k + 1
        for x in np.linspace(.5*(part - 1), .5*part, n+1):
            for y in range(b):
                for z in range(b):
                    rows.append(i(node) + f(x, .1*y/k, .1*z/k))
                    node += 1
        elements.append(f"/BRICK/{part}")
        for x in range(n):
            for y in range(k):
                for z in range(k):
                    c = a + b*b*x + b*y + z
                    elements.append(i(eid, *(c+j+l for l in (0, 1) for j in (0, b*b, b*b+b, b))))
                    eid += 1
    rows += elements
    rows += [
        "/GRNOD/NODE/1", "secondary", i(*range(a, a+9)),
        "/SURF/SEG/6", "main", i(1, a-4, a-2, a-1, a-3),
        "/INTER/TYPE2/1", "tie", i(1, 6, 0, 0, 0, 0, 0, 0) + f(0),
        "/GRNOD/NODE/2", "left end", i(1, 2, 3, 4),
    ]
    if not wave:
        rows += ["/BCS/1", "axial support", "   100 000" + i(0, 2)]
    rows += ["/FUNCT/1", "end force"]
    for t in np.linspace(0, 1, 201):
        rows.append(f(t*(.0004 if wave else .010), 500*(1-np.cos((2 if wave else 1)*np.pi*t))))
    rows.append(f(stop, 0 if wave else 1000))
    if wave:
        loads = [(2, .25)]
        gauge = a + n//2*9
        requests = ["/TH/NODE/1", "gauge", "VX", *(i(j, 0) for j in range(gauge, gauge+9))]
    else:
        loads = [(3, 1/16), (4, 1/8), (5, 1/4)]
        end = node - 9
        for group, offsets in enumerate(((0, 2, 6, 8), (1, 3, 5, 7), (4,)), 3):
            rows.extend([f"/GRNOD/NODE/{group}", "tributary", i(*(end+j for j in offsets))])
        requests = [
            "/TH/NODE/1", "support", "REACX", *(i(j, 0) for j in range(1, 5)),
            "/TH/NODE/2", "end", "DX", *(i(j, 0) for j in range(end, end+9)),
            "/TH/BRICK/3", "axial", "SX", *(i(j) for j in range(1, eid)),
        ]
    for group, weight in loads:
        rows.extend([f"/CLOAD/{group}", "axial", i(1) + "         X" + i(0, 0, group) + " "*10 + f(1, weight)])
    rows.append("/END")
    engine = ["/RUN/xpull/1", f(stop), "/TFILE", f(1e-6 if wave else 10e-6),
              "/ANIM/DT", f(0, stop/2), "/DT", f(.35 if wave else .4, 0), "/PRINT/1", "/END"]
    requests += ["/IOFLAG", i(1)]
    return "\n".join(rows)+"\n", "\n".join(engine)+"\n", "\n".join(requests)+"\n"
