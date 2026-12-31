# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Free cubes with a velocity jump across a coincident solid interface.

OpenCourant starter/source/interfaces/int02/hm_read_inter_type02.F:299-333.
"""

from __future__ import annotations

from test_m7_native import _floats as f, _ints as i


def penalty_deck(n: int) -> tuple[str, str, str]:
    """One lower cell, n x n upper cells. Return separate native-only gauges."""
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "lower", i(1, 1), "/PART/2", "upper", i(1, 1),
        "/MAT/LAW1/1", "elastic", f(1000), f(1.e9, 0),
        "/PROP/SOLID/1", "solid", i(1, 2, 0, 0, 0, 0, 1000), f(1.5, .06), "", "",
        "/NODE",
    ]
    nodes, cells = [], []
    eid = 1
    for part, count in enumerate((1, n), start=1):
        first = len(nodes) + 1
        side = count + 1
        for z in range(2):
            for y in range(side):
                for x in range(side):
                    nodes.append(i(len(nodes) + 1) + f(.01*x/count, .01*y/count, .01*(z+part-2)))
        cells.append(f"/BRICK/{part}")
        for y in range(count):
            for x in range(count):
                base = first + y*side + x
                cells.append(i(eid, *(base + j + k for k in (0, side**2)
                                      for j in (0, 1, side+1, side))))
                eid += 1
    upper = range(first, len(nodes) + 1)
    rows += nodes + cells + [
        "/GRNOD/NODE/1", "secondary", i(*upper[:side**2]),
        "/SURF/SEG/6", "main", i(1, 5, 6, 8, 7),
        "/INTER/TYPE2/1", "tie", i(1, 6, 0, 25, 0, 0, 0, 0) + f(0.),
        f(1., .05) + " "*20 + i(2),
        "/GRNOD/NODE/2", "cap", *(i(*upper[j:j+10]) for j in range(0, len(upper), 10)),
        "/INIVEL/TRA/1", "kick", f(0, 0, .1) + i(2), "/END",
    ]
    engine = [
        "/RUN/xpull/1", f(3.e-5), "/TFILE", f(1.e-8), "/ANIM/DT", f(0, 1.5e-5),
        "/DT", f(.025, 0), "/PRINT/1", "/END",
    ]
    gauges = [
        "/IOFLAG", i(5), "/TH/NODE/1", "gauge", "        DZ        VZ        AZ",
        *(i(j, 0) for j in range(1, len(nodes) + 1)),
    ]
    return "\n".join(rows) + "\n", "\n".join(engine) + "\n", "\n".join(gauges) + "\n"
