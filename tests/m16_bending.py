# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 solid bending meshes in common OpenCourant and mini-explicit decks.

OpenCourant starter/source/interfaces/inter3d1/i2tid3.F,
engine/source/elements/solid/solidez/szhour3.F and engine/source/output/th/thnod.F.
"""

from __future__ import annotations

import numpy as np

from m11_bending import solid
from m11_bending_deck import T1
from test_m7_native import _floats as f, _ints as i


def bending_deck(nx: int, nz: int, continuous: bool) -> tuple[str, str]:
    """Preserve M11's node ordering, traction weights and half-cosine ramp."""
    model = solid(continuous, nx=nx, nz=nz)
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/MAT/LAW1/1", "elastic", f(2700), f(70e9, 0),
        "/PROP/SOLID/1", "HEPH", i(24, 2, 0, 0, 0, 0, 1000), f(1.5, .06), "", "",
        "/NODE", *(i(j) + f(*xyz) for j, xyz in enumerate(model.nodes, 1)),
    ]
    eid = 1
    for mesh in model.element_meshes:
        rows.extend([f"/PART/{mesh.part_id}", "beam", i(1, 1), f"/BRICK/{mesh.part_id}"])
        rows.extend(i(j, *conn) for j, conn in enumerate(mesh.conn + 1, eid))
        eid += len(mesh.conn)

    def group(gid: int, nodes: np.ndarray) -> None:
        rows.extend([f"/GRNOD/NODE/{gid}", "beam nodes"])
        rows.extend(i(*chunk) for chunk in np.array_split(nodes + 1, (len(nodes) + 9) // 10))

    if model.ties:
        tie, = model.ties
        group(1, tie.secondary_nodes)
        rows.extend(["/SURF/SEG/6", "main",
                     *(i(j, *face) for j, face in enumerate(tie.main.segments + 1, 1)),
                     "/INTER/TYPE2/1", "joint", i(1, 6, 0, 0, 0, 0, 0, 0) + f(0)])
    group(2, model.bcs[0].node_indices)
    curve = model.curves[1]
    rows.extend(["/BCS/1", "clamped", "   111 000" + i(0, 2), "/FUNCT/1", "half cosine",
                 *(f(x, y) for x, y in zip(curve.x, curve.y, strict=True)), f(5*T1, 1)])
    for gid, load in enumerate(model.loads, 3):
        group(gid, load.node_indices)
        rows.extend([f"/CLOAD/{gid}", "tip", i(1) + "         Z" + i(0, 0, gid)
                     + " "*10 + f(1, load.fz)])
    tip = np.flatnonzero(model.nodes[:, 0] == .2)
    rows.extend(["/TH/NODE/1", "tip", "        DX        DZ", *(i(j+1, 0) for j in tip), "/END"])
    engine = ["/RUN/xpull/1", f(5*T1), "/TFILE", f(1.e-6), "/ANIM/DT", f(0, 2*T1),
              "/DT", f(.8, 0), "/PRINT/100", "/END"]
    return "\n".join(rows)+"\n", "\n".join(engine)+"\n"
