# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conforming quadratic tetrahedra and triangular prisms in a free SI bar.

OpenCourant starter/source/elements/solid/solide10/s10mass3.F (IPERM1/2),
engine/source/elements/solid/solide10/s10forc3.F (four equal weights).
OpenCourant starter/source/elements/initia/initia.F (prism, Isolid=24),
engine/source/elements/solid/solide6z/s6zderi3.F90 (ordered triangles).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from examples.taylor_bar.mesh import hex_layer_prism_to_tet4
from test_m7_native import _floats as f, _ints as i

RHO, YOUNG = 1.e3, 1.e9
SPEED = np.sqrt(YOUNG / RHO)
HALF_WIDTH = .1875


@dataclass(frozen=True)
class Bar:
    element: str
    wave: bool

    @property
    def cells(self) -> int:
        if not self.wave:
            return 2
        # Both wave meshes resolve the initial pulse at 1/128 m intervals.
        return 64 if self.element == "tet10" else 128

    @property
    def stop(self) -> float:
        return .00071 if self.wave else 1.25e-5

    def __str__(self) -> str:
        return self.element + ("-wave" if self.wave else "-patch")


def bar_mesh(case: Bar, *, skew: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Cubic cells with one shared node set at each cross section."""
    n = case.cells
    if case.element == "penta6":
        # Four sectors meet at an interior node. Positive winding in yz
        # gives a normal in the direction of the extrusion (+x).
        section = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [.5, .5]])
        xyz = np.column_stack((np.repeat(np.arange(n+1), 5), np.tile(section, (n+1, 1)))) / n
        if skew:
            xyz[5*(n//2), 0] += .125/n
        bottom = np.array([[5*j+k, 5*j+(k+1)%4, 5*j+4] for j in range(n) for k in range(4)])
        return xyz, np.hstack((bottom, bottom+5))
    vertices = np.indices((2, 2, n+1))[::-1].reshape(3, -1).T / n
    if skew:
        # Move one interface corner along a boundary edge. The exterior
        # remains the same box and both triangles retain their common edge.
        vertices[n//2, 0] += .125/n
    bottom = np.arange(n)[:, None] + [0, 1, n+2, n+1]
    corners = hex_layer_prism_to_tet4(vertices, np.hstack((bottom, bottom + 2*(n+1))))
    edges = corners[:, [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]]
    pairs, index = np.unique(np.sort(edges.reshape(-1, 2)), axis=0, return_inverse=True)
    xyz = np.vstack((vertices, vertices[pairs].mean(axis=1)))
    return xyz, np.column_stack((corners, len(vertices) + index.reshape(-1, 6)))


def bar_deck(case: Bar, *, split: bool = True, skew: bool = False) -> tuple[str, str]:
    """A free affine initial field or a compact pulse separating into two waves."""
    wave, stop = case.wave, case.stop
    tet = case.element == "tet10"
    keyword = "TETRA10" if tet else "PENTA6"
    flags = i(1, 2, 0, 0, 1000, 0, 1000) if tet else i(24, 2, 0, 0, 0, 0, 1000)
    xyz, conn = bar_mesh(case, skew=skew)
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/MAT/LAW1/1", "elastic", f(RHO), f(YOUNG, 0),
        "/PROP/SOLID/1", "quadratic" if tet else "prism", flags, f(1.5, .06), "", "",
        "/NODE", *(i(j) + f(*point) for j, point in enumerate(xyz, 1)),
    ]
    eid = 1
    for part, elements in enumerate(np.split(conn, 2 if split else 1), 1):
        rows.extend([f"/PART/{part}", "bar", i(1, 1), f"/{keyword}/{part}"])
        for nodes in elements:
            if tet:
                rows.extend([i(eid), i(*(nodes+1))])
            else:
                rows.append(i(eid, *(nodes+1)))
            eid += 1
    for gid, x in enumerate(np.unique(xyz[:, 0]), 1):
        if wave and abs(x-.25) >= HALF_WIDTH:
            continue
        speed = .5*(1.+np.cos(np.pi*(x-.25)/HALF_WIDTH)) if wave else x
        if speed:
            group = np.flatnonzero(xyz[:, 0] == x)+1
            rows.extend([f"/GRNOD/NODE/{gid}", "section", i(*group),
                         f"/INIVEL/TRA/{gid}", "axial", f(speed, 0, 0)+i(gid), ""])
    gauge = np.flatnonzero(xyz[:, 0] == (.75 if wave else 1.))+1
    rows.extend(["/TH/NODE/1", "gauge", "        VX" if wave else "        DX",
                 *(i(j, 0) for j in gauge), "/END"])
    engine = ["/RUN/xpull/1", f(stop), "/TFILE", f(1.e-7),
              "/ANIM/DT", f(0, stop/2), "/DT", f(.4 if wave else .01, 0), "/PRINT/10", "/END"]
    return "\n".join(rows)+"\n", "\n".join(engine)+"\n"
