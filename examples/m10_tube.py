# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Axial impact of a closed steel square tube in kg, m, s.

See OpenCourant engine/source/interfaces/intsort/inter7_candidate_pairs.F90,
engine/source/interfaces/int07/i7for3.F and
engine/source/constraints/general/rwall/rgwall.F for the contact mechanisms.
This is a project benchmark in the spirit of Abramowicz and Jones, not a
reconstruction of an experimental specimen.
"""

import numpy as np

from miniexp import (
    ContactSurfaceSpec, JohnsonCookMaterial, Model, OutputRequest, Part,
    PenaltyContact, ShellProperty,
)

LENGTH = 0.180
THICKNESS = 0.0015


def square_tube(side: int = 20, *, triangles: bool = False) -> Model:
    """Use a guided, distributed rear-end mass and a frictionless rigid floor."""
    model = Model("closed square tube")
    model.add_material(JohnsonCookMaterial(
        1, "steel", 7800., E=210e9, nu=.3, A=250e6, B=450e6, n=.5,
    ))
    model.add_property(ShellProperty(
        1, thickness=THICKNESS, ishell=24, hm=.015, hf=.015, hr=.015, dm=.015, n_ipts=4,
        type1_integration=True,
    ))
    model.add_part(Part(1, "tube", 1, 1))
    # Half-open sides give one node per corner. The trigger bows opposing
    # faces inwards and the other two outwards without separating corners.
    s = np.arange(side) / side
    z = np.linspace(0., LENGTH, 3 * side + 1)
    envelope = np.sin(np.pi * np.minimum(z / .024, 1.)) ** 2
    trigger = .0009 * envelope[:, None] * np.sin(np.pi * s)
    x = np.broadcast_to(.06 * (s - .5), trigger.shape)
    y = -.03 + trigger
    layers = np.stack([
        np.concatenate((x, .03 + trigger, -x, -.03 - trigger), axis=1),
        np.concatenate((y, x, -y, -x), axis=1),
        np.broadcast_to(z[:, None], (len(z), 4 * side)),
    ], axis=-1)
    nodes = model.add_nodes(layers.reshape(-1, 3)).reshape(len(z), -1)
    neighbor = np.roll(nodes, -1, axis=1)
    faces = np.stack((nodes[:-1], neighbor[:-1], neighbor[1:], nodes[1:]), axis=-1).reshape(-1, 4)
    if triangles:
        model.add_elements("tri3", 1, faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3))
    else:
        model.add_elements("shell4", 1, faces)
    model.add_point_mass(nodes[-1], 16. / nodes.shape[1])
    model.add_bc(nodes[-1], True, True, False, True, True, True)
    model.add_inivel(nodes.ravel(), vz=-40.)
    model.add_rwall((0., 0., 0.), (0., 0., 1.))
    model.add_contact(PenaltyContact(
        ContactSurfaceSpec(part_ids=[1]), nodes.ravel(), self_contact=True,
        gap_min=THICKNESS,
    ))
    model.output = OutputRequest(t_end=.00275, cfl=.8, dt_vtk=1e-8)
    return model


def tube_deck() -> tuple[str, str]:
    """Render the common 1,200-quad Starter and Engine in SI units.

    OpenCourant starter/source/tools/admas/hm_read_admas.F applies the
    type-0 mass to *each* rear node. The wall is the only external axial
    reaction, so global z momentum provides its accumulated impulse.
    """
    tube = square_tube(10)
    conn = tube.build_element_blocks()[0].conn
    rear = tube.point_masses[0]

    def i(*values: int) -> str:
        return "".join(f"{v:10d}" for v in values)

    def f(*values: float) -> str:
        return "".join(f"{v:20.12e}" for v in values)

    blank = " " * 10
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "tube", i(1, 1), "/MAT/LAW2/1", "steel", f(7800), f(210e9, .3),
        f(250e6, 450e6, .5, 0, 0), f(0, 1), "", "/PROP/TYPE1/1", "QEPH",
        i(24, 2, 2, 0), f(0, 0, 0, 0, .015),
        i(4) + blank + f(THICKNESS) + f"{5/6:20.17f}" + blank + i(0, 1),
        "/NODE",
        *(i(n) + "".join(f"{v:20.17f}" for v in xyz) for n, xyz in enumerate(tube.nodes, 1)),
        "/SHELL/1", *(i(n, *cell) for n, cell in enumerate(conn + 1, 1)),
        "/GRNOD/NODE/4", "rear",
        *(i(*group) for group in np.split(rear.node_indices + 1, 4)),
        "/ADMAS/0/1", "rear mass per node", f(rear.masses[0]) + i(4),
        "/BCS/1", "guide", "   110 111" + i(0, 4),
        "/GRNOD/PART/2", "all nodes", i(1), "/SURF/PART/3", "all faces", i(1),
        "/INIVEL/TRA/1", "impact", f(0, 0, -40) + i(2),
        "/RWALL/PLANE/1", "floor", i(0, 0, 2, 0), f(0, 0, 0), f(0, 0, 0), f(0, 0, 1),
        "/INTER/TYPE7/1", "self", i(2, 3, 0, 0, 0) + blank + i(0, 0, 0, 0),
        f(0, 0, 0), f(0, 0, 0, 0) + i(0, 0), f(1, 0, THICKNESS, 0, 0),
        i(0) + 2 * blank + i(0) + f(.05, 0, 0),
        i(0, 0) + f(0) + i(0, 0, 0) + f(0) + i(0), "/END",
    ]
    engine = ["/RUN/xpull/1", f(tube.output.t_end), "/TFILE", f(1e-8),
              "/ANIM/DT", f(0, tube.output.dt_vtk), "/DT", f(tube.output.cfl, 0),
              "/PRINT/1", "/END"]
    return "\n".join(rows) + "\n", "\n".join(engine) + "\n"
