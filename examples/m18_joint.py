# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Guided pull and lap shear with two breakable TYPE4 attachments.

OpenCourant starter/source/properties/spring/hm_read_prop04.F and
engine/source/elements/spring/r1def3.F. Units are kg, m and s.
"""

from __future__ import annotations


def joint_deck(shear: bool) -> tuple[str, str]:
    """Return a Starter/Engine pair for a translating, guided crossbar.

    In lap shear the guide moves parallel to the layer plane (x,z) and
    the attachments span the y gap. The third spring joins the two tips,
    providing permanent inertia without stretching in symmetric motion.
    """
    def f(*values: float) -> str:
        return "".join(f"{v:20.12e}" for v in values)

    def i(*values: int) -> str:
        return "".join(f"{v:10d}" for v in values)

    units = "                  kg                   m                   s"
    dx, dy = (.6, .8) if shear else (1., 0.)
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "attachment pair", i(1, 0), "/PROP/TYPE4/1", "linear",
        f(2) + " " * 30 + i(0, 0, 0), f(100, 0, 0, 0, 0),
        i(0, 0, 0, 0, 0) + " " * 10 + f(0, .0625), f(0, 0, 0, 0),
        "/NODE", i(1) + f(-dx, -dy, -.5), i(2) + f(-dx, -dy, .5),
        i(3) + f(0, 0, -.5), i(4) + f(0, 0, .5),
        "/SPRING/1", i(1, 1, 3), i(2, 2, 4), i(3, 3, 4),
        "/GRNOD/NODE/1", "roots", i(1, 2), "/GRNOD/NODE/2", "tips", i(3, 4),
        "/BCS/1", "clamp", "   111 000" + i(0, 1),
        "/BCS/2", "guide", "   011 000" + i(0, 2),
        "/INIVEL/TRA/1", "pull", f(1, 0, 0) + i(2), "/END",
    ]
    engine = ["/RUN/xpull/1", f(.14), "/TFILE", f(.0005), "/ANIM/DT", f(0, .07),
              "/DT", f(.002, 0), "/PRINT/1", "/END"]
    return "\n".join(rows) + "\n", "\n".join(engine) + "\n"
