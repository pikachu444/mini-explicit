# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Starter level checks for fixed gravity and follower segment pressure."""

from pathlib import Path

import numpy as np
import pytest

from miniexp.io.rad import load_rad
from miniexp.model import Model

pytestmark = pytest.mark.host


def _read(tmp_path: Path, cards: str, units: str = "kg m s") -> Model:
    path = tmp_path / "distributed.rad"
    path.write_text(f"""/BEGIN
loads
2024 0
{units}
kg m s
{cards}
/GRNOD/NODE/22
selected
60 20
/SURF/SEG/9
ordered
1 60 50 30 20
2 20 30 70 70
3 50 60 80
/NODE
20 0 0 0
30 1 0 0
50 1 1 0
60 0 1 0
70 0 -1 0
80 0 2 0
/FUNCT/10
load
0 0
1 2
2 2
/END
""", encoding="ascii")
    return load_rad(path)


def test_gravity_fixed_columns_and_defaults(tmp_path: Path) -> None:
    # OpenCourant qa-tests/miniqa/OPTIONS/NEW_BOX_V11/BOX_GRSHEL/data/FOAM_GRSHEL_0000.rad
    model = _read(tmp_path, """/GRAV/1
sphere
        10         Y         0         0        22                             0                   7
/GRAV/2
negative
10 Z 0 0 22 0 -2""")
    first, second = model.gravity_loads
    np.testing.assert_array_equal(first.node_indices, [0, 3])
    assert (first.ax, first.ay, first.az, first.time_scale, first.curve_id) == (0, 7, 0, 1, 10)
    assert (second.ax, second.ay, second.az) == (0, 0, -2)


def test_fixed_skew_preserves_z_and_ignores_origin(tmp_path: Path) -> None:
    cards = "".join(f"/GRAV/{i}\ng\n10 {axis} 5 0 22\n" for i, axis in enumerate("XYZ", 1))
    model = _read(tmp_path, cards + "/SKEW/FIX/5\nlocal\n8 -6 3\n-2 0 5\n0 0 3")
    basis = [(g.ax, g.ay, g.az) for g in model.gravity_loads]
    np.testing.assert_allclose(basis, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])


def test_units_shared_function_and_ordered_segments(tmp_path: Path) -> None:
    row = f"{9:10}{10:10}{'':20}{1:10}{1:10}{4:20}{-3:20}"
    model = _read(tmp_path, f"""/GRAV/1
gravity
10 X 0 0 22 2 -4
/PLOAD/1
pressure
{row}
/CLOAD/1
nodal
10 Y 0 0 22""", "kg mm ms")
    gravity, = model.gravity_loads
    pressure, = model.pressure_loads
    assert gravity.ax == pytest.approx(-4000)
    assert gravity.time_scale == pytest.approx(.002)
    assert pressure.pressure == pytest.approx(-3e9)
    assert pressure.time_scale == pytest.approx(.004)
    np.testing.assert_array_equal(pressure.faces, [[3, 2, 1, 0], [0, 1, 4, 4], [2, 3, 5, 5]])
    assert gravity.curve_id == pressure.curve_id == 10 != model.loads[0].curve_id
    np.testing.assert_array_equal(model.curves[10].x, [0, 1, 2])


@pytest.mark.parametrize("row", ["9 10", "9 10 0 0 0 0 0 0"])
def test_pressure_defaults(tmp_path: Path, row: str) -> None:
    load, = _read(tmp_path, f"/PLOAD/1\np\n{row}").pressure_loads
    assert (load.pressure, load.time_scale) == (1, 1)


@pytest.mark.parametrize("card", ["/GRAV/1\ng\n1 X 0 0 22", "/PLOAD/1\np\n9 1"])
def test_missing_function_cannot_bind_to_converted_cload(tmp_path: Path, card: str) -> None:
    with pytest.raises(ValueError, match="undefined /FUNCT/1"):
        _read(tmp_path, f"/CLOAD/1\nc\n10 X 0 0 22\n{card}", "kg mm ms")


@pytest.mark.parametrize("vectors", [
    "0 0 0\n0 0 1", "1 2 3\n3 6 9", "1 0 0\n1 1e-15 0", "0 1 0\n0 0 0",
])
def test_reject_degenerate_basis(tmp_path: Path, vectors: str) -> None:
    with pytest.raises(ValueError, match="Degenerate skew"):
        _read(tmp_path, f"/SKEW/FIX/5\ninvalid\n0 0 0\n{vectors}")


@pytest.mark.parametrize("card", [
    "/GRAV/1\ng\n10 XX 0 0 22", "/GRAV/1\ng\n10 X 0 1 22", "/GRAV/1\ng\n10 X 0 0 23",
    "/GRAV/1\ng\n10 X 5 0 22", "/GRAV/1\ng\n10 X 0 0 22 -1", "/GRAV/1\ng\n10 X 0 0 22 1 1 1",
    "/GRAV/1\ng\n10 X 0 0 22\n/GRAV/1\ng\n10 Y 0 0 22",
    "/SKEW/MOV/5\ninvalid\n1 2 3", "/SKEW/FIX/5\ninvalid\n0 1 0\n0 0 1",
    "/PLOAD/1\np\n8 10", "/PLOAD/1\np\n9 10 1", "/PLOAD/1\np\n9 10 0 1",
    "/PLOAD/1\np\n9 10 0 0 2", "/PLOAD/1\np\n9 10 0 0 0 2",
    "/PLOAD/1\np\n9 10 0 0 0 0 -1", "/PLOAD/1\np\n9 10\n/PLOAD/1\np\n9 10",
])
def test_reject_invalid_options(tmp_path: Path, card: str) -> None:
    with pytest.raises(ValueError, match="GRAV|PLOAD|SKEW"):
        _read(tmp_path, card)
