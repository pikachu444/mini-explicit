# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Time-driven per-node translational loads for the native bar comparisons."""

from pathlib import Path

import numpy as np
import pytest

from miniexp.io.rad import load_rad
from miniexp.model import Model

pytestmark = pytest.mark.host


def _read(tmp_path: Path, row: str, extra: str = "", units: str = "kg m s",
          points: str = "0 0\n1 200\n2 200") -> Model:
    path = tmp_path / "load.rad"
    path.write_text(f"""/BEGIN
load
2024 0
{units}
kg m s
/CLOAD/9
load
{row}
{extra}/GRNOD/NODE/3
end
20 10
/NODE
10 0 0 0
20 1 0 0
/FUNCT/7
force
{points}
/END
""", encoding="ascii")
    return load_rad(path)


def test_cload_fixed_group_force_per_node(tmp_path: Path) -> None:
    row = f"{7:10d}{'X':>10}{0:10d}{0:10d}{3:10d}{'':10}{1:20.12e}{0.25:20.12e}"
    model = _read(tmp_path, row)
    load, = model.loads
    np.testing.assert_array_equal(load.node_indices, [0, 1])
    assert (load.fx, load.fy, load.fz, load.curve_id) == (0.25, 0, 0, 7)
    assert model.curves[7].y[1] * load.fx == 50


def test_cload_free_defaults_and_sign(tmp_path: Path) -> None:
    model = _read(tmp_path, "7 Y 0 0 3 0 0 0", "/CLOAD/10\nnegative\n7 Z 0 0 3 1 1 -2\n")
    assert [(ld.fx, ld.fy, ld.fz) for ld in model.loads] == [(0, 1, 0), (0, 0, -2)]


def test_cload_unit_conversion_preserves_original_curve(tmp_path: Path) -> None:
    model = _read(tmp_path, "7 X 0 0 3", "/CLOAD/10\nother\n7 Z 0 0 3\n", "kg mm ms")
    first, second = model.loads
    assert first.fx == second.fz == pytest.approx(1000)
    assert first.curve_id == second.curve_id != 7
    np.testing.assert_array_equal(model.curves[7].x, [0, 1, 2])
    np.testing.assert_allclose(model.curves[first.curve_id].x, [0, .001, .002])


def test_cload_cannot_reference_synthetic_curve(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="undefined /FUNCT/1"):
        _read(tmp_path, "7 X 0 0 3", "/CLOAD/10\nother\n1 Z 0 0 3\n", "kg mm ms")


@pytest.mark.parametrize("points", ["0 0\n1 200", "1 200\n2 200"])
def test_cload_rejects_unverified_extrapolation(tmp_path: Path, points: str) -> None:
    with pytest.raises(ValueError, match="CLOAD"):
        _read(tmp_path, "7 X 0 0 3", points=points)


@pytest.mark.parametrize("row", [
    "7 XX 0 0 3", "7 1 0 0 3", "7 X 1 0 3", "7 X 0 1 3", "7 X 0 0 3 2",
    "7 X 0 0 3 0 2", "7 X 0 0 3 0 1 nan", "7 X 0 0 3 0 1 1 1", "7 X 0 0 3\n1",
    "7 X 0 0 4", "8 X 0 0 3", "7 X 0 0 3\n/CLOAD/9\nsecond\n7 Y 0 0 3",
])
def test_cload_rejects_unverified_or_ambiguous_input(tmp_path: Path, row: str) -> None:
    with pytest.raises(ValueError, match="CLOAD"):
        _read(tmp_path, row)
