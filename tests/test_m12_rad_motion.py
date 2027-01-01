# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Starter motion, group resolution, units and explicit global node requests."""

from pathlib import Path

import numpy as np
import pytest

from miniexp.io.rad import load_rad
from miniexp.model import Model

pytestmark = pytest.mark.host


def _read(tmp_path: Path, cards: str, units: str = "kg m s") -> Model:
    path = tmp_path / "motion.rad"
    path.write_text(f"""/BEGIN
motion
2024 0
{units}
kg m s
{cards}
/GRNOD/NODE/3
end
20 10
/NODE
10 0 0 0
20 1 0 0
/FUNCT/7
ramp
0 0
1 2
2 2
/END
""", encoding="ascii")
    return load_rad(path)


def test_fixed_motion_and_history_preserve_external_node_order(tmp_path: Path) -> None:
    model = _read(tmp_path, f"""/IMPDISP/9
pull
{7:10d}{'X':>10}{'':20}{3:10d}{'':10}{0:10d}
{2:20.10e}{-3:20.10e}{0:20d}{0:20d}
/TH/NODE/2
tips
{'DX':<10}{'VX':<10}{'REACX':<10}
{20:10d}{0:10d}
{10:10d}""", "kg mm ms")
    motion, = model.motions
    assert (motion.kind, motion.axis, motion.curve_id) == ("displacement", 0, 7)
    assert (motion.time_scale, motion.scale) == pytest.approx((.002, -.003))
    np.testing.assert_array_equal(motion.node_indices, [0, 1])
    history, = model.node_histories
    assert history.fields == ("displacement_x", "velocity_x", "reaction_x")
    np.testing.assert_array_equal(history.node_indices, [1, 0])


def test_motion_cload_share_raw_curve_and_zero_scale_defaults(tmp_path: Path) -> None:
    model = _read(tmp_path, """/IMPVEL/1
drive
7 Y 0 0 3
0 0 0 0
/CLOAD/2
force
7 Y 0 0 3
/IMPDISP/3
drive
7 Z 0 0 3
1 -2""", "kg m ms")
    vel, disp = model.motions
    assert (vel.kind, vel.axis, disp.axis) == ("velocity", 1, 2)
    assert (vel.time_scale, vel.scale, disp.scale) == pytest.approx((.001, 1000, -2))
    assert vel.curve_id == disp.curve_id == 7 != model.loads[0].curve_id
    np.testing.assert_array_equal(model.curves[7].x, [0, 1, 2])


@pytest.mark.parametrize("row,scale,option", [
    ("7 XX 0 0 3", "1 1", "direction"),
    ("7 X 1 0 3", "1 1", "skew"),
    ("7 X 0 1 3", "1 1", "sensor"),
    ("7 X 0 0 3 1", "1 1", "frame"),
    ("7 X 0 0 3 0 1", "1 1", "Icoor"),
    ("7 X 0 0 3", "1 1 1 0", "Tstart"),
    ("7 X 0 0 3", "1 1 0 1", "Tstop"),
    ("7 X 0 0 3", "-1 1", "Ascale"),
    ("7 X 0 0 8", "1 1", "group"),
    ("7 X 0 0 3", "1 1 0 0 0", "trailing"),
    ("7 X 0 0 3 0 0 0", "1 1", "trailing"),
])
def test_reject_motion_option(tmp_path: Path, row: str, scale: str, option: str) -> None:
    with pytest.raises(ValueError, match=option) as err:
        _read(tmp_path, f"/IMPVEL/9\ndrive\n{row}\n# omitted\n{scale}")
    assert "/IMPVEL/9" in str(err.value)
    if option in ("Tstop", "Tstart", "Ascale"):
        assert "data line 10" in str(err.value)


def test_motion_blank_scale_does_not_shift_time_window(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Tstart=2"):
        _read(tmp_path, f"/IMPDISP/9\ndrive\n7 X 0 0 3\n{'':40}{2:20d}")


def test_motion_conflict_identifies_second_card(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"motion.rad:10 /IMPDISP/2.*overlap"):
        _read(tmp_path, "/IMPVEL/1\nv\n7 X 0 0 3\n1 1\n/IMPDISP/2\nd\n7 X 0 0 3\n1 1")


def test_validate_scaled_motion_against_engine_work_time(tmp_path: Path) -> None:
    _read(tmp_path, "/IMPVEL/1\nv\n7 X 0 0 3\n2 1", "kg mm ms")
    engine = tmp_path / "engine.rad"
    engine.write_text("/RUN/motion\n0.004\n/END\n", encoding="ascii")
    load_rad(tmp_path / "motion.rad", engine)
    engine.write_text("/RUN/motion\n0.005\n/END\n", encoding="ascii")
    with pytest.raises(ValueError, match=r"motion.rad:6 /IMPVEL/1.*t_end"):
        load_rad(tmp_path / "motion.rad", engine)


def test_motion_cannot_bind_generated_cload_curve(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="undefined /FUNCT/1"):
        _read(tmp_path, "/CLOAD/2\nf\n7 Y 0 0 3\n/IMPVEL/3\nv\n1 X 0 0 3\n1 1", "kg mm ms")


@pytest.mark.parametrize("body", [
    "DEF\n10", "AX\n10", "DX\n10 2", "DX\n10 0 name", "DX\n30",
    "DX DX\n10", "VX\n20\n20", "DX", "REACZ\n20", "DX\n10\n/TH/NODE/1\ndup\nDY\n20",
])
def test_reject_history_option(tmp_path: Path, body: str) -> None:
    with pytest.raises(ValueError, match="TH/NODE"):
        _read(tmp_path, f"/TH/NODE/1\ntip\n{body}")
