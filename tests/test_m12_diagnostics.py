# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read the original source locations even across comments and deferred lookups."""

from pathlib import Path

import pytest

from miniexp.io.rad import load_rad

pytestmark = pytest.mark.host
_BASE = "/BEGIN\ns\n2024 0\nkg m s\nkg m s\n/NODE\n1 0 0 0\n"


@pytest.mark.parametrize("keyword, category", [
    ("/DEF_SOLID", "analysis defaults"),
    ("/DEF_SHELL", "analysis defaults"),
    ("/ANALY", "analysis defaults"),
    ("/TH/PART/47", "output request"),
    ("/RBODY/1", "unsupported"),
])
def test_unsupported_starter_category(tmp_path: Path, keyword: str, category: str) -> None:
    sp = tmp_path / "sample.rad"
    sp.write_text(_BASE + "# comment\n" + keyword + "\n/END\n")
    with pytest.raises(ValueError) as exc:
        load_rad(sp)
    assert "sample.rad:9" in str(exc.value)
    assert keyword in str(exc.value)
    assert category in str(exc.value).lower()


@pytest.mark.parametrize("block, option", [
    ("/BCS/1\nfix\n# flags\n100 0 2 1", "skew_id=2"),
    ("/BCS/1\nfix\n# flags\n100 0 0 9", "node group ID=9"),
    ("/PROP/TYPE14/1\nsolid\n# flags\n1 0 3", "Iale=3"),
    ("/PROP/TYPE14/1\nsolid\n# flags\n0", "Isolid=0"),
    ("/PART/2\nbar\n# ids\n3 1", "property_id=3"),
    ("/CLOAD/1\npull\n# flags\n7 X 0 4 1", "sensor=4"),
])
def test_starter_option_context(tmp_path: Path, block: str, option: str) -> None:
    sp = tmp_path / "sample.rad"
    sp.write_text(_BASE + block + "\n/END\n")
    with pytest.raises(ValueError) as exc:
        load_rad(sp)
    msg = str(exc.value)
    assert f"sample.rad:8 {block.splitlines()[0]}" in msg
    assert "data line 11" in msg
    assert option in msg


@pytest.mark.parametrize("block, detail", [
    ("/DT\n# comment\n0.8 1.0", "Tmin=1"),
    ("/ANIM/DT\n# comment\n1 1", "Tstart=1"),
    ("/ANIM/VECT/VEL", "output request"),
])
def test_engine_option_context(tmp_path: Path, block: str, detail: str) -> None:
    sp = tmp_path / "sample_0000.rad"
    ep = tmp_path / "sample_0001.rad"
    sp.write_text(_BASE + "/END\n")
    ep.write_text("/RUN/s/1\n1\n" + block + "\n/END\n")
    with pytest.raises(ValueError) as exc:
        load_rad(sp)
    msg = str(exc.value)
    assert "sample_0001.rad:3" in msg and block.splitlines()[0] in msg
    if "\n" in block:
        assert "data line 5" in msg
    assert detail in msg


def test_material_extra_row_after_comment(tmp_path: Path) -> None:
    sp = tmp_path / "bar.rad"
    sp.write_text(_BASE + "/MAT/LAW1/1\nbar\n1\n10 .2\n# optional\n4\n/END\n")
    with pytest.raises(ValueError, match=r"Unexpected extra card.*bar.rad:8 /MAT/LAW1/1 .*data line 13"):
        load_rad(sp)


@pytest.mark.parametrize("block, row", [
    ("/PROP/TYPE14/1\nsolid\n1\n0 0\n# option\n2", 13),
    ("/PROP/SHELL/1\nshell\n1\n0 0\n1 0 1\n# option\n2", 14),
    ("/INIVEL/TRA/1\nv\n1 0 0\n# group\n42 12", 12),
    ("/INIVEL/TRA/1\nv\n1 0 0\n# group\n-1", 12),
    ("/INIVEL/TRA/1\nv\n1 0 0 0 4\n# group\n1", 10),
    ("/RWALL/PLANE/1\nw\n0 0 1 0\n0 0 0\n0 0 0\n# end\n0 1 0 7", 14),
    ("/TH/NODE/1\nn\nDX\n1\n# duplicate\n1", 13),
])
def test_multirow_card_reports_offending_row(tmp_path: Path, block: str, row: int) -> None:
    sp = tmp_path / "bar.rad"
    sp.write_text(_BASE + block + "\n/END\n")
    with pytest.raises(ValueError) as exc:
        load_rad(sp)
    assert f"bar.rad:8 {block.splitlines()[0]} (data line {row})" in str(exc.value)


def test_deferred_motion_scale_overflow(tmp_path: Path) -> None:
    sp = tmp_path / "bar.rad"
    sp.write_text(_BASE + "/IMPVEL/3\nv\n1 X 0 0 1\n# scale\n1 1e308\n"
                  "/GRNOD/NODE/1\nend\n1\n/FUNCT/1\nf\n0 0\n1 2\n/END\n")
    with pytest.raises(ValueError, match=r"bar.rad:8 /IMPVEL/3 .*data line 12.*scaling"):
        load_rad(sp)


def test_engine_extra_row(tmp_path: Path) -> None:
    sp = tmp_path / "bar.rad"
    ep = tmp_path / "engine.rad"
    sp.write_text(_BASE + "/END\n")
    ep.write_text("/RUN/bar/1\n1\n/TFILE\n1e-5\n# extra\n2\n/END\n")
    with pytest.raises(ValueError, match=r"engine.rad:3 /TFILE .*data line 6"):
        load_rad(sp, ep)


@pytest.mark.parametrize("keyword, value", [
    ("/TFILE", "0.1"), ("/ANIM/DT", "0 0.1"), ("/DT", "0.9 0"),
])
def test_duplicate_engine_control(tmp_path: Path, keyword: str, value: str) -> None:
    sp = tmp_path / "bar.rad"
    ep = tmp_path / "engine.rad"
    sp.write_text(_BASE + "/END\n")
    ep.write_text(f"/RUN/bar/1\n1\n{keyword.lower()}\n{value}\n# duplicate\n{keyword}\n{value}\n/END\n")
    with pytest.raises(ValueError, match=rf"engine.rad:6 {keyword}: duplicate"):
        load_rad(sp, ep)


@pytest.mark.parametrize("d5, flags, failip, row, field", [
    (2, "0 0 0", 0, 10, "D5=2"),
    (0, "0 2 0", 0, 12, "IFAIL_SH=2"),
    (0, "0 0 2", 0, 12, "IFAIL_SO=2"),
    (0, "0 0 0", 2, 14, "FAILIP=2"),
])
def test_johnson_failure_option(tmp_path: Path, d5: int, flags: str, failip: int, row: int, field: str) -> None:
    sp = tmp_path / "bar.rad"
    sp.write_text(_BASE + f"/FAIL/JOHNSON/1\n# damage\n1 0 0 0 {d5}\n# flags\n{flags}\n"
                  f"# through thickness\n{failip}\n/END\n")
    with pytest.raises(ValueError) as exc:
        load_rad(sp)
    assert f"bar.rad:8 /FAIL/JOHNSON/1 (data line {row})" in str(exc.value)
    assert field in str(exc.value)


def test_native_print_frequency_is_explicit(tmp_path: Path) -> None:
    sp = tmp_path / "bar.rad"
    ep = tmp_path / "engine.rad"
    sp.write_text(_BASE + "/END\n")
    ep.write_text("/RUN/bar/1\n1\n/PRINT/5\n/END\n")
    with pytest.warns(UserWarning, match=r"engine.rad:3 /PRINT/5.*not applied"):
        load_rad(sp, ep)


@pytest.mark.parametrize("row, translation, rotation", [
    ("   1   000         0         1", "100", "000"),
    ("    1  000         0         1", "010", "000"),
    ("   1 1  1          0         1", "101", "010"),
    ("   000 1           0         1", "000", "100"),
    ("1 10 0 1", "001", "010"),
    ("   1 0 0 1", "001", "000"),
])
def test_bcs_switch_positions(tmp_path: Path, row: str, translation: str, rotation: str) -> None:
    sp = tmp_path / "bar.rad"
    sp.write_text(_BASE + f"/GRNOD/NODE/1\ng\n1\n/BCS/1\nfix\n{row}\n/END\n")
    bc, = load_rad(sp).bcs
    assert (bc.fix_x, bc.fix_y, bc.fix_z) == tuple(c == "1" for c in translation)
    assert (bc.fix_rx, bc.fix_ry, bc.fix_rz) == tuple(c == "1" for c in rotation)


@pytest.mark.parametrize("switches, axis", [("1  ", "X"), (" 1 ", "Y"), ("1 1", "X")])
def test_bcs_blank_switch_motion_conflict(tmp_path: Path, switches: str, axis: str) -> None:
    sp = tmp_path / "bar.rad"
    sp.write_text(_BASE + f"/GRNOD/NODE/1\ng\n1\n/BCS/1\nfix\n   {switches} 000         0         1\n"
                  f"/IMPVEL/1\nv\n1 {axis} 0 0 1\n1 1\n/FUNCT/1\nf\n0 0\n1 1\n/END\n")
    with pytest.raises(ValueError, match=r"/IMPVEL/1.*overlap"):
        load_rad(sp)
