# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Failures must identify the data row even for forward references."""

from __future__ import annotations

from pathlib import Path

import pytest

from miniexp.io import load_k

pytestmark = pytest.mark.host
_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_TENSION = _EXAMPLES / "m12_tension" / "impvel" / "xpull.k"
_TAYLOR = _EXAMPLES / "taylor_bar" / "taylor_bar.k"
_ROD = _EXAMPLES / "m20" / "rod.k"
_SI = ("kg", "m", "s")


def test_keyword_package_is_warp_free() -> None:
    """Use the project's AST guard, including lazy and dynamic imports."""
    from test_phase_c_infra import _imports_in_file

    root = _EXAMPLES.parent / "miniexp" / "io" / "dyna"
    assert (root / "__init__.py").is_file()
    for path in root.rglob("*.py"):
        for module in _imports_in_file(path):
            assert module.split(".")[0] != "warp", f"{path} imports {module}"
            if module.split(".")[0] == "miniexp":
                allowed = ("miniexp.model", "miniexp.io.units", "miniexp.io.dyna")
                assert any(module == p or module.startswith(p + ".") for p in allowed), (
                    f"{path} imports {module}"
                )


@pytest.mark.parametrize("law,tail", [
    ("*MAT_001", ""),
    ("*MAT_003", ",1e6,0,0\n0,0,0,0"),
    ("*MAT_024", ",0,0,0,0\n0,0,7,0,0\n*DEFINE_CURVE\n7\n0,20000\n0.01,21000"),
])
@pytest.mark.parametrize("young,nu", [
    ("3e38", "0.4"), ("1e-45", "0"), ("1e9", ".499999999"),
    ("3e38", "-0.9"), ("1e-35", "1e-12"),
])
def test_derived_isotropic_parameters(tmp_path: Path, law: str, tail: str, young: str, nu: str) -> None:
    lines = _TENSION.read_text(encoding="ascii").splitlines()
    index = lines.index("*MAT_001")
    lines[index:index + 2] = [law, f"1,1000,{young},{nu}{tail}"]
    deck = tmp_path / "derived.k"
    deck.write_text("\n".join(lines), encoding="ascii")
    with pytest.raises(ValueError) as caught:
        load_k(deck, in_units=_SI)
    assert f"{deck}:{index + 2}:" in str(caught.value)
    assert "float32" in str(caught.value)


@pytest.mark.parametrize("point,replacement", [("0,0.05", "0.0001,0.05"), ("0.021,0.05", "0.0001,0.05")])
def test_reject_at_motion_curve_endpoint(tmp_path: Path, point: str, replacement: str) -> None:
    lines = _TENSION.read_text(encoding="ascii").splitlines()
    index = lines.index(point)
    lines[index] = replacement
    deck = tmp_path / "short.k"
    deck.write_text("\n".join(lines), encoding="ascii")
    with pytest.raises(ValueError) as caught:
        load_k(deck, in_units=_SI)
    assert str(caught.value).startswith(f"{deck}:{index + 1}:")


@pytest.mark.parametrize("before_spc", [False, True])
@pytest.mark.parametrize("history", [False, True])
def test_initial_velocity_on_fixed_translation(tmp_path: Path, before_spc: bool, history: bool) -> None:
    lines = _ROD.read_text(encoding="ascii").splitlines()
    if not history:
        lines[lines.index("*DATABASE_HISTORY_NODE_SET"):] = ["*END"]
    index = lines.index("*BOUNDARY_SPC_SET" if before_spc else "*END")
    lines[index:index] = ["*INITIAL_VELOCITY", "1", "1,0,0"]
    deck = tmp_path / "fixed.k"
    deck.write_text("\n".join(lines), encoding="ascii")
    with pytest.raises(ValueError) as caught:
        load_k(deck, in_units=_SI)
    assert str(caught.value).startswith(f"{deck}:{index + 3}: nonzero initial velocity")


@pytest.mark.parametrize("old,new", [
    ("0.004,100", "0.004,101"),
    ("3,1,7,1,0", "3,1,7,1e38,0"),
    ("0,0", "0.0001,0"),
    ("1,1,1,2", "1,1,1,2,7"),
])
def test_rod_error_source(tmp_path: Path, old: str, new: str) -> None:
    lines = _ROD.read_text(encoding="ascii").splitlines()
    index = lines.index(old)
    lines[index] = new
    deck = tmp_path / "rod.k"
    deck.write_text("\n".join(lines), encoding="ascii")
    with pytest.raises(ValueError) as caught:
        load_k(deck, in_units=_SI)
    assert f"{deck}:{index + 1}:" in str(caught.value)


def test_rod_rejects_plastic_material(tmp_path: Path) -> None:
    lines = _ROD.read_text(encoding="ascii").splitlines()
    index = lines.index("*MAT_001")
    lines[index:index + 2] = ["*MAT_003", "1,1000,1e9,0.25,1e6,0,0", "0,0,0,0"]
    deck = tmp_path / "plastic.k"
    deck.write_text("\n".join(lines), encoding="ascii")
    with pytest.raises(ValueError, match="truss requires MAT_001"):
        load_k(deck, in_units=_SI)


@pytest.mark.parametrize("keyword,offset,bad", [
    ("*PART", 2, "1,1,1,0,7"),
    ("*PART", 2, "1,3,1"),
    ("*PART", 2, "1,1,3"),
    ("*SECTION_SOLID", 1, "1,2"),
    ("*SECTION_SOLID", 1, "1,1,0"),
    ("*MAT_001", 0, "*MAT_001_UNSUPPORTED"),
    ("*MAT_001", 1, "1,1000,1e9,0,1"),
    ("*MAT_001", 1, "1,1000,1e9,0.5"),
    ("*CONTROL_HOURGLASS", 1, "4,0.05"),
    ("*CONTROL_HOURGLASS", 1, "2,0.1"),
    ("*NODE", 1, "1,1e-999,0,0"),
    ("*NODE", 1, "1,1e999,0,0"),
    ("*NODE", 1, "1,1_000,0,0"),
    ("*NODE", 1, "1,0,0,0,1"),
    ("*NODE", 2, "1,0,0,0"),
    ("*ELEMENT_SOLID", 1, "1,1,1,5,7,3,2,6,8,8"),
    ("*ELEMENT_SOLID", 1, "1,8,1,5,7,3,2,6,8,4"),
    ("*ELEMENT_SOLID", 2, "1,1,1,5,7,3,2,6,8,4"),
    ("*SET_NODE_LIST", 2, "1,2,1"),
    ("*SET_NODE_LIST", 2, "1,2,3,999"),
    ("*BOUNDARY_SPC_SET", 1, "1,1,1"),
    ("*BOUNDARY_SPC_SET", 1, "1,0,-1"),
    ("*BOUNDARY_SPC_SET", 1, "3,0,1"),
    ("*BOUNDARY_SPC_SET", 1, "1,0,1,0,0,1"),
    ("*DEFINE_CURVE", 1, "1,0,1,2"),
    ("*DEFINE_CURVE", 3, "0,0.1"),
    ("*BOUNDARY_PRESCRIBED_MOTION_SET", 1, "2,1,1,1,1,0"),
    ("*BOUNDARY_PRESCRIBED_MOTION_SET", 1, "2,1,0,1,1,7"),
    ("*BOUNDARY_PRESCRIBED_MOTION_SET", 1, "2,1,0,7,1,0"),
    ("*BOUNDARY_PRESCRIBED_MOTION_SET", 1, "1,1,0,1,1,0"),
    ("*CONTROL_TERMINATION", 1, "0.02,100"),
    ("*CONTROL_TIMESTEP", 1, "0,0.1,0,0,1e-6"),
    ("*DATABASE_HISTORY_NODE_SET", 1, "1,7"),
    ("*DATABASE_BINARY_D3PLOT", 1, "0"),
    ("*DATABASE_GLSTAT", 1, "1e-5,1"),
    ("*MAT_003", 1, "1,8970,1.1e11,0.3,3.14e8,1,0"),
    ("*MAT_003", 1, "1,8970,1.1e11,0.3,1e-50,0,0"),
    ("*MAT_003", 1, "1,8970,1.1e11,0.3,1e50,0,0"),
    ("*MAT_003", 2, "0,0,0.1,0"),
    ("*INITIAL_VELOCITY", 1, "3,1"),
    ("*INITIAL_VELOCITY", 2, "0,0,-227,1"),
    ("*INITIAL_VELOCITY", 2, "0,0,-1e-50"),
    ("*RIGIDWALL_PLANAR", 1, "3,0,0,0.01"),
    ("*RIGIDWALL_PLANAR", 2, "0,0,0,0,0,1,0.15"),
    ("*RIGIDWALL_PLANAR", 2, "1,2,3,1,2,3,0"),
])
def test_reject_at_row(tmp_path: Path, keyword: str, offset: int, bad: str) -> None:
    source = _TAYLOR if keyword in {"*MAT_003", "*INITIAL_VELOCITY", "*RIGIDWALL_PLANAR"} else _TENSION
    lines = source.read_text(encoding="ascii").splitlines()
    index = lines.index(keyword) + offset
    lines[index] = bad
    deck = tmp_path / "unsupported.k"
    deck.write_text("\n".join(lines), encoding="ascii")
    with pytest.raises(ValueError) as caught:
        load_k(deck, in_units=_SI)
    assert f"{deck}:{index + 1}:" in str(caught.value)


def test_long_node_id_exceeds_model_range(tmp_path: Path) -> None:
    lines = _TENSION.read_text(encoding="ascii").splitlines()
    lines[lines.index("*KEYWORD")] = "*KEYWORD LONG=Y"
    index = lines.index("*NODE") + 1
    lines[index] = "2147483648,0,0,0"
    deck = tmp_path / "id.k"
    deck.write_text("\n".join(lines), encoding="ascii")
    with pytest.raises(ValueError, match="positive int32 ID") as caught:
        load_k(deck, in_units=_SI)
    assert f"{deck}:{index + 1}:" in str(caught.value)


@pytest.mark.parametrize("mass", ("KG", "ton", "unknown"))
def test_explicit_unit_tokens(mass: str) -> None:
    with pytest.raises(ValueError, match=mass):
        load_k(_TENSION, in_units=(mass, "m", "s"))
