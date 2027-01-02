# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M20 source locations, file boundaries, and global parameter references."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from miniexp.io.dyna.cards import read_cards

pytestmark = pytest.mark.host


@pytest.mark.parametrize("header,keyword,row,reason", [
    ("*KEYWORD", "*MAT_001", "1,1000,1e9,0.499999999", "field 4 exceeds width 10"),
    ("*KEYWORD", "*NODE", "123456789,0,0,0", "field 1 exceeds width 8"),
    ("*KEYWORD", "*NODE", "1,0.0005866666666667,0,0", "field 2 exceeds width 16"),
    ("*KEYWORD", "*NODE", "1,0,0,0,000000000", "field 5 exceeds width 8"),
    ("*KEYWORD", "*ELEMENT_SOLID", "1,123456789,1,2,3,4,5,6,7,8", "field 2 exceeds width 8"),
    ("*KEYWORD", "*ELEMENT_SHELL", "1,1,123456789,2,3,4", "field 3 exceeds width 8"),
    ("*KEYWORD", "*ELEMENT_BEAM", "1,1,1,123456789", "field 4 exceeds width 8"),
    ("*KEYWORD", "*SET_NODE_LIST", "123456789," * 8 + "1", "exceeds 80 columns"),
    ("*KEYWORD long=y", "*NODE", "1,0." + "1" * 19 + ",0,0", "field 2 exceeds width 20"),
    ("*KEYWORD LONG=Y", "*SET_NODE_LIST", ("1" * 19 + ",") * 8 + "1", "exceeds 160 columns"),
])
def test_reject_overwidth(tmp_path: Path, header: str, keyword: str, row: str, reason: str) -> None:
    path = tmp_path / "wide.k"
    path.write_text(f"{header}\n{keyword}\n{row}\n*END\n", encoding="ascii")
    with pytest.raises(ValueError, match=rf"wide\.k:3:.*{reason}"):
        list(read_cards(path))


def test_include_inherits_long_format(tmp_path: Path) -> None:
    main = tmp_path / "main.k"
    child = tmp_path / "mesh.k"
    child.write_text("*NODE\n1,0.0005866666666667,0,0\n", encoding="ascii")
    body = "\n*INCLUDE\nmesh.k\n*END\n"
    main.write_text("*KEYWORD" + body, encoding="ascii")
    with pytest.raises(ValueError, match=r"mesh\.k:2:.*width 16"):
        list(read_cards(main))
    main.write_text("*KEYWORD long=y" + body, encoding="ascii")
    node, = read_cards(main)
    assert node.rows[0].fields[1] == "0.0005866666666667"


def test_split_m12_mesh_resolves_model_and_reports_bad_node(tmp_path: Path) -> None:
    from miniexp.io.dyna import load_k

    original = Path(__file__).resolve().parents[1] / "examples/m12_tension/impvel/xpull.k"
    prefix, rest = original.read_text(encoding="utf-8").split("*NODE\n", 1)
    mesh, suffix = rest.split("*SET_NODE_LIST\n", 1)
    fragment = tmp_path / "mesh.k"
    main = tmp_path / "main.k"
    # Use an ID from the parent inside the included connectivity and a
    # coordinate parameter for the far end. The main deck still owns the sets.
    parameterized = "*NODE\n" + mesh.replace("44,1.0,", "44,&P1,").replace(",44,40", ",&P2,40")
    fragment.write_text(parameterized, encoding="utf-8")
    template = (
        prefix + "*PARAMETER\nRP1,1.0\nIP2,44\n*INCLUDE\nmesh.k\n*SET_NODE_LIST\n" + suffix
    )
    main.write_text(template, encoding="utf-8")
    units = ("kg", "m", "s")
    expected = load_k(original, in_units=units)
    actual = load_k(main, in_units=units)
    np.testing.assert_array_equal(actual.node_ids, expected.node_ids)
    np.testing.assert_array_equal(actual.nodes, expected.nodes)
    np.testing.assert_array_equal(actual.element_meshes[0].conn, expected.element_meshes[0].conn)
    assert actual.output == expected.output

    main.write_text(template.replace("IP2,44", "IP2,999"), encoding="utf-8")
    line = next(i for i, row in enumerate(parameterized.splitlines(), 1) if "&P2" in row)
    with pytest.raises(ValueError) as error:
        load_k(main, in_units=units)
    assert f"{fragment}:{line}:" in str(error.value)
    assert "999" in str(error.value)


@pytest.mark.parametrize("name", ["PI", "dx", "Curve", "VX", "mOdE", "P", "P12345678", "P1A"])
def test_parameter_name_outside_numeric_profile(tmp_path: Path, name: str) -> None:
    deck = tmp_path / "names.k"
    deck.write_text(f"*KEYWORD\n*PARAMETER\nR{name},1\n*END\n", encoding="ascii")
    with pytest.raises(ValueError, match=rf"names\.k:3:.*reserved or unsupported.*'{name}'"):
        list(read_cards(deck))


def test_split_deck_preserves_locations_blanks_and_titles(tmp_path: Path) -> None:
    main = tmp_path / "main.k"
    child = tmp_path / "mesh.k"
    main.write_text(
        "$ test\n*keyword\n*PARAMETER\nIp1,12\nRP1234567,1.5e-2\n"
        "*include\nmesh.k\n*PART\nA, B & C\n&p2,1,1\n*END\n$ end\n",
        encoding="utf-8-sig",
    )
    child.write_text(
        "*NODE\n$ coordinates\n&P1, &p1234567,0,0,,\n*PARAMETER\nIP2,3\n",
        encoding="utf-8",
    )
    node, part = read_cards(main)
    assert (node.path, node.line, node.keyword) == (child, 1, "*NODE")
    row, = node.rows
    assert (row.path, row.line) == (child, 3)
    assert row.fields == ("12", "0.015", "0", "0", "", "")
    assert (part.path, part.line) == (main, 8)
    assert part.rows[0].fields == ("A, B & C",)
    assert part.rows[1].fields == ("3", "1", "1")


@pytest.mark.parametrize(
    ("deck", "line", "reason"),
    [
        ("*NODE\n*END", 1, "expected *KEYWORD"),
        ("*KEYWORD LONG=N\n*END", 1, "expected *KEYWORD"),
        ("*KEYWORD\n1,2", 2, "outside"),
        ("*KEYWORD\n*NODE\n1,2", 4, "missing *END"),
        ("*KEYWORD\n*END\n*NODE", 3, "after *END"),
        ("*KEYWORD\n*KEYWORD\n*END", 2, "unsupported keyword"),
        ("*KEYWORD\n*NODE,OFFSET=1\n*END", 2, "unsupported keyword"),
        ("*KEYWORD\n*PARAMETER\n*END", 2, "empty"),
        ("*KEYWORD\n*PARAMETER\nIp1,1\nRP1,2\n*END", 4, "duplicate"),
        ("*KEYWORD\n*PARAMETER\nRTIME,1.0\n*END", 3, "reserved"),
        ("*KEYWORD\n*PARAMETER\nItImE,1\n*END", 3, "reserved"),
        ("*KEYWORD\n*PARAMETER\nIp1,1.2\n*END", 3, "integer"),
        ("*KEYWORD\n*PARAMETER\nRP1,1e999\n*END", 3, "float64"),
        ("*KEYWORD\n*PARAMETER\nRP1,1e-999\n*END", 3, "float64"),
        ("*KEYWORD\n*PARAMETER\nCx,string\n*END", 3, "pair"),
        ("*KEYWORD\n*NODE\n&p1,0,0,0\n*PARAMETER\nIp1,1\n*END", 3, "undefined"),
        ("*KEYWORD\n*PARAMETER\nIp1,1\n*NODE\n&p1+1,0,0,0\n*END", 5, "reference"),
        ("*KEYWORD\n*INCLUDE\nmain.k\n*END", 3, "cyclic"),
        ("*KEYWORD\n*INCLUDE\n../a.k\n*END", 3, "filename"),
        ("*KEYWORD\n*INCLUDE\nC:/a.k\n*END", 3, "filename"),
        ("*KEYWORD\n*INCLUDE\nmissing.k\n*END", 3, "resolve"),
        ("*KEYWORD\n*INCLUDE\na.k\nb.k\n*END", 4, "one filename"),
        ("*KEYWORD\n*INCLUDE\na.k,b.k\n*END", 3, "one filename"),
    ],
)
def test_reject_bad_deck(tmp_path: Path, deck: str, line: int, reason: str) -> None:
    main = tmp_path / "main.k"
    main.write_text(deck, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        list(read_cards(main))
    assert str(error.value).startswith(f"{main}:{line}:")
    assert reason in str(error.value)


@pytest.mark.parametrize(
    ("child", "line"),
    [
        (b"*INCLUDE\nmain.k", 1),
        (b"*NODE\n&absent,0,0,0", 2),
        (b"*NODE\n1,0,0,0\n*END", 3),
        (b"*NODE\n\xff", 2),
        (b"$ empty fragment", 1),
    ],
)
def test_include_errors_report_child(tmp_path: Path, child: bytes, line: int) -> None:
    main = tmp_path / "main.k"
    main.write_text("*KEYWORD\n*INCLUDE\nmesh.k\n*END", encoding="utf-8")
    fragment = tmp_path / "mesh.k"
    fragment.write_bytes(child)
    with pytest.raises(ValueError) as error:
        list(read_cards(main))
    assert str(error.value).startswith(f"{fragment}:{line}:")
