# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Starter rigid body references, physical source rows and unsupported options."""

from pathlib import Path

import numpy as np
import pytest

from miniexp.io.rad import load_rad
from miniexp.model import Model

pytestmark = pytest.mark.host

_BODY = """/RBODY/7
tool
# mass from the group
90 0 0 0 0 3 0 0 0
0 0 0
0 0 0
0 0 0"""


def _read(tmp_path: Path, cards: str, group: str = "20 10 40 30", *, group_id: int = 3) -> Model:
    path = tmp_path / "tool.rad"
    path.write_text(f"""/BEGIN
tool
2024 0
g mm ms
kg m s
{cards}
/NODE
40 0 0 1
90 2 2 2
30 0 1 0
10 0 0 0
20 1 0 0
/GRNOD/NODE/{group_id}
members
{group}
/ADMAS/0/4
weights
2000 {group_id}
/END
""", encoding="ascii")
    return load_rad(path)


@pytest.mark.parametrize("row", [
    "90 0 0 0 0 3 0 0 0",
    f"{90:10d}{'':20}{2:10d}{'':20}{3:10d}{'':10}{1:10d}",
])
def test_rbody_resolves_forward_ids_and_point_mass_units(tmp_path: Path, row: str) -> None:
    model = _read(tmp_path, _BODY.replace("90 0 0 0 0 3 0 0 0", row))
    body, = model.rigid_bodies
    assert (body.body_id, body.reference) == (7, 1)
    np.testing.assert_array_equal(body.node_indices, [0, 2, 3, 4])
    np.testing.assert_allclose(model.point_masses[0].masses, [2.] * 4)


def test_rbody_part_group_and_driven_reference(tmp_path: Path) -> None:
    model = _read(tmp_path, f"""{_BODY}
/NODE
50 1 1 0
60 1 0 1
70 1 1 1
80 0 1 1
/PART/4
tool
1 1
/MAT/LAW1/1
elastic
1
10 .2
/PROP/SOLID/1
solid
24 2
1.5 .06
/BRICK/4
1 10 20 50 30 40 60 70 80
/GRNOD/PART/3
tool
4
/GRNOD/NODE/8
reference
90
/BCS/1
guide
110 111 0 8
/IMPVEL/1
drive
2 Z 0 0 8
1 1
/FUNCT/2
drive
0 0
1 -1
2 -1""", group_id=4)
    body, = model.rigid_bodies
    assert model.node_ids[body.reference] == 90
    np.testing.assert_array_equal(np.sort(model.node_ids[body.node_indices]), np.arange(10, 81, 10))
    np.testing.assert_array_equal(model.motions[0].node_indices, [body.reference])


@pytest.mark.parametrize("index,number,field", [
    (1, 5, "sens_ID"), (2, 4, "Skew_ID"), (3, 1, "Ispher"), (3, 3, "Ispher"),
    (4, 1, "Mass"), (6, 1, "Ikrem"), (7, 2, "ICoG"), (8, 1, "surf_ID"),
    (0, 0, "node_ID"), (5, 0, "grnd_ID"), (0, 21, "undefined reference"), (5, 2, "undefined node group"),
])
def test_rbody_invalid_options_retain_data_location(
    tmp_path: Path, index: int, number: int, field: str,
) -> None:
    fields = _BODY.splitlines()[3].split()
    fields[index] = str(number)
    with pytest.raises(ValueError, match=rf"tool.rad:6 /RBODY/7 .*data line 9.*{field}"):
        _read(tmp_path, _BODY.replace("90 0 0 0 0 3 0 0 0", " ".join(fields)))


@pytest.mark.parametrize("line,index,field", [
    (4, 0, "Jxx"), (4, 1, "Jyy"), (4, 2, "Jzz"),
    (5, 0, "Jxy"), (5, 1, "Jyz"), (5, 2, "Jxz"),
    (6, 0, "Ioptoff"), (6, 1, "Iexpams"), (6, 2, "Ifail"),
])
def test_rbody_extra_inertia_and_flags(tmp_path: Path, line: int, index: int, field: str) -> None:
    lines = _BODY.splitlines()
    values = [0, 0, 0]
    values[index] = 1
    lines[line] = "".join(f"{v:{10 if line == 6 else 20}d}" for v in values)
    with pytest.raises(ValueError, match=rf"/RBODY/7 .*data line {line + 6}.*{field}"):
        _read(tmp_path, "\n".join(lines))


@pytest.mark.parametrize("cards,reason", [
    (_BODY.replace("/RBODY/7", "/RBODY/7/2"), "unsupported"),
    (_BODY.rsplit("\n", 1)[0], "unsupported"),
    (_BODY + "\n0", "extra"),
    (_BODY + " 1", "trailing"),
    (_BODY.replace("\n0 0 0\n", "\n1e-400 0 0\n", 1), "underflow"),
    (_BODY.replace("\n0 0 0\n", "\nNaN 0 0\n", 1), "finite"),
    (_BODY + "\n" + _BODY, "duplicate"),
    ("/MAT/RIGID/7\ntool\n1", "Unsupported"),
])
def test_rbody_malformed_and_unverified_cards(tmp_path: Path, cards: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason) as err:
        _read(tmp_path, cards)
    assert cards.splitlines()[0] in str(err.value)


@pytest.mark.parametrize("group,reason", [
    ("90 10 20 30 40", "reference"),
    ("10 20 20 30 40", "duplicate"),
    ("10 20", "three"),
])
def test_rbody_invalid_group_keeps_header_context(tmp_path: Path, group: str, reason: str) -> None:
    with pytest.raises(ValueError, match=rf"tool.rad:6 /RBODY/7.*{reason}"):
        _read(tmp_path, _BODY, group)


def test_bcs_rejects_repeated_rigid_reference_before_group_deduplication(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"tool.rad:16 /BCS/1.*duplicate.*reference.*90"):
        _read(tmp_path, f"""{_BODY}
/GRNOD/NODE/7
guide
90 90
/BCS/1
rotations
000 111 0 7""")
