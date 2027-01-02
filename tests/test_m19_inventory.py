# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Original deck inventory stops at the validated model boundary."""

from hashlib import sha256
from pathlib import Path

import pytest

from examples.m19_inventory import inventory

pytestmark = pytest.mark.host


def test_reader_stages_and_unmodified_inputs(tmp_path: Path) -> None:
    starter = b"/BEGIN\ntest\n2024 0\nkg m s\nkg m s\n/NODE\n1 0 0 0\n/END\n"
    files = {
        "a/case_0000.rad": b"/RANDOM\n0.001 0\n/END\n",
        "a/case_0001.rad": b"/UNSUPPORTED\n",
        "b/case_0000.rad": starter,
        "b/case_0001.rad": b"/UNSUPPORTED\n",
        "c/case_0000.rad": starter,
        "c/case_0001.rad": b"/RUN/case/1\n1\n",
        "d/case_0000.rad": starter,
    }
    for name, data in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)

    a, b, c, d = inventory(tmp_path)
    assert a.starter == "a/case_0000.rad"
    assert not a.model_returned and "/RANDOM" in a.reader_error
    assert not b.model_returned and "case_0001.rad:1" in b.reader_error
    assert c.model_returned and c.reader_error is None
    assert c.engine_sha256 == sha256(files["c/case_0001.rad"]).hexdigest()
    assert d.model_returned and d.engine_sha256 is None
    for result in (a, b, c, d):
        assert result.integration == "not run" and result.physics == "unverified"
        assert result.starter_sha256 == sha256(files[result.starter]).hexdigest()
    assert {name: (tmp_path / name).read_bytes() for name in files} == files


def test_empty_inventory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No .*_0000.rad"):
        inventory(tmp_path)
