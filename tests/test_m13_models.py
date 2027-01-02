# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check M13 topology and physical clocks without allocating full workloads."""

from unittest.mock import patch

import numpy as np
import pytest

from examples import m13_models
from miniexp.model.contact import extract_surface

pytestmark = pytest.mark.host


def test_mixed_contact_geometry() -> None:
    n = 5
    model = m13_models._mixed(n)
    model.validate()
    slab, skin, tool = model.element_meshes
    assert [len(mesh.conn) for mesh in (slab, skin, tool)] == [8*n*n, n*n, n*n]
    np.testing.assert_array_equal(skin.conn, slab.conn[-n*n:, 4:])
    body, = model.rigid_bodies
    np.testing.assert_array_equal(np.unique(tool.conn), body.node_indices)
    nodes = model.nodes
    np.testing.assert_allclose(nodes[body.reference], nodes[body.node_indices].mean(axis=0))
    contact, = model.contacts
    surface = extract_surface(model, contact.surface, contact=contact)
    centers = nodes[surface.conn].mean(axis=1)
    lower = nodes[contact.slave_nodes]
    assert len(lower) == (n - 1)**2
    np.testing.assert_allclose(lower[:, 2] - centers[0, 2] - contact.gap_min, 1.e-6)
    distances = np.linalg.norm(lower[:, None, :2] - centers[None, :, :2], axis=2)
    np.testing.assert_allclose(distances.min(axis=1), 0., atol=1.e-17)
    assert model.output.t_end == 1.e-6 and model.output.cfl == .5


def test_fixed_sizes_and_clock() -> None:
    with patch.object(m13_models, "_mixed") as mixed:
        m13_models.build_model("mixed")
        mixed.assert_called_once_with(100)
    with patch.object(m13_models, "_build_box_model") as box:
        basic = m13_models.build_model("basic")
        box.assert_called_once_with(100, 100, 100, cycles=1000)
        assert basic.output.t_end == 1.e-6 and basic.output.cfl == .9
    with pytest.raises(ValueError, match="Unknown M13 case"):
        m13_models.build_model("other")
