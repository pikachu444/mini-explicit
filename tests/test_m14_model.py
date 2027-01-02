# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Host preflight for mass-proportional acceleration and follower pressure."""

from __future__ import annotations

import numpy as np
import pytest

from miniexp import (
    ContactSurfaceSpec, GravityLoad, JohnsonCookMaterial, Model, OutputRequest, PressureLoad,
    SpringProperty, TiedContact,
)

pytestmark = pytest.mark.host


@pytest.fixture
def plate() -> Model:
    model = Model()
    model.add_nodes([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]])
    model.add_point_mass(range(5), 1.)
    model.output = OutputRequest(t_end=1.)
    return model


def test_loads_own_connectivity_and_independent_clocks(plate: Model) -> None:
    plate.add_curve(3, [0, 1], [1, 2])
    indices = np.array([0, 1, 2, 3])
    plate.add_gravity(indices, az=-9.81, curve_id=3)
    plate.add_pressure([indices, [1, 4, 2, 2]], 24., curve_id=3, time_scale=2.)
    indices[:] = 0
    plate.validate()
    gravity, = plate.gravity_loads
    pressure, = plate.pressure_loads
    assert isinstance(gravity, GravityLoad) and isinstance(pressure, PressureLoad)
    assert gravity.node_indices.dtype == pressure.faces.dtype == np.int32
    assert not gravity.node_indices.flags.writeable and not pressure.faces.flags.writeable
    np.testing.assert_array_equal(pressure.scaled_curve(plate).x, [0, 2])
    np.testing.assert_array_equal(gravity.scaled_curve(plate).x, [0, 1])
    np.testing.assert_array_equal(plate.curves[3].x, [0, 1])


@pytest.mark.parametrize("chunks", [1, 2, 5])
def test_pressure_only_gathers_requested_corners(monkeypatch: pytest.MonkeyPatch, chunks: int) -> None:
    model = Model()
    points = np.array([[0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [2, 0, 0]])
    for chunk in np.array_split(points, chunks):
        model.add_nodes(chunk)
    model.add_pressure([[3, 1, 2, 0], [1, 4, 2, 2]], 1.)

    def reject_snapshot(self: Model) -> np.ndarray:
        pytest.fail("pressure preflight must not stack the entire mesh")

    monkeypatch.setattr(Model, "nodes", property(reject_snapshot))
    model.validate()
    faces = model.pressure_loads[0].faces
    np.testing.assert_array_equal(model._gather_nodes(faces), points[faces])


@pytest.mark.parametrize("indices", [[True, 1], [1, 2**32], [-1], [5], [1, 1], [], [[1, 2]], [1.2]])
def test_gravity_bad_selection(plate: Model, indices: list) -> None:
    with pytest.raises(ValueError, match="GravityLoad"):
        plate.add_gravity(indices, ax=1.)
        plate.validate()


@pytest.mark.parametrize("faces", [
    [[0, 1, 2]], [[0, 1, 2, 5]], [[0, 1, 2, -1]], [[0, 1, 2, True]],
    [[0, 1, 2, 2**32]], [[0, 1, 2, 0]], [[0, 1, 2, 3], [3, 2, 1, 0]],
    [[0, 1, 2, 2], [2, 1, 0, 0]], [[0, 2, 1, 3]], [[0, 1, 4, 4]], [[0, 1, 4, 3]],
])
def test_invalid_or_duplicate_pressure_faces(plate: Model, faces: list) -> None:
    with pytest.raises(ValueError, match="PressureLoad"):
        plate.add_pressure(faces, 2.)
        plate.validate()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, True])
@pytest.mark.parametrize("gravity", [False, True])
def test_load_values(plate: Model, bad: float, gravity: bool) -> None:
    if gravity:
        plate.add_gravity([0], ay=bad)
    else:
        plate.add_pressure([[0, 1, 2, 3]], bad)
    with pytest.raises(ValueError, match="finite"):
        plate.validate()


@pytest.mark.parametrize(("cid", "scale"), [
    (2, 1.), (True, 1.), (None, 3.), (1, 0.), (1, np.inf), (1, -1.), (1, .25), (1, 1e308),
])
def test_invalid_curve_reference_or_scale(plate: Model, cid: int | None, scale: float) -> None:
    plate.add_curve(1, [0, 2], [0, 1])
    plate.add_gravity([0], ax=1., curve_id=cid, time_scale=scale)
    with pytest.raises(ValueError, match="curve|Curve|time_scale"):
        plate.validate()


def test_pressure_rechecks_mutable_curve(plate: Model) -> None:
    plate.add_curve(1, [0, 1], [1, 2])
    plate.add_pressure([[0, 1, 2, 3]], 1., curve_id=1)
    plate.validate()
    plate.curves[1].y[1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        plate.validate()


def test_gravity_rejects_implicit_material_deletion(plate: Model) -> None:
    plate.add_material(JohnsonCookMaterial(1, "jc", 7800., E=2e11, A=2e8, eps_max=.25))
    plate.add_gravity([0, 1], az=-9.81)
    with pytest.raises(ValueError, match="element deletion"):
        plate.validate()


@pytest.mark.parametrize("family", ["ties", "rigid bodies", "element deletion"])
def test_unsupported_load_combinations(plate: Model, family: str) -> None:
    plate.add_pressure([[0, 1, 2, 3]], 1.)
    if family == "ties":
        plate.add_tie(TiedContact([4], ContactSurfaceSpec(segments=[[0, 1, 2, 3]])))
    elif family == "rigid bodies":
        plate.add_rigid_body(1, 4, [0, 1, 2, 3])
    else:
        plate.add_property(SpringProperty(1, mass=1., k=1., delta_max=1.))
    with pytest.raises(ValueError, match=family):
        plate.validate()
