# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Format-independent input contract for global translational motion."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from miniexp import (
    ContactSurfaceSpec, JohnsonCookMaterial, Model, OutputRequest, Part,
    PenaltyContact, PlasticStrainFailure, SpringProperty, TiedContact,
)
from miniexp.io.rad import load_rad
from miniexp.model.motion import RequestError

pytestmark = pytest.mark.host


def _model() -> Model:
    model = Model()
    model.add_nodes(np.zeros((4, 3)), node_ids=[10, 23, 44, 90])
    model.add_point_mass([0, 1, 2, 3], 2.)
    model.add_curve(3, [0., 1.], [0., 2.])
    model.output = OutputRequest(t_end=1.)
    return model


def test_independent_axes_and_shared_curve() -> None:
    model = _model()
    indices = np.array([1, 0])
    model.add_motion(indices, 0, 3, kind="displacement", time_scale=2., scale=-2.)
    model.add_motion([1], 1, 3, kind="velocity")
    model.add_bc([1], fix_z=True)
    model.add_inivel([1], vx=2.)
    model.add_load([1], fx=2., curve_id=3)
    model.add_node_history(indices, ("reaction_x", "velocity_x"))
    model.add_node_history([1], ("reaction_y", "reaction_z"))
    indices[:] = -1
    model.validate()
    np.testing.assert_array_equal(model.motions[0].node_indices, [1, 0])
    np.testing.assert_array_equal(model.node_histories[0].node_indices, [1, 0])
    np.testing.assert_array_equal(model.curves[3].y, [0., 2.])


@pytest.mark.parametrize("nodes", [[False, 1], [-1], [4], [2**32], [1.], [[0]], [1, 1], []])
@pytest.mark.parametrize("history", [False, True])
def test_reject_bad_selection(nodes: list, history: bool) -> None:
    model = _model()
    with pytest.raises(ValueError):
        if history:
            model.add_node_history(nodes, ("velocity_x",))
        else:
            model.add_motion(nodes, 0, 3, kind="velocity")
        model.validate()


@pytest.mark.parametrize("changes", [
    dict(axis=True), dict(axis=1.), dict(axis=-1), dict(axis=3), dict(curve_id=3.),
    dict(curve_id=9), dict(kind="rotation"), dict(scale=True), dict(scale=np.inf),
    dict(scale=0.), dict(time_scale=-1.), dict(time_scale=np.nan), dict(time_scale=.5),
    dict(scale=1e308),
])
def test_reject_bad_motion(changes: dict) -> None:
    model = _model()
    kwargs = dict(axis=0, curve_id=3, kind="velocity")
    with pytest.raises(ValueError):
        model.add_motion([0], **(kwargs | changes))
        model.validate()


@pytest.mark.parametrize("x, y, time_scale", [
    ([.1, 1.], [0., 2.], 1.), ([0., 1.], [1., 2.], 1.),
    ([0., 2.], [0., 1.], 1e308), ([0., 1e-300, 1e300], [0., 1., 2.], 1e-300),
])
def test_reject_bad_displacement_curve(x: list, y: list, time_scale: float) -> None:
    model = _model()
    model.add_curve(5, x, y)
    with pytest.raises(ValueError):
        model.add_motion([0], 0, 5, kind="displacement", time_scale=time_scale)
        model.validate()


def test_recheck_after_end_time_change() -> None:
    model = _model()
    model.add_motion([0], 0, 3, kind="velocity", time_scale=.3)
    model.output.t_end = .1 + .2
    model.validate()
    model.output.t_end = .31
    with pytest.raises(RequestError, match="t_end") as error:
        model.validate()
    assert error.value.request_field == "curve"


def test_reject_silent_interpolation_underflow() -> None:
    model = _model()
    model.add_curve(4, [0., 1e200], [0., 1e-150])
    model.output.t_end = 5e199
    model.add_motion([0], 1, 4, kind="velocity")
    # np.interp would return zero at mid-interval instead of 5e-151.
    with pytest.raises(RequestError, match="interpolated"):
        model.validate()


@pytest.mark.parametrize("other", ["velocity", "displacement", "fixed"])
def test_reject_overlap_on_one_axis(other: str) -> None:
    model = _model()
    model.add_motion([0, 1], 1, 3, kind="displacement")
    if other == "fixed":
        model.add_bc([1, 2], fix_y=True)
    else:
        model.add_motion([1, 2], 1, 3, kind=other)
    with pytest.raises(ValueError, match="overlap|conflict|duplicate"):
        model.validate()


@pytest.mark.parametrize("same_request", [False, True])
@pytest.mark.parametrize("driven", [False, True])
def test_reject_repeated_fixed_translation_only_for_motion_or_history(
    same_request: bool, driven: bool,
) -> None:
    model = _model()
    if same_request:
        model.add_bc([0, 1, 0], fix_y=True)
    else:
        model.add_bc([0, 1], fix_y=True)
        model.add_bc([1, 2], fix_y=True, fix_z=True)
    model.validate()  # Existing models without motion or nodal output remain unchanged.
    if driven:
        model.add_motion([0], 0, 3, kind="velocity")
    else:
        model.add_node_history([0], ("reaction_y",))
    with pytest.raises(RequestError, match="duplicate fixed translation") as error:
        model.validate()
    assert error.value.index == (0 if same_request else 1)


def test_accept_different_fixed_axes_on_same_nodes() -> None:
    model = _model()
    model.add_bc([0, 1], fix_x=True)
    model.add_bc([1, 0], fix_y=True, fix_z=True)
    model.add_node_history([0, 1], ("reaction_x", "reaction_y", "reaction_z"))
    model.validate()


def test_repeated_fixed_translation_reports_second_card(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.rad"
    path.write_text("""/BEGIN
fixed
2024 0
kg m s
kg m s
/BCS/1
first
100 0 0 4
/BCS/2
second
# mask follows
100 0 0 4
/TH/NODE/3
support
REACX
10
/GRNOD/NODE/4
group
10
/NODE
10 0 0 0
/END
""", encoding="ascii")
    with pytest.raises(ValueError, match=r"duplicate.rad:9 /BCS/2.*data line 12.*duplicate fixed translation"):
        load_rad(path)


@pytest.mark.parametrize("fields", [
    (), ("acceleration_x",), ("velocity_X",), ("reaction_z",),
    ("velocity_x", "velocity_x"), "displacement_y",
])
def test_reject_unknown_duplicate_or_free_reaction(fields: tuple | str) -> None:
    model = _model()
    model.add_bc([1], fix_z=True)
    with pytest.raises(ValueError):
        model.add_node_history([0, 1], fields)
        model.validate()


def test_reject_duplicate_history_across_requests() -> None:
    model = _model()
    model.add_node_history([0, 1], ("velocity_x",))
    model.add_node_history([1, 2], ("displacement_y", "velocity_x"))
    with pytest.raises(RequestError, match="duplicate") as error:
        model.validate()
    assert (error.value.request_type, error.value.index) == ("node history", 1)


def test_fixed_support_rejects_unaccounted_initial_velocity() -> None:
    model = _model()
    model.add_inivel([0], vx=2.)
    model.add_bc([0], fix_x=True)
    model.add_node_history([0], ("reaction_x",))
    with pytest.raises(ValueError, match="initial velocity"):
        model.validate()


def test_curve_scaling_preserves_shared_input() -> None:
    model = _model()
    model.add_motion([0], 2, 3, kind="velocity", time_scale=10., scale=-3.)
    scaled = model.motions[0].scaled_curve(model)
    np.testing.assert_array_equal(scaled.x, [0., 10.])
    np.testing.assert_array_equal(scaled.y, [0., -6.])
    np.testing.assert_array_equal(model.curves[3].x, [0., 1.])
    np.testing.assert_array_equal(model.curves[3].y, [0., 2.])


@pytest.mark.parametrize("other", ["wall", "tie", "contact", "failure", "embedded_failure"])
@pytest.mark.parametrize("driven", [True, False])
def test_reject_unqualified_reaction_paths(other: str, driven: bool) -> None:
    model = _model()
    if driven:
        model.add_motion([0], 0, 3, kind="velocity")
    else:
        model.add_bc([0], fix_x=True)
        model.add_node_history([0], ("reaction_x",))
    surface = ContactSurfaceSpec(segments=[[1, 2, 3]])
    if other == "wall":
        model.add_rwall((0., 0., 0.), (1., 0., 0.))
    elif other == "tie":
        model.add_tie(TiedContact([0], surface))
    elif other == "contact":
        model.add_contact(PenaltyContact(surface, slave_nodes=[0]))
    else:
        eps = .1 if other == "embedded_failure" else 0.
        model.add_material(JohnsonCookMaterial(1, "plastic", 1., E=100., A=2., eps_max=eps))
        if not eps:
            model.add_failure(PlasticStrainFailure(2, 1, .1))
    with pytest.raises(ValueError, match="motion|reaction"):
        model.validate()


@pytest.mark.parametrize("limit", [{"delta_min": -.01}, {"delta_max": .01}])
@pytest.mark.parametrize("driven", [False, True])
def test_spring_rupture_invalidates_reaction_mass(limit: dict, driven: bool) -> None:
    model = Model()
    model.add_nodes([[0., 0., 0.], [1., 0., 0.]])
    model.add_property(SpringProperty(1, mass=2., k=8., **limit))
    model.add_part(Part(1, "spring", None, 1))
    model.add_elements("spring", 1, [[0, 1]])
    model.add_bc([0], fix_x=True)
    model.output = OutputRequest(t_end=.25, dt_max=.0625)
    model.add_node_history([1], ("velocity_x",))
    model.validate()  # Kinematic history alone needs no support impulse.
    if driven:
        model.add_curve(1, [0., .25], [.125, .125])
        model.add_motion([1], 0, 1, kind="velocity")
    else:
        model.add_node_history([0], ("reaction_x",))
    with pytest.raises(RequestError, match="property 1.*deletion"):
        model.validate()


@pytest.mark.parametrize("ileng", [0, 1])
def test_scaled_default_spring_limits_are_not_explicit_rupture(tmp_path: Path, ileng: int) -> None:
    path = tmp_path / "scaled.rad"
    path.write_text(f"""/BEGIN
spring
2024 0
kg mm ms
kg m s
/PROP/TYPE4/1
spring
2 0 0 {ileng}
8
0 0 0 0 0 0 0
0 0 2 0
/PART/1
pair
1 0
/SPRING/1
1 10 20
/NODE
10 0 0 0
20 1000 0 0
/END
""", encoding="ascii")
    model = load_rad(path)
    model.add_curve(1, [0., 1.], [0., 1.])
    model.add_motion([1], 0, 1, kind="velocity")
    model.validate()
    prop = model.properties[1]
    assert prop.delta_max == pytest.approx(2e27)
    model.properties[1] = replace(prop, k=9.)
    model.validate()
    model.properties[1].delta_max = .01
    with pytest.raises(RequestError, match="deletion"):
        model.validate()


@pytest.mark.parametrize("kind", ["velocity", "displacement"])
def test_modified_curve_cannot_drop_extra_ordinate(kind: str) -> None:
    model = _model()
    model.add_motion([0], 0, 3, kind=kind)
    model.curves[3].y = np.array([0., .5, 1.])
    with pytest.raises(ValueError, match="matching 1D arrays"):
        model.validate()
