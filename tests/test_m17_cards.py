# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""LAW28 and TYPE6 input contract, including direct solid block preflight.

OpenCourant starter/source/materials/mat/mat028/hm_read_mat28.F and
starter/source/properties/solid/hm_read_prop06.F.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from miniexp import HoneycombFailure, HoneycombMaterial, Model, SolidProperty, Solver, SolverConfig
from miniexp.elements.hex8 import Hex8Handler
from miniexp.elements.tet4 import Tet4Handler
from miniexp.io.rad import load_rad
from miniexp.precision import get_precision
from test_m17_native import _deck
from test_m7_native import _floats as f, _ints as i


def _read(tmp_path: Path, deck: str) -> Model:
    path = tmp_path / "core.rad"
    path.write_text(deck, encoding="ascii")
    return load_rad(path)


@pytest.mark.host
@pytest.mark.parametrize("scale", [0., 2.])
@pytest.mark.parametrize("working", ["kg m s", "g mm ms"])
def test_law28_scales_caps_and_keeps_dimensionless_limits(tmp_path: Path, scale: float, working: str) -> None:
    rows = _deck()[0].splitlines()
    rows[rows.index("/BEGIN") + 4] = working
    m = rows.index("/MAT/LAW28/1")
    rows[m+2] = f(100, 0)
    rows[m+5] = rows[m+7] = i(1, 1, 1, 1) + f(scale, scale, scale)
    rows[m+6] = f(.1, 0, .3)
    rows[m+8] = f(.4, .5, .6)
    with pytest.raises(ValueError, match="motion and reaction output do not support material failure"):
        _read(tmp_path, "\n".join(rows))
    model = _read(tmp_path, "\n".join(rows[:rows.index("/IMPVEL/1")] + ["/END"]))
    mat = model.materials[1]
    assert isinstance(mat, HoneycombMaterial)
    # g/mm³ and g/(mm·ms²) both have a 1e6 SI scale.
    factor = 1.e-6 if working == "g mm ms" else 1.
    assert mat.rho == pytest.approx(100 * factor)
    assert mat.E == pytest.approx(1.e6 * factor)
    assert mat.cap == pytest.approx(1.e4 * (scale or 1.) * factor)
    assert model.failures[1] == HoneycombFailure(1, 1, limits=(.1, 0., .3, .4, .5, .6))
    np.testing.assert_array_equal(model.curves[1].y, [1.e4, 1.e4])
    assert model.properties[1] == SolidProperty(
        1, "aligned", isolid=1, aligned_orthotropic=True, hg_visc=.1, hg_stiff=0.,
    )


@pytest.mark.host
@pytest.mark.parametrize(("header", "row", "value"), [
    ("/MAT/LAW28/1", 0, "/MAT/LAW28/1/2"),
    ("/MAT/LAW28/1", 2, f(100, 80)),
    ("/MAT/LAW28/1", 3, f(1.e6, 1.e6, 2.e6)),
    ("/MAT/LAW28/1", 4, f(5.e5, 4.e5, 5.e5)),
    ("/MAT/LAW28/1", 5, i(1, 1, 1, 0)),
    ("/MAT/LAW28/1", 5, i(1, 2, 1, 1)),
    ("/MAT/LAW28/1", 5, i(1, 1, 1, 1) + f(1, 2, 1)),
    ("/MAT/LAW28/1", 6, f(-.01, 0, 0)),
    ("/MAT/LAW28/1", 7, i(1, 1, 1, -1)),
    ("/MAT/LAW28/1", 8, f(0, 0, 1.e-2, 2)),
    ("/MAT/LAW28/1", 8, f(0, 0, 0) + "\n" + f(1)),
    ("/MAT/LAW28/1", 8, "1e-999 0 0"),
    ("/FUNCT/1", 3, f(1, 1.e4 + .01)),
    ("/PROP/TYPE6/1", 0, "/PROP/TYPE6/1/2"),
    ("/PROP/TYPE6/1", 2, i(24, 2)),
    ("/PROP/TYPE6/1", 2, i(1, 0)),
    ("/PROP/TYPE6/1", 2, i(1, 2, 1)),
    ("/PROP/TYPE6/1", 2, i(1, 2) + " " * 10 + i(0, 0, 0, 0, 1)),
    ("/PROP/TYPE6/1", 3, f(-1., .06, 0)),
    ("/PROP/TYPE6/1", 4, f(0, 0, 0) + i(0, 2, 0)),
    ("/PROP/TYPE6/1", 4, f(0, 0, 1) + i(0, 1, 0)),
    ("/PROP/TYPE6/1", 5, f(90)),
    ("/PROP/TYPE6/1", 6, f(0, 0, 0, 0, .01)),
    ("/PROP/TYPE6/1", 6, f(0) + "\n" + i(1, 2)),
    ("/NODE", 1, i(1) + f(.01, 0, 0)),
    ("/BRICK/1", 1, i(1, 2, 4, 3, 1, 8, 10, 9, 7)),
    ("/BRICK/1", 2, i(2, 3, 4, 6, 5, 9, 10, 11, 12)),
])
def test_law28_rejects_unsupported_cards(tmp_path: Path, header: str, row: int, value: str) -> None:
    rows = _deck()[0].split("/IMPVEL/1")[0].splitlines() + ["/END"]
    rows[rows.index(header) + row] = value
    with pytest.raises(ValueError):
        _read(tmp_path, "\n".join(rows))


@pytest.mark.host
def test_law28_resolution_and_pairing(tmp_path: Path) -> None:
    deck = _deck()[0]
    with pytest.raises(KeyError, match="Undefined curve"):
        _read(tmp_path, deck.replace("/FUNCT/1", "/FUNCT/3"))
    before, after = deck.split("/PROP/TYPE6/1")
    with pytest.raises(ValueError, match="TYPE6"):
        _read(tmp_path, before + "/PROP/TYPE14/1\nplain\n1 2\n/PART/1" + after.split("/PART/1")[1])
    with pytest.raises(ValueError, match="TYPE6"):
        _read(tmp_path, before.split("/MAT/LAW28/1")[0] + "/MAT/LAW1/1\nsteel\n100\n1e6 .3\n/PROP/TYPE6/1" + after)
    with pytest.raises(ValueError, match="HoneycombFailure"):
        _read(tmp_path, deck.replace("/END", "/FAIL/JOHNSON/1\n.01 0 0 0 0\n1 0 1\n/END"))


@pytest.mark.host
def test_law28_direct_block_rechecks_orientation_and_sections(tmp_path: Path) -> None:
    model = _read(tmp_path, _deck()[0])
    assert not model.failures
    block, = model.build_element_blocks()
    prec = get_precision("float64")
    skew = model.nodes.copy()
    skew[-1, 0] -= .01
    with pytest.raises(ValueError, match="axis-aligned"):
        Hex8Handler().init_block(block, skew, "cpu", prec)
    with pytest.raises(ValueError, match="axis-aligned"):
        Hex8Handler().init_block(block, wp.array(skew, dtype=wp.vec3d, device="cpu"), "cpu", prec)
    mixed = replace(block, properties={1: model.properties[1], 2: SolidProperty(2, isolid=1)},
                    prop_ids=np.array([1, 2], dtype=np.int32))
    with pytest.raises(ValueError, match="TYPE6"):
        Hex8Handler().init_block(mixed, model.nodes, "cpu", prec)
    tet = replace(block, elem_type="tet4", conn=block.conn[:, [0, 1, 3, 4]])
    with pytest.raises(ValueError, match="TYPE6"):
        Tet4Handler().init_block(tet, model.nodes, "cpu", prec)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_law28_setup_reuses_host_coordinates(
    tmp_path: Path, device: str, precision: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _read(tmp_path, _deck()[0])
    original = wp.array.numpy

    def checked_readback(array: wp.array) -> np.ndarray:
        assert not (array.dtype == wp.vec3d and len(array) == model.num_nodes)
        return original(array)

    monkeypatch.setattr(wp.array, "numpy", checked_readback)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    assert len(solver.block_states) == 1


def test_law28_respects_handler_initialization_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CustomHex8(Hex8Handler):
        calls = 0

        def init_block(self, block, nodes, device, prec):
            self.calls += 1
            return super().init_block(block, nodes, device, prec)

    handler = CustomHex8()
    monkeypatch.setattr("miniexp.solver.get_element_handler", lambda elem_type: handler)
    solver = Solver(_read(tmp_path, _deck()[0]), SolverConfig(device="cpu"))
    assert handler.calls == len(solver.block_states) == 1


@pytest.mark.host
def test_law28_estimator_requires_consistent_attached_failures(tmp_path: Path) -> None:
    model = _read(tmp_path, _deck()[0].split("/IMPVEL/1")[0] + "/END")
    failure = HoneycombFailure(1, 1, limits=(.01, 0., 0., 0., 0., 0.))
    model.add_failure(failure)
    block, = model.build_element_blocks()
    assert block.estimate_block_bytes(4) > 0
    # Hypothetical layouts with no attached criteria remain useful for planning.
    assert replace(block, failures={}, failure_type="fail_johnson_cook").estimate_block_bytes(4) > 0
    for inconsistent in (
        replace(block, failure_type="fail_johnson_cook"),
        replace(block, failures={2: failure}),
        replace(block, failures={1: replace(failure, mat_id=2)}),
        replace(block, materials={1: replace(model.materials[1], mat_id=2)}),
        replace(block, materials={**block.materials, 2: replace(model.materials[1], mat_id=2)}),
    ):
        with pytest.raises(ValueError, match="ElementBlock"):
            inconsistent.estimate_block_bytes(4)
