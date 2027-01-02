# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Unified element block handler protocol and registry."""

from __future__ import annotations

from typing import Any, Dict, Protocol


class ElementHandler(Protocol):
    """Unified interface required for every element family (hex8, tet4, shell4, bar1d).

    `block.has_rotational_dofs` determines whether a section needs
    `rot_mass_dev`, `omega`, and `moment`. A handler may serve both kinds.
    """

    elem_type: str
    nodes_per_elem: int

    def estimate_block_bytes(self, block: Any, prec: Any) -> int: ...

    def init_block(self, block: Any, nodes: Any, device: str, prec: Any) -> Any: ...

    def assemble_mass(
        self,
        block_state: Any,
        mass_dev: Any,
        node_elem_count_dev: Any,
        rot_mass_dev: Any = None,
    ) -> None: ...

    def reassemble_active_mass(
        self,
        block_state: Any,
        mass_dev: Any,
        node_elem_count_dev: Any,
        rot_mass_dev: Any = None,
    ) -> None: ...

    def launch_internal_forces(
        self,
        block_state: Any,
        x: Any,
        v: Any,
        f: Any,
        dt_old: float,
        dt_min_buf: Any,
        energy_buf: Any,
        status_buf: Any,
        cfl: float,
        omega: Any = None,
        moment: Any = None,
    ) -> None: ...

    def extract_cell_fields(self, block_state: Any) -> Dict[str, Any]: ...


_ELEMENT_HANDLERS: Dict[str, ElementHandler] = {}
_LOADED_DEFAULTS = False


def register_element_handler(handler: ElementHandler) -> None:
    _ELEMENT_HANDLERS[handler.elem_type] = handler


def get_element_handler(elem_type: str) -> ElementHandler:
    global _LOADED_DEFAULTS
    if not _LOADED_DEFAULTS:
        _load_default_handlers()
    if elem_type not in _ELEMENT_HANDLERS:
        raise KeyError(
            f"Unsupported element type {elem_type!r}. "
            f"Available: {sorted(_ELEMENT_HANDLERS)}"
        )
    return _ELEMENT_HANDLERS[elem_type]


def _load_default_handlers() -> None:
    global _LOADED_DEFAULTS
    try:
        from miniexp.elements.hex8 import Hex8Handler
    except ModuleNotFoundError as exc:
        if exc.name != "miniexp.elements.hex8":
            raise
    else:
        register_element_handler(Hex8Handler())

    from miniexp.elements.penta6 import Penta6Handler
    from miniexp.elements.tet4 import Tet4Handler

    from miniexp.elements.tet10 import Tet10Handler

    register_element_handler(Penta6Handler())
    register_element_handler(Tet4Handler())
    register_element_handler(Tet10Handler())

    from miniexp.elements.shell4 import Shell4Handler

    from miniexp.elements.tri3 import Tri3Handler
    from miniexp.elements.truss import TrussHandler
    from miniexp.elements.beam import BeamHandler
    from miniexp.elements.spring import SpringHandler

    register_element_handler(Shell4Handler())
    register_element_handler(Tri3Handler())
    register_element_handler(TrussHandler())
    register_element_handler(BeamHandler())
    register_element_handler(SpringHandler())
    _LOADED_DEFAULTS = True
