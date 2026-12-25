# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""General-purpose explicit FEM model IR package (pure Python + NumPy, Warp-free)."""

from __future__ import annotations

from miniexp.model.core import Model
from miniexp.model.entities import (
    BoundaryCondition,
    ConcentratedLoad,
    ELEM_NODE_COUNTS,
    ElementBlock,
    ElementMesh,
    InitialVelocity,
    OutputRequest,
    Part,
    PointMass,
    Property,
    RigidWall,
    SolidProperty,
    _check_int32_id,
    _validate_node_indices,
)
from miniexp.model.history import EnergyHistory, EnergyRecord
from miniexp.model.materials import (
    CowperSymondsMaterial,
    Curve,
    ElasticMaterial,
    FAILURE_STATE_COLS,
    FailureModel,
    HyperelasticMaterial,
    JohnsonCookFailure,
    JohnsonCookMaterial,
    LAW_PLASTIC_STATE_COLS,
    LAW_STATE_COLS,
    MAX_OGDEN_TERMS,
    MAX_PRONY_TERMS,
    Material,
    PRONY_STATE_PER_TERM,
    PlasticStrainFailure,
    TabulatedFoamMaterial,
    TabulatedPlasticMaterial,
    ViscoelasticMaterial,
    ZerilliArmstrongMaterial,
    _law36_zero_crossing,
    _rate_mode_code,
    _validate_failure_state_cols,
    estimate_material_table_bytes,
    resolve_state_cols,
)

__all__ = [
    "BoundaryCondition",
    "ConcentratedLoad",
    "CowperSymondsMaterial",
    "Curve",
    "ELEM_NODE_COUNTS",
    "ElasticMaterial",
    "ElementBlock",
    "ElementMesh",
    "EnergyHistory",
    "EnergyRecord",
    "FAILURE_STATE_COLS",
    "FailureModel",
    "HyperelasticMaterial",
    "InitialVelocity",
    "JohnsonCookFailure",
    "JohnsonCookMaterial",
    "LAW_PLASTIC_STATE_COLS",
    "LAW_STATE_COLS",
    "MAX_OGDEN_TERMS",
    "MAX_PRONY_TERMS",
    "Material",
    "Model",
    "OutputRequest",
    "PRONY_STATE_PER_TERM",
    "Part",
    "PlasticStrainFailure",
    "PointMass",
    "Property",
    "RigidWall",
    "SolidProperty",
    "TabulatedFoamMaterial",
    "TabulatedPlasticMaterial",
    "ViscoelasticMaterial",
    "ZerilliArmstrongMaterial",
    "_check_int32_id",
    "_law36_zero_crossing",
    "_rate_mode_code",
    "_validate_failure_state_cols",
    "_validate_node_indices",
    "estimate_material_table_bytes",
    "resolve_state_cols",
]
