# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens, and OpenCourant contributors under GNU AGPL v3.

"""mini-explicit: lightweight general-purpose explicit FEM solver in Python + Warp."""

from miniexp.model import (
    BoundaryCondition,
    ConcentratedLoad,
    CowperSymondsMaterial,
    Curve,
    ElasticMaterial,
    ElementBlock,
    ElementMesh,
    FailureModel,
    InitialVelocity,
    JohnsonCookFailure,
    JohnsonCookMaterial,
    Material,
    Model,
    OutputRequest,
    Part,
    PlasticStrainFailure,
    PointMass,
    RigidWall,
    SolidProperty,
    TabulatedPlasticMaterial,
    ZerilliArmstrongMaterial,
)
from miniexp.precision import Precision, get_precision, select_device
from miniexp.solver import (
    STATUS_DT_COLLAPSE,
    STATUS_INVERSION,
    STATUS_MATERIAL_NONCONVERGENCE,
    STATUS_MAX_CYCLES,
    STATUS_OK,
    RunResult,
    Solver,
    SolverConfig,
)

__all__ = [
    "BoundaryCondition",
    "ConcentratedLoad",
    "CowperSymondsMaterial",
    "Curve",
    "ElasticMaterial",
    "ElementBlock",
    "ElementMesh",
    "FailureModel",
    "InitialVelocity",
    "JohnsonCookFailure",
    "JohnsonCookMaterial",
    "Material",
    "Model",
    "OutputRequest",
    "Part",
    "PlasticStrainFailure",
    "PointMass",
    "Precision",
    "RigidWall",
    "RunResult",
    "STATUS_DT_COLLAPSE",
    "STATUS_INVERSION",
    "STATUS_MATERIAL_NONCONVERGENCE",
    "STATUS_MAX_CYCLES",
    "STATUS_OK",
    "SolidProperty",
    "Solver",
    "SolverConfig",
    "TabulatedPlasticMaterial",
    "ZerilliArmstrongMaterial",
    "get_precision",
    "select_device",
]
