# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""mini-explicit: lightweight general-purpose explicit FEM solver in Python + Warp.

Model IR, energy history, VTK exporter, and resource byte estimators are
Warp-free on import. Warp-backed modules (`precision`, `solver`) load lazily
on first attribute access so CPU-only pre-checks never require Warp.
"""

from typing import Any

from miniexp.io.vtk import VtkWriter
from miniexp.model import (
    BeamProperty,
    BoundaryCondition,
    ConcentratedLoad,
    ContactSurfaceSpec,
    CompositeFailure,
    CompositeShellMaterial,
    CowperSymondsMaterial,
    Curve,
    EdgeContact,
    ElasticMaterial,
    ElementBlock,
    ElementMesh,
    EnergyHistory,
    EnergyRecord,
    FailureModel,
    HoneycombFailure,
    HoneycombMaterial,
    GravityLoad,
    HillMaterial,
    HillTabMaterial,
    HyperelasticMaterial,
    InitialVelocity,
    JohnsonCookFailure,
    JohnsonCookMaterial,
    Material,
    Model,
    NodeHistoryRequest,
    NodeHistorySample,
    OutputRequest,
    Part,
    PenaltyContact,
    PlasticStrainFailure,
    PointMass,
    PrescribedMotion,
    PressureLoad,
    Property,
    RigidBody,
    RigidWall,
    ShellPly,
    ShellProperty,
    SolidProperty,
    SpringBeamProperty,
    SpringProperty,
    TabulatedFoamMaterial,
    TabulatedPlasticMaterial,
    TiedContact,
    TiePenalty,
    TrussProperty,
    ViscoelasticMaterial,
    ZerilliArmstrongMaterial,
)
from miniexp.model.history import register_output_sink_factory
from miniexp.resources import (
    MemoryBreakdown,
    ResourcePlan,
    estimate_model_memory,
    plan_execution,
)

# Register default VTK/CSV writer without importing solver/warp or adding solver -> io edge.
register_output_sink_factory(lambda out_dir: VtkWriter(out_dir, prefix="step"))

_LAZY_PRECISION = {"Precision", "get_precision", "select_device"}
_LAZY_SOLVER = {
    "ContactDeactivation",
    "STATUS_CONTACT_NUMERICS",
    "STATUS_CONTACT_PROJECTION",
    "STATUS_CONTACT_BVH",
    "STATUS_CONTACT_EDGE",
    "STATUS_CONTACT_OVERFLOW",
    "STATUS_ORPHAN_CONTACT",
    "STATUS_DT_COLLAPSE",
    "STATUS_INVERSION",
    "STATUS_MATERIAL_NONCONVERGENCE",
    "STATUS_LOAD_NUMERICS",
    "STATUS_TIED_NUMERICS",
    "STATUS_MAX_CYCLES",
    "STATUS_OK",
    "OutputSink",
    "RunResult",
    "Solver",
    "SolverConfig",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_PRECISION:
        from miniexp import precision as _prec_mod

        val = getattr(_prec_mod, name)
        globals()[name] = val
        return val
    if name in _LAZY_SOLVER:
        from miniexp import solver as _solver_mod

        val = getattr(_solver_mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BeamProperty",
    "BoundaryCondition",
    "ConcentratedLoad",
    "ContactSurfaceSpec",
    "CompositeFailure",
    "CompositeShellMaterial",
    "CowperSymondsMaterial",
    "Curve",
    "EdgeContact",
    "ElasticMaterial",
    "ElementBlock",
    "ElementMesh",
    "EnergyHistory",
    "EnergyRecord",
    "FailureModel",
    "HoneycombFailure",
    "HoneycombMaterial",
    "GravityLoad",
    "HillMaterial",
    "HillTabMaterial",
    "HyperelasticMaterial",
    "InitialVelocity",
    "JohnsonCookFailure",
    "JohnsonCookMaterial",
    "Material",
    "MemoryBreakdown",
    "Model",
    "NodeHistoryRequest",
    "NodeHistorySample",
    "OutputRequest",
    "OutputSink",
    "Part",
    "PenaltyContact",
    "PlasticStrainFailure",
    "PointMass",
    "Precision",
    "PrescribedMotion",
    "PressureLoad",
    "Property",
    "ResourcePlan",
    "RigidBody",
    "RigidWall",
    "RunResult",
    "ContactDeactivation",
    "STATUS_CONTACT_NUMERICS",
    "STATUS_CONTACT_PROJECTION",
    "STATUS_CONTACT_BVH",
    "STATUS_CONTACT_EDGE",
    "STATUS_CONTACT_OVERFLOW",
    "STATUS_ORPHAN_CONTACT",
    "STATUS_DT_COLLAPSE",
    "STATUS_INVERSION",
    "STATUS_MATERIAL_NONCONVERGENCE",
    "STATUS_LOAD_NUMERICS",
    "STATUS_TIED_NUMERICS",
    "STATUS_MAX_CYCLES",
    "STATUS_OK",
    "ShellPly",
    "ShellProperty",
    "SolidProperty",
    "Solver",
    "SolverConfig",
    "SpringBeamProperty",
    "SpringProperty",
    "TabulatedFoamMaterial",
    "TabulatedPlasticMaterial",
    "TiedContact",
    "TiePenalty",
    "TrussProperty",
    "ViscoelasticMaterial",
    "ZerilliArmstrongMaterial",
    "estimate_model_memory",
    "get_precision",
    "plan_execution",
    "register_output_sink_factory",
    "select_device",
]
