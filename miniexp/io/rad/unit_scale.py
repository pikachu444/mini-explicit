# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Convert resolved Starter cards from input to working units.

OpenCourant references:
  starter/source/general_controls/computation/hm_read_unit.F
  starter/source/properties/spring/hm_read_prop04.F
  starter/source/properties/spring/hm_read_prop13.F
  starter/source/elements/spring/rinit3.F
  hm_cfg_files/config/CFG/radioss2023/INTER/inter_type24.cfg
  hm_cfg_files/config/CFG/radioss2024/INTER/inter_type11.cfg:204-227
  hm_cfg_files/config/CFG/radioss2026/INTER/inter_type25.cfg
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import TYPE_CHECKING

from miniexp.model import (
    BeamProperty, CompositeShellMaterial, HillMaterial, HillTabMaterial,
    CowperSymondsMaterial, ElasticMaterial, HyperelasticMaterial, JohnsonCookFailure,
    HoneycombMaterial, JohnsonCookMaterial, ShellProperty, SpringBeamProperty, SpringProperty,
    TabulatedFoamMaterial, TabulatedPlasticMaterial, TrussProperty,
    ViscoelasticMaterial, ZerilliArmstrongMaterial,
)

from .edge_contact import _PendingType11
from .symmetric_contact import _PendingSymmetricContact
from .tied import _PendingType2

if TYPE_CHECKING:
    from .starter import _RadState


def _scaled_contact(value: float, factor: float, field: str, ctx: str) -> float:
    """Preserve the distinction between explicit inputs and zero-valued defaults."""
    scaled = value * factor
    if not math.isfinite(scaled) or (value != 0 and scaled == 0):
        raise ValueError(f"{ctx}: {field} out of range after unit conversion ({value} * {factor})")
    return scaled


def _apply_unit_scale(st: _RadState) -> None:
    """Convert Starter quantities from `in_units` to `work_units` once `/BEGIN` is confirmed."""
    u = st.unit_scale
    if u.is_identity:
        return
    f_l, f_v, f_rho, f_sig, f_rate = u.length, u.velocity, u.density, u.stress, u.strain_rate
    st.nodes = [(nid, x * f_l, y * f_l, z * f_l) for nid, x, y, z in st.nodes]
    for interface in st.interfaces.values():
        ctx = interface.ctx
        if isinstance(interface, _PendingType2):
            interface.dsearch = _scaled_contact(interface.dsearch, f_l, "dsearch", ctx)
            continue
        interface.t_start = _scaled_contact(interface.t_start, u.time, "t_start", ctx)
        if interface.t_stop != math.inf:  # Omitted stop is the sole unlimited-window sentinel.
            interface.t_stop = _scaled_contact(interface.t_stop, u.time, "t_stop", ctx)
        if isinstance(interface, (_PendingSymmetricContact, _PendingType11)):
            # Limits on the pair stiffness have units of force per length.
            for field in ("stiffness_min", "stiffness_max"):
                value = getattr(interface, field)
                if value != math.inf:
                    setattr(interface, field, _scaled_contact(value, u.stiffness, field, ctx))
        if isinstance(interface, _PendingType11):
            interface.dt_min = _scaled_contact(interface.dt_min, u.time, "dt_min", ctx)
        if isinstance(interface, _PendingSymmetricContact):
            # Gap_scale and automatic Stfac are dimensionless.
            for field in ("gap_max_secondary", "gap_max_main"):
                value = getattr(interface, field)
                if value != math.inf:
                    setattr(interface, field, _scaled_contact(value, f_l, field, ctx))
        else:
            interface.gap_min = _scaled_contact(interface.gap_min, f_l, "gap_min", ctx)
            if interface.stiffness is not None:
                interface.stiffness = _scaled_contact(interface.stiffness, u.stiffness, "stiffness", ctx)
    # Rotational velocity (/INIVEL/ROT) has dimension 1/T (same as strain_rate), never L/T.
    st.inivel_raw = [
        (kind, v1 * (f_v if kind == "TRA" else f_rate),
         v2 * (f_v if kind == "TRA" else f_rate),
         v3 * (f_v if kind == "TRA" else f_rate), gid, ctx)
        for kind, v1, v2, v3, gid, ctx in st.inivel_raw
    ]
    for prop in st.model.properties.values():
        if isinstance(prop, ShellProperty):
            prop.thickness *= f_l
            prop.plies = tuple(
                replace(ply, thickness=ply.thickness * f_l, z=None if ply.z is None else ply.z * f_l)
                for ply in prop.plies
            )
        elif isinstance(prop, TrussProperty):
            prop.area *= u.area
            prop.gap_ini *= f_l
        elif isinstance(prop, BeamProperty):
            prop.area *= u.area
            prop.ixx *= u.second_moment
            prop.iyy *= u.second_moment
            prop.izz *= u.second_moment
        elif isinstance(prop, (SpringProperty, SpringBeamProperty)):
            # rinit3.F:342-365 sets XL=L0 for Ileng=1 and XL=1 otherwise.
            # Endpoint mass scales with XL, while stiffness and damping divide by it.
            lam = f_l if prop.ileng else 1.0
            prop.mass *= u.mass / lam
            if isinstance(prop, SpringProperty):
                prop.k *= u.stiffness * lam
                prop.c *= u.damping * lam
                # The reader already applied the deck's AScale1 to each limit.
                prop.scale_limits(f_l)
                x_unit = f_l / lam
                prop.a_scale *= x_unit
                if prop.force_curve is not None:
                    # The packer removes this unit from x because q/AScale
                    # already includes the input-to-work length conversion.
                    x, y = prop.force_curve
                    prop.force_curve = (x * x_unit, y * u.force)
                    prop.curve_x_unit = x_unit
            else:
                prop.inertia *= u.inertia / lam
                prop.k = tuple(k * lam * (u.stiffness if i < 3 else u.rot_stiffness)
                               for i, k in enumerate(prop.k))
                prop.c = tuple(c * lam * (u.damping if i < 3 else u.rot_damping)
                               for i, c in enumerate(prop.c))
    st.added_masses = {aid: (mass * u.mass, gid, ctx) for aid, (mass, gid, ctx) in st.added_masses.items()}
    st.rwall_raw = [
        (wid, (ox * f_l, oy * f_l, oz * f_l), normal, fric, gid, ctx)
        for wid, (ox, oy, oz), normal, fric, gid, ctx in st.rwall_raw
    ]
    for mat in st.model.materials.values():
        mat.rho *= f_rho
        if isinstance(mat, ElasticMaterial):
            mat.E *= f_sig
        elif isinstance(mat, HoneycombMaterial):
            mat.E *= f_sig
            mat.cap *= f_sig
        elif isinstance(mat, JohnsonCookMaterial):
            mat.E *= f_sig
            mat.A *= f_sig
            mat.B *= f_sig
            mat.sigma_max *= f_sig
            mat.eps0_dot *= f_rate
        elif isinstance(mat, CowperSymondsMaterial):
            mat.E *= f_sig
            mat.A *= f_sig
            mat.B *= f_sig
            mat.sigma_max *= f_sig
            mat.C *= f_rate
        elif isinstance(mat, ZerilliArmstrongMaterial):
            mat.E *= f_sig
            mat.C0 *= f_sig
            mat.C1 *= f_sig
            mat.C5 *= f_sig
            mat.sigma_max *= f_sig
            mat.eps0_dot *= f_rate
        elif isinstance(mat, HillMaterial):
            mat.E *= f_sig
            mat.A *= f_sig
            mat.sigma_max *= f_sig
        elif isinstance(mat, CompositeShellMaterial):
            mat.E11 *= f_sig
            mat.E22 *= f_sig
            mat.G12 *= f_sig
            mat.G23 *= f_sig
            mat.G31 *= f_sig
            mat.sig_1yt *= f_sig
            mat.sig_2yt *= f_sig
            mat.sig_1yc *= f_sig
            mat.sig_2yc *= f_sig
            mat.sig_12yc *= f_sig
            mat.sig_12yt *= f_sig
            # Plastic work per volume has the same units as stress.
            mat.wp_ref *= f_sig
            if mat.failure is not None:
                mat.failure.wp_max *= f_sig
        elif isinstance(mat, (TabulatedPlasticMaterial, HillTabMaterial)):
            mat.E *= f_sig
            mat.curves = [(r * f_rate, x, y * f_sig) for r, x, y in mat.curves]
            if isinstance(mat, TabulatedPlasticMaterial):
                mat.rate_cutoff = _scaled_contact(mat.rate_cutoff, f_rate, "LAW36 F_cut", mat.name)
        elif isinstance(mat, TabulatedFoamMaterial):
            mat.E0 *= f_sig
            mat.E_max *= f_sig
            if mat.load_curve is not None:
                lx, ly = mat.load_curve
                mat.load_curve = (lx, ly * f_sig)
            if mat.unload_curve is not None:
                ux, uy = mat.unload_curve
                mat.unload_curve = (ux, uy * f_sig)
        elif isinstance(mat, HyperelasticMaterial):
            mat.ogden_terms = [(_scaled_contact(mu, f_sig, "LAW42 mu", mat.name), al)
                               for mu, al in mat.ogden_terms]
            mat.sigma_cut = _scaled_contact(mat.sigma_cut, f_sig, "LAW42 sigma_cut", mat.name)
            if mat.bulk_modulus is not None:
                mat.bulk_modulus = _scaled_contact(mat.bulk_modulus, f_sig, "LAW42 K", mat.name)
        elif isinstance(mat, ViscoelasticMaterial):
            mat.K_inf = _scaled_contact(mat.K_inf, f_sig, "LAW34 K_inf", mat.name)
            mat.G_inf = _scaled_contact(mat.G_inf, f_sig, "LAW34 G_inf", mat.name)
            mat.prony_shear = [(_scaled_contact(g, f_sig, "Prony G", mat.name),
                                _scaled_contact(b, f_rate, "Prony beta", mat.name))
                               for g, b in mat.prony_shear]
            mat.prony_bulk = [(_scaled_contact(k, f_sig, "Prony K", mat.name),
                               _scaled_contact(b, f_rate, "Prony beta", mat.name))
                              for k, b in mat.prony_bulk]
    for fm in st.model.failures.values():
        if isinstance(fm, JohnsonCookFailure):
            fm.eps0_dot *= f_rate
