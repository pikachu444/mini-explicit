# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derived from OpenCourant (OpenRadioss), copyright Altair Engineering Inc.,
# Siemens (2026) and OpenCourant contributors under GNU AGPL v3.

"""Linear TYPE24 and TYPE25 cards and their surface ownership.

OpenCourant references
    hm_cfg_files/config/CFG/radioss2023/INTER/inter_type24.cfg:597–620
    hm_cfg_files/config/CFG/radioss2026/INTER/inter_type25.cfg:627–649
    starter/source/interfaces/int24/hm_read_inter_type24.F:204–250,306–318,326–400,494–511,592–605
    starter/source/interfaces/int25/hm_read_inter_type25.F:220–276,372–391,397–444,477–509,
        520–529,545–569,628–643
    starter/source/interfaces/interf1/definter.F:233–311,331–338
    starter/source/interfaces/inter3d1/i25surfi.F:195–199,598–655
    starter/source/interfaces/inter3d1/i25neigh.F:805–921
    engine/source/interfaces/intsort/i25trivox_edg.F:446–448,535–548
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Callable, Sequence
import warnings

import numpy as np

from miniexp.model.contact import ContactSurfaceSpec, PenaltyContact
from .cards import _parse_ibc_row, _parse_id, _parse_mixed_row, _parse_row_floats

if TYPE_CHECKING:
    from .starter import _RadState

_I = ("i", 10)
_F = ("f", 20)
_B10 = ("blank", 10)
_B20 = ("blank", 20)


@dataclass
class _PendingSymmetricContact:
    ctx: str
    formulation: str
    surface_id: int
    secondary_id: int
    group_id: int
    stiffness_mode: int
    stiffness_scale: float
    stiffness_min: float
    stiffness_max: float
    gap_scale: float
    gap_max_secondary: float
    gap_max_main: float
    friction_coeff: float
    vis_n: float
    t_start: float
    t_stop: float
    delete_segments_on_fail: bool
    edge_mode: int
    exclude_tied_pairs: bool

    def resolve(
        self, interface_id: int, surfaces: dict[int, ContactSurfaceSpec],
        resolve_grnod: Callable[[int], np.ndarray], _resolve_surface_nodes: Callable[[int], np.ndarray],
    ) -> PenaltyContact:
        for sid in (self.surface_id, self.secondary_id):
            if sid and sid not in surfaces:
                raise ValueError(f"{self.ctx}: undefined surface ID={sid}")
        # Surface-based node sets are derived by IR validation, using exactly
        # the selected exterior and its checked parent ownership.
        nodes: Sequence[int] | np.ndarray = ()
        if self.group_id:
            try:
                nodes = resolve_grnod(self.group_id)
            except KeyError as exc:
                raise ValueError(f"{self.ctx}: undefined node group ID={self.group_id}") from exc
        return PenaltyContact(
            interface_id=interface_id, formulation=self.formulation, symmetric=True,
            surface=surfaces[self.surface_id], secondary_surface=surfaces.get(self.secondary_id),
            slave_nodes=nodes, self_contact=not (self.secondary_id or self.group_id),
            penalty_law="linear", stiffness_mode=self.stiffness_mode,
            stiffness_scale=self.stiffness_scale, stiffness_min=self.stiffness_min,
            stiffness_max=self.stiffness_max, gap_scale=self.gap_scale,
            gap_max_secondary=self.gap_max_secondary, gap_max_main=self.gap_max_main,
            friction_coeff=self.friction_coeff, vis_n=self.vis_n,
            t_start=self.t_start, t_stop=self.t_stop,
            delete_segments_on_fail=self.delete_segments_on_fail, edge_mode=self.edge_mode,
            exclude_tied_pairs=self.exclude_tied_pairs,
        )


def _parse_symmetric_contact(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3 or not 2 <= len(lines) <= 7:
        raise ValueError(f"Expected interface ID, title and up to six data cards in {ctx}")
    iid = _parse_id(hdr[2], "interface_id", ctx)
    if iid in st.interfaces:
        raise ValueError(f"Duplicate interface ID={iid} in {ctx}")
    ids, gaps, limits, params, damping, friction = lines[1:] + [""] * (7 - len(lines))

    def require(name: str, value: int | float, allowed: tuple[float, ...] = (0,)) -> None:
        if value not in allowed:
            raise ValueError(f"Unsupported {name}={value} in {ctx}")

    # Keep the two CFG layouts separate. In particular, the Igap field
    # spelling on TYPE25 card 3 conflicts with the reader's Igap0 lookup.
    # Only its no-change default is accepted, independently of card 1.
    if hdr[1].upper() == "TYPE24":
        formulation = "offset_surface_linear"
        s1, s2, istf, irem, idel, ipstif = _parse_mixed_row(
            ids, [_I, _I, _I, _B20, _I, _B10, _I, _B10, _I], ctx=ctx,
        )
        group, iedge, angle, gap_s, gap_m = _parse_mixed_row(
            gaps, [_I, _B20, _I, _F, _F, _F], ctx=ctx,
        )
        require("Iedge", iedge, (0, 1000))
        scale = 1.0
        stmin, stmax, igap0, ipen0, penmax, mdt = _parse_mixed_row(
            limits, [_F, _F, _I, _I, _F, _F], ctx=ctx,
        )
        stfac, fric, start, stop = _parse_mixed_row(params, [_F, _F, _B20, _F, _F], ctx=ctx)
        ibc, inacti, vis, pressfit = _parse_ibc_row(
            damping, [_B20, _I, _F, _B20, _F], ctx=f"{ctx} (IBC, Inacti, VisS, Tpressfit)",
        )
        # hm_read_inter_type24.F:474–480 resets both limits in these modes.
        # hm_read_inter_type25.F:535–548 retains them in every mode.
        if istf in (0, 1):
            require("Stmin", stmin)
            require("Stmax", stmax)
        require("Ipen0", ipen0, (0, 1000))
        require("Ipen_max", penmax)
    else:
        formulation = "interpolated_gap_linear"
        s1, s2, istf, ithe, igap, irem, idel, iedge, ipstif = _parse_mixed_row(
            ids, [_I] * 6 + [_B10, _I, _I, _I], ctx=ctx,
        )
        group, scale, mesh, gap_s, gap_m = _parse_mixed_row(
            gaps, [_I, _B10, _F, _F, _F, _F], ctx=ctx,
        )
        stmin, stmax, igap0, shape, angle, mdt = _parse_mixed_row(
            limits, [_F, _F, _I, _I, _F, _F], ctx=ctx,
        )
        stfac, fric, pressfit, start, stop = _parse_row_floats(params, 5, ctx=ctx)
        ibc, ivis2, inacti, vis, thick, pmax = _parse_ibc_row(
            damping, [_B10, _I, _I, _F, _I, _B10, _F],
            ctx=f"{ctx} (IBC, IVIS2, Inacti, VisS, Ithick, Pmax)",
        )
        require("Ithe", ithe)
        require("Iedge", iedge, (0, 1, 1000))
        # ILEV=3 supplies only main segments. Native edge sorting applies
        # its cross-set test only for ILEV=2. Main-only edge self-contact
        # alongside one-way node contact is a separate, unsupported mode.
        if iedge == 1 and group:
            raise ValueError(f"Unsupported Iedge=1 with grnd_IDs in {ctx}")
        require("Igap", igap, (0, 1))
        require("%mesh_size", mesh, (0, 0.4))  # GUI default, active only for unsupported Igap=3.
        require("Ishape", shape, (0, 1))
        require("IVIS2", ivis2, (0, 1))
        require("Ithick", thick, (0, 1000))
        require("Pmax", pmax)

    ifric, ifiltr, freq, sensor, dtstif, fric_id = _parse_mixed_row(
        friction, [_I, _I, _F, _B10, _I, _F, _B10, _I], ctx=ctx,
    )
    require("Istf", istf, (0, 1, 2, 3, 4, 5))
    # Zero selects the default 1 on both symmetric interfaces.
    require("Irem_i2", irem, (0, 1))
    require("Idel", idel, (0, 2, 1000))
    # TYPE25 defaults to 135 degrees. Only solid sharp-edge selection
    # consumes this angle in I25NEIGH, and that option is unsupported.
    require("Edge_angle", angle, (0, 135))
    require("Igap0", igap0, (0, 1000))
    require("Inacti", inacti, (0, 1000))
    require("IPSTIF", ipstif)
    require("STFAC_MDT", mdt)
    require("Tpressfit", pressfit)
    require("IBC", ibc)
    require("Ifric", ifric)
    require("Ifiltr", ifiltr)
    require("Xfreq", freq, (0, 1))
    require("sens_ID", sensor)
    require("DTSTIF", dtstif)
    require("fric_ID", fric_id)

    # Check user values before negating Stfac or installing infinite sentinels.
    if not all(map(math.isfinite, (scale, gap_s, gap_m, stmin, stmax, stfac, fric, vis, start, stop))):
        raise ValueError(f"Non-finite contact parameter in {ctx}")
    if istf == 1:
        # The installed 20261011 Starter reverses the factor's sign in mode 1.
        # Negative input reproduced mode 0 with the opposite sign on both
        # interfaces. Positive input allowed through-crossing in the same run.
        if stfac >= 0:
            raise ValueError(f"Istf=1 requires a negative dimensionless Stfac in {ctx}")
        stfac = -stfac
    if min(scale, gap_s, gap_m, stmin, stmax, stfac, fric, vis, start, stop) < 0:
        raise ValueError(f"Negative gap, stiffness, friction, damping or time in {ctx}")
    if (stop and stop <= start) or (stmax and stmax < stmin):
        raise ValueError(f"Invalid time window or stiffness limits in {ctx}")
    # ILEV=3 has no secondary surface. Additional node groups alongside
    # ILEV=1 or 2 would require a separate membership and ownership rule.
    if min(s1, s2, group) < 0 or (s1 and group) or (not s1 and not (s2 and group)):
        raise ValueError(f"Invalid combination of surf_ID1, surf_ID2 and grnd_IDs in {ctx}")
    if s1 == s2:
        warnings.warn(f"{ctx}: identical surface IDs, using single-surface self-contact",
                      UserWarning, stacklevel=2)
        s2 = 0
    st.interfaces[iid] = _PendingSymmetricContact(
        ctx=ctx, formulation=formulation, surface_id=s2 or s1, secondary_id=s1 if s2 else 0,
        group_id=group, stiffness_mode=istf, stiffness_scale=stfac or 1.0,
        stiffness_min=stmin, stiffness_max=stmax or math.inf, gap_scale=scale or 1.0,
        gap_max_secondary=gap_s or math.inf, gap_max_main=gap_m or math.inf,
        friction_coeff=fric, vis_n=vis or 0.05, t_start=start, t_stop=stop or math.inf,
        delete_segments_on_fail=idel == 2, edge_mode=1 if iedge == 1 else 0,
        exclude_tied_pairs=(irem or 1) == 1,
    )
