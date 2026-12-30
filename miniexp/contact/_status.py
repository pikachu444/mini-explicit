# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device reduction shared by contact search, assembly and integration."""

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

STATUS_CONTACT_EDGE = 11


@wp.func
def free_orphan(mass: wp.float64, mask: int):
    return mass <= wp.float64(0.0) and (mask & 7) != 7


@wp.func
def contact_status(status: wp.array(dtype=wp.int32)):
    # Other rows may be raising the contact priority during this traversal.
    return wp.atomic_add(status, 0, 0)


@wp.func
def report_contact_error(status: wp.array(dtype=wp.int32), code: int):
    # Element errors (1..4) take precedence. Within the contact phase take
    # the largest code, independent of thread, interface and traversal order.
    previous = wp.atomic_cas(status, 0, 0, code)
    if previous >= 5:
        wp.atomic_max(status, 0, code)
