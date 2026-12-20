# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

"""Separate launches for validating the garment graph's fused bounds and pair filters.

Both schedules use the production Quadrants clipping and truncation kernels.
"""

import warp as wp

from eden.engine.solvers.nedo._warp.collision.dat import (
    _expand_box,
    _init_projection_impl,
    _pack_aabb_fp16,
    _pair_filter_impl,
)
from eden.engine.solvers.nedo._warp.warp_utils import from_torch
from eden.engine.solvers.nedo.collision.warp_dat import GarmentDAT


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _build_prim_bounds(
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    face_boxes: wp.array[wp.vec4i],
    edge_boxes: wp.array[wp.vec4i],
    stats: wp.array[wp.int32],
):
    if stats[1] == 0:
        return
    idx = wp.tid()
    if idx < face_boxes.shape[0]:
        a, b, c = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        pa, pb, pc = origin[a], origin[b], origin[c]
        lo = wp.min(pa, wp.min(pb, pc))
        hi = wp.max(pa, wp.max(pb, pc))
        motion = wp.sqrt(
            wp.max(wp.length_sq(displacement[a]), wp.max(wp.length_sq(displacement[b]), wp.length_sq(displacement[c])))
        )
        blo, bhi = _expand_box(lo, hi, motion)
        face_boxes[idx] = _pack_aabb_fp16(blo, bhi, motion)
    if idx < edge_boxes.shape[0]:
        ea, eb = edges[idx, 0], edges[idx, 1]
        epa, epb = origin[ea], origin[eb]
        lo = wp.min(epa, epb)
        hi = wp.max(epa, epb)
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[ea]), wp.length_sq(displacement[eb])))
        blo, bhi = _expand_box(lo, hi, motion)
        edge_boxes[idx] = _pack_aabb_fp16(blo, bhi, motion)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _pair_filter(
    boxes_a: wp.array[wp.vec4i],
    boxes_b: wp.array[wp.vec4i],
    ids_a: wp.array[wp.int32],
    ids_b: wp.array[wp.int32],
    pair_counts: wp.array[int],
    stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32],
    bucket_radius: float,
    is_ee: int,
    stride: int,
    surv: wp.array[wp.int32],
):
    _pair_filter_impl(
        wp.tid(), boxes_a, boxes_b, ids_a, ids_b, pair_counts, stats, bucket_ends, bucket_radius, is_ee, stride, surv
    )


@wp.kernel(grid_stride=False, module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _init_projection(
    reference: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    vert_boxes: wp.array[wp.vec4i],
    fractions: wp.array[float],
    refresh: wp.array[wp.int32],
    stats: wp.array[wp.int32],
    n: int,
):
    _init_projection_impl(wp.tid(), n, reference, proposed, origin, displacement, vert_boxes, fractions, refresh, stats)


class UnfusedDAT(GarmentDAT):
    def _filter(self, pairs, ref, proposed, origin, refresh, pair_counts, n):
        w = self.workspace
        wp.launch(
            _init_projection,
            ((n + 255) // 256) * 256,
            block_dim=256,
            inputs=[ref, proposed, origin, w._disp_wp, w._vert_boxes_wp, w._fractions_wp, refresh, w._stats_wp, n],
        )
        wp.launch(
            _build_prim_bounds,
            max(len(w._faces_i32), len(w._edges_i32)),
            inputs=[origin, w._disp_wp, w._faces_wp, w._edges_wp, w._face_boxes_wp, w._edge_boxes_wp, w._stats_wp],
        )
        v, f, a, b = self.ids
        for is_ee, (first, second, src, dst, out) in enumerate(
            (
                (w._vert_boxes_wp, w._face_boxes_wp, v, f, self.vt),
                (w._edge_boxes_wp, w._edge_boxes_wp, a, b, self.ee),
            )
        ):
            stride = min(((len(src) + 255) // 256) * 256, self.filter_threads)
            if stride:
                wp.launch(
                    _pair_filter,
                    stride,
                    block_dim=256,
                    inputs=[
                        first,
                        second,
                        src,
                        dst,
                        from_torch(pair_counts),
                        w._stats_wp,
                        from_torch(pairs.bucket_ends),
                        float(pairs.bucket_radius),
                        is_ee,
                        stride,
                        out,
                    ],
                )
