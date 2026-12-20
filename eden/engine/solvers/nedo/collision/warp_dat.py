"""CUDA-only counting and Divide and Truncate for recorded cloth.

Uses the conservative box, bucket and separating plane functions from NeDO
7fdfb8c (Apache-2.0). All arrays belong to one captured rollout.
"""

import torch
import warp as wp

from eden.engine.solvers.nedo import garment_kernels as garment
from eden.engine.solvers.nedo._warp.collision import dat
from eden.engine.solvers.nedo._warp.warp_utils import from_torch
from eden.engine.solvers.nedo.collision.qd_clip import clip
from eden.engine.solvers.nedo.collision.self_contact import without_fast_math
from eden.engine.solvers.nedo.garment_compat import launch_qd


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False, "fuse_fp": False})
def _bounds(
    reference: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    origin: wp.array[wp.vec3],
    dx: wp.array[wp.vec3],
    vertex_box: wp.array[wp.vec4i],
    fractions: wp.array[float],
    refresh: wp.array[int],
    stats: wp.array[int],
    faces: wp.array2d[int],
    edges: wp.array2d[int],
    face_box: wp.array[wp.vec4i],
    edge_box: wp.array[wp.vec4i],
    vertex_threads: int,
    face_threads: int,
):
    # Each warp owns one primitive type. Compute motion from the proposal
    # directly so face and edge warps never wait for a vertex write.
    tid = wp.tid()
    if tid < vertex_threads:
        dat._init_projection_impl(
            tid, origin.shape[0], reference, proposed, origin, dx, vertex_box, fractions, refresh, stats
        )
        return
    i = tid - vertex_threads
    if i < face_threads:
        if i < faces.shape[0]:
            a = faces[i, 0]
            b = faces[i, 1]
            c = faces[i, 2]
            p = origin[a]
            q = origin[b]
            r = origin[c]
            m = wp.max(wp.length_sq(proposed[a] - p), wp.length_sq(proposed[b] - q))
            motion = wp.sqrt(wp.max(m, wp.length_sq(proposed[c] - r)))
            lo, hi = dat._expand_box(wp.min(p, wp.min(q, r)), wp.max(p, wp.max(q, r)), motion)
            face_box[i] = dat._pack_aabb_fp16(lo, hi, motion)
    else:
        j = i - face_threads
        u = edges[j, 0]
        v = edges[j, 1]
        pu = origin[u]
        pv = origin[v]
        speed = wp.sqrt(wp.max(wp.length_sq(proposed[u] - pu), wp.length_sq(proposed[v] - pv)))
        lower, upper = dat._expand_box(wp.min(pu, pv), wp.max(pu, pv), speed)
        edge_box[j] = dat._pack_aabb_fp16(lower, upper, speed)


@wp.kernel(grid_stride=False, enable_backward=False)
def _compact(
    vertices: wp.array[wp.vec4i],
    triangles: wp.array[wp.vec4i],
    edges: wp.array[wp.vec4i],
    v: wp.array[int],
    f: wp.array[int],
    a: wp.array[int],
    b: wp.array[int],
    counts: wp.array[int],
    stats: wp.array[int],
    ends: wp.array[int],
    radius: float,
    stride: int,
    vt: wp.array[int],
    ee: wp.array[int],
):
    # The native ballot uses blockIdx and a full warp mask. Give each block
    # the same tiles in both lists and keep even the final block full.
    i = wp.tid()
    dat._pair_filter_impl(i, vertices, triangles, v, f, counts, stats, ends, radius, 0, stride, vt)
    dat._pair_filter_impl(i, edges, edges, a, b, counts, stats, ends, radius, 1, stride, ee)


class GarmentDAT:
    """Specialize a DAT workspace for a graph with two fixed contact capacities."""

    def __init__(self, workspace, pairs):
        self.workspace = workspace
        self.fraction_bits = workspace._fractions.view(torch.int32)
        self.gamma = workspace.gamma
        self.query_radius = workspace.query_radius
        self.radius = workspace.radius
        self.ids = [from_torch(t) for t in pairs.tensors()]
        # At most one survivor per input pair. Size for the worst case, so
        # no overflow branch or lossy truncation is necessary during clipping.
        self.vt = wp.empty_like(self.ids[0])
        self.ee = wp.empty_like(self.ids[2])
        sms = wp.get_device(self.vt.device).sm_count
        self.filter_threads = sms * 4 * 256
        self.clip_threads = sms * 8 * 128

    def project(self, snapshot, proposed, current, *, pair_counts, positions_out=None, refresh_out=None):
        w = self.workspace
        if positions_out is None:
            positions_out = torch.empty_like(current)
        if refresh_out is None:
            refresh_out = torch.empty(1, device=current.device, dtype=torch.int32)
        origin = from_torch(current, dtype=wp.vec3)
        ref = from_torch(snapshot.reference, dtype=wp.vec3)
        refresh = from_torch(refresh_out)
        n = len(current)
        self._filter(snapshot.contacts, ref, from_torch(proposed, dtype=wp.vec3), origin, refresh, pair_counts, n)
        # Preserve compensated edge products and the rounding of the displacement budget.
        # This setting matters on first compilation, before CUDA graph capture.
        with without_fast_math():
            self._launch_clip(origin)
            launch_qd(
                garment.project,
                n,
                [
                    ref,
                    origin,
                    w._disp_wp,
                    w._fractions_wp,
                    self.radius,
                    from_torch(positions_out, dtype=wp.vec3),
                    self.radius * (1 - 1e-06),
                    -1,
                    refresh,
                    w._stats_wp,
                ],
            )
        return dat.Projection(positions_out, refresh_out)

    def _filter(self, pairs, ref, proposed, origin, refresh, pair_counts, n):
        w = self.workspace
        vertex_threads = (n + 31) // 32 * 32
        face_threads = (len(w._faces_i32) + 31) // 32 * 32
        wp.launch(
            _bounds,
            vertex_threads + face_threads + len(w._edges_i32),
            inputs=[
                ref,
                proposed,
                origin,
                w._disp_wp,
                w._vert_boxes_wp,
                w._fractions_wp,
                refresh,
                w._stats_wp,
                w._faces_wp,
                w._edges_wp,
                w._face_boxes_wp,
                w._edge_boxes_wp,
                vertex_threads,
                face_threads,
            ],
        )
        wp.launch(
            _compact,
            self.filter_threads,
            block_dim=256,
            inputs=[
                w._vert_boxes_wp,
                w._face_boxes_wp,
                w._edge_boxes_wp,
                *self.ids,
                from_torch(pair_counts),
                w._stats_wp,
                from_torch(pairs.bucket_ends),
                float(pairs.bucket_radius),
                self.filter_threads,
                self.vt,
                self.ee,
            ],
        )

    def _launch_clip(self, origin):
        w = self.workspace
        launch_qd(
            clip,
            self.clip_threads,
            [
                origin,
                w._disp_wp,
                w._faces_wp,
                w._edges_wp,
                *self.ids,
                w._stats_wp,
                self.vt,
                self.ee,
                self.clip_threads,
                self.gamma,
                self.fraction_bits,
            ],
        )
