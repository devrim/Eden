# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

from dataclasses import dataclass

import torch
import warp as wp

from eden.engine.solvers.nedo._warp.warp_utils import from_torch

wp.set_module_options({"enable_backward": False})


# Conservative slack for division_plane's 5% minimum ratio (1 / (1 - 0.05) ~= 1 / 0.94).
_MARGIN_SCALE = wp.constant(1.0 / 0.94)
SEPARATION_EPS = wp.constant(1.0e-6)
_FP32_EPS = wp.constant(1.1920929e-7)
ULP_FACTOR = wp.constant(4.0)


@wp.func
def separation_eps(scale: float):
    return wp.max(SEPARATION_EPS, ULP_FACTOR * _FP32_EPS * scale)


@dataclass(frozen=True)
class Projection:
    positions: torch.Tensor
    needs_refresh: torch.Tensor


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint16_t lx, hx, ly, hy, lz, hz;
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lx) : "f"(lo[0]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hx) : "f"(-hi[0]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(ly) : "f"(lo[1]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hy) : "f"(-hi[1]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lz) : "f"(lo[2]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hz) : "f"(-hi[2]));
    uint32_t px = (uint32_t)lx | ((uint32_t)hx << 16u);
    uint32_t py = (uint32_t)ly | ((uint32_t)hy << 16u);
    uint32_t pz = (uint32_t)lz | ((uint32_t)hz << 16u);
    int32_t mw = __float_as_int(motion);
    return wp::vec4i((int32_t)px, (int32_t)py, (int32_t)pz, mw);
#else
    union { float f; int32_t i; } u;
    u.f = motion;
    return wp::vec4i(0, 0, 0, u.i);
#endif
""")
def _pack_aabb_fp16(lo: wp.vec3, hi: wp.vec3, motion: wp.float32) -> wp.vec4i: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    auto f_to_ord = [](float f) {
        int bits = __float_as_int(f);
        return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
    };
    float d2 = 0.0f, s2 = 0.0f, sc = 1.0f;
    float lx = INFINITY, ly = INFINITY, lz = INFINITY;
    float hx = -INFINITY, hy = -INFINITY, hz = -INFINITY;
    if (i < n) {
        wp::vec3 p = origin.data[i];
        wp::vec3 prop = proposed.data[i];
        wp::vec3 ref = reference.data[i];
        wp::vec3 d(prop[0] - p[0], prop[1] - p[1], prop[2] - p[2]);
        displacement.data[i] = d;
        fractions.data[i] = 1.0f;

        s2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        float rx = p[0] - ref[0], ry = p[1] - ref[1], rz = p[2] - ref[2];
        d2 = rx * rx + ry * ry + rz * rz;
        lx = hx = rx; ly = hy = ry; lz = hz = rz;
        sc = fmaxf(1.0f, fmaxf(fabsf(p[0]), fmaxf(fabsf(p[1]), fabsf(p[2]))));
        float motion = sqrtf(s2);
        float eps = fmaxf(1.0e-6f, 4.0f * 1.1920929e-7f * sc);
        float pad = (motion + 24.0f * eps) * (1.0f / 0.94f) + 1.0e-5f * sc;

        uint16_t b_lx, b_hx, b_ly, b_hy, b_lz, b_hz;
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_lx) : "f"(p[0] - pad));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_hx) : "f"(-(p[0] + pad)));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_ly) : "f"(p[1] - pad));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_hy) : "f"(-(p[1] + pad)));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_lz) : "f"(p[2] - pad));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_hz) : "f"(-(p[2] + pad)));
        uint32_t px = (uint32_t)b_lx | ((uint32_t)b_hx << 16u);
        uint32_t py = (uint32_t)b_ly | ((uint32_t)b_hy << 16u);
        uint32_t pz = (uint32_t)b_lz | ((uint32_t)b_hz << 16u);
        vert_boxes.data[i] = wp::vec4i((int32_t)px, (int32_t)py, (int32_t)pz, __float_as_int(motion));

        if (!isfinite(d2)) { d2 = INFINITY; lx = ly = lz = -INFINITY; hx = hy = hz = INFINITY; }
        if (!isfinite(s2)) s2 = INFINITY;
        if (!isfinite(sc)) sc = INFINITY;
        if (i == 0) {
            refresh.data[0] = 0;
            if (refresh.shape[0] > 1) refresh.data[1] = 0;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        d2 = fmaxf(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, offset));
        s2 = fmaxf(s2, __shfl_xor_sync(0xFFFFFFFFu, s2, offset));
        sc = fmaxf(sc, __shfl_xor_sync(0xFFFFFFFFu, sc, offset));
        lx = fminf(lx, __shfl_xor_sync(0xFFFFFFFFu, lx, offset));
        ly = fminf(ly, __shfl_xor_sync(0xFFFFFFFFu, ly, offset));
        lz = fminf(lz, __shfl_xor_sync(0xFFFFFFFFu, lz, offset));
        hx = fmaxf(hx, __shfl_xor_sync(0xFFFFFFFFu, hx, offset));
        hy = fmaxf(hy, __shfl_xor_sync(0xFFFFFFFFu, hy, offset));
        hz = fmaxf(hz, __shfl_xor_sync(0xFFFFFFFFu, hz, offset));
    }
    if ((threadIdx.x & 31) == 0) {
        if (d2 > 0.0f) atomicMax(stats.data + 0, __float_as_int(d2));
        if (s2 > 0.0f) atomicMax(stats.data + 1, __float_as_int(s2));
        atomicMax(stats.data + 2, __float_as_int(sc));
        if (isfinite(lx)) {
            atomicMin(stats.data + 3, f_to_ord(lx));
            atomicMin(stats.data + 4, f_to_ord(ly));
            atomicMin(stats.data + 5, f_to_ord(lz));
            atomicMax(stats.data + 6, f_to_ord(hx));
            atomicMax(stats.data + 7, f_to_ord(hy));
            atomicMax(stats.data + 8, f_to_ord(hz));
        }
    }
#else
    if (i < n) {
        wp::vec3 p = origin.data[i];
        wp::vec3 d = proposed.data[i] - p;
        displacement.data[i] = d;
        fractions.data[i] = 1.0f;
        union { float f; int32_t ii; } u;
        u.f = wp::length(d);
        vert_boxes.data[i] = wp::vec4i(0, 0, 0, u.ii);
        if (i == 0) {
            refresh.data[0] = 0;
            if (refresh.shape[0] > 1) refresh.data[1] = 0;
            stats.data[1] = 1;
        }
    }
#endif
""")
def _init_projection_impl(
    i: wp.int32,
    n: wp.int32,
    reference: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    vert_boxes: wp.array[wp.vec4i],
    fractions: wp.array[float],
    refresh: wp.array[wp.int32],
    stats: wp.array[wp.int32],
): ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    int total = ids_a.shape[0];
    if (pair_counts.shape[0] > 0) total = pair_counts.data[is_ee ? 1 : 0];
    int s2_bits = stats.data[1];
    if (s2_bits == 0) return;
    int count = total;
    if (bucket_ends.shape[0] >= 32 && bucket_radius > 0.0f) {
        float d2 = __int_as_float(stats.data[0]);
        float s2 = __int_as_float(s2_bits);
        float sc = __int_as_float(stats.data[2]);
        if (isfinite(d2) && isfinite(s2) && isfinite(sc)) {
            auto ord_to_f = [](int o) { return __int_as_float((o >= 0) ? o : (o ^ 0x7FFFFFFF)); };
            float wx = ord_to_f(stats.data[6]) - ord_to_f(stats.data[3]);
            float wy = ord_to_f(stats.data[7]) - ord_to_f(stats.data[4]);
            float wz = ord_to_f(stats.data[8]) - ord_to_f(stats.data[5]);
            float w_rel = sqrtf(fmaxf(0.0f, wx * wx + wy * wy + wz * wz));
            float d_bound = 2.0f * sqrtf(d2);
            if (isfinite(w_rel) && w_rel < d_bound) d_bound = w_rel;
            float s_max = sqrtf(s2);
            float eps = fmaxf(1.0e-6f, 4.0f * 1.1920929e-7f * sc);
            float cutoff = (d_bound + 2.0f * s_max) * 1.001f + 68.0f * eps + 1.0e-5f * sc;
            static const float fracs[16] = {
                0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
                0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
            };
            int k = 0;
            if (fracs[k + 8] * bucket_radius <= cutoff) k += 8;
            if (fracs[k + 4] * bucket_radius <= cutoff) k += 4;
            if (fracs[k + 2] * bucket_radius <= cutoff) k += 2;
            if (fracs[k + 1] * bucket_radius <= cutoff) k += 1;
            int lim = bucket_ends.data[(is_ee ? 16 : 0) + k];
            if (lim < count) count = lim;
        }
    }
    const int lane = threadIdx.x & 31;
    const int4* ba_ptr = (const int4*)boxes_a.data;
    const int4* bb_ptr = (const int4*)boxes_b.data;
    const int surv_cap = surv.shape[0];
    const int cnt_slot = is_ee ? 10 : 9;
    const int ovf_bit = is_ee ? 2 : 1;
    for (int base = blockIdx.x * 256; base < count; base += stride) {
        int pair = base + threadIdx.x;
        bool ok = false;
        if (pair < count) {
            int ia = __ldg(ids_a.data + pair);
            int ib = __ldg(ids_b.data + pair);
            int4 b0 = __ldg(ba_ptr + ia);
            int4 b1 = __ldg(bb_ptr + ib);
            if (((b0.w | b1.w) & 0x7FFFFFFF) != 0) {
                uint32_t a0 = (uint32_t)b0.x;
                uint32_t c0 = __byte_perm((uint32_t)b1.x, 0u, 0x1032u) ^ 0x80008000u;
                uint32_t a1 = (uint32_t)b0.y;
                uint32_t c1 = __byte_perm((uint32_t)b1.y, 0u, 0x1032u) ^ 0x80008000u;
                uint32_t a2 = (uint32_t)b0.z;
                uint32_t c2 = __byte_perm((uint32_t)b1.z, 0u, 0x1032u) ^ 0x80008000u;
                uint32_t r0, r1, r2;
                asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r0) : "r"(a0), "r"(c0));
                asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r1) : "r"(a1), "r"(c1));
                asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r2) : "r"(a2), "r"(c2));
                ok = ((r0 | r1 | r2) == 0u);
            }
        }
        unsigned mask = __ballot_sync(0xFFFFFFFFu, ok);
        if (mask) {
            int n_hits = __popc(mask);
            int r = __popc(mask & ((1u << lane) - 1u));
            int slot_base = 0;
            if (lane == 0) slot_base = atomicAdd(stats.data + cnt_slot, n_hits);
            slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
            if (ok) {
                int pos = slot_base + r;
                if (pos < surv_cap) surv.data[pos] = pair;
                else atomicOr(stats.data + 11, ovf_bit);
            }
        }
    }
#else
    if (gid == 0) stats.data[11] |= (is_ee ? 2 : 1);
#endif
""")
def _pair_filter_impl(
    gid: wp.int32,
    boxes_a: wp.array[wp.vec4i],
    boxes_b: wp.array[wp.vec4i],
    ids_a: wp.array[wp.int32],
    ids_b: wp.array[wp.int32],
    pair_counts: wp.array[wp.int32],
    stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32],
    bucket_radius: wp.float32,
    is_ee: wp.int32,
    stride: wp.int32,
    surv: wp.array[wp.int32],
): ...


@wp.func
def _expand_box(lo: wp.vec3, hi: wp.vec3, motion: float):
    scale = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
    extent = wp.max(hi - lo)
    pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * _MARGIN_SCALE + 1.0e-5 * scale
    p = wp.vec3(pad, pad, pad)
    return lo - p, hi + p


class DATWorkspace:
    """Persistent geometry and scratch arrays for Divide and Truncate."""

    def __init__(self, model, *, query_radius=0.02, gamma=0.85):
        wp.init()
        self.query_radius = query_radius
        self.gamma = gamma
        self._faces_i32 = model.faces.to(torch.int32).contiguous()
        self._edges_i32 = model.edges.to(torch.int32).contiguous()
        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)

        num_verts = len(model.rest)
        dev = model.rest.device
        self._displacement = model.rest.new_empty((num_verts, 3))
        self._vert_boxes = torch.empty((num_verts, 4), dtype=torch.int32, device=dev)
        self._fractions = model.rest.new_empty(num_verts)
        self._face_boxes = torch.empty((len(self._faces_i32), 4), dtype=torch.int32, device=dev)
        self._edge_boxes = torch.empty((len(self._edges_i32), 4), dtype=torch.int32, device=dev)
        self._stats = torch.tensor(
            [0, 0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0],
            dtype=torch.int32,
            device=dev,
        )
        self._disp_wp = from_torch(self._displacement, dtype=wp.vec3)
        self._vert_boxes_wp = from_torch(self._vert_boxes, dtype=wp.vec4i)
        self._fractions_wp = from_torch(self._fractions)
        self._face_boxes_wp = from_torch(self._face_boxes, dtype=wp.vec4i)
        self._edge_boxes_wp = from_torch(self._edge_boxes, dtype=wp.vec4i)
        self._stats_wp = from_torch(self._stats)

    @property
    def radius(self):
        return self.gamma * self.query_radius * 0.5
