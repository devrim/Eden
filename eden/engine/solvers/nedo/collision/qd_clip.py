"""Quadrants clipping for the packed NeDO contact graph. Fractions are int32 views of nonnegative FP32 values."""

import quadrants as qd

from eden.engine.solvers.nedo.collision import truncation as dat

V = qd.types.ndarray(dtype=qd.types.vector(3, qd.f32), ndim=1)
I = qd.types.ndarray(dtype=qd.i32, ndim=1)
M = qd.types.ndarray(dtype=qd.i32, ndim=2)


@qd.func
def lower(i, p, d, n, plane, gamma, eps, f: qd.template()):
    t = dat.func_planar_t(p, d, n, plane, gamma, eps)
    if t < 1.0:
        # The fractions are nonnegative. Canonicalize signed zero.
        qd.atomic_min(f[i], qd.bit_cast(t, qd.i32) if t > 0.0 else 0)


@qd.kernel
def clip(
    size: qd.template(),
    x: V,
    d: V,
    faces: M,
    edges: M,
    v: I,
    f: I,
    a: I,
    b: I,
    stats: I,
    vt: I,
    ee: I,
    stride: qd.i32,
    gamma: qd.f32,
    frac: I,
):
    qd.loop_config(block_dim=128)
    for tid in range(size):
        split = ((stats[9] + 31) // 32) * 32
        index = tid
        while index < split + stats[10]:
            if index >= split:
                pair = ee[index - split]
                i, j = edges[a[pair], 0], edges[a[pair], 1]
                k, l = edges[b[pair], 0], edges[b[pair], 1]
                eps = dat.func_dat_separation_epsilon(dat._coordinate_scale(x[i], x[j], x[k], x[l]))
                valid, n, support, gap = dat.func_edge_edge_separator(x[i], x[j], x[k], x[l], eps)
                if valid and gap > 0.0:
                    pos = qd.max(0.0, -n.dot(d[i]), -n.dot(d[j]))
                    neg = qd.max(0.0, n.dot(d[k]), n.dot(d[l]))
                    plane = dat.func_place_division_plane(n, support, gap, pos, neg, eps)
                    lower(i, x[i], d[i], n, plane, gamma, eps, frac)
                    lower(j, x[j], d[j], n, plane, gamma, eps, frac)
                    lower(k, x[k], d[k], -n, plane, gamma, eps, frac)
                    lower(l, x[l], d[l], -n, plane, gamma, eps, frac)
            elif index < stats[9]:
                pair = vt[index]
                i = v[pair]
                j, k, l = faces[f[pair], 0], faces[f[pair], 1], faces[f[pair], 2]
                eps = dat.func_dat_separation_epsilon(dat._coordinate_scale(x[i], x[j], x[k], x[l]))
                valid, n, support, gap = dat.func_vertex_triangle_separator(x[i], x[j], x[k], x[l], eps, True)
                if valid and gap > 0.0:
                    pos = qd.max(0.0, -n.dot(d[i]))
                    neg = qd.max(0.0, n.dot(d[j]), n.dot(d[k]), n.dot(d[l]))
                    plane = dat.func_place_division_plane(n, support, gap, pos, neg, eps)
                    lower(i, x[i], d[i], n, plane, gamma, eps, frac)
                    lower(j, x[j], d[j], -n, plane, gamma, eps, frac)
                    lower(k, x[k], d[k], -n, plane, gamma, eps, frac)
                    lower(l, x[l], d[l], -n, plane, gamma, eps, frac)
            index += stride
