"""Keep the displacement and velocity of one string in a single Triton program."""

import triton
import triton.language as tl


@triton.jit
def _lap(x, left, right, interior):
    return tl.where(interior, tl.gather(x, left, axis=0) + tl.gather(x, right, axis=0) - 2 * x, 0.0)


@triton.jit
def _step(
    state,
    coefficients,
    tips,
    radius,
    out,
    samples,
    dt,
    COUNT: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    SUB: tl.constexpr,
    CONTACT: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = pid // COUNT
    s = pid % COUNT
    i = tl.arange(0, BLOCK)
    interior = (i > 0) & (i < N - 1)
    left = tl.maximum(i - 1, 0)
    right = tl.minimum(i + 1, N - 1)
    base = state + pid * 4 * N + i
    y = tl.load(base, interior, 0.0)
    z = tl.load(base + N, interior, 0.0)
    vy = tl.load(base + 2 * N, interior, 0.0)
    vz = tl.load(base + 3 * N, interior, 0.0)
    p = coefficients + s * 12
    wave = tl.load(p + 4)
    bend = tl.load(p + 5)
    loss = tl.load(p + 6)
    visc = tl.load(p + 7)
    scale = tl.load(p + 11) / SUB
    if CONTACT:
        tip = tips + batch * 6
        duration = samples * SUB * dt
        sx = (tl.load(tip + 3) - tl.load(tip)) / duration
        sy = (tl.load(tip + 4) - tl.load(tip + 1)) / duration
        sz = (tl.load(tip + 5) - tl.load(tip + 2)) / duration
        x0 = tl.load(p) + i * tl.load(p + 3) - tl.load(tip)
        y0 = tl.load(p + 1) - tl.load(tip + 1)
        z0 = tl.load(p + 2) - tl.load(tip + 2)
        k = tl.load(p + 8)
        d = tl.load(p + 9)
        mu = tl.load(p + 10)
    for sample in range(samples):
        fy = tl.full((BLOCK,), 0.0, tl.float32)
        fz = tl.full((BLOCK,), 0.0, tl.float32)
        for j in range(SUB):
            fy += y
            fz += z
            cy = _lap(y, left, right, interior)
            cz = _lap(z, left, right, interior)
            ay = wave * cy - bend * _lap(cy, left, right, interior) - loss * vy + visc * _lap(vy, left, right, interior)
            az = wave * cz - bend * _lap(cz, left, right, interior) - loss * vz + visc * _lap(vz, left, right, interior)
            if CONTACT:
                t = (sample * SUB + j) * dt
                dx = x0 - t * sx
                dy = y0 + y - t * sy
                dz = z0 + z - t * sz
                r = tl.maximum(tl.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
                nx = dx / r
                ny = dy / r
                nz = dz / r
                vn = -sx * nx + (vy - sy) * ny + (vz - sz) * nz
                tx = -sx - vn * nx
                ty = vy - sy - vn * ny
                tz = vz - sz - vn * nz
                friction = mu / tl.sqrt(tx * tx + ty * ty + tz * tz + 1e-6)
                load = tl.where(r < radius, tl.maximum(k * (radius - r) - d * vn, 0.0), 0.0)
                ay += load * (ny - friction * ty)
                az += load * (nz - friction * tz)
            vy = tl.where(interior, vy + dt * ay, 0.0)
            vz = tl.where(interior, vz + dt * az, 0.0)
            y += dt * vy
            z += dt * vz
        dest = out + ((batch * samples + sample) * COUNT + s) * 2
        tl.store(dest + (i - 1) * 2, fy * scale, i == 1)
        tl.store(dest + (i - 1) * 2 + 1, fz * scale, i == 1)
    tl.store(base, y, i < N)
    tl.store(base + N, z, i < N)
    tl.store(base + 2 * N, vy, i < N)
    tl.store(base + 3 * N, vz, i < N)


def integrate(state, coefficients, tips, radius, out, oversample, dt):
    import torch

    batch, count, _, nodes = state.shape
    with torch.cuda.device(state.device):
        _step.run(
            state,
            coefficients,
            tips,
            float(radius),
            out,
            out.shape[1],
            dt,
            count,
            nodes,
            triton.next_power_of_2(nodes),
            oversample,
            radius > 0,
            grid=(batch * count,),
            warmup=False,
            num_warps=1,
        )
