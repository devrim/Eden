"""Adaptive octree finite-volume projection with a finest-grid MAC interface."""

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

if TYPE_CHECKING:
    from eden.engine.solvers.aero.air import MACGrid


class Octree:
    """Rebuild a forest of dyadic cubes from velocity variation each step.

    A leaf is indexed by the low corner of its footprint. Partial roots
    subdivide until all leaves are complete. Face neighbors differ by at
    most one level. No padding cells take part in the pressure solve.
    """

    def __init__(self, grid: "MACGrid") -> None:
        if grid.box is None or grid.options.sources or "inlet" in grid.box.faces:
            raise ValueError(
                f"Octree projection requires a finite open/wall box without sources, got "
                f"boundaries={grid.options.boundaries}, sources={len(grid.options.sources)}."
            )
        self.box = grid.box
        self.threshold = grid.options.octree_threshold
        self.shape = self.box.size
        self.depth = min(grid.options.octree_depth, min(self.shape).bit_length() - 1)
        self.coords = torch.meshgrid(*(torch.arange(n, device=grid.velocity.device) for n in self.shape), indexing="ij")
        self.counts: list[int] = []
        self.protected: torch.Tensor | None = None

    def protect(self, origin: torch.Tensor | Sequence[float], surfaces: Iterable[torch.Tensor]) -> None:
        """Retain full resolution over moving bodies, including the interpolation stencil."""
        self.protected = None
        origin_tensor: torch.Tensor | None = origin if isinstance(origin, torch.Tensor) else None
        for points in surfaces:
            if points.shape[1] == 0:
                continue
            ref = (
                origin_tensor.to(device=points.device, dtype=points.dtype)
                if origin_tensor is not None
                else points.new_tensor(origin)
            )
            coords = (points - ref) / self.box.dx
            lo = coords.amin(1) - 4
            hi = coords.amax(1) + 4
            inside: torch.Tensor | None = None
            for i, c in enumerate(self.coords):
                slab = (c + 1 > lo[:, i, None, None, None]) & (c < hi[:, i, None, None, None])
                inside = slab if inside is None else inside & slab
            assert inside is not None
            self.protected = inside if self.protected is None else self.protected | inside

    def partition(self, u: torch.Tensor) -> torch.Tensor:
        # Include both bounding faces of every component in the error indicator.
        fields = []
        for i, n in enumerate(self.shape):
            f = self.box.component(u, i)
            fields.extend(f.narrow(i + 1, k, n) for k in (0, 1))
        values = torch.stack(fields, 1)
        width = torch.ones_like(values[:, 0], dtype=torch.long)
        for level in range(1, self.depth + 1):
            size = 1 << level
            # Refuse a merge next to a neighbor finer than half the new width.
            smallest = -F.max_pool3d(-width.to(u.dtype), 3, 1, 1)
            blocked = F.max_pool3d((smallest < size // 2).to(u.dtype), size, size)
            if self.protected is not None:
                blocked = blocked + F.max_pool3d(self.protected.to(u.dtype), size, size)
            hi = F.max_pool3d(values, size, size)
            lo = -F.max_pool3d(-values, size, size)
            spread = torch.maximum(hi[:, ::2], hi[:, 1::2]) - torch.minimum(lo[:, ::2], lo[:, 1::2])
            merge = (spread.amax(1) < self.threshold) & (blocked == 0)
            for axis in range(1, 4):
                merge = merge.repeat_interleave(size, dim=axis)
            region = width[tuple(slice(n) for n in merge.shape)]
            region.masked_fill_(merge, size)
        return width

    def project(self, u: torch.Tensor) -> torch.Tensor:
        u = torch.where(self.box.free, u, 0)
        widths = self.partition(u)
        result = torch.zeros_like(u)
        self.counts = []
        for b, w in enumerate(widths):
            self._solve(u[b : b + 1], result[b : b + 1], w)
        return result

    def _solve(self, u: torch.Tensor, out: torch.Tensor, w: torch.Tensor) -> None:
        x, y, z = (coord - coord % w for coord in self.coords)
        corner = (x * self.shape[1] + y) * self.shape[2] + z
        starts = corner.flatten() == torch.arange(w.numel(), device=w.device)
        widths = w.flatten()[starts].to(u.dtype)
        n = len(widths)
        self.counts.append(n)
        ids = (starts.long().cumsum(0) - 1)[corner]
        # A boundary ghost with zero pressure is shared by all open faces.
        edges = []
        masks = []
        for i in range(3):
            ghost = ids.narrow(i, 0, 1).new_full(ids.narrow(i, 0, 1).shape, n)
            left = torch.cat((ghost, ids), i)
            right = torch.cat((ids, ghost), i)
            mask = left != right
            masks.append(mask)
            edges.append(torch.stack((left[mask], right[mask], torch.full_like(left[mask], i))))
        a, b, axis = torch.cat(edges, 1)
        flux = torch.cat([self.box.component(u, i)[0][mask] for i, mask in enumerate(masks)])
        free = torch.cat([self.box.component(self.box.free, i)[0][mask] for i, mask in enumerate(masks)])
        # Aggregate coplanar subfaces by the smaller adjacent leaf and side.
        sizes = F.pad(widths, (0, 1), value=float("inf"))
        left_finer = sizes[a] <= sizes[b]
        key = (torch.where(left_finer, a, b) * 3 + axis) * 2 + left_finer.long()
        area = torch.minimum(sizes[a], sizes[b]).square()
        flux = flux.new_zeros(6 * n).scatter_add_(0, key, flux)[key] / area
        distance = torch.where((a == n) | (b == n), area.sqrt(), (sizes[a] + sizes[b]) * 0.5)
        weight = free.to(u.dtype) / distance

        def divergence(v: torch.Tensor) -> torch.Tensor:
            return v.new_zeros(n + 1).scatter_add_(0, a, v).scatter_add_(0, b, -v)[:n]

        def gradient(p: torch.Tensor) -> torch.Tensor:
            p = F.pad(p, (0, 1))
            return weight * (p[a] - p[b])

        # One pressure unknown per leaf. Each finest subface contributes
        # equal and opposite volume flux to the two adjacent equations.
        diagonal = weight.new_zeros(n + 1).scatter_add_(0, a, weight).scatter_add_(0, b, weight)[:n]
        r = divergence(flux)
        pressure = torch.zeros_like(r)
        d = r / diagonal
        rho = r @ d
        target = rho * (1e-12 if u.dtype == torch.float64 else 1e-8)
        tiny = torch.finfo(u.dtype).tiny
        for k in range(2 * sum(self.shape)):
            # Using `not (rho > target)` exits immediately on convergence AND on NaN.
            if k % 8 == 0 and not (rho > target):
                break
            q = divergence(gradient(d))
            alpha = rho / (d @ q).clamp_min(tiny)
            pressure += alpha * d
            r -= alpha * q
            z = r / diagonal
            next_rho = r @ z
            d = z + (next_rho / rho.clamp_min(tiny)) * d
            rho = next_rho
        corrected = flux - gradient(pressure)
        # Interpolate internal normal faces between the two side averages.
        # Retain each hanging subface value on the leaf boundary. The dense
        # MAC projection removes remaining subcell divergence before coupling.
        side = flux.new_zeros(6 * (n + 1))
        side.scatter_add_(0, 6 * a + 2 * axis + 1, corrected)
        side.scatter_add_(0, 6 * b + 2 * axis, corrected)
        mean = side.view(n + 1, 3, 2)[:n] / widths[:, None, None].square()
        for i, (mask, values) in enumerate(zip(masks, corrected.split([e.shape[1] for e in edges]))):
            field = self.box.component(out, i)[0]
            low, high = mean[:, i].unbind(1)
            frac = (self.coords[i] % w).to(u.dtype) / w
            field.narrow(i, 0, self.shape[i]).copy_(torch.lerp(low[ids], high[ids], frac))
            field[mask] = values
