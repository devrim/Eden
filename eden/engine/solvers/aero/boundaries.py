"""Staggered finite box. Each component has one extra face on its own axis."""

import torch

from eden.engine.solvers.aero.options import AeroOptions, Face


class OpenBox:
    def __init__(self, options: AeroOptions, like: torch.Tensor) -> None:
        if options.boundaries is None:
            raise ValueError("OpenBox requires bounded `AeroOptions.boundaries` (got None).")
        self.faces: tuple[Face, Face, Face, Face, Face, Face] = options.boundaries
        self.inlet = options.inlet_velocity
        self.size = options.resolution
        self.dx = options.spacing
        self.mask = torch.zeros_like(like[:1], dtype=torch.bool)
        self.free = torch.zeros_like(like[:1], dtype=torch.bool)
        self.fixed = torch.zeros_like(like[:1])
        self.basis: list[torch.Tensor] = []
        spectrum: torch.Tensor | None = None
        for axis, n in enumerate(self.size):
            # Factor D D^T in each dimension once. A fixed boundary removes
            # one column of D, an open face sees zero exterior pressure.
            off = torch.ones(n - 1, dtype=torch.float64).diag(1)
            a = 2 * torch.eye(n, dtype=torch.float64) - off - off.T
            self.component(self.mask, axis).fill_(True)
            free = self.component(self.free, axis)
            free.fill_(True)
            for side, edge in enumerate((0, -1)):
                kind = self.faces[2 * axis + side]
                if kind != "open":
                    a[edge, edge] -= 1
                    free.select(axis + 1, edge).zero_()
                    if kind == "inlet":
                        self.component(self.fixed, axis).select(axis + 1, edge).fill_(self.inlet[axis])
            values, vectors = torch.linalg.eigh(a)
            self.basis.append(vectors.to(like))
            shape = [1, 1, 1]
            shape[axis] = n
            term = values.reshape(shape)
            spectrum = term if spectrum is None else spectrum + term
        assert spectrum is not None
        self.inverse = torch.div(self.dx**2, spectrum).to(like)

    def component(self, u: torch.Tensor, axis: int) -> torch.Tensor:
        nx, ny, nz = self.size
        return u[:, axis, : nx + (axis == 0), : ny + (axis == 1), : nz + (axis == 2)]

    def divergence(self, u: torch.Tensor) -> torch.Tensor:
        dx_u = self.component(u, 0).diff(dim=1)
        dy_u = self.component(u, 1).diff(dim=2)
        dz_u = self.component(u, 2).diff(dim=3)
        return (dx_u + dy_u + dz_u) / self.dx

    def project(self, u: torch.Tensor, target: torch.Tensor | float | None = None) -> torch.Tensor:
        # target=None is the linear, homogeneous impulse operator used by PCG.
        result = torch.where(self.free, u, 0)
        if target is not None:
            result += self.fixed
        p = self.divergence(result)
        if target is not None:
            p = p - target
        for i, q in enumerate(self.basis):
            p = (p.transpose(i + 1, -1) @ q).transpose(i + 1, -1)
        p *= self.inverse
        for i, q in enumerate(self.basis):
            p = (p.transpose(i + 1, -1) @ q.T).transpose(i + 1, -1)
        for i in range(3):
            edge = torch.zeros_like(p.narrow(i + 1, 0, 1))
            gradient = torch.diff(p, dim=i + 1, prepend=edge, append=edge) / self.dx
            self.component(result, i).add_(gradient * self.component(self.free, i))
        return result

    def transport(self, u: torch.Tensor, nu: float) -> torch.Tensor:
        """Donor-cell fluxes. Extend outflow with zero gradient, prescribe inflow."""
        delta = torch.zeros_like(u)
        for i in range(3):
            v = self.component(u, i)
            change = self.component(delta, i)
            for j in range(3):
                # Interpolate the j face speed to the two sides of each i face.
                speed = self.component(u, j)
                padded = torch.cat((speed.narrow(i + 1, 0, 1), speed, speed.narrow(i + 1, -1, 1)), i + 1)
                adv = (
                    padded.narrow(i + 1, 0, padded.size(i + 1) - 1) + padded.narrow(i + 1, 1, padded.size(i + 1) - 1)
                ) * 0.5
                edges = []
                for side, k in enumerate((0, -1)):
                    ghost = v.narrow(j + 1, k, 1)
                    if self.faces[2 * j + side] == "inlet":
                        ghost = torch.full_like(ghost, self.inlet[i])
                    edges.append(ghost)
                left = torch.cat((edges[0], v), j + 1)
                right = torch.cat((v, edges[1]), j + 1)
                flux = adv * torch.where(adv >= 0, left, right) - (nu / self.dx) * (right - left)
                change -= flux.diff(dim=j + 1)
        return delta
