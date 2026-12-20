"""Immersed free-slip boundaries. Interpolation and impulse spreading are exact transposes."""

from collections.abc import Callable
from typing import TYPE_CHECKING, NoReturn

import torch

if TYPE_CHECKING:
    from eden.engine.solvers.aero.air import MACGrid


def _raise_out_of_bounds(grid: "MACGrid", points: torch.Tensor) -> NoReturn:
    lo = tuple(round(a, 9) for a in grid.options.origin)
    hi = tuple(round(a + n * grid.dx, 9) for a, n in zip(grid.options.origin, grid.options.resolution))
    if not torch.isfinite(points).all():
        raise ValueError(
            f"AERO boundary samples contain nonfinite coordinates; all samples must be finite and inside [{lo}, {hi}]."
        )
    flat = points.reshape(-1, points.shape[-1])
    pmin = tuple(round(float(v), 6) for v in flat.amin(dim=0).tolist())
    pmax = tuple(round(float(v), 6) for v in flat.amax(dim=0).tolist())
    raise ValueError(
        f"AERO boundary samples (min={pmin}, max={pmax}) must stay inside the bounded air grid [{lo}, {hi}]."
    )


class Interface:
    def __init__(
        self, grid: "MACGrid", points: torch.Tensor, normals: torch.Tensor, *, check_bounds: bool = True
    ) -> None:
        self.shape = grid.velocity.shape
        local = (points - grid._origin) / grid.dx
        coord = local[:, :, None, :] - grid._offsets
        if grid.options.interface_kernel == "peskin3":
            # Three-point immersed-boundary delta. Both the first moment and
            # the sum of squared weights are independent of the grid phase.
            base = torch.nan_to_num(coord.round(), nan=0.0, posinf=0.0, neginf=0.0)
            offset = coord - base
            root = (1 - 3 * offset.square()).sqrt().unsqueeze(-2)
            distance = (offset.unsqueeze(-2) - grid._corners).abs()
            weights = torch.where(grid._corners == 0, (1 + root) / 3, (5 - 3 * distance - root) / 6).prod(-1)
        else:
            base = torch.nan_to_num(coord.floor(), nan=0.0, posinf=0.0, neginf=0.0)
            frac = (coord - base).unsqueeze(-2)
            weights = torch.where(grid._corners_bool, frac, 1 - frac).prod(-1)
        self.weights = (weights * normals.unsqueeze(-1)).transpose(1, 2)
        self.in_bounds: torch.Tensor | None = None
        if grid.box is None:
            ijk = (base.long().unsqueeze(-2) + grid._corners) % grid._resolution
        else:
            self.in_bounds = ((local >= 0) & (local <= grid._resolution)).all()
            if check_bounds and not self.in_bounds:
                _raise_out_of_bounds(grid, points)
            # Clamp before int64 conversion so deferred out-of-bounds samples cannot overflow or read out of range.
            base = base.clamp(min=-1).minimum(grid._resolution)
            ijk = torch.minimum((base.long().unsqueeze(-2) + grid._corners).clamp_min(0), grid._last[:, None, :])
        _, ny, nz = self.shape[-3:]
        i, j, k = ijk.unbind(-1)
        self.idx = ((i * ny + j) * nz + k).transpose(1, 2).flatten(2)

    def sample(self, u: torch.Tensor) -> torch.Tensor:
        samples = u.flatten(2).gather(2, self.idx).view_as(self.weights)
        return (samples * self.weights).sum((1, 3))

    def spread(self, impulse: torch.Tensor) -> torch.Tensor:
        values = (self.weights * impulse[:, None, :, None]).flatten(2)
        return values.new_zeros(self.shape).flatten(2).scatter_add_(2, self.idx, values).view(self.shape)


def _exchange(
    grid: "MACGrid",
    air: torch.Tensor,
    points: torch.Tensor,
    velocity: torch.Tensor,
    normals: torch.Tensor,
    inverse_mass: torch.Tensor,
    *,
    check_bounds: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    normal_speed = (velocity * normals).sum(-1)
    updated, x, sampled, in_bounds = _project_interface(
        grid,
        air,
        points,
        normals,
        normal_speed,
        inverse_mass,
        lambda p: inverse_mass * p,
        check_bounds=check_bounds,
    )
    impulse = x.unsqueeze(-1) * normals
    projected = velocity + inverse_mass.unsqueeze(-1) * impulse
    slip = sampled - (projected * normals).sum(-1)
    return updated, projected, impulse, slip, in_bounds


def exchange(
    grid: "MACGrid",
    air: torch.Tensor,
    points: torch.Tensor,
    velocity: torch.Tensor,
    normals: torch.Tensor,
    inverse_mass: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project predicted velocities together in the mass metric, one scalar constraint per vertex.

    Solve (M_shell^-1 + J P J^T / m_air) lambda = J u - n.v with batched PCG.
    A fixed vertex has zero mobility. Its reaction belongs to the external support.
    """
    updated, projected, impulse, slip, _ = _exchange(
        grid, air, points, velocity, normals, inverse_mass, check_bounds=True
    )
    return updated, projected, impulse, slip


def _project_interface(
    grid: "MACGrid",
    air: torch.Tensor,
    points: torch.Tensor,
    normals: torch.Tensor,
    normal_speed: torch.Tensor,
    mobility_diagonal: torch.Tensor,
    mobility: Callable[[torch.Tensor], torch.Tensor],
    *,
    check_bounds: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    mapping = Interface(grid, points, normals, check_bounds=check_bounds)
    rhs = mapping.sample(air) - normal_speed
    diagonal = mobility_diagonal + mapping.weights.square().sum((1, 3)) / grid.cell_mass

    def fluid(x: torch.Tensor) -> torch.Tensor:
        return grid.project(mapping.spread(x)) / grid.cell_mass

    x = torch.zeros_like(rhs)
    r = rhs
    z = r / diagonal
    p = z
    rz = (r * z).sum(-1, keepdim=True)
    # Re-evaluating the true slip from projected velocities adds roundoff.
    tol = grid.options.tolerance * (0.5 if grid.options.coupling == "strong" else 1.0)
    check_interval = grid.options.check_interval
    for iteration in range(grid.options.iterations):
        active = r.abs().amax(1, keepdim=True) > tol
        if check_interval and iteration % check_interval == 0 and not active.any():
            break
        ap = mobility(p) + mapping.sample(fluid(p))
        denom = (p * ap).sum(-1, keepdim=True)
        alpha = torch.where(active, rz / denom.clamp_min(torch.finfo(r.dtype).tiny), 0)
        x = x + alpha * p
        r = r - alpha * ap
        z = r / diagonal
        new = (r * z).sum(-1, keepdim=True)
        p = z + torch.where(active, new / rz.clamp_min(torch.finfo(r.dtype).tiny), 0) * p
        rz = new
    updated = air - fluid(x)
    return updated, x, mapping.sample(updated), mapping.in_bounds


def project_interface(
    grid: "MACGrid",
    air: torch.Tensor,
    points: torch.Tensor,
    normals: torch.Tensor,
    normal_speed: torch.Tensor,
    mobility_diagonal: torch.Tensor,
    mobility: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve for normal impulses. Mobility maps impulses into changes of boundary speed."""
    updated, x, sampled, _ = _project_interface(
        grid, air, points, normals, normal_speed, mobility_diagonal, mobility, check_bounds=True
    )
    return updated, x, sampled
