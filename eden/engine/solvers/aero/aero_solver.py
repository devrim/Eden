"""Two-way air projection after each Mochi elastic/contact predictor.

An independent immersed-boundary implementation inspired by STRING AERO. The periodic
uniform MAC grid and split impulse solve replace Cirrus and consensus ADMM. The air is
free-slip at shells and explicitly sampled native rigid links. Shell positions advance in
Mochi, with the projected velocity feeding the next backward-Euler predictor.
"""

import numpy as np
import torch
from genesis.engine.solvers.rigid.rigid_solver import RigidSolver

from eden.engine._surface import require_members
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import _exchange, _raise_out_of_bounds
from eden.engine.solvers.aero.options import AeroOptions

require_members(__name__, {RigidSolver: ("refresh_forward_kinematics",)})


class AeroSolver:
    def __init__(
        self, options: AeroOptions, shells, batch: int, *, device: torch.device | str | None, dtype: torch.dtype
    ) -> None:
        if not shells:
            raise ValueError("AERO requires at least one Mochi shell.")
        self.rigid = None
        self.shells = shells
        self.grid = MACGrid(options, batch, device=device, dtype=dtype)
        triangles = []
        masses = []
        offset = 0
        for shell in shells:
            if shell.attachments:
                raise ValueError("AERO does not support rigid attachments. Use set_vertices_fixed for pins.")
            vertices = shell.init_positions
            faces = shell.elems
            a, b, c = vertices[faces].transpose(1, 0, 2)
            areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
            mass = np.zeros(len(vertices))
            for corner in faces.T:
                np.add.at(mass, corner, areas * shell.material.areal_density / 3)
            if not np.all(mass > 0):
                raise ValueError("AERO needs nondegenerate shells with positive vertex masses.")
            masses.append(mass)
            triangles.append(faces + offset)
            offset += len(vertices)
        self.faces = torch.as_tensor(np.concatenate(triangles), device=device, dtype=torch.long)
        self.mass = torch.as_tensor(np.concatenate(masses), device=device, dtype=dtype)
        self.impulse = self.mass.new_zeros((batch, offset, 3))
        self.slip = self.mass.new_zeros((batch, offset))

    @torch.no_grad()
    def step(self, dt: float, position: torch.Tensor, velocity: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
        a, b, c = position[:, self.faces].unbind(2)
        area = torch.linalg.cross(b - a, c - a)
        normals = torch.zeros_like(position)
        for idx in self.faces.T:
            normals.index_add_(1, idx, area)
        length = normals.norm(dim=-1, keepdim=True)
        normals_ok = (length > 0).all()
        inv_mass = (~fixed).to(velocity.dtype) / self.mass
        normals = torch.where(length > 0, normals / length.clamp_min(torch.finfo(velocity.dtype).tiny), 0)
        predicted, finite, cfl_ok = self.grid._advance(dt)
        if self.rigid is None:
            sample_points = position
            air, projected, impulse, slip, in_bounds = _exchange(
                self.grid, predicted, position, velocity, normals, inv_mass, check_bounds=False
            )
            count = 0
            velocities = []
        else:
            from eden.engine.solvers.aero.rigid import _project_bodies

            points, directions, blocks = self.rigid.gather()
            count = points.size(1)
            sample_points = torch.cat((points, position), dim=1)
            air, velocities, impulse, slip, in_bounds = _project_bodies(
                self.grid,
                predicted,
                sample_points,
                torch.cat((directions, normals), dim=1),
                blocks,
                shell=(velocity, inv_mass),
                check_bounds=False,
            )
            projected = velocities.pop()
        max_slip = slip.abs().max()
        ok = normals_ok & torch.isfinite(slip).all() & (max_slip <= self.grid.options.tolerance)
        if finite is not None and cfl_ok is not None:
            ok = ok & finite & cfl_ok
        if in_bounds is not None:
            ok = ok & in_bounds
        if not ok:
            if finite is not None and not finite:
                raise FloatingPointError("Nonfinite AERO velocity")
            if cfl_ok is not None and not cfl_ok:
                raise RuntimeError(
                    "AERO CFL subcycle budget exceeded. Reduce the scene timestep or increase max_subcycles."
                )
            if in_bounds is not None and not in_bounds:
                _raise_out_of_bounds(self.grid, sample_points)
            if not normals_ok:
                raise ValueError("AERO encountered a collapsed or inconsistently wound shell.")
            raise RuntimeError(
                f"AERO projection residual {max_slip.item():.3g} m/s. Increase iterations or refine the air grid."
            )
        if self.rigid is not None:
            self.rigid.apply(velocities, impulse[:, :count], slip[:, :count])
            # Genesis commits derived arrays after this hook. Rebuild the link
            # velocities now so sensors and the next substep see the correction.
            self.rigid.scene.rigid_solver.refresh_forward_kinematics(None)
            impulse, slip = impulse[:, count:], slip[:, count:]
        self.grid.velocity.copy_(air)
        self.impulse.copy_(impulse)
        self.slip.copy_(slip)
        return projected
