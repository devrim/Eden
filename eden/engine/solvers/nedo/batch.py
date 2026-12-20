"""Mixed-topology vector environments for NeDO's coupled particle and rigid solver."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from genesis.engine.scene import Scene
    from genesis.engine.states.solvers import SimState


@dataclass(frozen=True)
class NedoBatchState:
    """A physics checkpoint belonging to one live batch."""

    owner: object
    states: tuple["SimState", ...]


@dataclass(frozen=True)
class _Group:
    scene: "Scene"
    envs: tuple[int, ...]
    particles: torch.Tensor
    bodies: torch.Tensor


def _rows(envs, offsets, device):
    # Request order can interleave layouts. Build both scatter and gather indices once.
    starts = torch.tensor([offsets[i] for i in envs], device=device)
    width = offsets[envs[0] + 1] - offsets[envs[0]]
    return starts[:, None] + torch.arange(width, device=device)


class NedoBatch:
    """Own one native parallel scene per distinct layout, with a single global environment index.

    Each factory receives the number of environments of its layout and returns a fresh scene
    built with that exact positive n_envs. Use NedoRigid for dynamic bodies. All scenes must
    have the same step duration. Calls to step dispatch once per layout, in first-use order.
    Packed rows of environment i occupy offsets[i]:offsets[i+1] in the respective arrays.
    """

    def __init__(self, layouts: Sequence[str], factories: Mapping[str, Callable[[int], "Scene"]]):
        self.layouts = tuple(layouts)
        if not self.layouts:
            raise ValueError("Provide at least one NeDO environment layout.")
        members = {}
        for env, key in enumerate(self.layouts):
            if key not in factories:
                raise ValueError(f"Missing NeDO scene factory for layout {key!r} at environment {env}.")
            members.setdefault(key, []).append(env)

        self.n_envs = len(self.layouts)
        particles = [0] * self.n_envs
        bodies = [0] * self.n_envs
        self._owner = object()
        self._groups = {}
        self._locations = {}
        with ExitStack() as stack:
            scenes = {}
            for key, envs in members.items():
                scene = factories[key](len(envs))
                if any(scene is other for other in scenes.values()):
                    raise ValueError(f"Factory {key!r} reused another layout's scene. Return a fresh scene.")
                stack.callback(scene.destroy)
                solver = getattr(scene, "nedo_solver", None)
                if (
                    scene.n_envs != len(envs)
                    or solver is None
                    or not solver.n_particles
                    or solver.rigid_model is None
                    or not solver.rigid_model.body_free.any()
                ):
                    raise ValueError(
                        f"Build layout {key!r} with n_envs={len(envs)}, NeDO particles and dynamic NedoRigid bodies."
                    )
                if not scenes:
                    self.dt = scene.dt
                    self.device = solver.get_bodies_pose()[0].device
                elif scene.dt != self.dt:
                    raise ValueError(f"Layout {key!r} has dt={scene.dt}. Use dt={self.dt} for all layouts.")
                scenes[key] = scene
                for local, env in enumerate(envs):
                    self._locations[env] = (key, local)
                    particles[env] = solver.n_particles
                    bodies[env] = solver.n_bodies
            self.particle_offsets = tuple(accumulate(particles, initial=0))
            self.body_offsets = tuple(accumulate(bodies, initial=0))
            for key, scene in scenes.items():
                ids = tuple(members[key])
                self._groups[key] = _Group(
                    scene,
                    ids,
                    _rows(ids, self.particle_offsets, self.device),
                    _rows(ids, self.body_offsets, self.device),
                )
            self._initial = self.get_state()
            self._resources = stack.pop_all()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._resources.close()

    def groups(self) -> Iterator[tuple[str, "Scene", tuple[int, ...]]]:
        """Yield layout, native scene and global IDs in lane order for vectorized controls."""
        for key, group in self._groups.items():
            yield key, group.scene, group.envs

    def _location(self, env: int) -> tuple[str, int]:
        if isinstance(env, bool) or not isinstance(env, int) or env not in self._locations:
            raise IndexError(f"Expected an environment ID in [0, {self.n_envs}), got {env!r}.")
        return self._locations[env]

    def locate(self, env: int) -> tuple["Scene", int]:
        """Resolve a global environment for native entity controls and joint commands."""
        key, local = self._location(env)
        return self._groups[key].scene, local

    def step(self):
        """Advance every environment by dt without rendering."""
        for group in self._groups.values():
            group.scene.step(update_visualizer=False)

    def get_state(self) -> NedoBatchState:
        return NedoBatchState(self._owner, tuple(group.scene.get_state() for group in self._groups.values()))

    def reset(self, envs_idx: Sequence[int] | torch.Tensor | None = None, *, state: NedoBatchState | None = None):
        """Restore selected global IDs from the initial or a saved physics state."""
        checkpoint = self._initial if state is None else state
        if checkpoint.owner is not self._owner:
            raise ValueError("Use a checkpoint from this NeDO batch.")
        selected = {}
        if isinstance(envs_idx, torch.Tensor):
            if envs_idx.ndim != 1 or envs_idx.dtype not in (torch.int32, torch.int64):
                raise ValueError("Provide a 1-D int32 or int64 tensor of global environment IDs.")
            envs_idx = envs_idx.tolist()
        if envs_idx is not None:
            for env in envs_idx:
                key, local = self._location(env)
                selected.setdefault(key, set()).add(local)
        for (key, group), saved in zip(self._groups.items(), checkpoint.states, strict=True):
            if envs_idx is None or key in selected:
                group.scene.reset(state=saved, envs_idx=None if envs_idx is None else sorted(selected[key]))

    def _read_particles(self, read):
        pos = torch.empty((self.particle_offsets[-1], 3), device=self.device, dtype=torch.float32)
        for group in self._groups.values():
            pos[group.particles] = read(group.scene.nedo_solver)
        return pos

    def get_particles_pos(self) -> torch.Tensor:
        return self._read_particles(lambda solver: solver.get_particles_pos())

    def get_particles_vel(self) -> torch.Tensor:
        return self._read_particles(lambda solver: solver.get_particles_vel())

    def _read_bodies(self, read, width):
        pos = torch.empty((self.body_offsets[-1], 3), device=self.device, dtype=torch.float32)
        second = pos.new_empty((len(pos), width))
        for group in self._groups.values():
            pos[group.bodies], second[group.bodies] = read(group.scene.nedo_solver)
        return pos, second

    def get_bodies_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return packed positions in metres and wxyz orientations."""
        return self._read_bodies(lambda solver: solver.get_bodies_pose(), 4)

    def get_bodies_vel(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return packed linear and angular velocities in the world frame."""
        return self._read_bodies(lambda solver: solver.get_bodies_vel(), 3)

    def set_particles_external_force(self, force: torch.Tensor):
        """Set persistent per-particle forces in newtons in global packed order."""
        shape = (self.particle_offsets[-1], 3)
        if force.shape != shape or force.device != self.device or force.dtype != torch.float32:
            raise ValueError(f"Provide packed float32 particle forces of shape {shape} on {self.device}.")
        for group in self._groups.values():
            group.scene.nedo_solver.set_particles_external_force(force[group.particles])
