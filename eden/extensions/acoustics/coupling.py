"""Explicit multirate coupling of a selected surface patch to native Genesis links."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from eden.engine.solvers.vibration import SAMPLE_RATE

from .body import _transition
from .regions import Patch
from .surfaces import _positive


@dataclass(frozen=True)
class Block:
    """Modal coordinates, accelerations and net normal load for one rigid step."""

    coordinates: np.ndarray
    acceleration: np.ndarray
    force: np.ndarray


class RigidVibration:
    """One patch, one native link, one environment. Recreate or reset when resetting the scene."""

    def __init__(self, patch: Patch, link, *, env=0, damping=0.008):
        self.patch = patch
        self.link = link
        self.env = env
        scene = link.entity.scene
        self.parallel = bool(scene.n_envs)
        if type(env) is not int or not 0 <= env < max(1, scene.n_envs):
            raise ValueError("Choose a valid scene environment.")
        samples = scene.sim.dt * SAMPLE_RATE
        if round(samples) < 1 or not np.isclose(samples, round(samples), rtol=0, atol=1.0e-6):
            raise ValueError("Choose a rigid timestep equal to an integer number of 48 kHz samples.")
        self.samples = round(samples)
        self.transition = _transition(patch.frequency, damping)
        self.reset()

    def reset(self):
        self.q = np.zeros_like(self.patch.frequency)
        self.v = np.zeros_like(self.q)

    def _read(self, tensor):
        return (tensor[self.env] if self.parallel else tensor).detach().cpu().numpy().astype(float)

    def pose(self):
        """Authored link pose, including rotation relative to world."""
        from eden.utils.geom import quat_to_R

        return self._read(self.link.get_pos()), self._read(quat_to_R(self.link.get_quat()))

    def world_vertices(self, vertices, *, gain=1.0):
        origin, rotation = self.pose()
        return self.patch.deform(vertices, self.q, gain=gain) @ rotation.T + origin

    def _step(self, drive, total, contact=None):
        a, b, c, d, g = self.transition
        q, v = self.q, self.v
        coords = np.empty((self.samples, len(q)))
        acceleration = np.empty_like(coords)
        force = np.full(self.samples, total, dtype=float)
        for i in range(self.samples):
            q0 = a * q + b * v + g * drive
            v0 = c * q + d * v + b * drive
            if contact is not None:
                weights, gap, rate, k, loss = contact
                # Predict relative rigid motion over this step. Resolve the
                # compliant surface implicitly for each held contact load.
                overlap = weights @ q0 - gap - rate * (i + 1) / SAMPLE_RATE
                if overlap > 0:
                    compliance = weights @ (g * weights)
                    closing = weights @ v0 - rate
                    drag = weights @ (b * weights)

                    def residual(f):
                        return f - k * max(0.0, overlap - compliance * f) ** 1.5 * max(
                            0.0, 1 + loss * (closing - drag * f)
                        )

                    upper = -residual(0.0)
                    load = brentq(residual, 0.0, upper) if upper else 0.0
                    q0 -= g * weights * load
                    v0 -= b * weights * load
                    force[i] = -load
            acceleration[i] = (v0 - v) * SAMPLE_RATE
            coords[i] = q0
            q, v = q0, v0
        self.q, self.v = q, v
        return Block(coords, acceleration, force)

    def contacts(self, *, tolerance=0.003, other=None):
        """Call after scene.step(). Read existing native contacts once, without adding a second rigid impulse."""
        _positive(tolerance=tolerance)
        if self.link.entity.scene.sim.substeps != 1:
            raise ValueError("Use substeps=1 to sample each native contact solve.")
        info = self.link.entity.get_contacts(with_entity=other)
        origin, rotation = self.pose()
        a, b = [self._read(info[key]) == self.link.idx for key in ("link_a", "link_b")]
        valid = a ^ b
        if "valid_mask" in info:
            valid &= self._read(info["valid_mask"]).astype(bool)
        points = (self._read(info["position"])[valid] - origin) @ rotation
        forces = np.where(a[:, None], self._read(info["force_a"]), self._read(info["force_b"]))[valid] @ rotation
        drive = np.zeros_like(self.q)
        total = 0.0
        for p, f in zip(points, forces):
            near, n, weights = self.patch.project(p)
            if np.linalg.norm(p - near) <= tolerance:
                load = n @ f
                drive += load * weights
                total += load
        return self._step(drive, total)

    def _apply(self, link, force, point):
        kwargs = dict(links_idx_local=[link.idx_local])
        if self.parallel:
            kwargs["envs_idx"] = [self.env]
        shape = (1, 1, 3) if self.parallel else (1, 3)
        link.entity.apply_links_external_wrench(force=force.reshape(shape), pos=point.reshape(shape), **kwargs)

    def sphere(self, tip, radius, *, offset=(0.0, 0.0, 0.0), stiffness=1.5e5, loss=0.45):
        """Call before scene.step() with native collision disabled for this pair.

        A spherical tip on another link presses the outward side of this patch.
        Apply equal and opposite step-averaged world forces at the same point.
        """
        from eden.utils.geom import quat_to_R

        _positive(radius=radius, stiffness=stiffness)
        if tip.solver is not self.link.solver or tip.idx == self.link.idx:
            raise ValueError("Choose a different tip link in the same solver.")
        if not np.isfinite(loss) or loss < 0 or np.shape(offset) != (3,) or not np.isfinite(offset).all():
            raise ValueError("Pass finite nonnegative loss and a finite local XYZ offset.")
        origin, rotation = self.pose()
        arm = self._read(quat_to_R(tip.get_quat())) @ offset
        center = self._read(tip.get_pos()) + arm
        local = (center - origin) @ rotation
        p, n, weights = self.patch.project(local)
        delta = local - p
        dist = delta @ n
        zero = np.zeros_like(self.q)
        if dist < 0 or np.linalg.norm(delta - dist * n) > 1.0e-6 or dist - radius > abs(weights @ self.q) + radius:
            return self._step(zero, 0.0)
        normal = rotation @ n
        point = origin + rotation @ p
        tip_v = self._read(tip.get_vel()) + np.cross(self._read(tip.get_ang()), arm)
        link_v = self._read(self.link.get_vel()) + np.cross(self._read(self.link.get_ang()), point - origin)
        speed = normal @ (tip_v - link_v)
        block = self._step(zero, 0.0, (weights, dist - radius, speed, stiffness, loss))
        if block.force.any():
            force = normal * block.force.mean()
            self._apply(self.link, force, point)
            self._apply(tip, -force, point)
        return block
