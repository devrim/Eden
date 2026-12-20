"""Small-deflection stiff strings parallel to world X. SI units throughout."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import RigidLink

import torch

SAMPLE_RATE = 48000


@dataclass(frozen=True)
class String:
    """Pinned endpoints at origin and origin + (length, 0, 0). Pitch specifies the ideal flexible string."""

    pitch: float
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    length: float = 0.56
    linear_density: float = 0.0018
    rigidity: float = 2e-5  # EI in N m²
    loss: float = 1.5  # sigma_0 in 1/s
    diffusion: float = 0.00045  # sigma_1 in m²/s

    def __post_init__(self):
        if len(self.origin) != 3 or not all(math.isfinite(x) for x in self.origin):
            raise ValueError(f"Expected a finite XYZ anchor in metres, got {self.origin}.")
        for key in ("pitch", "length", "linear_density", "rigidity", "loss", "diffusion"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0 or (value == 0 and key in ("pitch", "length", "linear_density")):
                raise ValueError(
                    f"Invalid {key}={value}. Use positive pitch, length and density and nonnegative stiffness and losses."
                )

    @property
    def tension(self):
        return self.linear_density * (2 * self.length * self.pitch) ** 2


@dataclass(frozen=True)
class LinkTip:
    """A spherical pick carried at a fixed offset in a Genesis rigid or articulated link frame."""

    link: "RigidLink"
    radius: float
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def center(self):
        from genesis.utils.geom import transform_by_quat

        p = self.link.get_pos(relative=False).reshape(-1, 3)
        q = self.link.get_quat(relative=False).reshape(-1, 4)
        return p + transform_by_quat(p.new_tensor(self.offset).expand_as(p), q)


class VibrationSolver:
    """Integrate a bank of strings, one CUDA program per environment and string.

    Advance once per scene step with the sphere centres before and after the step.
    The pick motion is prescribed. No impulse is applied to the driving link.
    The CPU path is a slow reference for checking the GPU integrator.
    """

    def __init__(
        self, strings, *, device, batch=1, intervals=64, oversample=3, stiffness=6000.0, damping=0.08, friction=0.18
    ):
        self.strings = tuple(strings)
        if (
            not self.strings
            or not all(type(n) is int and n > 0 for n in (batch, intervals, oversample))
            or not 4 <= intervals <= 256
        ):
            raise ValueError("Supply at least one string, positive batch and oversample, and 4 to 256 intervals.")
        if not all(math.isfinite(c) and c >= 0 for c in (stiffness, damping, friction)):
            raise ValueError("Pick stiffness, damping and friction must be finite and nonnegative.")
        self.oversample = oversample
        self.dt = 1 / (SAMPLE_RATE * oversample)
        self.batch = batch
        self.intervals = intervals
        params = []
        for s in self.strings:
            dx = s.length / intervals
            mass = s.linear_density * dx
            wave = s.tension / (mass * dx)
            bend = s.rigidity / (mass * dx**3)
            visc = 2 * s.diffusion / dx**2
            # Highest frequency of the discrete string plus the local contact spring.
            omega2 = 4 * wave + 16 * bend + stiffness / mass
            drag = 2 * s.loss + 4 * visc + damping / mass
            if self.dt**2 * omega2 + 2 * self.dt * drag >= 3.6:
                raise ValueError(
                    f"Unstable step for {s.pitch} Hz at {oversample}x. Increase oversample or reduce intervals."
                )
            params.append(
                [
                    *s.origin,
                    dx,
                    wave,
                    bend,
                    2 * s.loss,
                    visc,
                    stiffness / mass,
                    damping / mass,
                    friction,
                    s.tension / dx,
                ]
            )
        self.params = torch.tensor(params, dtype=torch.float32, device=device)
        if self.params.device.type not in ("cpu", "cuda"):
            raise ValueError(f"Choose cpu or cuda, got {device}.")
        # channel order: displacement Y/Z, velocity Y/Z
        self.state = self.params.new_zeros(batch, len(params), 4, intervals + 1)

    def reset(self, envs=slice(None)):
        self.state[envs] = 0

    def pluck(self, index, *, fraction=0.3, displacement=(0.0, 0.003), envs=slice(None)):
        """Set a triangular initial displacement and release from rest."""
        if not 0 < fraction < 1 or len(displacement) != 2 or not all(math.isfinite(d) for d in displacement):
            raise ValueError("Use a fraction strictly between 0 and 1 and a finite (Y, Z) displacement.")
        u = torch.linspace(0, 1, self.intervals + 1, device=self.state.device, dtype=self.state.dtype)
        profile = torch.minimum(u / fraction, (1 - u) / (1 - fraction))
        self.state[envs, index, :2] = self.state.new_tensor(displacement)[:, None] * profile
        self.state[envs, index, 2:] = 0

    @torch.no_grad()
    def advance(self, samples, *, start=None, end=None, radius=0.0):
        """Return bridge forces in N as [batch, sample, string, Y/Z]. Interpolate one moving sphere per environment."""
        if type(samples) is not int or samples <= 0:
            raise ValueError(f"Expected a positive integer audio sample count, got {samples}.")
        if start is None and end is None and radius == 0:
            tips = self.state.new_zeros((self.batch, 2, 3))
        else:
            if not math.isfinite(radius) or radius <= 0 or start is None or end is None:
                raise ValueError("Pass both start and end with positive finite pick radius, or omit all three.")
            tips = torch.stack(
                [torch.as_tensor(x, device=self.state.device, dtype=self.state.dtype) for x in (start, end)], dim=1
            )
            if tips.shape != (self.batch, 2, 3) or not torch.isfinite(tips).all():
                raise ValueError(f"Expected finite start and end positions of shape ({self.batch}, 3).")
        out = self.state.new_empty(self.batch, samples, len(self.strings), 2)
        if self.state.is_cuda:
            from eden.engine.solvers.vibration._cuda import integrate

            integrate(self.state, self.params, tips, radius, out, self.oversample, self.dt)
        else:
            self._reference(tips, radius, out)
        return out

    def _reference(self, tips, radius, out):
        """Symplectic Euler with pinned, zero-moment endpoints."""

        def lap(x):
            return torch.nn.functional.pad(x[..., 2:] + x[..., :-2] - 2 * x[..., 1:-1], (1, 1))

        u, v = self.state.split(2, dim=2)
        p = self.params
        x = p[:, 0, None] + p[:, 3, None] * torch.arange(self.intervals + 1)
        origin = p[:, 1:3, None]
        wave, bend, loss, visc, k, d, mu, scale = p[:, 4:, None, None].unbind(1)
        steps = out.shape[1] * self.oversample
        speed = (tips[:, 1] - tips[:, 0]) / (steps * self.dt)
        for i in range(out.shape[1]):
            force = 0.0
            for j in range(self.oversample):
                force = force + u[..., 1] * scale[..., 0]
                curvature = lap(u)
                a = wave * curvature - bend * lap(curvature) - loss * v + visc * lap(v)
                if radius:
                    center = tips[:, 0] + (i * self.oversample + j) * self.dt * speed
                    delta = origin + u - center[:, None, 1:, None]
                    dx = x - center[:, None, 0, None]
                    distance = (dx.square() + delta.square().sum(2)).sqrt().clamp_min(1e-12)
                    n = delta / distance.unsqueeze(2)
                    rel = v - speed[:, None, 1:, None]
                    normal = (n * rel).sum(2, keepdim=True) - (dx / distance * speed[:, None, 0, None]).unsqueeze(2)
                    tangent = rel - normal * n
                    tx = -speed[:, None, 0, None] - normal.squeeze(2) * dx / distance
                    slip = (tangent.square().sum(2) + tx.square() + 1e-6).sqrt()
                    depth = (radius - distance).unsqueeze(2)
                    load = (k * depth - d * normal).clamp_min(0) * (depth > 0)
                    a += load * (n - mu * tangent / slip.unsqueeze(2))
                v[..., 1:-1] += self.dt * a[..., 1:-1]
                u += self.dt * v
            out[:, i] = force / self.oversample
