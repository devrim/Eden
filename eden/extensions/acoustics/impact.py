"""Frictionless normal contact of a freely moving drumstick tip with a modal membrane."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from eden.engine.solvers.vibration import SAMPLE_RATE

from .body import Modes, _transition
from .surfaces import _positive


@dataclass(frozen=True)
class Strike:
    """Endpoint stick height, velocity, local head height and interval force on the head (SI)."""

    height: np.ndarray
    velocity: np.ndarray
    head: np.ndarray
    force: np.ndarray


def strike(
    modes: Modes, point, samples, *, height=0.04, speed=1.0, mass=0.004, stiffness=4e6, loss=0.12, damping=0.009
):
    """Launch one effective tip mass toward a resting surface. Positive height is outside.

    The stiffness is in N/m^1.5 and loss is in s/m. Replay the signed load with
    render_body using the same damping ratio for stereo pressure and full motion.
    """
    _positive(speed=speed, mass=mass, stiffness=stiffness)
    if type(samples) is not int or samples < 1 or not np.isfinite([height, loss]).all() or min(height, loss) < 0:
        raise ValueError("Use positive integer samples and finite nonnegative height and loss.")
    shape = modes.at([point])[0]
    a, b, c, d, g = _transition(modes.frequency, damping)
    dt = 1 / SAMPLE_RATE
    compliance = dt**2 / (2 * mass) + shape @ (g * shape)
    q = np.zeros_like(shape)
    v = np.zeros_like(shape)
    z, u = height, -speed
    out = np.empty((4, samples))
    for i in range(samples):
        q0 = a * q + b * v
        v0 = c * q + d * v
        old = shape @ q - z
        free = shape @ q0 - (z + dt * u)
        load = 0.0
        if max(old, free) > 0:
            # Solve for endpoint overlap. The secant of Hertz potential
            # transfers equal and opposite work across the contact. A
            # nonnegative rate multiplier dissipates energy without adhesion.
            def residual(end):
                delta = end - old
                elastic = (
                    stiffness * max(old, 0.0) ** 1.5
                    if delta == 0
                    else 0.4 * stiffness * (max(end, 0.0) ** 2.5 - max(old, 0.0) ** 2.5) / delta
                )
                return end - free + compliance * elastic * max(0.0, 1 + loss * delta / dt)

            lower = min(0.0, free) - compliance * stiffness * max(old, 0.0) ** 1.5
            end = brentq(residual, lower, free, xtol=1e-15)
            load = (free - end) / compliance
        q = q0 - g * shape * load
        v = v0 - b * shape * load
        z += dt * (u + 0.5 * dt * load / mass)
        u += dt * load / mass
        out[:, i] = z, u, shape @ q, -load
    return Strike(*out)
