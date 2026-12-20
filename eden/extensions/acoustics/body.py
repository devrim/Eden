"""Small-signal surface and air resonances driven by recorded normal forces."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag, eigh
from scipy.signal import lfilter

from eden.engine.solvers.vibration import SAMPLE_RATE

from .surfaces import Surface, _positive

RHO = 1.2
C = 343.0


@dataclass(frozen=True)
class Cavity:
    """Uniform air compliance with optional moving port air. SI units, effective neck length includes end corrections."""

    volume: float = 0.024
    port_area: float = 0.0036
    neck_length: float = 0.046

    def __post_init__(self):
        _positive(volume=self.volume, neck_length=self.neck_length)
        if not np.isfinite(self.port_area) or self.port_area < 0:
            raise ValueError("Use nonnegative finite port area, zero for a sealed cavity.")


@dataclass(frozen=True)
class Modes:
    """Mass-normalized surface eigenvectors and corresponding port displacement and internal pressure."""

    surface: Surface
    frequency: np.ndarray
    vectors: np.ndarray
    port_volume: np.ndarray
    pressure: np.ndarray

    def at(self, points):
        return self.surface.at(points) @ self.vectors


def solve_modes(surface: Surface, cavity: Cavity | None = None, *, count=72):
    """Solve the coupled eigenproblem, retaining the lowest requested modes below Nyquist."""
    if type(count) is not int or count < 1:
        raise ValueError("Use a positive integer mode count.")
    k, m = surface.stiffness, surface.mass
    vented = cavity is not None and cavity.port_area > 0
    if cavity is not None:
        # Positive motion of either surface increases the enclosed volume.
        # The air energy is (rho c² / 2V) * (volume_row @ displacement)².
        volume_row = surface.weights @ surface.at(surface.points)
        if vented:
            volume_row = np.append(volume_row, cavity.port_area)
            k = block_diag(k, 0.0)
            m = block_diag(m, RHO * cavity.port_area * cavity.neck_length)
        bulk = RHO * C**2 / cavity.volume
        k = k + bulk * np.outer(volume_row, volume_row)
    w2, v = eigh(k, m, subset_by_index=(0, min(count, len(m)) - 1))
    if w2[0] <= 0 or w2[0] >= (np.pi * SAMPLE_RATE) ** 2:
        raise ValueError("No stable fundamental below Nyquist. Check surface dimensions and material.")
    freq = np.sqrt(w2) / (2 * np.pi)
    keep = freq < SAMPLE_RATE / 2
    v = v[:, keep]
    port = np.zeros(keep.sum())
    pressure = np.zeros_like(port)
    if cavity is not None:
        pressure = -bulk * (volume_row @ v)
        if vented:
            port = cavity.port_area * v[-1]
            v = v[:-1]
    return Modes(surface, freq[keep], v, port, pressure)


def _radiation(modes, mic):
    """Baffled Rayleigh integral plus a rear monopole. Linearly interpolate fractional propagation delays."""
    s = modes.surface
    distance = np.sqrt(np.sum((s.points - mic[:2]) ** 2, axis=1) + mic[2] ** 2)
    radius = np.append(distance, np.linalg.norm(mic + [0.0, 0.0, 0.12]))
    source = np.vstack([s.weights[:, None] * modes.at(s.points), 0.5 * modes.port_volume])
    delay = radius * (SAMPLE_RATE / C)
    integral = np.floor(delay).astype(int)
    fraction = delay - integral
    start = integral.min()
    kernel = np.zeros((integral.max() - start + 2, len(modes.frequency)))
    amplitude = source * (RHO / (2 * np.pi * radius[:, None]))
    np.add.at(kernel, integral - start, amplitude * (1 - fraction[:, None]))
    np.add.at(kernel, integral - start + 1, amplitude * fraction[:, None])
    return start, kernel


@dataclass(frozen=True)
class Response:
    """Stereo pressure (Pa), internal gauge pressure (Pa) and endpoint modal coordinates at audio rate."""

    stereo: np.ndarray
    internal: np.ndarray
    coordinates: np.ndarray


def render_body(modes: Modes, points, force, *, damping=0.009, microphones=((-0.16, 0.0, 0.7), (0.16, 0.0, 0.7))):
    """Render [sample,point] normal loads in N, held for one 48 kHz interval each, from rest."""
    loads = modes.at(points)
    f = np.asarray(force, dtype=float)
    if f.ndim != 2 or not f.size or f.shape[1] != len(loads) or not np.isfinite(f).all():
        raise ValueError(f"Expected finite [samples,{len(loads)}] normal force, got {f.shape}.")
    if not 0 < damping < 1:
        raise ValueError("Use a damping ratio between zero and one.")
    mics = np.asarray(microphones, dtype=float)
    if mics.shape != (2, 3) or not np.isfinite(mics).all() or np.any(mics[:, 2] <= 0):
        raise ValueError("Use two finite xyz microphone positions above the surface.")
    filters = [_radiation(modes, mic) for mic in mics]
    stereo = np.zeros((len(f), 2))
    q = np.empty((len(f), len(modes.frequency)), order="F")
    for i, w in enumerate(2 * np.pi * modes.frequency):
        drive = np.einsum("ij,j->i", f, loads[:, i])
        wd = w * np.sqrt(1 - damping**2)
        decay = np.exp(-damping * w / SAMPLE_RATE)
        a = decay * np.cos(wd / SAMPLE_RATE)
        b = decay * np.sin(wd / SAMPLE_RATE) / wd
        den = [1.0, -2 * a, decay**2]
        # Exact zero-order hold. Differencing endpoint velocities gives the
        # interval-average acceleration, including the direct force term.
        u = damping * w * b
        q[:, i] = lfilter(np.array([1 - a - u, decay**2 - a + u]) / w**2, den, drive)
        acc = lfilter(SAMPLE_RATE * b * np.array([1.0, -2.0, 1.0]), den, drive)
        for ch, (start, kernel) in enumerate(filters):
            if start < len(f):
                stereo[start:, ch] += lfilter(kernel[:, i], [1.0], acc[: len(f) - start])
    return Response(stereo, q @ modes.pressure, q)
