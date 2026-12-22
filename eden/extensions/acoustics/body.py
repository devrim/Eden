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
    port_position: tuple[float, float, float] = (0.0, 0.0, -0.12)

    def __post_init__(self):
        _positive(volume=self.volume, neck_length=self.neck_length)
        if (
            np.shape(self.port_position) != (3,)
            or not np.isfinite(self.port_position).all()
            or self.port_position[2] > 0
        ):
            raise ValueError("Use a finite XYZ port position on or behind the surface.")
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

    rear: "Modes | None" = None
    depth: float = 0.0
    port_position: tuple[float, float, float] = (0.0, 0.0, -0.12)

    def at(self, points):
        return self.surface.at(points) @ self.vectors


def solve_modes(surface: Surface, cavity: Cavity | None = None, *, count=72, rear: Surface | None = None, depth=0.0):
    """Solve the coupled eigenproblem, retaining the lowest requested modes below Nyquist."""
    if type(count) is not int or count < 1:
        raise ValueError("Use a positive integer mode count.")
    k, m = surface.stiffness, surface.mass
    if rear is not None:
        if cavity is None or cavity.port_area or not np.isfinite(depth) or depth <= 0:
            raise ValueError("A second head requires a sealed cavity and positive separation in metres.")
        k = block_diag(k, rear.stiffness)
        m = block_diag(m, rear.mass)
    vented = cavity is not None and cavity.port_area > 0
    if cavity is not None:
        # Positive motion of either surface increases the enclosed volume.
        # The air energy is (rho c² / 2V) * (volume_row @ displacement)².
        volume_row = surface.weights @ surface.at(surface.points)
        if rear is not None:
            volume_row = np.concatenate([volume_row, rear.weights @ rear.at(rear.points)])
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
    back = None
    if rear is not None:
        split = len(surface.mass)
        back = Modes(rear, freq[keep], v[split:], port, pressure)
        v = v[:split]
    return Modes(
        surface, freq[keep], v, port, pressure, back, depth, cavity.port_position if cavity else (0.0, 0.0, -0.12)
    )


def _radiation(modes, mic):
    """Baffled Rayleigh integral plus a rear monopole. Linearly interpolate fractional propagation delays."""
    s = modes.surface
    distance = np.sqrt(np.sum((s.points - mic[:2]) ** 2, axis=1) + mic[2] ** 2)
    radius = np.append(distance, np.linalg.norm(mic - modes.port_position))
    source = np.vstack([s.weights[:, None] * modes.at(s.points), 0.5 * modes.port_volume])
    if modes.rear is not None:
        # Both displacement fields use outward normals. Approximate the
        # unbaffled pair by two sheets of free-space monopoles.
        back = modes.rear
        r = back.surface
        dist = np.sqrt(np.sum((r.points - mic[:2]) ** 2, axis=1) + (mic[2] + modes.depth) ** 2)
        radius = np.append(distance, dist)
        source = 0.5 * np.vstack([source[:-1], r.weights[:, None] * back.at(r.points)])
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


def _transition(frequency, damping):
    """Exact homogeneous transition and input gain for one held load."""
    if not 0 < damping < 1:
        raise ValueError("Use a damping ratio between zero and one.")
    w = 2 * np.pi * frequency
    wd = w * np.sqrt(1 - damping**2)
    decay = np.exp(-damping * w / SAMPLE_RATE)
    a = decay * np.cos(wd / SAMPLE_RATE)
    b = decay * np.sin(wd / SAMPLE_RATE) / wd
    u = damping * w * b
    return a + u, b, -(w**2) * b, a - u, (1 - a - u) / w**2


def render_body(modes: Modes, points, force, *, damping=0.009, microphones=((-0.16, 0.0, 0.7), (0.16, 0.0, 0.7))):
    """Render [sample,point] normal loads in N, held for one 48 kHz interval each, from rest."""
    loads = modes.at(points)
    f = np.asarray(force, dtype=float)
    if f.ndim != 2 or not f.size or f.shape[1] != len(loads) or not np.isfinite(f).all():
        raise ValueError(f"Expected finite [samples,{len(loads)}] normal force, got {f.shape}.")
    aa, ab, ba, bb, gain = _transition(modes.frequency, damping)
    mics = np.asarray(microphones, dtype=float)
    if mics.shape != (2, 3) or not np.isfinite(mics).all() or np.any(mics[:, 2] <= 0):
        raise ValueError("Use two finite xyz microphone positions above the surface.")
    filters = [_radiation(modes, mic) for mic in mics]
    stereo = np.zeros((len(f), 2))
    q = np.empty((len(f), len(modes.frequency)), order="F")
    for i in range(len(modes.frequency)):
        drive = np.einsum("ij,j->i", f, loads[:, i])
        det = aa[i] * bb[i] - ab[i] * ba[i]
        den = [1.0, -aa[i] - bb[i], det]
        # The impulse response starts at the held input gain. Differencing
        # endpoint velocities gives the interval-average acceleration.
        q[:, i] = lfilter([gain[i], ab[i] ** 2 - bb[i] * gain[i]], den, drive)
        acc = lfilter(SAMPLE_RATE * ab[i] * np.array([1.0, -2.0, 1.0]), den, drive)
        for ch, (start, kernel) in enumerate(filters):
            if start < len(f):
                stereo[start:, ch] += lfilter(kernel[:, i], [1.0], acc[: len(f) - start])
    return Response(stereo, q @ modes.pressure, q)
