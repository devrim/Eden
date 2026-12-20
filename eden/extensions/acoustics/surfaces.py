"""Small linear FEM surfaces for offline acoustics. Coordinates are in metres, centred on the origin."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay


@dataclass(frozen=True)
class Surface:
    """Reduced matrices after eliminating fixed DOFs, integration rule and point interpolator."""

    stiffness: np.ndarray
    mass: np.ndarray
    points: np.ndarray
    weights: np.ndarray
    basis: Callable[[np.ndarray], np.ndarray]

    def at(self, points):
        """Rows map DOFs to displacements. The transpose distributes point loads by virtual work."""
        xy = np.asarray(points, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
            raise ValueError(f"Expected finite surface points of shape (count,2), got {xy.shape}.")
        return self.basis(xy)


def _positive(**values):
    for name, value in values.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Expected positive finite {name}, got {value}.")


def _hermite(x, length, count, order=0):
    """Cubic Hermite value/slope DOFs, excluding both clamped ends."""
    if np.any(abs(x) > length / 2 + 1e-12):
        raise ValueError(f"Plate coordinate outside [-{length / 2}, {length / 2}] m.")
    h = length / count
    u = np.clip((x + length / 2) / h, 0, count)
    cell = np.minimum(u.astype(int), count - 1)
    t = u - cell
    if order == 0:
        values = (1 - 3 * t**2 + 2 * t**3, h * t * (1 - t) ** 2, 3 * t**2 - 2 * t**3, h * t**2 * (t - 1))
    elif order == 1:
        values = (6 * t * (t - 1) / h, 1 - 4 * t + 3 * t**2, 6 * t * (1 - t) / h, 3 * t**2 - 2 * t)
    else:
        values = ((12 * t - 6) / h**2, (6 * t - 4) / h, (6 - 12 * t) / h**2, (6 * t - 2) / h)
    basis = np.zeros((len(x), 2 * (count + 1)))
    basis[np.arange(len(x))[:, None], 2 * cell[:, None] + np.arange(4)] = np.stack(values, axis=1)
    return basis[:, 2:-2]


def _axis(length, count):
    # Four Gauss points integrate products of cubic basis functions exactly.
    t, w = np.polynomial.legendre.leggauss(4)
    x = ((np.arange(count)[:, None] + (t + 1) / 2) / count - 0.5).ravel() * length
    weights = np.tile(w, count) * length / (2 * count)
    blocks = []
    for order in range(3):
        b = _hermite(x, length, count, order)
        blocks.append(b.T @ (weights[:, None] * b))
    return x, weights, blocks


def soundboard(
    *,
    width=0.34,
    height=0.54,
    nx=10,
    ny=16,
    thickness=0.0045,
    density=450.0,
    young_x=10.8e9,
    young_y=0.84e9,
    shear=0.69e9,
    poisson=0.37,
):
    """Clamped orthotropic Kirchhoff plate with bicubic Bogner–Fox–Schmit elements."""
    _positive(
        width=width, height=height, thickness=thickness, density=density, young_x=young_x, young_y=young_y, shear=shear
    )
    if not all(type(n) is int and n >= 2 for n in (nx, ny)):
        raise ValueError("Use at least two elements on each axis.")
    det = 1 - poisson**2 * young_y / young_x
    if not np.isfinite(det) or det <= 0:
        raise ValueError("Choose a Poisson ratio with positive orthotropic compliance determinant.")
    x, wx, (mx, gx, bx) = _axis(width, nx)
    y, wy, (my, gy, by) = _axis(height, ny)
    # The mixed-curvature integral reduces to the twisting integral by parts
    # on a clamped boundary. D12 = nu_xy E_y h^3 / (12 det).
    k = (
        thickness**3
        / 12
        * (
            young_x / det * np.kron(bx, my)
            + young_y / det * np.kron(mx, by)
            + (2 * poisson * young_y / det + 4 * shear) * np.kron(gx, gy)
        )
    )
    m = density * thickness * np.kron(mx, my)

    def basis(xy):
        a = _hermite(xy[:, 0], width, nx)
        b = _hermite(xy[:, 1], height, ny)
        return (a[:, :, None] * b[:, None, :]).reshape(len(xy), -1)

    points = np.column_stack([np.repeat(x, len(y)), np.tile(y, len(x))])
    return Surface(k, m, points, np.kron(wx, wy), basis)


def drumhead(*, radius=0.165, tension=2400.0, areal_density=0.35, rings=12):
    """Fixed-rim circular membrane with linear triangles, tension in N/m and density in kg/m²."""
    _positive(radius=radius, tension=tension, areal_density=areal_density)
    if type(rings) is not int or rings < 2:
        raise ValueError("Use at least two rings of triangles.")
    circles = [np.zeros((1, 2))]
    for j in range(1, rings + 1):
        theta = np.arange(6 * j) * np.pi / (3 * j)
        circles.append(radius * j / rings * np.column_stack([np.cos(theta), np.sin(theta)]))
    mesh = Delaunay(np.vstack(circles))
    tri = mesh.simplices
    nodes = mesh.points[tri]
    # Rows of the inverse affine map are the first two barycentric gradients.
    inv = mesh.transform[:, :2, :]
    grad = np.concatenate([inv, -inv.sum(1, keepdims=True)], axis=1)
    area = 0.5 / abs(np.linalg.det(inv))
    k = np.zeros((len(mesh.points),) * 2)
    m = np.zeros_like(k)
    indices = (tri[:, :, None], tri[:, None, :])
    np.add.at(k, indices, tension * area[:, None, None] * (grad @ grad.transpose(0, 2, 1)))
    np.add.at(m, indices, areal_density * area[:, None, None] * (1 + np.eye(3)) / 12)
    free = len(k) - len(circles[-1])

    def basis(xy):
        cell = mesh.find_simplex(xy)
        if (cell < 0).any():
            raise ValueError("Point outside the triangulated drumhead. Move it inside the rim.")
        uv = np.einsum("nij,nj->ni", inv[cell], xy - mesh.transform[cell, 2])
        a = np.zeros((len(xy), len(k)))
        a[np.arange(len(xy))[:, None], tri[cell]] = np.column_stack([uv, 1 - uv.sum(1)])
        return a[:, :free]

    return Surface(k[:free, :free], m[:free, :free], nodes.mean(1), area, basis)
