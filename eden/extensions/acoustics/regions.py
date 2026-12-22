"""Select triangular surface patches in an authored rigid-link frame and reduce their normal vibration."""

from dataclasses import dataclass
from fnmatch import fnmatchcase

import numpy as np
import trimesh as tm
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from eden.engine.solvers.vibration import SAMPLE_RATE

from .body import C, RHO
from .surfaces import _positive


@dataclass(frozen=True)
class Region:
    """Selection in link metres. Masks refer to the original node's faces and vertices.

    Tension is in N/m, flexural rigidity in N m and areal density in kg/m².
    With no pins the perimeter is fixed. Closed surfaces omit the constant mode.
    """

    node: str = "*"
    material: str = "*"
    faces: np.ndarray | None = None
    vertices: np.ndarray | None = None
    bounds: tuple | None = None
    pins: np.ndarray | None = None
    tension: float = 0.0
    rigidity: float = 0.0
    density: float = 1.0
    count: int = 48

    def __post_init__(self):
        _positive(density=self.density)
        if (
            not np.isfinite([self.tension, self.rigidity]).all()
            or min(self.tension, self.rigidity) < 0
            or not max(self.tension, self.rigidity)
        ):
            raise ValueError("Specify positive tension or rigidity and nonnegative coefficients.")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("Use a positive integer mode count.")


def _mask(mask, size):
    if mask is None:
        return np.ones(size, dtype=bool)
    values = np.asarray(mask)
    if values.dtype != bool or values.shape != (size,):
        raise ValueError(f"Provide a boolean mask with {size} entries.")
    return values


class Asset:
    """World transforms in the file are baked once into the link-local meshes. Lengths default to metres."""

    def __init__(self, path, *, scale=1.0, transform=None):
        _positive(scale=scale)
        scene = tm.load_scene(path, process=False)
        self.parts = {}
        for name in scene.graph.nodes_geometry:
            pose, key = scene.graph[name]
            mesh = scene.geometry[key].copy()
            if isinstance(mesh, tm.Trimesh) and len(mesh.faces):
                mesh.apply_transform(pose)
                mesh.apply_scale(scale)
                if transform is not None:
                    mesh.apply_transform(transform)
                self.parts[name] = mesh
        if not self.parts:
            raise ValueError(f"No triangle meshes found in {path}.")

    def select(self, spec: Region):
        """Return one independently vibrating patch per matching scene node."""
        patches = []
        for name, part in self.parts.items():
            if not fnmatchcase(name, spec.node):
                continue
            selected = _mask(spec.faces, len(part.faces)).copy()
            selected &= _mask(spec.vertices, len(part.vertices))[part.faces].all(1)
            if spec.material != "*":
                material = getattr(part.visual, "material", None)
                materials = getattr(material, "materials", [material])
                matches = np.array([fnmatchcase(getattr(m, "name", "") or "", spec.material) for m in materials])
                ids = getattr(part.visual, "face_materials", None)
                selected &= matches[0] if ids is None else matches[np.asarray(ids)]
            if spec.bounds is not None:
                bounds = np.asarray(spec.bounds)
                if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[0] > bounds[1]).any():
                    raise ValueError("Pass ordered XYZ lower and upper bounds in link metres.")
                selected &= ((part.triangles_center >= bounds[0]) & (part.triangles_center <= bounds[1])).all(1)
            if selected.any():
                patches.append(Patch(name, part, selected, spec))
        if not patches:
            raise ValueError(f"No triangles matched {spec.node!r} and the supplied filters. Nodes: {list(self.parts)}.")
        return patches


class Patch:
    """Lumped-mass scalar normal field with membrane and squared-Laplacian bending terms."""

    def __init__(self, name, part, selected, spec):
        self.name = name
        self.face_ids = np.flatnonzero(selected)
        ids, local = np.unique(part.faces[selected].ravel(), return_inverse=True)
        # Weld coincident vertices across texture seams while retaining the original render indices.
        xyz, weld = np.unique(part.vertices[ids], axis=0, return_inverse=True)
        faces = weld[local].reshape(-1, 3)
        self.mesh = tm.Trimesh(xyz, faces, process=False)
        if not self.mesh.is_winding_consistent or self.mesh.area_faces.min() < 1.0e-14:
            raise ValueError(f"Repair degenerate or inconsistently wound faces on {name!r}.")
        self.indices = ids
        self.weld = weld
        area = self.mesh.area_faces
        self.areas = np.bincount(faces.ravel(), weights=np.repeat(area / 3, 3))
        self.mass = self.areas * spec.density
        if spec.pins is None:
            edges, counts = np.unique(self.mesh.edges_sorted, axis=0, return_counts=True)
            pinned = np.unique(edges[counts == 1])
        else:
            pinned = np.unique(weld[_mask(spec.pins, len(part.vertices))[ids]])
        free = np.setdiff1d(np.arange(len(xyz)), pinned)
        if not len(free):
            raise ValueError(f"No free nodes in {name!r}. Refine the mesh or supply a pins mask.")
        tri = xyz[faces]
        opposite = np.roll(tri, 1, axis=1) - np.roll(tri, -1, axis=1)
        element = (opposite @ opposite.transpose(0, 2, 1)) / (4 * area[:, None, None])
        rows = np.repeat(faces, 3, axis=1).ravel()
        cols = np.tile(faces, (1, 3)).ravel()
        lap = sparse.coo_matrix((element.ravel(), (rows, cols)), shape=(len(xyz),) * 2).tocsr()
        k = spec.tension * lap
        if spec.rigidity:
            k += spec.rigidity * (lap.T @ sparse.diags(1 / self.areas) @ lap)
        inv = 1 / np.sqrt(self.mass[free])
        b = sparse.diags(inv)
        reduced = b @ k[free][:, free] @ b
        count = min(spec.count + 1, len(free))
        if len(free) <= 256 or count == len(free):
            w2, v = eigh(reduced.toarray(), subset_by_index=(0, count - 1))
        else:
            w2, v = eigsh(reduced, k=count, sigma=-1.0, v0=np.random.default_rng(0).normal(size=len(free)))
        keep = np.flatnonzero((w2 > 1.0e-5) & (w2 < (np.pi * SAMPLE_RATE) ** 2))[: spec.count]
        if not len(keep):
            raise ValueError(f"No nonzero modes below Nyquist on {name!r}. Check mesh and material units.")
        self.frequency = np.sqrt(w2[keep]) / (2 * np.pi)
        self.vectors = np.zeros((len(xyz), len(keep)))
        self.vectors[free] = inv[:, None] * v[:, keep]

    def project(self, point):
        """Return closest surface position, outward normal and work-conjugate modal weights."""
        near, _, face = tm.proximity.closest_point_naive(self.mesh, np.asarray(point).reshape(1, 3))
        bary = tm.triangles.points_to_barycentric(self.mesh.triangles[face], near)[0]
        return near[0], self.mesh.face_normals[face[0]], bary @ self.vectors[self.mesh.faces[face[0]]]

    def deform(self, vertices, q, *, gain=1.0):
        """Move only selected vertices of a link-local mesh, preserving texture seams."""
        result = np.array(vertices, dtype=float, copy=True)
        u = self.vectors @ q
        result[self.indices] += gain * (u[:, None] * self.mesh.vertex_normals)[self.weld]
        return result

    def listen(self, acceleration, microphones=((-0.17, 0.0, 0.6), (0.17, 0.0, 0.6))):
        """Free-space monopole quadrature with fractional delays to link-local microphones."""
        acc = np.asarray(acceleration)
        mics = np.asarray(microphones)
        if mics.shape != (2, 3) or not np.isfinite(mics).all():
            raise ValueError("Pass two finite XYZ microphone positions.")
        if acc.ndim != 2 or acc.shape[1] != len(self.frequency) or not np.isfinite(acc).all():
            raise ValueError("Expected finite [samples, modes] accelerations.")
        sound = np.zeros((len(acc), 2))
        for channel, mic in enumerate(mics):
            dist = np.linalg.norm(self.mesh.vertices - mic, axis=1)
            _positive(distance=dist.min())
            delay = dist * SAMPLE_RATE / C
            bins = delay.astype(int)
            frac = delay - bins
            strength = RHO / (4 * np.pi) * self.areas / dist
            for offset, weights in [(0, 1 - frac), (1, frac)]:
                for t in np.unique(bins):
                    start = t + offset
                    if start < len(acc):
                        mask = bins == t
                        kernel = (weights[mask] * strength[mask]) @ self.vectors[mask]
                        sound[start:, channel] += acc[: len(acc) - start] @ kernel
        return sound
