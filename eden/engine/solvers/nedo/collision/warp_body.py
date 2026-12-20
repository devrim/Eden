"""Optional Warp BVH queries for prescribed triangle bodies. Quadrants still computes the forces."""

import numpy as np
import torch
import warp as wp
from genesis.utils.misc import qd_to_torch

from eden.engine.solvers.nedo.collision.animated import _evaluate, body_components
from eden.engine.solvers.nedo.network.cuda_graph import NedoTorchGraph


@wp.kernel(enable_backward=False)
def _closest(
    mesh: wp.uint64,
    particles: wp.array(dtype=wp.vec3),
    previous: wp.array(dtype=wp.vec3),
    current: wp.array(dtype=wp.vec3),
    faces: wp.array(dtype=wp.int32),
    hints: wp.array2d(dtype=wp.int32),
    bounds: wp.array(dtype=wp.vec3),
    reach: float,
    component: int,
    planes: wp.array3d(dtype=float),
):
    i = wp.tid()
    p = particles[i]
    for k in range(3):
        if p[k] < bounds[0][k] - reach or p[k] > bounds[1][k] + reach:
            for j in range(9):
                planes[i, component, j] = 0.0
            return
    radius = float(1.0e8)  # noqa: UP018 - Warp needs a mutable local
    hint = hints[i, component]
    if hint >= 0:
        radius = wp.length(p - current[hint]) * 1.001 + 0.0001
    hit = wp.mesh_query_point_sign_parity(mesh, p, radius)
    if not hit.result:
        for j in range(9):
            planes[i, component, j] = 0.0
        return
    a = faces[3 * hit.face]
    b = faces[3 * hit.face + 1]
    c = faces[3 * hit.face + 2]
    hints[i, component] = a
    w = 1.0 - hit.u - hit.v
    point = hit.u * current[a] + hit.v * current[b] + w * current[c]
    shift = hit.u * (current[a] - previous[a]) + hit.v * (current[b] - previous[b]) + w * (current[c] - previous[c])
    normal = hit.sign * wp.normalize(p - point)
    if wp.length(p - point) <= 1.0e-7:
        normal = wp.normalize(wp.cross(current[b] - current[a], current[c] - current[a]))
    for j in range(3):
        planes[i, component, j] = point[j]
        planes[i, component, 3 + j] = normal[j]
        planes[i, component, 6 + j] = shift[j]


class WarpBodyContact:
    """Keep zero-copy point views alive for one fixed-topology motion stepper."""

    def __init__(self, faces, pos, old, body, *, graph=False):
        wp.init()
        self.reach = None
        self._warp_graph = None
        self.inputs = pos, old, body
        self.views = [qd_to_torch(x, copy=False)[:, 0] for x in self.inputs]
        points, _, vertices = self.views
        self.device = points.device
        self.arrays = [wp.from_torch(x, dtype=wp.vec3) for x in self.views]
        labels = body_components(len(vertices), faces)
        groups = labels[faces[:, 0]]
        self.components = []
        with self._scope():
            for group in np.unique(groups):
                indices = wp.array(faces[groups == group].reshape(-1), dtype=wp.int32)
                mesh = wp.Mesh(points=self.arrays[2], indices=indices)
                ids = torch.as_tensor(np.flatnonzero(labels == group), device=self.device)
                self.components.append((mesh, indices, ids))
            shape = (len(points), len(self.components))
            self.planes = torch.empty((*shape, 9), device=self.device, dtype=torch.float32)
            self.output = wp.from_torch(self.planes)
            self.hints = wp.full(shape, -1, dtype=wp.int32)
            self.bounds = torch.empty((2, 3), device=self.device, dtype=torch.float32)
            self.box = wp.from_torch(self.bounds, dtype=wp.vec3)

        self.graph = (
            NedoTorchGraph(self._launch, outputs=(self.planes,)) if graph and self.device.type == "cuda" else None
        )

    def _scope(self):
        if self.device.type == "cpu":
            return wp.ScopedDevice("cpu")
        return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device)), sync_enter=False)

    def query(self, pos, old, body, reach):
        if any(x is not y for x, y in zip(self.inputs, (pos, old, body), strict=True)):
            raise ValueError("Warp body buffers changed. Rebuild the scene to bind new buffers.")
        if reach != self.reach:
            self.reach = reach
            if self.graph is not None:
                self.graph.invalidate()
        if self.graph is None:
            self._launch()
        else:
            self.graph()

    def _launch(self):
        with self._scope():
            # Warp must know when Torch owns capture so refit scratch stays
            # alive on the replay stream instead of being released mid-capture.
            capture = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
            if capture:
                wp.capture_begin(external=True)
            try:
                self._refit_and_query()
            finally:
                if capture:
                    self._warp_graph = wp.capture_end()

    def _refit_and_query(self):
        for i, (mesh, indices, ids) in enumerate(self.components):
            mesh.refit()
            vertices = self.views[2].index_select(0, ids)
            torch.aminmax(vertices, dim=0, out=(self.bounds[0], self.bounds[1]))
            wp.launch(
                _closest,
                dim=len(self.planes),
                inputs=[mesh.id, *self.arrays, indices, self.hints, self.box, self.reach, i, self.output],
            )

    def evaluate(self, pos, prev, out, radius, stiffness, mu, eps):
        _evaluate(self.planes, pos, prev, out, radius, stiffness, mu, eps)
