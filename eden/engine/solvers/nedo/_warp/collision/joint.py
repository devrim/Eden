# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
from dataclasses import dataclass, replace

import torch

from eden.engine.solvers.nedo._warp.collision.dat import DATWorkspace
from eden.engine.solvers.nedo._warp.collision.hash import Detector
from eden.engine.solvers.nedo._warp.collision.topology import contact_filter_keys, mesh_topology
from eden.engine.solvers.nedo._warp.state import ContactSnapshot
from eden.engine.solvers.nedo._warp.warp_utils import KernelLauncher, from_torch


@dataclass(frozen=True)
class JointBodyConfig:
    refresh_interval: int | None = 1
    self_contact: bool = False
    pair_contact_stiffness: float = 0.0
    pair_contact_radius: float | None = None


@dataclass(frozen=True)
class _JointMesh:
    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    config: object
    faces_i32: torch.Tensor | None = None
    edges_i32: torch.Tensor | None = None
    vertex_triangle_filter: torch.Tensor | None = None
    edge_edge_filter: torch.Tensor | None = None
    cloth_counts: tuple[int, int, int] | None = None


def _primitive_extents(positions, primitives):
    pts = positions[primitives]
    return (pts.max(1).values - pts.min(1).values).max(1).values


def _remap_keys(keys, old_cols, new_cols, row_offset=0, col_offset=0):
    return (keys // old_cols + row_offset) * new_cols + (keys % old_cols + col_offset)


class BodyDAT:
    def __init__(self, cloth, body, body_faces, solver_config, config: JointBodyConfig):
        self.nv = len(cloth.rest)
        self.nf = len(cloth.faces)
        self.ne = len(cloth.edges)
        self.config = config
        self.body_surface = torch.zeros(len(body), dtype=torch.bool, device=body.device)
        self.body_surface[body_faces.flatten()] = True
        self.has_unused_vertices = not bool(self.body_surface.all())
        self.surface_vertices = torch.cat(
            (torch.ones(self.nv, dtype=torch.bool, device=body.device), self.body_surface)
        )

        body_edges, _, _ = mesh_topology(body_faces)
        faces = torch.cat((cloth.faces, body_faces + self.nv))
        edges = torch.cat((cloth.edges, body_edges + self.nv))
        rest = torch.cat((cloth.rest, body))
        self.model = _JointMesh(
            rest=rest,
            faces=faces,
            edges=edges,
            config=cloth.config,
            faces_i32=faces.int().contiguous(),
            edges_i32=edges.int().contiguous(),
        )
        self.solver_config = replace(solver_config, vt_buffer_size=None, ee_buffer_size=None)

        det_model = self._build_detector_mesh(cloth, body, body_faces, body_edges, solver_config.filter_rings)
        if not config.self_contact:
            det_model = replace(det_model, cloth_counts=(self.nv, self.nf, self.ne))
        self.detector = Detector(det_model, self.solver_config)
        self.dat = DATWorkspace(self.model, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma)
        self.faces_wp = from_torch(self.model.faces_i32)
        self.edges_wp = from_torch(self.model.edges_i32)
        self.pressure_launcher = KernelLauncher()
        self._current_buf = torch.empty_like(rest)
        self._proposal_buf = torch.empty_like(rest)
        self.surface_mask_i32 = self.surface_vertices.to(torch.int32).contiguous() if self.has_unused_vertices else None
        self._jcounts = torch.zeros(6, dtype=torch.int32, device=body.device)
        self._jsafe = torch.zeros(1, dtype=torch.int32, device=body.device)
        self.snapshot = None
        self.cloth_snapshot = None
        self.updates = 0
        self.detections = 0

    def _build_detector_mesh(self, cloth, body, body_faces, body_edges, filter_rings):
        # Keep oversized collider primitives (e.g. ground planes) out of the fine spatial hash grid.
        cloth_ext = float(_primitive_extents(cloth.rest, cloth.faces).max()) if self.nf else 0.0
        large_thresh = max(4.0 * cloth_ext, 0.08)
        bf_large = None
        be_large = None
        if not self.config.self_contact:
            if len(body_faces):
                bf_large = _primitive_extents(body, body_faces) > large_thresh
            if len(body_edges):
                be_large = _primitive_extents(body, body_edges) > large_thresh
        self.has_large = bf_large is not None and bool(bf_large.any() or be_large.any())
        if self.has_large and self.solver_config.collision_backend == "counting" and not self.config.self_contact:
            large_f = int(bf_large.sum()) if bf_large is not None else 0
            large_e = int(be_large.sum()) if be_large is not None else 0
            if large_f <= 0.08 * max(len(self.model.faces), 1) and large_e <= 0.08 * max(len(self.model.edges), 1):
                self.has_large = False
        vt = _remap_keys(cloth.vertex_triangle_filter, self.nf, len(self.model.faces))
        ee = _remap_keys(cloth.edge_edge_filter, self.ne, len(self.model.edges))
        if self.config.self_contact or self.solver_config.collision_backend != "counting":
            body_vt, body_ee = contact_filter_keys(body_faces, body_edges, len(body), filter_rings)
            # Both CSR key sequences are sorted, and body rows follow cloth rows.
            vt = torch.cat(
                (
                    vt,
                    _remap_keys(
                        body_vt, len(body_faces), len(self.model.faces), row_offset=self.nv, col_offset=self.nf
                    ),
                )
            )
            ee = torch.cat(
                (
                    ee,
                    _remap_keys(
                        body_ee, len(body_edges), len(self.model.edges), row_offset=self.ne, col_offset=self.ne
                    ),
                )
            )
        return replace(self.model, vertex_triangle_filter=vt, edge_edge_filter=ee)

    def pack(self, cloth: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        return torch.cat((cloth, body), out=self._current_buf)

    def detect(self, positions):
        if self.has_large or self.has_unused_vertices:
            raise ValueError("Warp joint contact needs a compact surface without oversized primitives.")
        pairs = self.detector.detect(positions, self.dat.query_radius)
        self.snapshot = ContactSnapshot(positions.clone(), pairs)
