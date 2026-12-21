# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
import torch

from eden.engine.solvers.nedo._warp.config import SolverConfig
from eden.engine.solvers.nedo.garment import contact as gc
from eden.engine.solvers.nedo.garment import kernels as garment
from eden.engine.solvers.nedo.garment.compat import launch_qd

TERM_NAMES = (
    "inertia",
    "stretching",
    "bending",
    "gravity",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
)


def scalar_terms(terms):
    return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))


def _stretching_coefficients(material):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = material.tri_ka + material.tri_ke
    slope = (bulk * (1e-10 - 1) - material.tri_ke) / 2e-10
    return bulk, slope


class Energy:
    """Physical incremental potential and analytical gradients (pure Quadrants)."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        dev = model.rest.device
        sm_count = torch.cuda.get_device_properties(dev).multi_processor_count if dev.type == "cuda" else 0
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        self.contact_launch_size = sm_count * 12 * 256 if sm_count else (1 << 30)

        self._empty_body_planes = model.rest.new_empty((0, 0, 3))
        self._empty_ref = torch.empty((0, 3), dtype=torch.float32, device=dev)
        self._empty_i32 = torch.empty(0, dtype=torch.int32, device=dev)
        self._empty_hx = torch.empty(0, dtype=torch.uint32, device=dev)
        self._empty_hyz = torch.empty(0, dtype=torch.uint64, device=dev)
        self._drift_stats = torch.tensor(
            [0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0, 0],
            dtype=torch.int32,
            device=dev,
        )
        self._vert_hx = torch.empty(len(model.rest), dtype=torch.uint32, device=dev)
        self._vert_hyz = torch.empty(len(model.rest), dtype=torch.uint64, device=dev)
        self._face_hx = torch.empty(len(model.faces), dtype=torch.uint32, device=dev)
        self._face_hyz = torch.empty(len(model.faces), dtype=torch.uint64, device=dev)
        self._edge_hx = torch.empty(len(model.edges), dtype=torch.uint32, device=dev)
        self._edge_hyz = torch.empty(len(model.edges), dtype=torch.uint64, device=dev)

        self._static_tensors = (
            model.vertex_mass,
            model.faces.int().contiguous(),
            model.dm_inverse.contiguous(),
            model.face_area.contiguous(),
            model.bending_indices.int().contiguous(),
            model.bending_weight.contiguous(),
            model.edges.int().contiguous(),
        )

    @torch.no_grad()
    def evaluate(
        self, candidate, inertial, current, body_contact=None, *, cloth_pairs, cloth_stiffness=None, body_stiffness=None
    ):
        config, material = self.model.config, self.model.material
        mass, faces, dm, area, hinges, bending_weight, edges = self._static_tensors
        body = (
            (self._empty_body_planes, self._empty_body_planes, self._empty_body_planes)
            if body_contact is None
            else (
                body_contact.collision_points,
                body_contact.collision_displacement,
                body_contact.collision_normals,
            )
        )
        pairs = (
            (self._empty_i32, self._empty_i32, self._empty_i32, self._empty_i32)
            if cloth_pairs is None
            else (cloth_pairs.vertex_ids, cloth_pairs.face_ids, cloth_pairs.edge_a, cloth_pairs.edge_b)
        )
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        bulk, slope = _stretching_coefficients(material)
        pair_count = len(pairs[0]) + len(pairs[2]) if cloth_k else 0
        count = max(self.bins, pair_count)
        values = candidate.new_zeros((len(TERM_NAMES), self.bins))
        launch_qd(
            gc.physical_values,
            count,
            [
                candidate,
                inertial,
                current,
                mass,
                faces,
                dm,
                area,
                hinges,
                bending_weight,
                edges,
                *pairs,
                *body,
                float(config.dt),
                float(config.friction_eps * config.dt),
                float(config.gravity),
                float(material.tri_ke),
                float(bulk),
                float(slope),
                float(config.body_contact_radius),
                float(config.cloth_contact_radius),
                float(body_k),
                float(cloth_k),
                float(material.friction),
                float(cloth_friction),
                float(self.solver_config.edge_eps),
                values,
            ],
        )
        totals = values.sum(1)
        return totals.sum(), dict(zip(TERM_NAMES, totals.unbind(), strict=True))

    def cloth_gradient(self, candidate, inertial, current, gradient, drift_stats, body_contact=None, body_k=0.0):
        """Initialize cloth gradients before stitches and pair contact contributions."""
        config, material = self.model.config, self.model.material
        mass, faces, dm, area, hinges, bending_weight, _ = self._static_tensors
        body = (
            [self._empty_body_planes] * 3
            if body_contact is None
            else [body_contact.collision_points, body_contact.collision_displacement, body_contact.collision_normals]
        )
        launch_qd(
            garment.vertex,
            len(candidate),
            [
                candidate,
                inertial,
                current,
                mass,
                config.dt,
                config.gravity,
                *body,
                config.body_contact_radius,
                body_k,
                material.friction,
                config.friction_eps * config.dt,
                gradient,
                drift_stats,
            ],
        )
        count = max(len(faces), len(hinges))
        if count:
            bulk, slope = _stretching_coefficients(material)
            launch_qd(
                garment.elastic,
                count,
                [candidate, faces, dm, area, hinges, bending_weight, material.tri_ke, bulk, slope, gradient],
            )

    @torch.no_grad()
    def gradient(
        self,
        candidate,
        inertial,
        current,
        body_contact=None,
        *,
        cloth_pairs,
        cloth_stiffness=None,
        body_stiffness=None,
        pair_counts=None,
        reference=None,
    ):
        model = self.model
        config = model.config
        material = model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction

        gradient = torch.empty_like(candidate)
        _, faces, _, _, _, _, edges = self._static_tensors
        epsilon = float(config.friction_eps * config.dt)
        self.cloth_gradient(candidate, inertial, current, gradient, self._drift_stats, body_contact, body_k)
        if cloth_pairs is not None and cloth_k != 0.0:
            counts = self._empty_i32 if pair_counts is None else pair_counts
            vt_cap = len(cloth_pairs.vertex_ids)
            ee_cap = len(cloth_pairs.edge_a)
            use_buckets = (
                cloth_pairs.bucket_ends is not None
                and cloth_pairs.bucket_radius > 0.0
                and reference is not None
                and len(reference) == len(candidate)
            )
            ref_t = reference if use_buckets else self._empty_ref
            b_ends = cloth_pairs.bucket_ends if use_buckets else self._empty_i32
            b_rad = float(cloth_pairs.bucket_radius) if use_buckets else 0.0
            if vt_cap or ee_cap:
                vhx = self._vert_hx if vt_cap else self._empty_hx
                vhyz = self._vert_hyz if vt_cap else self._empty_hyz
                fhx = self._face_hx if vt_cap else self._empty_hx
                fhyz = self._face_hyz if vt_cap else self._empty_hyz
                ehx = self._edge_hx if ee_cap else self._empty_hx
                ehyz = self._edge_hyz if ee_cap else self._empty_hyz
                prim_raw = max(
                    len(candidate) if (use_buckets or vt_cap) else 0,
                    len(model.faces) if vt_cap else 0,
                    len(model.edges) if ee_cap else 0,
                )
                prim_dim = ((prim_raw + 255) // 256) * 256
                launch_qd(
                    gc.build_primitive_boxes,
                    prim_dim,
                    [
                        candidate,
                        ref_t,
                        faces,
                        edges,
                        vhx,
                        vhyz,
                        fhx,
                        fhyz,
                        ehx,
                        ehyz,
                        float(config.cloth_contact_radius),
                        self._drift_stats,
                    ],
                )
            if vt_cap:
                stride = ((min(vt_cap, self.contact_launch_size) + 255) // 256) * 256
                launch_qd(
                    gc.vt_gradient,
                    stride,
                    [
                        False,
                        candidate,
                        current,
                        faces,
                        vhx,
                        vhyz,
                        fhx,
                        fhyz,
                        cloth_pairs.vertex_ids,
                        cloth_pairs.face_ids,
                        0,
                        0,
                        float(config.cloth_contact_radius),
                        float(cloth_k),
                        float(cloth_friction),
                        0.0,
                        0.0,
                        0.0,
                        epsilon,
                        counts,
                        self._drift_stats,
                        b_ends,
                        b_rad,
                        int(stride),
                        gradient,
                    ],
                )
            if ee_cap:
                stride = ((min(ee_cap, self.contact_launch_size) + 255) // 256) * 256
                launch_qd(
                    gc.ee_gradient,
                    stride,
                    [
                        False,
                        candidate,
                        current,
                        edges,
                        ehx,
                        ehyz,
                        cloth_pairs.edge_a,
                        cloth_pairs.edge_b,
                        0,
                        float(config.cloth_contact_radius),
                        float(cloth_k),
                        float(cloth_friction),
                        0.0,
                        0.0,
                        0.0,
                        epsilon,
                        float(self.solver_config.edge_eps),
                        counts,
                        self._drift_stats,
                        b_ends,
                        b_rad,
                        int(stride),
                        gradient,
                    ],
                )
        return gradient
