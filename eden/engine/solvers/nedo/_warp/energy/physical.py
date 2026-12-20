# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
import torch
import warp as wp

from eden.engine.solvers.nedo import garment_kernels as garment
from eden.engine.solvers.nedo._warp.config import SolverConfig
from eden.engine.solvers.nedo._warp.energy.kernels import (
    EnergyTrajectory,
    build_primitive_boxes,
    cloth_ee_gradient,
    cloth_vt_gradient,
    physical_values,
)
from eden.engine.solvers.nedo._warp.warp_utils import KernelLauncher, from_torch, warp_stream
from eden.engine.solvers.nedo.garment_compat import launch_qd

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
    """Physical incremental potential and analytical gradients."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        wp.init()
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.launcher = KernelLauncher()
        sm_count = wp.get_device(str(model.rest.device)).sm_count
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        self.contact_launch_size = sm_count * 12 * 256
        if sm_count == 0:  # the CPU reports 0 SMs, which made the contact gradient launch empty
            self.contact_launch_size = 1 << 30

        dev = model.rest.device
        self._empty_body_planes = model.rest.new_empty((0, 0, 3))
        self._empty_grad_1d = from_torch(model.rest.new_empty((0, 3)), dtype=wp.vec3)
        self._empty_planes = from_torch(self._empty_body_planes, dtype=wp.vec3)
        self._empty_indices = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_counts = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_hx = from_torch(torch.empty(0, dtype=torch.int32, device=dev))
        self._empty_hyz = from_torch(torch.empty((0, 2), dtype=torch.int32, device=dev), dtype=wp.vec2i)
        self._drift_stats = torch.tensor(
            [0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0, 0],
            dtype=torch.int32,
            device=dev,
        )
        self._drift_stats_wp = from_torch(self._drift_stats)
        self._vert_hx = torch.empty(len(model.rest), dtype=torch.int32, device=dev)
        self._vert_hyz = torch.empty((len(model.rest), 2), dtype=torch.int32, device=dev)
        self._face_hx = torch.empty(len(model.faces), dtype=torch.int32, device=dev)
        self._face_hyz = torch.empty((len(model.faces), 2), dtype=torch.int32, device=dev)
        self._edge_hx = torch.empty(len(model.edges), dtype=torch.int32, device=dev)
        self._edge_hyz = torch.empty((len(model.edges), 2), dtype=torch.int32, device=dev)
        self._vert_hx_wp = from_torch(self._vert_hx)
        self._vert_hyz_wp = from_torch(self._vert_hyz, dtype=wp.vec2i)
        self._face_hx_wp = from_torch(self._face_hx)
        self._face_hyz_wp = from_torch(self._face_hyz, dtype=wp.vec2i)
        self._edge_hx_wp = from_torch(self._edge_hx)
        self._edge_hyz_wp = from_torch(self._edge_hyz, dtype=wp.vec2i)

        # Keep backing int32 tensors alive for static Warp array views.
        self._static_tensors = (
            model.vertex_mass,
            model.faces.int().contiguous(),
            model.dm_inverse.contiguous(),
            model.face_area.contiguous(),
            model.bending_indices.int().contiguous(),
            model.bending_weight.contiguous(),
            model.edges.int().contiguous(),
        )
        self.static = [from_torch(tensor) for tensor in self._static_tensors]

    def _body_arrays(self, contact):
        if contact is None:
            return [self._empty_planes, self._empty_planes, self._empty_planes]
        return [
            from_torch(contact.collision_points, dtype=wp.vec3),
            from_torch(contact.collision_displacement, dtype=wp.vec3),
            from_torch(contact.collision_normals, dtype=wp.vec3),
        ]

    def _pair_arrays(self, pairs):
        if pairs is None:
            return [self._empty_indices] * 4
        return [
            from_torch(pairs.vertex_ids),
            from_torch(pairs.face_ids),
            from_torch(pairs.edge_a),
            from_torch(pairs.edge_b),
        ]

    def build_trajectory(self, contact, pairs, body_stiffness, cloth_stiffness) -> EnergyTrajectory:
        config = self.model.config
        material = self.model.material
        traj = EnergyTrajectory()
        traj.mass, traj.faces, traj.dm, traj.area, traj.hinges, traj.bending_weight, traj.edges = self.static
        traj.points, traj.body_displacement, traj.normals = self._body_arrays(contact)
        traj.vertices, traj.face_ids, traj.first_edges, traj.second_edges = self._pair_arrays(pairs)
        traj.dt = config.dt
        traj.epsilon = config.friction_eps * config.dt
        traj.gravity = config.gravity
        traj.mu = material.tri_ke
        traj.bulk, traj.slope = _stretching_coefficients(material)
        traj.body_radius = config.body_contact_radius
        traj.cloth_radius = config.cloth_contact_radius
        traj.body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        traj.cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        traj.body_friction = material.friction
        traj.cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        traj.edge_epsilon = self.solver_config.edge_eps
        pair_count = len(traj.vertices) + len(traj.first_edges) if traj.cloth_k else 0
        traj.count = max(self.bins, pair_count)
        return traj

    @torch.no_grad()
    def evaluate(
        self, candidate, inertial, current, body_contact=None, *, cloth_pairs, cloth_stiffness=None, body_stiffness=None
    ):
        traj = self.build_trajectory(body_contact, cloth_pairs, body_stiffness, cloth_stiffness)
        values = candidate.new_zeros((len(TERM_NAMES), self.bins))
        traj.x = from_torch(candidate, dtype=wp.vec3)
        traj.inertial = from_torch(inertial, dtype=wp.vec3)
        traj.current = from_torch(current, dtype=wp.vec3)
        traj.values = from_torch(values)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(physical_values, traj.count, [traj], device=str(candidate.device))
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
        if material.cloth_friction is None:
            cloth_friction = material.friction
        else:
            cloth_friction = material.cloth_friction

        gradient = torch.empty_like(candidate)
        _, faces, _, _, _, _, edges = self.static
        x = (candidate, wp.vec3)
        previous = (current, wp.vec3)
        grad_arg = (gradient, wp.vec3)
        epsilon = config.friction_eps * config.dt
        self.cloth_gradient(candidate, inertial, current, gradient, self._drift_stats, body_contact, body_k)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            if cloth_pairs is not None and cloth_k != 0.0:
                counts = self._empty_counts if pair_counts is None else pair_counts
                vt_cap = len(cloth_pairs.vertex_ids)
                ee_cap = len(cloth_pairs.edge_a)
                use_buckets = (
                    cloth_pairs.bucket_ends is not None
                    and cloth_pairs.bucket_radius > 0.0
                    and reference is not None
                    and len(reference) == len(candidate)
                )
                ref_arg = (reference, wp.vec3) if use_buckets else self._empty_grad_1d
                b_ends = cloth_pairs.bucket_ends if use_buckets else self._empty_counts
                b_rad = float(cloth_pairs.bucket_radius) if use_buckets else 0.0
                if vt_cap or ee_cap:
                    vhx_wp = self._vert_hx_wp if vt_cap else self._empty_hx
                    vhyz_wp = self._vert_hyz_wp if vt_cap else self._empty_hyz
                    fhx_wp = self._face_hx_wp if vt_cap else self._empty_hx
                    fhyz_wp = self._face_hyz_wp if vt_cap else self._empty_hyz
                    ehx_wp = self._edge_hx_wp if ee_cap else self._empty_hx
                    ehyz_wp = self._edge_hyz_wp if ee_cap else self._empty_hyz
                    prim_raw = max(
                        len(candidate) if (use_buckets or vt_cap) else 0,
                        len(model.faces) if vt_cap else 0,
                        len(model.edges) if ee_cap else 0,
                    )
                    prim_dim = ((prim_raw + 255) // 256) * 256
                    self.launcher.launch(
                        build_primitive_boxes,
                        prim_dim,
                        inputs=[
                            x,
                            ref_arg,
                            faces,
                            edges,
                            vhx_wp,
                            vhyz_wp,
                            fhx_wp,
                            fhyz_wp,
                            ehx_wp,
                            ehyz_wp,
                            config.cloth_contact_radius,
                            self._drift_stats_wp,
                        ],
                    )
                if vt_cap:
                    stride = min(vt_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_vt_gradient,
                        stride,
                        inputs=[
                            x,
                            previous,
                            faces,
                            vhx_wp,
                            vhyz_wp,
                            fhx_wp,
                            fhyz_wp,
                            cloth_pairs.vertex_ids,
                            cloth_pairs.face_ids,
                            config.cloth_contact_radius,
                            cloth_k,
                            cloth_friction,
                            epsilon,
                            counts,
                            self._drift_stats_wp,
                            b_ends,
                            b_rad,
                            stride,
                            grad_arg,
                        ],
                    )
                if ee_cap:
                    stride = min(ee_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_ee_gradient,
                        stride,
                        inputs=[
                            x,
                            previous,
                            edges,
                            ehx_wp,
                            ehyz_wp,
                            cloth_pairs.edge_a,
                            cloth_pairs.edge_b,
                            config.cloth_contact_radius,
                            cloth_k,
                            cloth_friction,
                            epsilon,
                            self.solver_config.edge_eps,
                            counts,
                            self._drift_stats_wp,
                            b_ends,
                            b_rad,
                            stride,
                            grad_arg,
                        ],
                    )
        return gradient
