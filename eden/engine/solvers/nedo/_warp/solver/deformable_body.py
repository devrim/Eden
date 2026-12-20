# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
"""Coupled cloth + deformable body solver with shared NeDO weights, joint DAT, and CUDA Graph."""

import math
from dataclasses import dataclass, replace
from weakref import proxy

import torch
import warp as wp

from eden.engine.solvers.nedo import garment_kernels as garment
from eden.engine.solvers.nedo._warp.collision.joint import BodyDAT, JointBodyConfig
from eden.engine.solvers.nedo._warp.collision.topology import mesh_topology
from eden.engine.solvers.nedo._warp.energy import StitchEnergy
from eden.engine.solvers.nedo._warp.energy.kernels import (
    build_primitive_boxes,
    cloth_ee_gradient,
    cloth_vt_gradient,
    combined_ee_gradient,
    combined_vt_gradient,
)
from eden.engine.solvers.nedo._warp.nn.fused import FusedOptimizer
from eden.engine.solvers.nedo._warp.nn.network import MeshGraph
from eden.engine.solvers.nedo._warp.state import History
from eden.engine.solvers.nedo._warp.warp_utils import from_torch
from eden.engine.solvers.nedo.garment_compat import launch_qd

wp.set_module_options({"enable_backward": False})

from eden.engine.solvers.nedo._warp.solver.recorded import (
    DETECTIONS,
    ITER,
    REFRESH,
    UPDATED,
    RecordedGraph,
    _predictor_advance,
    _predictor_init,
)


@wp.kernel(enable_backward=False)
def _body_laplacian_gradient(
    x_curr: wp.array[wp.vec3],
    body_target: wp.array[wp.vec3],
    edges: wp.array2d[wp.int32],
    grad: wp.array[wp.vec3],
    nv: int,
    k_lap: float,
):
    idx = wp.tid()
    u, v = edges[idx, 0], edges[idx, 1]
    d = k_lap * ((x_curr[nv + u] - body_target[u]) - (x_curr[nv + v] - body_target[v]))
    wp.atomic_add(grad, nv + u, d)
    wp.atomic_add(grad, nv + v, -d)


@dataclass(frozen=True)
class DeformableBodyConfig:
    """Configuration for co-simulating an animated surface body with shared NeDO + joint DAT."""

    target_stiffness: float = 100.0
    membrane_stiffness: float = 800.0
    regularization: str = "membrane"  # "membrane" (3 terms), "laplacian" (3 terms), or "none" (2 terms)
    refresh_interval: int | None = None
    init_substeps: int = 8
    self_contact: bool = False
    query_radius_scale: float = 1.2

    def __post_init__(self):
        if self.regularization not in ("membrane", "laplacian", "none"):
            raise ValueError(f"Unknown body regularization: {self.regularization!r}")
        if self.query_radius_scale <= 0.0:
            raise ValueError(f"query_radius_scale must be positive, got {self.query_radius_scale}")


class DeformableBodyGraph(RecordedGraph):
    """Joint cloth and deformable body graph."""

    joint = True

    def read(self, control, measure):
        owner = self.owner
        owner.body_surf.copy_(self.x_prev[owner.nv :])
        owner._sync_full_positions(control.body_next)
        if measure:
            owner._compute_metrics(
                control.body_current, control.body_next, self.last_status[DETECTIONS] - self.detections
            )
        self.detections = self.last_status[DETECTIONS]
        return self.cloth_prev, owner.positions, {}

    def __init__(self, owner: "DeformableBody", state, control):
        self.owner = proxy(owner)
        self.solver = proxy(owner.solver)
        self.cloth_net = owner.solver.inference_network()
        self.body_net = owner.body_net
        self._init_state(owner, state, control)
        self._init_contact_buffers(owner)
        self._capture_graph(owner, state, control)

    def _init_state(self, owner: "DeformableBody", state, control):
        dev, nv, n_surf = owner.device, owner.nv, owner.n_surf
        n_tot = nv + n_surf
        self.x_prev, self.x_curr, self.x_next, self.x_prop, self.x_pred, self.grad = [
            torch.empty((n_tot, 3), dtype=torch.float32, device=dev) for _ in range(6)
        ]
        self.cloth_prev, self.cloth_curr, self.cloth_pred, self.cloth_grad = (
            self.x_prev[:nv],
            self.x_curr[:nv],
            self.x_pred[:nv],
            self.grad[:nv],
        )
        self.body_curr, self.body_grad = self.x_curr[nv:], self.grad[nv:]

        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self.cloth_vel, self.cloth_prev_vel = state.velocity.clone(), prev_vel.clone()
        self.cloth_inertial = torch.empty((nv, 3), dtype=torch.float32, device=dev)
        self.cloth_history, self.body_history = state.history.clone(), owner.body_history.clone()
        self.body_curr_target = torch.empty((n_surf, 3), dtype=torch.float32, device=dev)
        self.body_next_target = torch.empty((n_surf, 3), dtype=torch.float32, device=dev)
        self.body_dm = torch.empty((len(owner.surf_faces), 2, 2), dtype=torch.float32, device=dev)
        self.body_area = torch.empty((len(owner.surf_faces),), dtype=torch.float32, device=dev)

        for name in ("x_prev", "x_curr", "grad", "body_curr", "body_grad", "body_next_target"):
            setattr(self, f"{name}_wp", from_torch(getattr(self, name), dtype=wp.vec3))
        self.body_dm_wp, self.body_area_wp = from_torch(self.body_dm), from_torch(self.body_area)

        self.stitch = owner.solver.energy if isinstance(owner.solver.energy, StitchEnergy) else None
        if self.stitch is not None and len(self.stitch.attachment_ids):
            self.stitch.targets = self.cloth_curr.new_empty((len(self.stitch.attachment_ids), 3))

    def _init_contact_buffers(self, owner: "DeformableBody"):
        dev = owner.device
        if owner.joint.has_large or not (
            owner.config.self_contact or owner.solver.config.collision_backend == "counting"
        ):
            raise ValueError("Warp garments require graph-compatible counting contact.")
        self._init_contacts(owner.joint.detector, owner.joint.snapshot, owner.joint.dat.query_radius)
        self._init_predictor()
        self.bucket_ends_wp = wp.from_torch(self.bucket_ends)
        self.snapshot_ref_wp = from_torch(self.snapshot.reference, dtype=wp.vec3)
        self.vt_v_wp, self.vt_f_wp, self.ee_a_wp, self.ee_b_wp = (from_torch(t) for t in self.pairs.tensors())
        self.refresh_flag = torch.zeros_like(self.condition)
        self.drift_stats = torch.zeros(11, dtype=torch.int32, device=dev)
        for name in ("pair_counts", "refresh_flag", "drift_stats"):
            setattr(self, f"{name}_wp", wp.from_torch(getattr(self, name)))

    def _launch_finish(self):
        owner = self.owner
        launch_qd(
            garment.finish,
            owner.nv + owner.n_surf,
            [
                self.x_curr,
                self.x_prev,
                self.cloth_vel,
                self.cloth_prev_vel,
                self.status,
                self.finish_flag,
                float(owner.solver.model.config.dt),
                int(owner.solver.config.iterations),
            ],
        )

    def load_controls(self, control):
        owner = self.owner
        if owner.has_unused:
            torch.index_select(control.body_current, 0, owner.surf_ids, out=self.body_curr_target)
            torch.index_select(control.body_next, 0, owner.surf_ids, out=self.body_next_target)
        else:
            self.body_curr_target.copy_(control.body_current)
            self.body_next_target.copy_(control.body_next)

    def load(self, owner: "DeformableBody", state, control):
        nv = owner.nv
        self.x_prev[:nv].copy_(state.positions)
        self.x_prev[nv:].copy_(owner.body_surf_prev)
        self.x_curr[:nv].copy_(state.candidate)
        self.x_curr[nv:].copy_(owner.body_surf)
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        torch._foreach_copy_(
            [
                self.cloth_vel,
                self.cloth_prev_vel,
                self.cloth_inertial,
                self.cloth_history.last_gradient,
                self.cloth_history.last_update,
                self.cloth_history.log_scale,
                self.body_history.last_gradient,
                self.body_history.last_update,
                self.body_history.log_scale,
            ],
            [
                state.velocity,
                prev_vel,
                state.inertial,
                state.history.last_gradient,
                state.history.last_update,
                state.history.log_scale,
                owner.body_history.last_gradient,
                owner.body_history.last_update,
                owner.body_history.log_scale,
            ],
        )
        self.load_controls(control)
        owner._launch_body_rest_shape(self.body_next_target_wp, self.body_dm_wp, self.body_area_wp)
        self.status[ITER].fill_(state.iteration)
        self.status[UPDATED].zero_()
        self.status[DETECTIONS].zero_()
        self.finish_flag.zero_()
        self.load_snapshot(owner.joint.snapshot)

    def prepare(self):
        owner, solver = self.owner, self.solver
        nv, n_surf = owner.nv, owner.n_surf
        self.status[REFRESH : REFRESH + 1].zero_()
        solver.predict(self.cloth_prev, self.cloth_vel, self.cloth_prev_vel, self.cloth_inertial, self.cloth_pred)
        launch_qd(
            garment.animate,
            n_surf,
            [self.x_prev, self.body_curr_target, self.body_next_target, self.x_pred, int(nv)],
        )
        owner._launch_body_rest_shape(self.body_next_target_wp, self.body_dm_wp, self.body_area_wp)
        owner.joint.dat.project(
            self.snapshot,
            self.x_pred,
            self.x_prev,
            pair_counts=self.pair_counts,
            positions_out=self.x_curr,
            refresh_out=self.refresh_flag,
        )
        wp.capture_if(self.refresh_flag_wp, self.refresh)
        extra = max(owner.config.init_substeps - 1, 0)
        if extra > 0:
            wp.launch(
                _predictor_init,
                1,
                inputs=[self.refresh_flag_wp, self.pred_remaining_wp, self.status_wp, self.pred_cond_wp, int(extra)],
            )
            wp.capture_while(self.pred_cond_wp, self._predictor_step)
        self.condition.copy_(1 - self.status[REFRESH : REFRESH + 1])

    def _predictor_step(self):
        self.owner.joint.dat.project(
            self.snapshot,
            self.x_pred,
            self.x_curr,
            pair_counts=self.pair_counts,
            positions_out=self.x_next,
            refresh_out=self.refresh_flag,
        )
        self.x_curr.copy_(self.x_next)
        wp.capture_if(self.refresh_flag_wp, self.refresh)
        wp.launch(
            _predictor_advance,
            1,
            inputs=[self.refresh_flag_wp, self.pred_remaining_wp, self.status_wp, self.pred_cond_wp],
        )

    def iteration(self):
        owner, solver = self.owner, self.solver
        nv, n_surf = owner.nv, owner.n_surf
        n_tot = nv + n_surf
        base_energy = self.stitch.base if self.stitch is not None else solver.energy
        base_energy.cloth_gradient(
            self.cloth_curr, self.cloth_inertial, self.cloth_prev, self.cloth_grad, self.drift_stats
        )
        if self.stitch is not None:
            if self.stitch.targets is not None and owner._att_surf_ids is not None:
                launch_qd(
                    garment.attach,
                    len(self.stitch.attachment_ids),
                    [
                        self.x_curr,
                        owner._att_surf_ids,
                        owner._att_bary,
                        owner._att_offsets,
                        self.stitch.targets,
                        int(nv),
                    ],
                )
            self.stitch._constraints(self.cloth_curr, self.stitch.empty_values, self.cloth_grad)

        launch_qd(
            garment.spring,
            n_surf,
            [self.x_curr, self.body_next_target, self.grad, int(nv), float(owner.config.target_stiffness)],
        )
        owner._launch_contact_gradients(
            self.x_curr_wp,
            self.x_prev_wp,
            self.snapshot_ref_wp,
            self.vt_v_wp,
            self.vt_f_wp,
            len(self.pairs.vertex_ids),
            self.ee_a_wp,
            self.ee_b_wp,
            len(self.pairs.edge_a),
            self.pair_counts_wp,
            self.drift_stats_wp,
            self.bucket_ends_wp,
            float(self.pairs.bucket_radius),
            self.grad_wp,
        )
        owner._launch_body_regularization(
            self.x_curr_wp,
            self.body_curr_wp,
            self.body_next_target_wp,
            self.body_dm_wp,
            self.body_area_wp,
            self.grad_wp,
            self.body_grad_wp,
        )

        c_update, c_hist = self.cloth_net(
            gradient=self.cloth_grad[None], history=self.cloth_history, pinned=solver.model.pinned, graph=solver.graph
        )
        b_update, b_hist = self.body_net(
            gradient=self.body_grad[None], history=self.body_history, pinned=owner.body_pinned, graph=owner.body_graph
        )
        launch_qd(
            garment.update,
            n_tot,
            [
                self.x_curr,
                c_update[0],
                b_update[0],
                self.x_prop,
                int(nv),
            ],
        )
        owner.joint.dat.project(
            self.snapshot,
            self.x_prop,
            self.x_curr,
            pair_counts=self.pair_counts,
            positions_out=self.x_next,
            refresh_out=self.refresh_flag,
        )
        launch_qd(
            garment.joint,
            n_tot,
            [
                self.x_curr,
                self.x_next,
                c_hist.last_gradient.reshape(-1, 3),
                c_hist.log_scale.reshape(-1, 3),
                b_hist.last_gradient.reshape(-1, 3),
                b_hist.log_scale.reshape(-1, 3),
                self.cloth_history.last_gradient.reshape(-1, 3),
                self.cloth_history.last_update.reshape(-1, 3),
                self.cloth_history.log_scale.reshape(-1, 3),
                self.body_history.last_gradient.reshape(-1, 3),
                self.body_history.last_update.reshape(-1, 3),
                self.body_history.log_scale.reshape(-1, 3),
                self.status,
                self.condition,
                self.no_refresh,
                int(nv),
                float(owner.max_log_scale),
            ],
        )
        wp.capture_if(self.refresh_flag_wp, self.refresh)


class DeformableBody:
    """Coupled cloth + deformable surface body stepper with minimal 3-term body gradient:
    g_b = k_target * (x_b - x_target) + g_reg(x_b; x_target) + g_contact(x_c, x_b).
    """

    def __init__(
        self,
        solver,
        body: torch.Tensor,
        body_faces: torch.Tensor,
        config: DeformableBodyConfig | None = None,
        targets=None,
        attachments=None,
    ):
        if not len(body_faces):
            raise ValueError("DeformableBody requires a non-empty body surface mesh")
        wp.init()
        self.solver, self.config, self.targets = solver, config or DeformableBodyConfig(), targets
        self.device, self.nv, self.nb = body.device, len(solver.model.rest), len(body)
        self.positions = body.clone()

        body_surface = torch.zeros(self.nb, dtype=torch.bool, device=self.device)
        body_surface[body_faces.flatten()] = True
        self.surf_ids = body_surface.nonzero().flatten()
        self.n_surf = len(self.surf_ids)
        self.has_unused = not bool(body_surface.all())

        local_map = torch.full((self.nb,), -1, dtype=torch.long, device=self.device)
        local_map[self.surf_ids] = torch.arange(self.n_surf, device=self.device)
        surf_faces = local_map[body_faces].contiguous()
        surf_edges, _, _ = mesh_topology(surf_faces)
        self.surf_faces = surf_faces.int().contiguous()
        self.surf_edges = surf_edges.int().contiguous()
        self.surf_faces_wp, self.surf_edges_wp = from_torch(self.surf_faces), from_torch(self.surf_edges)
        self.body_surf = body[self.surf_ids].contiguous().clone()
        self.body_surf_prev = self.body_surf.clone()

        jb_cfg = JointBodyConfig(refresh_interval=self.config.refresh_interval, self_contact=self.config.self_contact)
        joint_cfg = replace(solver.config, query_radius=solver.config.query_radius * self.config.query_radius_scale)
        self.joint = BodyDAT(solver.model, self.body_surf, surf_faces, joint_cfg, jb_cfg)
        self.max_log_scale = math.log(0.5 * self.joint.dat.gamma * self.joint.dat.query_radius)

        self._empty_hinges = from_torch(torch.empty((0, 4), dtype=torch.int32, device=self.device))
        self._empty_bweight = from_torch(torch.empty(0, dtype=torch.float32, device=self.device))
        self._att_surf_ids = None
        if attachments is not None and attachments[0].numel():
            remapped = local_map[attachments[0]]
            if bool((remapped >= 0).all()):
                self._att_surf_ids = remapped.int().contiguous()
                self._att_bary = attachments[1].float().contiguous()
                self._att_offsets = attachments[2].float().contiguous()

        loops = torch.arange(self.n_surf, device=self.device).expand(2, -1)
        self.body_graph = MeshGraph.build(torch.cat((surf_edges.T, surf_edges.T.flip(0), loops), dim=1), self.n_surf)
        self.body_pinned = torch.zeros(self.n_surf, dtype=torch.bool, device=self.device)
        self.body_net = (
            FusedOptimizer(solver.network, self.body_graph, self.n_surf)
            if FusedOptimizer.supports(solver.network)
            else solver.network
        )
        self.body_history: History | None = None

        sm = wp.get_device(str(self.device)).sm_count
        self._contact_launch_size = sm * 16 * 256 if sm else (1 << 30)
        n_tot, nf_tot, ne_tot = self.nv + self.n_surf, len(self.joint.model.faces), len(self.joint.model.edges)
        self._vert_hx = torch.empty(n_tot, dtype=torch.int32, device=self.device)
        self._vert_hyz = torch.empty((n_tot, 2), dtype=torch.int32, device=self.device)
        self._face_hx = torch.empty(nf_tot, dtype=torch.int32, device=self.device)
        self._face_hyz = torch.empty((nf_tot, 2), dtype=torch.int32, device=self.device)
        self._edge_hx = torch.empty(ne_tot, dtype=torch.int32, device=self.device)
        self._edge_hyz = torch.empty((ne_tot, 2), dtype=torch.int32, device=self.device)
        self._vert_hx_wp, self._face_hx_wp, self._edge_hx_wp = (
            from_torch(t) for t in (self._vert_hx, self._face_hx, self._edge_hx)
        )
        self._vert_hyz_wp, self._face_hyz_wp, self._edge_hyz_wp = (
            from_torch(t, dtype=wp.vec2i) for t in (self._vert_hyz, self._face_hyz, self._edge_hyz)
        )
        self._empty_hx = from_torch(torch.empty(0, dtype=torch.int32, device=self.device))
        self._empty_hyz = from_torch(torch.empty((0, 2), dtype=torch.int32, device=self.device), dtype=wp.vec2i)
        self._eager_bufs = None
        self.iteration_graph = None
        self.metrics: dict = {}

    def _launch_body_rest_shape(self, target_wp, dm_wp, area_wp):
        if self.config.regularization == "membrane" and self.config.membrane_stiffness > 0.0:
            launch_qd(garment.rest, len(self.surf_faces), [target_wp, self.surf_faces_wp, dm_wp, area_wp])

    def _launch_contact_gradients(
        self,
        x_curr_wp,
        x_prev_wp,
        ref_wp,
        vt_v_wp,
        vt_f_wp,
        vt_cap: int,
        ee_a_wp,
        ee_b_wp,
        ee_cap: int,
        pair_counts_wp,
        drift_stats_wp,
        bucket_ends_wp,
        bucket_radius: float,
        grad_wp,
    ):
        if not (vt_cap or ee_cap):
            return
        cfg, mat = self.solver.model.config, self.solver.model.material
        vhx, vhyz = (self._vert_hx_wp, self._vert_hyz_wp) if vt_cap else (self._empty_hx, self._empty_hyz)
        fhx, fhyz = (self._face_hx_wp, self._face_hyz_wp) if vt_cap else (self._empty_hx, self._empty_hyz)
        ehx, ehyz = (self._edge_hx_wp, self._edge_hyz_wp) if ee_cap else (self._empty_hx, self._empty_hyz)
        prim_raw = max(
            self.nv + self.n_surf,
            len(self.joint.model.faces) if vt_cap else 0,
            len(self.joint.model.edges) if ee_cap else 0,
        )
        wp.launch(
            build_primitive_boxes,
            ((prim_raw + 255) // 256) * 256,
            inputs=[
                x_curr_wp,
                ref_wp,
                self.joint.faces_wp,
                self.joint.edges_wp,
                vhx,
                vhyz,
                fhx,
                fhyz,
                ehx,
                ehyz,
                float(max(cfg.cloth_contact_radius, cfg.body_contact_radius)),
                drift_stats_wp,
            ],
        )
        cf = mat.friction if mat.cloth_friction is None else mat.cloth_friction
        eps = float(cfg.friction_eps * cfg.dt)
        same = (
            cfg.cloth_contact_radius == cfg.body_contact_radius
            and cfg.cloth_contact_stiffness == cfg.body_contact_stiffness
            and cf == mat.friction
        )
        if vt_cap:
            s = min(vt_cap, self._contact_launch_size)
            if same:
                wp.launch(
                    cloth_vt_gradient,
                    s,
                    inputs=[
                        x_curr_wp,
                        x_prev_wp,
                        self.joint.faces_wp,
                        vhx,
                        vhyz,
                        fhx,
                        fhyz,
                        vt_v_wp,
                        vt_f_wp,
                        float(cfg.cloth_contact_radius),
                        float(cfg.cloth_contact_stiffness),
                        float(cf),
                        eps,
                        pair_counts_wp,
                        drift_stats_wp,
                        bucket_ends_wp,
                        bucket_radius,
                        int(s),
                        grad_wp,
                    ],
                )
            else:
                wp.launch(
                    combined_vt_gradient,
                    s,
                    inputs=[
                        x_curr_wp,
                        x_prev_wp,
                        self.joint.faces_wp,
                        vhx,
                        vhyz,
                        fhx,
                        fhyz,
                        vt_v_wp,
                        vt_f_wp,
                        int(self.nv),
                        int(self.joint.nf),
                        float(cfg.cloth_contact_radius),
                        float(cfg.cloth_contact_stiffness),
                        float(cf),
                        float(cfg.body_contact_radius),
                        float(cfg.body_contact_stiffness),
                        float(mat.friction),
                        eps,
                        pair_counts_wp,
                        drift_stats_wp,
                        bucket_ends_wp,
                        bucket_radius,
                        int(s),
                        grad_wp,
                    ],
                )
        if ee_cap:
            s = min(ee_cap, self._contact_launch_size)
            if same:
                wp.launch(
                    cloth_ee_gradient,
                    s,
                    inputs=[
                        x_curr_wp,
                        x_prev_wp,
                        self.joint.edges_wp,
                        ehx,
                        ehyz,
                        ee_a_wp,
                        ee_b_wp,
                        float(cfg.cloth_contact_radius),
                        float(cfg.cloth_contact_stiffness),
                        float(cf),
                        eps,
                        float(self.solver.config.edge_eps),
                        pair_counts_wp,
                        drift_stats_wp,
                        bucket_ends_wp,
                        bucket_radius,
                        int(s),
                        grad_wp,
                    ],
                )
            else:
                wp.launch(
                    combined_ee_gradient,
                    s,
                    inputs=[
                        x_curr_wp,
                        x_prev_wp,
                        self.joint.edges_wp,
                        ehx,
                        ehyz,
                        ee_a_wp,
                        ee_b_wp,
                        int(self.joint.ne),
                        float(cfg.cloth_contact_radius),
                        float(cfg.cloth_contact_stiffness),
                        float(cf),
                        float(cfg.body_contact_radius),
                        float(cfg.body_contact_stiffness),
                        float(mat.friction),
                        eps,
                        float(self.solver.config.edge_eps),
                        pair_counts_wp,
                        drift_stats_wp,
                        bucket_ends_wp,
                        bucket_radius,
                        int(s),
                        grad_wp,
                    ],
                )

    def _launch_body_regularization(
        self, x_curr_wp, body_curr_wp, body_target_wp, body_dm_wp, body_area_wp, grad_wp, body_grad_wp
    ):
        reg, k_reg = self.config.regularization, float(self.config.membrane_stiffness)
        if reg == "membrane" and k_reg > 0.0:
            bulk_b = 3.0 * k_reg
            slope_b = (bulk_b * (1.0e-10 - 1.0) - k_reg) / 2.0e-10
            launch_qd(
                garment.elastic,
                len(self.surf_faces),
                [
                    body_curr_wp,
                    self.surf_faces_wp,
                    body_dm_wp,
                    body_area_wp,
                    self._empty_hinges,
                    self._empty_bweight,
                    k_reg,
                    bulk_b,
                    slope_b,
                    body_grad_wp,
                ],
            )
        elif reg == "laplacian" and k_reg > 0.0:
            wp.launch(
                _body_laplacian_gradient,
                len(self.surf_edges),
                inputs=[x_curr_wp, body_target_wp, self.surf_edges_wp, grad_wp, int(self.nv), k_reg],
            )

    def _sync_full_positions(self, target_full: torch.Tensor):
        if self.has_unused:
            self.positions.copy_(target_full)
            self.positions[self.surf_ids] = self.body_surf
        else:
            self.positions.copy_(self.body_surf)

    def _compute_metrics(self, prev_body_full: torch.Tensor, target_full: torch.Tensor, detections: int):
        surf_tgt = target_full[self.surf_ids] if self.has_unused else target_full
        err = (self.body_surf - surf_tgt).norm(dim=-1)
        e0, e1 = self.surf_edges[:, 0].long(), self.surf_edges[:, 1].long()
        e_cur = (self.body_surf[e1] - self.body_surf[e0]).norm(dim=-1)
        e_tgt = (surf_tgt[e1] - surf_tgt[e0]).norm(dim=-1).clamp_min(1e-6)
        self.metrics = {
            "iterations": self.solver.config.iterations,
            "body_motion_max_mm": float((target_full - prev_body_full).norm(dim=-1).max()) * 1000.0,
            "body_target_mean_mm": float(err.mean() * 1000.0),
            "body_target_rms_mm": float(err.square().mean().sqrt() * 1000.0),
            "body_target_p99_mm": float(torch.quantile(err, 0.99) * 1000.0),
            "body_target_max_mm": float(err.max() * 1000.0),
            "body_edge_max": float((e_cur / e_tgt).max()),
            "joint_detections": detections,
        }
