"""Co-simulation of a recorded collision surface and a garment."""

import math
from dataclasses import dataclass

import numpy as np
import quadrants as qd
from genesis.utils.data import ENVS, Data, DataKind, field

from eden.engine.solvers.nedo.collision.self_contact import _array, without_fast_math
from eden.engine.solvers.nedo.data import NedoParticlesInfo
from eden.engine.solvers.nedo.forces import func_membrane_forces
from eden.engine.solvers.nedo.model import bending_edges, nedo_graph
from eden.engine.solvers.nedo.motion import VERTICES, JointProjection, JointScratch, MotionState
from eden.engine.solvers.nedo.optimizer import NedoOptimizer


@dataclass(frozen=True)
class DeformableBodyConfig:
    target_stiffness: float = 100.0
    membrane_stiffness: float = 800.0
    regularization: str = "membrane"
    refresh_interval: int | None = None
    init_substeps: int = 8
    self_contact: bool = False
    query_radius_scale: float = 1.2

    def __post_init__(self):
        if self.regularization not in ("membrane", "laplacian", "none"):
            raise ValueError(f"Unknown body regularization {self.regularization!r}")
        for value in (self.target_stiffness, self.membrane_stiffness, self.query_radius_scale):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Expected finite, nonnegative body coefficients.")
        if self.query_radius_scale == 0:
            raise ValueError("query_radius_scale must be positive.")
        for value in (self.init_substeps, self.refresh_interval if self.refresh_interval is not None else 1):
            if type(value) is not int or value < 1:
                raise ValueError("Expected positive integer body substeps and refresh interval.")
        if type(self.self_contact) is not bool:
            raise ValueError("Body self_contact must be boolean.")


def body_config(plan):
    config = plan["deformable_body"]
    if config is True:
        return DeformableBodyConfig()
    if not isinstance(config, dict):
        raise TypeError(f"Expected a boolean or mapping for deformable_body, got {config!r}.")
    return DeformableBodyConfig(**config)


class SurfaceScratch(Data, kind=DataKind.SCRATCH, shape=(VERTICES, ENVS)):
    prediction: qd.Tensor = field((qd.f32, 3))
    force: qd.Tensor = field((qd.f32, 3))
    applied: qd.Tensor = field((qd.f32, 3))
    detections: qd.Tensor = field(qd.i32, shape=(ENVS,))


@qd.kernel
def _predict(n: qd.template(), ids: qd.Tensor, full: MotionState, body: MotionState, scratch: SurfaceScratch):
    scratch.detections[0] = 0
    for i in range(n):
        target = full.target[ids[i], 0]
        body.previous[i, 0] = body.pos[i, 0]
        scratch.prediction[i, 0] = body.pos[i, 0] + (target - body.target[i, 0])
        body.target[i, 0] = target


@qd.kernel
def _proposals(
    n: qd.template(),
    total: qd.template(),
    joint: JointScratch,
    cloth: qd.Tensor,
    body: qd.Tensor,
    initial: qd.template(),
    refresh: qd.Tensor,
    scratch: SurfaceScratch,
):
    scratch.detections[0] += refresh[0]
    for i in range(total):
        if i < n:
            joint.delta[i, 0] = cloth[i, 0]
        else:
            joint.delta[i, 0] = body[i - n, 0]
        if qd.static(initial):
            joint.delta[i, 0] -= joint.origin[i, 0]


@qd.kernel
def _scatter(
    n: qd.template(),
    count: qd.template(),
    ids: qd.Tensor,
    full: MotionState,
    body: MotionState,
    joint: JointScratch,
    scratch: SurfaceScratch,
):
    for i in range(count):
        x = body.pos[i, 0]
        scratch.applied[i, 0] = x - joint.origin[n + i, 0]
        full.pos[ids[i], 0] = x


@qd.kernel
def _spring(
    n: qd.template(), count: qd.template(), body: MotionState, joint: JointScratch, scratch: SurfaceScratch, k: qd.f32
):
    for i in range(count):
        scratch.force[i, 0] = joint.force[n + i, 0] + k * (body.target[i, 0] - body.pos[i, 0])


@qd.kernel
def _regularize(
    count: qd.template(), elements: qd.Tensor, body: MotionState, force: qd.Tensor, k: qd.f32, membrane: qd.template()
):
    for t in range(count):
        i, j = elements[t, 0], elements[t, 1]
        a, b = body.pos[i, 0], body.pos[j, 0]
        u, v = body.target[i, 0], body.target[j, 0]
        if qd.static(membrane):
            h = elements[t, 2]
            c = body.pos[h, 0]
            e1, e2 = v - u, body.target[h, 0] - u
            length = qd.max(e1.norm(), 1e-8)
            twice_area = qd.max(e1.cross(e2).norm(), 1e-12)
            x = e1.dot(e2) / length
            y = qd.max(twice_area / length, 1e-8)
            pose = qd.Matrix([[1.0 / length, -x / (length * y)], [0.0, 1.0 / y]])
            f0, f1, f2 = func_membrane_forces(a, b, c, a, b, c, pose, 0.5 * twice_area, k, 2.0 * k, 0.0, 1.0)
            force[i, 0] += f0
            force[j, 0] += f1
            force[h, 0] += f2
        else:
            f = k * ((u - a) - (v - b))
            force[i, 0] += f
            force[j, 0] -= f


class DeformableBody:
    """Share checkpoint parameters, keeping independent histories for the two mesh graphs."""

    def __init__(self, motion, solver, weights):
        cfg = self.config = body_config(motion.plan)
        # Display-only vertices follow the recording directly and must not affect graph reductions.
        ids, inverse = np.unique(motion.faces, return_inverse=True)
        self.indices = ids
        vertices = motion.vertices[ids]
        faces = inverse.reshape(motion.faces.shape).astype(np.int32)
        self.edges = bending_edges(faces, contact_only=True)[:, 2:].astype(np.int32)
        self.count = count = len(ids)
        self.ids = _array(qd.i32, ids.shape, ids.astype(np.int32))
        elements = faces if cfg.regularization == "membrane" else self.edges
        self.elements = _array(qd.i32, elements.shape, elements)
        self.num_elements = len(elements)
        sizes = {"motion_vertices": count, "envs": 1}
        self.surface = MotionState(sizes=sizes, env_first=False)
        self.scratch = SurfaceScratch(sizes=sizes, env_first=False)
        for tensor in (self.surface.pos, self.surface.target):
            tensor.from_numpy(vertices[:, None, :].copy())
        physics = motion.plan["physics"]
        self.joint = JointProjection(
            solver,
            vertices,
            faces,
            {
                "pair_contact_radius": physics["body_contact_radius"],
                "pair_contact_stiffness": physics["body_contact_stiffness"],
                "refresh_interval": cfg.refresh_interval,
                "self_contact": cfg.self_contact,
            },
            bilateral=True,
        )
        source, target, row = nedo_graph(self.edges, count)
        self.optimizer = NedoOptimizer(
            source=source,
            row_ptr=row,
            rest_edge=vertices[source] - vertices[target],
            rest_frame=np.tile(np.eye(3), (count, 1, 1)),
            group=np.zeros(count, dtype=np.int32),
            n_envs=1,
            initial_log_scale=motion.optimizer.initial_log_scale,
            history_at_step_start="carry",
            scales=3,
        )
        self.info = NedoParticlesInfo(sizes={"particles": count})
        self.info.rest_pos.from_numpy(vertices)
        self.info.group.fill(0)
        for tensor in (self.info.mass, self.info.inv_mass, self.info.flags):
            tensor.fill(1)
        self.network = motion._make_network(solver.options, weights, self.optimizer)
        solver.register_struct("surface", self.surface)
        solver.register_struct("surface_scratch", self.scratch)
        solver.register_struct("surface_info", self.info)
        solver.register_struct("surface_optimizer", self.optimizer.data)
        for name, struct in self.network.arrays().items():
            solver.register_struct("surface_" + name, struct)

    def project(self, motion, cloth_update, body_update, initial):
        joint = self.joint
        _proposals(
            joint.n,
            joint.total,
            joint.data,
            cloth_update,
            body_update,
            initial,
            joint.trunc.state.refresh_a,
            self.scratch,
        )
        joint.project(
            self.surface,
            motion._pos,
            None,
            initial,
            motion.self_contact,
            motion.truncation.state,
            motion.scratch.applied,
        )
        _scatter(joint.n, self.count, self.ids, motion.body, self.surface, joint.data, self.scratch)

    def step(self, motion, solver):
        cfg = self.config
        opts = solver.options
        errors = (solver.nedo_state.errno, motion._vt_overflow_code, motion._ee_overflow_code)
        motion._start_kernel(*motion._start, solver.pin_steps_left)
        _predict(self.count, self.ids, motion.body, self.surface, self.scratch)
        prepare = (self.surface, motion._pos, motion._pos_prev, motion.self_contact, errors)
        for i in range(cfg.init_substeps):
            self.joint.prepare(*prepare, i == 0 and not motion._continuous)
            self.project(motion, motion.truncation.state.target, self.scratch.prediction, True)
            # A separation plane can stop the predictor without exhausting the
            # query budget. Only the latter warrants another projection.
            if i + 1 < cfg.init_substeps and not self.joint.refresh_pending():
                break
        cap = math.log(self.joint.trunc.max_displacement)
        for k in range(motion._iterations):
            self.joint.prepare(*prepare, False)
            buffers = motion.forces.buffers
            self.joint.pressure(buffers.body_contact, motion._dt, motion.friction, motion.epsilon)
            motion.constraints.apply(motion._pos, motion.body.pos, buffers.body_contact)
            motion.self_contact.force(
                motion._pos,
                motion._pos_prev,
                buffers.self_contact,
                dt=motion._dt,
                ke=opts.soft_contact_ke,
                kd=opts.soft_contact_kd,
                mu=opts.soft_contact_mu,
                friction_epsilon=motion.epsilon,
            )
            motion._launch_inputs[k == 0]()
            motion._network()
            cloth_update = motion.optimizer.evaluate_update(solver.nedo_info.particles)
            _spring(self.joint.n, self.count, self.surface, self.joint.data, self.scratch, cfg.target_stiffness)
            if cfg.regularization != "none" and cfg.membrane_stiffness > 0:
                _regularize(
                    self.num_elements,
                    self.elements,
                    self.surface,
                    self.scratch.force,
                    cfg.membrane_stiffness,
                    cfg.regularization == "membrane",
                )
            self.optimizer.evaluate_inputs(self.info, self.scratch.force, self.surface.pos)
            self.network()
            body_update = self.optimizer.evaluate_update(self.info)
            self.project(motion, cloth_update, body_update, False)
            with without_fast_math():
                motion.optimizer.commit(solver.nedo_info.particles, motion.scratch.applied, cap)
                self.optimizer.commit(self.info, self.scratch.applied, cap)
        motion._launch_end()
