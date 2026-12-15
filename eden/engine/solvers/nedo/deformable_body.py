"""Co-simulation of a recorded collision surface and a garment."""

import math
from dataclasses import dataclass

import numpy as np
import quadrants as qd
from genesis.utils.data import ENVS, Data, DataKind, field

from eden.engine.solvers.nedo.collision.self_contact import (
    NedoSelfContactPairs,
    NedoSelfContactTopology,
    _array,
    without_fast_math,
)
from eden.engine.solvers.nedo.collision.truncation import NedoTruncationState, func_incremental_position
from eden.engine.solvers.nedo.data import NedoParticlesInfo
from eden.engine.solvers.nedo.forces import func_membrane_forces
from eden.engine.solvers.nedo.model import bending_edges, nedo_graph
from eden.engine.solvers.nedo.motion import VERTICES, JointProjection, JointScratch, MotionState, func_joint_limits
from eden.engine.solvers.nedo.optimizer import (
    NedoOptimizer,
    NedoOptimizerGraph,
    NedoOptimizerHistory,
    NedoOptimizerScratch,
    func_nedo_evaluate_inputs,
    func_nedo_evaluate_update,
)
from eden.engine.solvers.nedo.stepper import _step_kernel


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


@_step_kernel
def _project_coupled(
    cloth: qd.template(),
    combined: qd.template(),
    cloth_topology: NedoSelfContactTopology,
    cloth_pairs: NedoSelfContactPairs,
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    state: NedoTruncationState,
    joint: JointScratch,
    cloth_update: qd.Tensor,
    body_update: qd.Tensor,
    initial: qd.template(),
    pos: qd.Tensor,
    applied: qd.Tensor,
    body: MotionState,
    scratch: SurfaceScratch,
    ids: qd.Tensor,
    display: qd.Tensor,
    gamma: qd.template(),
    radius: qd.template(),
):
    """Project both meshes and publish their applied updates in one strict graph."""
    scratch.detections[0] += state.refresh_a[0]
    state.refresh_a[0] = 0
    for i in range(combined.particles):
        if i < cloth.particles:
            joint.delta[i, 0] = cloth_update[i, 0]
        else:
            joint.delta[i, 0] = body_update[i - cloth.particles, 0]
        if qd.static(initial):
            joint.delta[i, 0] -= joint.origin[i, 0]
    func_joint_limits(cloth, combined, cloth_topology, cloth_pairs, topology, pairs, state, joint, gamma)
    for i in range(combined.particles):
        x = func_incremental_position(state, joint.origin, joint.delta, radius, True, i, 0)
        joint.projected[i, 0] = x
        if i < cloth.particles:
            pos[i, 0] = x
            applied[i, 0] = x - joint.origin[i, 0]
        else:
            j = i - cloth.particles
            body.pos[j, 0] = x
            scratch.applied[j, 0] = x - joint.origin[i, 0]
            display[ids[j], 0] = x


@_step_kernel
def _body_inputs(
    cloth_sizes: qd.template(),
    cloth_graph: NedoOptimizerGraph,
    cloth_scratch: NedoOptimizerScratch,
    cloth_info: NedoParticlesInfo,
    n: qd.template(),
    count: qd.template(),
    body: MotionState,
    joint: JointScratch,
    scratch: SurfaceScratch,
    target_stiffness: qd.f32,
    stiffness: qd.f32,
    regularize: qd.template(),
    membrane: qd.template(),
    num_elements: qd.template(),
    elements: qd.Tensor,
    sizes: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    opt: NedoOptimizerScratch,
    info: NedoParticlesInfo,
):
    """Finish the cloth proposal and prepare the second network in one replay."""
    func_nedo_evaluate_update(cloth_sizes, cloth_graph, cloth_scratch, cloth_info)
    for i in range(count):
        scratch.force[i, 0] = joint.force[n + i, 0] + target_stiffness * (body.target[i, 0] - body.pos[i, 0])
    if qd.static(regularize):
        _regularize(num_elements, elements, body, scratch.force, stiffness, membrane)
    func_nedo_evaluate_inputs(sizes, True, graph, history, opt, info, scratch.force, body.pos)


@qd.func
def _regularize(
    count: qd.template(),
    elements: qd.template(),
    body: MotionState,
    force: qd.template(),
    k: qd.template(),
    membrane: qd.template(),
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
        self._body_inputs = _body_inputs if solver.options.cuda_graph else _body_inputs.eager
        self._project = _project_coupled if solver.options.cuda_graph else _project_coupled.eager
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
        cloth = motion.self_contact
        with without_fast_math():
            self._project(
                cloth.sizes,
                joint.contacts.sizes,
                cloth.topology_data,
                cloth.pairs,
                joint.contacts.topology_data,
                joint.contacts.pairs,
                joint.trunc.state,
                joint.data,
                cloth_update,
                body_update,
                initial,
                motion._pos,
                motion.scratch.applied,
                self.surface,
                self.scratch,
                self.ids,
                motion.body.pos,
                joint.trunc.relaxation,
                joint.trunc.max_displacement,
            )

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
            cloth, body = motion.optimizer, self.optimizer
            self._body_inputs(
                cloth.sizes,
                cloth.graph,
                cloth.scratch,
                solver.nedo_info.particles,
                self.joint.n,
                self.count,
                self.surface,
                self.joint.data,
                self.scratch,
                cfg.target_stiffness,
                cfg.membrane_stiffness,
                cfg.regularization != "none" and cfg.membrane_stiffness > 0,
                cfg.regularization == "membrane",
                self.num_elements,
                self.elements,
                body.sizes,
                body.graph,
                body.history,
                body.scratch,
                self.info,
            )
            self.network()
            body_update = self.optimizer.evaluate_update(self.info)
            self.project(motion, cloth.scratch.update, body_update, False)
            with without_fast_math():
                motion.optimizer.commit(solver.nedo_info.particles, motion.scratch.applied, cap)
                self.optimizer.commit(self.info, self.scratch.applied, cap)
        motion._launch_end()
