"""Quadrants multi-step launch for autonomous, contact-free standalone solids."""

import quadrants as qd

from eden.engine.solvers.nedo.collision.truncation import NedoTruncationState, func_apply_truncation, func_reset_ts
from eden.engine.solvers.nedo.data import NedoParticles, NedoParticlesInfo
from eden.engine.solvers.nedo.forces import NedoForceBuffers, NedoForceElements
from eden.engine.solvers.nedo.network import NetworkBuffers, NetworkGraph, NetworkWeights, func_forward
from eden.engine.solvers.nedo.optimizer import (
    INITIALIZATIONS,
    NedoOptimizerGraph,
    NedoOptimizerHistory,
    NedoOptimizerScratch,
    func_nedo_evaluate_update,
    func_nedo_update_adaptive_scale,
)
from eden.engine.solvers.nedo.stepper import (
    NedoStepperScratch,
    func_nedo_add_update,
    func_nedo_finalize,
    func_nedo_iteration_commit,
    func_nedo_iteration_inputs,
    func_nedo_step_start,
)


@qd.kernel(graph=True)
def _advance(
    steps: qd.Tensor,
    inner: qd.Tensor,
    iterations: qd.template(),
    sizes: qd.template(),
    ts: qd.template(),
    os: qd.template(),
    fs: qd.template(),
    terms: qd.template(),
    ns: qd.template(),
    mode: qd.template(),
    limit: qd.Tensor,
    dt: qd.Tensor,
    gravity: qd.Tensor,
    info: NedoParticlesInfo,
    particles: NedoParticles,
    state: NedoTruncationState,
    scratch: NedoStepperScratch,
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    optimizer: NedoOptimizerScratch,
    elements: NedoForceElements,
    forces: NedoForceBuffers,
    weights: NetworkWeights,
    net: NetworkGraph,
    buffers: NetworkBuffers,
    errno: qd.Tensor,
    error: qd.i32,
):
    while qd.graph.do_while(steps):
        func_nedo_step_start(sizes, ts, os, mode, dt, history, info, gravity, particles, scratch.inertia, state, 1)
        func_reset_ts(ts, state)
        func_apply_truncation(ts, state, particles.pos, limit[None])
        inner[None] = iterations
        while qd.graph.do_while(inner):
            func_nedo_iteration_inputs(
                fs,
                terms,
                os,
                False,
                False,
                dt[None],
                particles.pos,
                particles.pos_prev,
                scratch.inertia,
                info,
                elements,
                forces,
                graph,
                history,
                optimizer,
            )
            func_forward(
                ns,
                weights,
                net,
                buffers,
                optimizer.features,
                optimizer.log_scale,
                optimizer.direction,
                optimizer.new_log_scale,
            )
            func_nedo_evaluate_update(os, graph, optimizer, info)
            func_nedo_add_update(sizes, optimizer.update, particles.pos, scratch.pos_before, state.displacement)
            func_nedo_iteration_commit(
                sizes,
                ts,
                os,
                state,
                limit[None],
                graph,
                history,
                optimizer,
                info,
                particles.pos,
                scratch.pos_before,
                scratch.applied,
            )
            inner[None] -= 1
        if qd.static(mode == 1):
            func_nedo_update_adaptive_scale(
                os, dt, history, info, gravity, particles.pos_prev, particles.pos, particles.vel
            )
        func_nedo_finalize(sizes, dt, particles, errno, error)
        steps[None] -= 1


class SolidGraph:
    """Private rollout only. No changing controls, external bodies, callbacks or viewer between samples."""

    def __init__(self, solver):
        engine = solver.stepper
        network = engine._network.network
        optimizer = engine.optimizer
        info, state = solver.nedo_info, solver.nedo_state
        if optimizer.history_at_step_start != "carry":
            raise ValueError("Multi-step requires standalone history carry.")
        self.steps = qd.tensor(qd.i32, (), backend=qd.Backend.NDARRAY)
        self.inner = qd.tensor(qd.i32, (), backend=qd.Backend.NDARRAY)
        self.args = (
            self.steps,
            self.inner,
            solver.options.iterations,
            engine.sizes,
            engine.truncation.sizes,
            optimizer.sizes,
            engine.forces.sizes,
            engine.forces.default_terms,
            network.sizes,
            INITIALIZATIONS[optimizer.initialization],
            engine._truncate[-1],
            info.dt,
            info.gravity,
            info.particles,
            state.particles,
            engine.truncation.state,
            engine.scratch,
            optimizer.graph,
            optimizer.history,
            optimizer.scratch,
            engine.forces.elements,
            engine.forces.buffers,
            network.weights,
            network.graph,
            network.buffers,
            state.errno,
            engine._non_finite_code,
        )

    def advance(self, count):
        if count < 1:
            raise ValueError("A graph launch needs at least one step.")
        self.steps.fill(count)
        _advance(*self.args)
