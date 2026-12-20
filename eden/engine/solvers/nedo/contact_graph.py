"""Graph replay for the learned iterations of prescribed-body cloth with self-contact."""

import genesis as gs
import quadrants as qd

from eden.engine.solvers.nedo.collision.self_contact import without_fast_math
from eden.engine.solvers.nedo.collision.truncation import NedoTruncationState
from eden.engine.solvers.nedo.data import NedoParticles, NedoParticlesInfo
from eden.engine.solvers.nedo.forces import NedoForceBuffers, NedoForceElements
from eden.engine.solvers.nedo.network.quadrants import NetworkBuffers, NetworkGraph, NetworkWeights, func_forward
from eden.engine.solvers.nedo.optimizer import (
    NedoOptimizerGraph,
    NedoOptimizerHistory,
    NedoOptimizerScratch,
    func_nedo_evaluate_update,
)
from eden.engine.solvers.nedo.stepper import (
    NedoStepperScratch,
    func_nedo_add_update,
    func_nedo_iteration_inputs,
)


@qd.kernel(graph=True)
def _propose(
    sizes: qd.template(),
    os: qd.template(),
    fs: qd.template(),
    terms: qd.template(),
    ns: qd.template(),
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
    dt: qd.Tensor,
):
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


class ContactGraph:
    """Replay a proposal graph and a DAT graph per iteration.

    Contact planes, forces, network and updates share the regular arithmetic mode.
    The existing DAT graph uses strict arithmetic for projection and refresh.
    Frame upload and BVH refits stay outside the learned iterations.
    """

    def __init__(self, motion, solver):
        if (
            motion.joint is not None
            or motion.self_contact is None
            or not motion._dat
            or not solver.options.cuda_graph
            or not gs.use_ndarray
            or motion.network_backend != "quadrants"
            or motion.optimizer.history_at_step_start != "carry"
        ):
            raise ValueError("Contact graph requires prescribed motion, Quadrants ndarrays, self-contact and DAT.")
        network = motion._network.network
        opt = motion.optimizer
        self.iterations = motion._iterations
        self.commit = motion._launch_commit
        self.args = (
            motion.sizes,
            opt.sizes,
            motion.forces.sizes,
            motion.forces.default_terms,
            network.sizes,
            solver.nedo_info.particles,
            solver.nedo_state.particles,
            motion.truncation.state,
            motion.scratch,
            opt.graph,
            opt.history,
            opt.scratch,
            motion.forces.elements,
            motion.forces.buffers,
            network.weights,
            network.graph,
            network.buffers,
            solver.nedo_info.dt,
        )

    def run(self, motion):
        for i in range(self.iterations):
            # Keep plane forces in the same kernel as ordinary stepping. Fusing them
            # into the graph changes near-contact rounding in long CUDA rollouts.
            motion._particle_contact_forces()
            _propose(*self.args)
            with without_fast_math():
                self.commit[i + 1 < self.iterations]()
