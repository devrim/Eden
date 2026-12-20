"""Unfused launches of the production optimizer functions for parity tests."""

import quadrants as qd

from eden.engine.solvers.nedo.data import NedoParticlesInfo
from eden.engine.solvers.nedo.optimizer import (
    HISTORY_AT_STEP_START,
    INITIALIZATIONS,
    NedoOptimizer,
    NedoOptimizerGraph,
    NedoOptimizerHistory,
    NedoOptimizerScratch,
    func_nedo_evaluate_inputs,
    func_nedo_initialize,
    func_nedo_update_adaptive_scale,
    kernel_nedo_history_at_step_start,
)


@qd.kernel(graph=True)
def kernel_nedo_evaluate_inputs(
    sizes: qd.template(),
    fit_frames: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    particles_info: NedoParticlesInfo,
    forces: qd.Tensor,
    positions: qd.Tensor,
):
    func_nedo_evaluate_inputs(sizes, fit_frames, graph, history, scratch, particles_info, forces, positions)


@qd.kernel
def kernel_nedo_initialize(
    sizes: qd.template(),
    initialization: qd.template(),
    dt: qd.Tensor,
    history: NedoOptimizerHistory,
    particles_info: NedoParticlesInfo,
    gravity: qd.Tensor,
    pos: qd.Tensor,
    vel: qd.Tensor,
    external_force: qd.Tensor,
    pos_prev: qd.Tensor,
    inertia: qd.Tensor,
    displacement: qd.Tensor,
):
    func_nedo_initialize(
        sizes,
        initialization,
        dt,
        history,
        particles_info,
        gravity,
        pos,
        vel,
        external_force,
        pos_prev,
        inertia,
        displacement,
    )


@qd.kernel
def kernel_nedo_update_adaptive_scale(
    sizes: qd.template(),
    dt: qd.Tensor,
    history: NedoOptimizerHistory,
    particles_info: NedoParticlesInfo,
    gravity: qd.Tensor,
    pos_start: qd.Tensor,
    pos: qd.Tensor,
    vel_start: qd.Tensor,
):
    func_nedo_update_adaptive_scale(sizes, dt, history, particles_info, gravity, pos_start, pos, vel_start)


def initialize(
    optimizer: NedoOptimizer,
    dt: qd.Tensor,
    particles_info: NedoParticlesInfo,
    gravity: qd.Tensor,
    pos: qd.Tensor,
    vel: qd.Tensor,
    external_force: qd.Tensor,
    pos_prev: qd.Tensor,
    inertia: qd.Tensor,
    displacement: qd.Tensor,
) -> None:
    """P4 without the truncation: write ``pos_prev``, the inertial target ``inertia`` and the start
    ``displacement`` (each (N, B) 3-vectors) from the step-start ``pos`` and ``vel``. ``dt`` is the 0-d float32
    array of the NeDO step duration (``NedoInfo.dt``), read on the device.
    """
    kernel_nedo_initialize(
        optimizer.sizes,
        INITIALIZATIONS[optimizer.initialization],
        dt,
        optimizer.history,
        particles_info,
        gravity,
        pos,
        vel,
        external_force,
        pos_prev,
        inertia,
        displacement,
    )


def start_step(optimizer: NedoOptimizer) -> None:
    """Apply ``history_at_step_start``; call it at the first iteration of every step, before
    :meth:`evaluate_inputs`.
    """
    clear_vectors, reset_scale = HISTORY_AT_STEP_START[optimizer.history_at_step_start]
    if clear_vectors or reset_scale:
        kernel_nedo_history_at_step_start(
            optimizer.sizes, clear_vectors, reset_scale, optimizer.graph, optimizer.history
        )


def evaluate_inputs(
    optimizer: NedoOptimizer,
    particles_info: NedoParticlesInfo,
    forces: qd.Tensor,
    positions: qd.Tensor,
    fit_frames: bool = True,
) -> None:
    """Gradient, group reductions, frames at ``positions`` (the iterate) and the network's inputs ``features`` and
    ``scratch.log_scale``, from the ``forces`` (N, B) of the force pass at the iterate. One call, three loops. With
    ``fit_frames`` false, ``scratch.frames`` is read as given (a test feeding recorded frames).
    """
    kernel_nedo_evaluate_inputs(
        optimizer.sizes,
        fit_frames,
        optimizer.graph,
        optimizer.history,
        optimizer.scratch,
        particles_info,
        forces,
        positions,
    )


def update_adaptive_scale(
    optimizer: NedoOptimizer,
    dt: qd.Tensor,
    particles_info: NedoParticlesInfo,
    gravity: qd.Tensor,
    pos_start: qd.Tensor,
    pos: qd.Tensor,
    vel_start: qd.Tensor,
) -> None:
    """P9: the adaptive scale for the next step, with ``"inertia-adaptive"`` only; a no-op otherwise. ``dt`` as
    in :meth:`initialize`.
    """
    if optimizer.initialization == "inertia-adaptive":
        kernel_nedo_update_adaptive_scale(
            optimizer.sizes, dt, optimizer.history, particles_info, gravity, pos_start, pos, vel_start
        )
