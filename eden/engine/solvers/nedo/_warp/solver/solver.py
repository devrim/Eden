# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
import math

import torch

from eden.engine.solvers.nedo import garment_kernels as garment
from eden.engine.solvers.nedo._warp.collision import DAT, BodyContactQuery, Detector
from eden.engine.solvers.nedo._warp.energy import Energy
from eden.engine.solvers.nedo._warp.nn.fused import FusedOptimizer
from eden.engine.solvers.nedo._warp.nn.network import MeshGraph
from eden.engine.solvers.nedo._warp.state import ContactSnapshot, Control, State
from eden.engine.solvers.nedo.garment_compat import launch_qd

_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


class ClothOperators:
    """Immutable mesh operators and scratch storage for an Eden motion stepper."""

    def __init__(self, model, network, body_faces, config):
        self.model, self.network, self.config = model, network, config
        self.has_pins = self.prescribe_pins = False
        self.energy = Energy(model, config)
        self.detector = Detector(model, config)
        self.body_query = BodyContactQuery(body_faces)
        loops = torch.arange(len(model.rest), device=model.rest.device).expand(2, -1)
        edges = torch.cat((model.edges.T, model.edges.T.flip(0), loops), dim=1)
        self.graph = MeshGraph.build(edges, len(model.rest))
        if not FusedOptimizer.supports(network):
            raise ValueError("Warp garment inference requires a width 96 depth 1 checkpoint.")
        self.fused = FusedOptimizer(network, self.graph, len(model.rest))
        self.dat = DAT(model, query_radius=config.query_radius, gamma=config.dat_gamma)
        self.max_log_scale = math.log(0.5 * self.dat.gamma * self.dat.query_radius)

    def inference_network(self):
        return self.fused

    def detect(self, reference):
        return ContactSnapshot(reference.clone(), self.detector.detect(reference, self.config.query_radius))

    def constrain(self, positions, control):
        return positions

    def predict(self, state: State, control: Control, *, inertial_out=None, target_out=None):
        dt = self.model.config.dt
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = _INIT_MODES[self.config.initialization]
        gravity_step = self.model.config.gravity * (dt * dt)
        if inertial_out is None:
            inertial_out = torch.empty_like(state.positions)
        if target_out is None:
            target_out = inertial_out if (mode == 0 or gravity_step == 0.0) else torch.empty_like(state.positions)
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        launch_qd(
            garment.predict,
            len(state.positions),
            [
                state.positions,
                state.velocity,
                prev_vel,
                float(dt * damping),
                float(dt),
                float(gravity_step),
                int(mode),
                inertial_out,
                target_out,
            ],
        )
        if self.has_pins:
            inertial_out[self.pin_indices] = control.pin_targets
            if target_out is not inertial_out:
                target_out[self.pin_indices] = control.pin_targets
        return inertial_out, target_out
