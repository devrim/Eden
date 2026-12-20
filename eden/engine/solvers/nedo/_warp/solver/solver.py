# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
import math

import torch

from eden.engine.solvers.nedo import garment_kernels as garment
from eden.engine.solvers.nedo._warp.collision import BodyContactQuery, DATWorkspace, Detector
from eden.engine.solvers.nedo._warp.energy import Energy
from eden.engine.solvers.nedo._warp.nn.fused import FusedOptimizer
from eden.engine.solvers.nedo._warp.nn.network import MeshGraph
from eden.engine.solvers.nedo._warp.state import ContactSnapshot
from eden.engine.solvers.nedo.garment_compat import launch_qd

_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


class ClothOperators:
    """Immutable mesh operators and scratch storage for an Eden motion stepper."""

    def __init__(self, model, network, body_faces, config):
        self.model, self.network, self.config = model, network, config
        self.energy = Energy(model, config)
        self.detector = Detector(model, config)
        self.body_query = BodyContactQuery(body_faces)
        loops = torch.arange(len(model.rest), device=model.rest.device).expand(2, -1)
        edges = torch.cat((model.edges.T, model.edges.T.flip(0), loops), dim=1)
        self.graph = MeshGraph.build(edges, len(model.rest))
        if not FusedOptimizer.supports(network):
            raise ValueError("Warp garment inference requires a width 96 depth 1 checkpoint.")
        self.fused = FusedOptimizer(network, self.graph, len(model.rest))
        self.dat = DATWorkspace(model, query_radius=config.query_radius, gamma=config.dat_gamma)
        self.max_log_scale = math.log(0.5 * self.dat.gamma * self.dat.query_radius)

    def inference_network(self):
        return self.fused

    def detect(self, reference):
        return ContactSnapshot(reference.clone(), self.detector.detect(reference, self.config.query_radius))

    def predict(self, positions, velocity, prev_vel, inertial_out, target_out):
        dt = self.model.config.dt
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = _INIT_MODES[self.config.initialization]
        gravity_step = self.model.config.gravity * (dt * dt)
        launch_qd(
            garment.predict,
            len(positions),
            [
                positions,
                velocity,
                prev_vel,
                float(dt * damping),
                float(dt),
                float(gravity_step),
                int(mode),
                inertial_out,
                target_out,
                self.graph.neighbors,
                self.graph.row_ptr,
                self.model.rest,
                self.model.vertex_mass,
                self.config.predictor_stretch or 0.0,
            ],
        )
