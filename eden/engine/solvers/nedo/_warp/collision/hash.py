# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
from dataclasses import dataclass

from eden.engine.solvers.nedo._warp.collision.counting import CountingEngine


@dataclass
class _Pool:
    capacity: int
    limit: None = None


class GridQuery:
    """Persistent counting grid with cached topology filters."""

    def __init__(self, detector, positions, radius, epsilon, capacities, *, capture=False):
        model = detector.model
        self.positions = positions.clone()
        self.radius, self.epsilon = radius, epsilon
        vt = max(capacities[0], min(max(len(positions) * 64, 131072), 4194304))
        ee = max(capacities[1], min(max(len(model.edges) * 64, 262144), 8388608))
        self.capacities = (vt, ee)
        self.vt, self.ee = _Pool(vt), _Pool(ee)
        self.counting = CountingEngine(
            positions,
            model.faces,
            model.edges,
            model.vertex_triangle_filter,
            model.edge_edge_filter,
            radius,
            epsilon,
            self.capacities,
            getattr(model, "cloth_counts", None),
            cached_filters=detector.filters,
        )
        detector.filters = self.counting.vt_flt, self.counting.ee_flt

    def calculate(self):
        self.summary = self.counting.run(self.positions)


class Detector:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.filters = None
        self.captured_query = None

    def detect(self, positions, radius):
        capacities = self.config.grid_row_reserve or (0, 0)
        while True:
            q = GridQuery(self, positions, radius, self.config.edge_eps, capacities)
            vt, v_cap, ee, e_cap = q.counting.run(positions).tolist()
            if v_cap <= q.vt.capacity and e_cap <= q.ee.capacity:
                self.captured_query = q
                return q.counting.pairs(vt, ee)
            capacities = max(v_cap, q.vt.capacity), max(e_cap, q.ee.capacity)
