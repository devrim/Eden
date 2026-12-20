# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
from eden.engine.solvers.nedo._warp.collision.counting import CountingEngine


class Detector:
    """Size the counting grid at the first pose and retain it for graph replay."""

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.engine = None

    def detect(self, positions, radius):
        model = self.model
        vt, ee = self.config.grid_row_reserve or (0, 0)
        vt = max(vt, min(max(len(positions) * 64, 131072), 4194304))
        ee = max(ee, min(max(len(model.edges) * 64, 262144), 8388608))
        filters = None
        while True:
            engine = CountingEngine(
                positions,
                model.faces,
                model.edges,
                model.vertex_triangle_filter,
                model.edge_edge_filter,
                radius,
                self.config.edge_eps,
                (vt, ee),
                getattr(model, "cloth_counts", None),
                cached_filters=filters,
            )
            nvt, required_vt, nee, required_ee = engine.run(positions).tolist()
            if required_vt <= vt and required_ee <= ee:
                self.engine = engine
                return engine.pairs(nvt, nee)
            filters = engine.vt_flt, engine.ee_flt
            vt, ee = max(vt, required_vt), max(ee, required_ee)
            del engine
