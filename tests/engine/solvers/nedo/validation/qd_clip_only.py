"""Opt in to Quadrants clipping in one forward-only garment process.

The driver adapter is limited to Quadrants 1.5.0. Keep it out of normal Eden
imports until allocation-free capture has a supported runtime interface.
"""

from contextlib import ExitStack
from unittest.mock import patch

import eden  # noqa: F401  # isort: skip
import torch
import warp as wp
from genesis.engine.state_change import untracked_launches
from quadrants.lang.stream import Stream

from eden.engine.solvers.nedo import standalone
from eden.engine.solvers.nedo.collision.qd_clip import clip
from eden.engine.solvers.nedo.collision.warp_dat import GarmentDAT
from eden.engine.solvers.nedo.warp_garment import _RecordedGraph
from tests.engine.solvers.nedo.validation.qd_bound import Bindings


class ClippedDAT(GarmentDAT):
    def __init__(self, workspace, pairs):
        super().__init__(workspace, pairs)
        self.bindings = Bindings()
        self.views = []
        w = self.workspace
        self.fixed = tuple(
            wp.to_torch(a) for a in (w._disp_wp, w._faces_wp, w._edges_wp, *self.ids, w._stats_wp, self.vt, self.ee)
        )
        self.fractions = wp.to_torch(w._fractions_wp).view(torch.int32)

    def _launch_clip(self, origin):
        args = (self.clip_threads, wp.to_torch(origin), *self.fixed, self.clip_threads, self.gamma, self.fractions)
        if torch.cuda.is_current_stream_capturing():
            self.views.append(args)
            self.bindings.launch(self.bindings.bind(clip, args))
        else:
            with untracked_launches():
                clip(*args, qd_stream=Stream(torch.cuda.current_stream().cuda_stream))


def main():
    capture = _RecordedGraph._capture_graph
    with ExitStack() as stack:

        def build(graph, *args):
            capture(graph, *args)
            dat = (graph.owner.joint if graph.joint else graph.solver).dat
            stack.callback(dat.bindings.close)
            if not dat.views:
                raise RuntimeError("The garment graph captured no Quadrants clipping calls")
            dat.bindings.upload()
            print(f"Quadrants clipping only, {len(dat.views)} calls, {len(dat.bindings.ops)} bindings", flush=True)

        stack.enter_context(patch("eden.engine.solvers.nedo.warp_garment.GarmentDAT", ClippedDAT))
        stack.enter_context(patch.object(_RecordedGraph, "_capture_graph", build))
        standalone.main()


if __name__ == "__main__":
    main()
