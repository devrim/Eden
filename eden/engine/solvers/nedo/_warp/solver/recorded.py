# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
"""Contact storage and capture shared by prescribed and coupled garment graphs."""

import torch
import triton
import warp as wp

from eden.engine.solvers.nedo import garment_kernels as garment
from eden.engine.solvers.nedo._warp.state import ContactPairs, ContactSnapshot
from eden.engine.solvers.nedo._warp.warp_utils import stream_from_torch
from eden.engine.solvers.nedo.collision.warp_dat import GarmentDAT
from eden.engine.solvers.nedo.garment_compat import capture_bindings, launch_qd

# The coupled graph appends a detection count to the common status buffer.
ITER, REFRESH, LIMIT, UPDATED, VT_COUNT, EE_COUNT, OVERFLOW, DETECTIONS = range(8)


@wp.kernel(enable_backward=False)
def _begin(status: wp.array[int], limit: int):
    status[ITER] = 0
    status[REFRESH] = 0
    status[LIMIT] = limit
    status[UPDATED] = 0


@wp.kernel(enable_backward=False)
def _predictor_init(
    refresh: wp.array[int], remaining: wp.array[int], status: wp.array[int], cond: wp.array[int], max_extra: int
):
    remaining[0] = max_extra
    cond[0] = wp.int32(refresh[0] != 0 and max_extra > 0 and status[REFRESH] == 0)


@wp.kernel(enable_backward=False)
def _predictor_advance(refresh: wp.array[int], remaining: wp.array[int], status: wp.array[int], cond: wp.array[int]):
    remaining[0] -= 1
    cond[0] = wp.int32(refresh[0] != 0 and remaining[0] > 0 and status[REFRESH] == 0)


class RecordedGraph:
    """Capture a fixed schedule with a persistent counting grid and contact snapshot."""

    def _init_contacts(self, detector, snapshot, radius):
        self.engine = detector.engine
        if self.engine is None or not self.solver.config.reuse_contacts:
            raise ValueError("Warp garments require graph-compatible counting contact.")
        device = snapshot.reference.device
        raw = snapshot.contacts
        vt_reserve, ee_reserve = self.solver.config.graph_pair_reserve or (0, 0)
        headroom = 4
        vt_cap = max(headroom * triton.next_power_of_2(max(len(raw.vertex_ids), 1)), 131072, vt_reserve)
        ee_cap = max(headroom * triton.next_power_of_2(max(len(raw.edge_a), 1)), 262144, ee_reserve)
        self.bucket_ends = torch.zeros(32, dtype=torch.int32, device=device)
        self.pairs = ContactPairs(
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            bucket_ends=self.bucket_ends,
            bucket_radius=float(radius),
        )
        self.snapshot = ContactSnapshot(snapshot.reference.clone(), self.pairs)
        self.snapshot_source = None

        self.status = torch.zeros(DETECTIONS + int(self.joint), dtype=torch.int32, device=device)
        self.pair_counts = self.status[VT_COUNT : EE_COUNT + 1]
        self.condition = torch.ones(1, dtype=torch.int32, device=device)
        self.no_refresh = torch.zeros_like(self.condition)

        self.finish_flag = torch.zeros_like(self.condition)
        self.status_wp = wp.from_torch(self.status)
        self.last_status = [0] * len(self.status)

    def _init_predictor(self):
        self.pred_remaining = torch.zeros_like(self.condition)
        self.pred_cond = torch.zeros_like(self.condition)
        self.pred_remaining_wp = wp.from_torch(self.pred_remaining)
        self.pred_cond_wp = wp.from_torch(self.pred_cond)

    def load_snapshot(self, snapshot):
        if snapshot is self.snapshot_source:
            return
        contacts = snapshot.contacts
        self.snapshot.reference.copy_(snapshot.reference)
        for dst, src in zip(self.pairs.tensors(), contacts.tensors(), strict=True):
            dst[: len(src)].copy_(src)
        self.status[VT_COUNT].fill_(len(contacts.vertex_ids))
        self.status[EE_COUNT].fill_(len(contacts.edge_a))
        if contacts.bucket_ends is not None and contacts.bucket_radius == self.pairs.bucket_radius:
            self.bucket_ends.copy_(contacts.bucket_ends)
        else:
            self.bucket_ends[:16].fill_(len(contacts.vertex_ids))
            self.bucket_ends[16:].fill_(len(contacts.edge_a))
        self.snapshot_source = snapshot

    def refresh(self):
        engine = self.engine
        x = self.x_curr if self.joint else self.state.candidate
        summary = engine.run(x)
        v, f, a, b = self.pairs.tensors()
        # One launch publishes the pair lengths, computes the distance-bin
        # offsets and records the exact positions used by the counting grid.
        launch_qd(
            garment.snapshot,
            len(x),
            [
                x,
                self.snapshot.reference,
                summary,
                len(v),
                len(a),
                engine.vt_cap,
                engine.ee_cap,
                self.status,
                engine.scalars,
                engine.bcur,
                self.bucket_ends,
            ],
        )
        engine.scatter((v, f, a, b), status=self.status)

    def _capture_graph(self, *args):
        contact = self.owner.joint if self.joint else self.solver
        contact.dat = GarmentDAT(contact.dat, self.pairs)
        self.load(*args)
        stream = torch.cuda.Stream(device=self.status.device)
        stream.wait_stream(torch.cuda.current_stream())
        ws = stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
            if not self.joint:
                self.refit_body()
            self.prepare()
            if self.joint or self.pred_target is not None:
                self._predictor_step()
            self.iteration()
            self.refresh()
            self._launch_finish()
            wp.launch(_begin, 1, inputs=[self.status_wp, self.solver.config.iterations])
        torch.cuda.current_stream().wait_stream(stream)
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (
            capture_bindings() as bindings,
            torch.cuda.graph(self.graph, stream=stream),
            torch.cuda.use_mem_pool(self.pool),
            wp.ScopedStream(ws, sync_enter=False, sync_exit=False),
        ):
            wp.capture_begin(stream=ws, external=True)
            try:
                n = self.solver.config.iterations
                wp.launch(_begin, 1, inputs=[self.status_wp, n])
                if not self.joint:
                    self.refit_body()
                self.prepare()
                for _ in range(n):
                    self.iteration()
                self._launch_finish()
            finally:
                self.wp_graph = wp.capture_end(stream=ws)
        self._qd_bindings = bindings
        self.snapshot_source = None
        self.status.zero_()
        self.load(*args)
        self.finish_flag.fill_(1)
        self.detections = 0

    def advance(self, control, measure):
        self.load_controls(control)
        if measure and not self.joint:
            self.finish_flag.zero_()
        self.graph.replay()
        if measure and not self.joint:
            self.finish_flag.fill_(1)

    def check(self):
        self.last_status = self.status.tolist()
        if (
            self.last_status[OVERFLOW]
            or self.last_status[REFRESH]
            or self.last_status[ITER] != self.solver.config.iterations
        ):
            raise RuntimeError(f"Incomplete Warp contact step or capacity exceeded. Status {self.last_status}")
