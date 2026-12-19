"""Optional recorded garment backend using NeDO's Warp operator library."""

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml
from nedo.collision.counting import _bucket_prefix_impl, _k_scatter_bucketed
from nedo.config import Material, PhysicsConfig, SolverConfig, inference_weights, load_checkpoint, resolve_device
from nedo.energy import StitchEnergy, scalar_terms
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.scene import attachment_targets
from nedo.solver.deformable_body import DeformableBody, DeformableBodyConfig, _DeformableBodyGraph
from nedo.solver.graph import IterationGraph
from nedo.solver.solver import Solver
from nedo.state import Control, State
from nedo.warp_utils import from_torch, stream_from_torch

from eden.engine.solvers.nedo.collision.warp_dat import GarmentDAT


@wp.kernel(enable_backward=False)
def _begin(status: wp.array[int], limit: int):
    status[0] = 0
    status[1] = 0
    status[2] = limit
    status[3] = 0


@wp.func
def _publish(summary: wp.array[wp.int64], vt: int, ee: int, rows_v: int, rows_e: int, status: wp.array[int]):
    # Fail closed. Publish zero lengths on overflow so even a later iteration
    # of the same unrolled graph cannot read past the end of either buffer.
    if (
        summary[0] > wp.int64(vt)
        or summary[2] > wp.int64(ee)
        or summary[1] > wp.int64(rows_v)
        or summary[3] > wp.int64(rows_e)
    ):
        status[6] = 1
        status[4] = 0
        status[5] = 0
    else:
        status[4] = wp.int32(summary[0])
        status[5] = wp.int32(summary[2])
        status[3] = 1
        if status.shape[0] > 7:
            status[7] += 1


@wp.kernel(enable_backward=False)
def _snapshot(
    x: wp.array[wp.vec3],
    reference: wp.array[wp.vec3],
    summary: wp.array[wp.int64],
    vt: int,
    ee: int,
    rows_v: int,
    rows_e: int,
    status: wp.array[int],
    histogram: wp.array[int],
    cursors: wp.array[int],
    ends: wp.array[int],
):
    i = wp.tid()
    reference[i] = x[i]
    if i == 0:
        _publish(summary, vt, ee, rows_v, rows_e, status)
        _bucket_prefix_impl(i, histogram, cursors, ends)


class _RecordedGraph:
    """Use NeDO's gradient and learned-update operators with a fixed CUDA schedule."""

    def refresh(self):
        engine = self.query.counting
        x = self.x_curr if self.joint else self.state.candidate
        summary = engine.run(x)
        v, f, a, b = self.pairs.tensors()
        # One launch publishes the pair lengths, computes the distance-bin
        # offsets and records the exact positions used by the counting grid.
        wp.launch(
            _snapshot,
            len(x),
            inputs=[
                from_torch(x, dtype=wp.vec3),
                from_torch(self.snapshot.reference, dtype=wp.vec3),
                from_torch(summary),
                len(v),
                len(a),
                engine.vt_cap,
                engine.ee_cap,
                self.status_wp,
                from_torch(engine.scalars),
                from_torch(engine.bcur),
                self.bucket_ends_wp,
            ],
        )
        wp.launch(
            _k_scatter_bucketed,
            engine.narrow_threads,
            block_dim=256,
            inputs=[
                1,
                self.status_wp,
                0,
                0,
                from_torch(engine.bcur),
                from_torch(engine.vt_osrc),
                from_torch(engine.vt_odst),
                from_torch(engine.ee_osrc),
                from_torch(engine.ee_odst),
                from_torch(v),
                from_torch(f),
                from_torch(a),
                from_torch(b),
                from_torch(engine._empty_i32),
                0,
            ],
        )

    def _capture_graph(self, *args):
        if not self.prepare_in_graph or self.query.counting is None:
            raise ValueError("Warp garments require graph-compatible counting contact.")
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
        if self.last_status[6] or self.last_status[1] or self.last_status[0] != self.solver.config.iterations:
            raise RuntimeError(f"Incomplete Warp contact step or capacity exceeded. Status {self.last_status}")


class _Prescribed(_RecordedGraph, IterationGraph):
    joint = False

    def read(self, control, measure):
        terms = {}
        if measure:
            # Energies use the previous position, so complete the velocity
            # update only after the diagnostic pass on these frames.
            s = self.state
            _, energies = self.energy.evaluate(
                s.candidate,
                s.inertial,
                s.positions,
                self.body,
                cloth_pairs=self.active_pairs(),
                body_stiffness=None,
                cloth_stiffness=None,
            )
            terms = scalar_terms(energies)
            with wp.ScopedStream(stream_from_torch(torch.cuda.current_stream())):
                self._launch_finish()
        return self.state.positions, control.body_next, terms


class _Coupled(_RecordedGraph, _DeformableBodyGraph):
    joint = True

    def read(self, control, measure):
        owner = self.owner
        owner.body_surf.copy_(self.x_prev[owner.nv :])
        owner._sync_full_positions(control.body_next)
        if measure:
            owner._compute_metrics(control.body_current, control.body_next, self.last_status[7] - self.detections)
        self.detections = self.last_status[7]
        return self.cloth_prev, owner.positions, {}


def _build(example, weights, control):
    device = resolve_device()
    plan = example.plan
    cfg = SolverConfig(**plan["solver"])
    if plan.get("deformable_body") is not None and plan["deformable_body"] is not False:
        # A joint query also sees cloth against the body. Reserve roughly
        # twice the counting grid's per-vertex allowance before capture.
        vertices = len(example.start) + len(control.body_current)
        reserve = 1 << (128 * vertices - 1).bit_length()
        vt, ee = cfg.grid_row_reserve or (0, 0)
        cfg = replace(cfg, grid_row_reserve=(max(vt, reserve), max(ee, 2 * reserve)))
    tensors = example.garment

    def tensor(value, dtype=torch.float32):
        return torch.as_tensor(np.array(value, copy=True), dtype=dtype, device=device)

    net = inference_weights(load_checkpoint(Path(weights)))
    network = LearnedOptimizer(**net["config"]["network"]).to(device).eval()
    network.load_state_dict(net["network"])
    mesh = example.mesh
    stitches = tensor(tensors.get("stitch_indices", np.empty((0, 3))), torch.long)
    ratios = tensor(tensors.get("stitch_ratio", []))
    model = ModelBuilder(tensor(mesh.positions), tensor(mesh.faces, torch.long), stitches=(stitches, ratios)).build(
        Material(**plan["material"]), PhysicsConfig(**plan["physics"]), filter_rings=cfg.filter_rings
    )
    faces = tensor(example.collision_faces if example.collision_faces is not None else example.body_faces, torch.long)
    solver = Solver(model, network, faces, config=cfg)
    # The captured predictor handles step one as well. Initialize at rest
    # in the animation's first pose without projecting that step twice.
    start = tensor(example.start)
    state = State(
        start,
        tensor(mesh.velocity),
        history=network.initial_history(start[None]),
        candidate=start.clone(),
        inertial=start.clone(),
    )
    attachments = None
    stiffness = plan.get("attachment_stiffness", 0.0)
    if len(stitches) or stiffness:
        ids = tensor(tensors["cloth_vertex_ids"] if stiffness else [], torch.long)
        solver.energy = StitchEnergy(solver.energy, stitches, ratios, plan.get("stitch_stiffness", 0.0), ids, stiffness)
        if stiffness:
            attachments = (
                tensor(tensors["body_vertex_ids"], torch.long),
                tensor(tensors["barycentric"]),
                tensor(tensors["local_offset"]),
            )
    owner = None
    if plan.get("deformable_body") is not None and plan["deformable_body"] is not False:
        owner = DeformableBody(
            solver,
            control.body_current,
            faces,
            DeformableBodyConfig(**plan["deformable_body"]),
            (lambda x: attachment_targets(x, *attachments)) if attachments else None,
            attachments=attachments,
        )
        if attachments and owner._att_surf_ids_wp is None:
            raise ValueError("Attachments require active body triangles.")
        owner.body_history = network.initial_history(owner.body_surf[None])
        owner.joint.detect(owner.joint.pack(start, owner.body_surf))
        graph = _Coupled(owner, state, control)
    else:
        if attachments:
            raise ValueError("Warp attachments require a deformable body.")
        state.collision_snapshot = solver.detect(start)
        state.body_contact = solver.body_query.allocate_planes(len(start), device)
        graph = _Prescribed(solver, state, control, body_stiffness=None, cloth_stiffness=None)
    return solver, owner, graph


def _metrics(solver, owner, step, x, body, terms, elapsed):
    ratio = solver.model.edge_ratios(x)
    row = {
        "step": step,
        "time": step * solver.model.config.dt,
        "seconds": elapsed,
        "edge_p99": float(torch.quantile(ratio, 0.99)),
        "edge_max": float(ratio.max()),
        "bad_edge_fraction": float((ratio > 4).float().mean()),
        "energy": terms,
    }
    query = solver.body_query
    if query is not None:
        planes = query.allocate_planes(len(x), x.device)
        query.query_into(
            x,
            body,
            body,
            planes,
            max_dist=1e8,
            cull_radius=0.001 if query.all_closed else 0.0,
            prev_faces=None,
            refit=True,
        )
        gap = ((x[:, None] - planes.collision_points) * planes.collision_normals).sum(-1)
        row["body_max_depth_mm"] = float((-gap).clamp_min(0).max() * 1000)
    if owner:
        row.update(owner.metrics)
    return row


@torch.no_grad()
def run(example, simulation, inverse, weights, output, count, saved):
    output = Path(output)
    device = resolve_device()
    stride = example.plan["check_stride"]
    if not np.isfinite(example.body_at.frames).all():
        raise ValueError("Recorded motion contains non-finite body targets.")
    frames = torch.as_tensor(example.body_at.frames, device=device, dtype=torch.float32)
    body = frames[0]
    order = torch.as_tensor(inverse, device=device)
    positions = torch.empty((len(saved), len(example.start), 3), dtype=torch.float32, pin_memory=True)
    bodies = torch.empty((len(saved), *body.shape), dtype=torch.float32, pin_memory=True)
    positions[0].copy_(torch.as_tensor(np.array(example.start)))
    bodies[0].copy_(body)
    index = 1
    started = time.monotonic()
    with (output / "metrics.jsonl").open("w") as log:
        for step in range(1, count + 1):
            offset = (step - 1) % 64
            if not offset:
                times = np.arange(step, min(count + 1, step + 64)) * example.dt
                targets = example.body_at.sample_batch(times, frames)
            control = Control(body, targets[offset])
            body = control.body_next
            if step == 1:
                solver, owner, graph = _build(simulation, weights, control)
            measure = step % stride == 0 or step == count
            graph.advance(control, measure)
            if step != saved[index] and not measure:
                continue
            graph.check()
            cloth, actual, terms = graph.read(control, measure)
            if step == saved[index]:
                positions[index].copy_(cloth[order], non_blocking=True)
                bodies[index].copy_(actual, non_blocking=True)
                index += 1
            if measure:
                row = _metrics(solver, owner, step, cloth, actual, terms, time.monotonic() - started)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
    torch.cuda.current_stream().synchronize()
    elapsed = time.monotonic() - started
    positions = positions.numpy()
    bodies = bodies.numpy()
    if not np.isfinite(positions).all() or not np.isfinite(bodies).all():
        raise FloatingPointError("Non-finite saved frame in Warp garment rollout.")
    result = {
        "steps": count,
        "total_steps": example.steps,
        "status": "complete",
        "seconds": elapsed,
        "iterations": solver.config.iterations,
        "checkpoint": str(weights),
        "morton": True,
        "network_backend": "nedo-triton",
        "precision": "fp16",
        "grid_row_reserve": solver.config.grid_row_reserve,
        "deformable_body": example.plan.get("deformable_body", False),
        "warp_contacts": True,
        "collision_backend": "counting",
        "cuda_graph": True,
        "dat": True,
        "reuse_contacts": True,
    }
    np.savez(
        output / "rollout.npz",
        positions=positions,
        body_positions=bodies,
        faces=example.mesh.faces,
        body_faces=example.body_faces,
        component_id=example.components,
        saved_steps=saved,
        times=saved * example.dt,
        dt=example.dt * example.plan["save_stride"],
        metadata_json=json.dumps(result),
    )
    (output / "plan.yaml").write_text(yaml.safe_dump(example.plan))
    (output / "result.json").write_text(json.dumps(result, indent=2))
