"""Compare CUDA contact operators on identical poses from a recorded rollout.

The forward displacement is the secant over a saved frame divided by its
step count. This deliberately stresses the projector with larger motions
than a typical learned iteration. Use full rollouts for throughput.
"""

import argparse
import json
from pathlib import Path

import eden  # isort: skip
import genesis as gs  # isort: skip
import numpy as np
import torch
import warp as wp

from eden.engine.solvers.nedo._warp.collision.counting import _k_bucket_prefix
from eden.engine.solvers.nedo._warp.warp_utils import stream_from_torch
from eden.engine.solvers.nedo.garment_compat import capture_bindings
from eden.engine.solvers.nedo.standalone import _morton_order, load_example
from tests.engine.solvers.nedo.validation.unfused_contacts import UnfusedDAT


@wp.kernel(enable_backward=False)
def _publish(summary: wp.array[wp.int64], vt: int, ee: int, rows_v: int, rows_e: int, status: wp.array[int]):
    fits = summary[0] <= wp.int64(vt) and summary[2] <= wp.int64(ee)
    fits = fits and summary[1] <= wp.int64(rows_v) and summary[3] <= wp.int64(rows_e)
    status[1] = wp.int32(not fits)
    status[4] = wp.int32(summary[0]) if fits else 0
    status[5] = wp.int32(summary[2]) if fits else 0


def _unfused_refresh(graph, x):
    engine = graph.engine
    summary = engine.run(x)
    wp.launch(
        _publish,
        1,
        inputs=[
            wp.from_torch(summary),
            len(graph.pairs.vertex_ids),
            len(graph.pairs.edge_a),
            engine.vt_cap,
            engine.ee_cap,
            graph.status_wp,
        ],
    )
    graph.snapshot.reference.copy_(x)
    wp.launch(
        _k_bucket_prefix,
        1,
        block_dim=32,
        inputs=[wp.from_torch(engine.scalars), wp.from_torch(engine.bcur), wp.from_torch(graph.bucket_ends)],
    )
    engine.scatter(graph.pairs.tensors(), status=graph.status)


def _time_us(launch, stream, warp_stream):
    launch()
    capture = torch.cuda.CUDAGraph()
    with capture_bindings() as bindings, torch.cuda.graph(capture, stream=stream):
        wp.capture_begin(stream=warp_stream, external=True)
        try:
            launch()
        finally:
            # Retain Warp's resources for the duration of graph replay.
            warp_graph = wp.capture_end(stream=warp_stream)
    for _ in range(10):
        capture.replay()
    samples = []
    repeats = 200
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            capture.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    del warp_graph, bindings
    return float(np.median(samples))


def _pairs(graph):
    v, f, a, b = graph.pairs.tensors()
    nv, ne = graph.pair_counts.tolist()
    return [torch.sort(u[:n].long() * 2**32 + w[:n]).values for u, w, n in ((v, f, nv), (a, b, ne))]


@torch.no_grad()
def benchmark(args):
    example = load_example(args.config, args.assets)
    simulation, inverse = _morton_order(example)
    scene, _, motion = simulation.build(args.weights, warp_contacts=True)
    solver, owner, graph = motion.warp.operators, motion.warp.owner, motion.warp.graph
    projector = owner.joint.dat if owner else solver.dat
    unfused = UnfusedDAT(projector.workspace, graph.pairs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    ws = stream_from_torch(stream)
    with np.load(args.reference) as data:
        np.testing.assert_array_equal(data["faces"], example.mesh.faces)
        np.testing.assert_array_equal(data["body_faces"], example.body_faces)
        cloth, body, steps = data["positions"], data["body_positions"], data["saved_steps"]
    if len(steps) < 4 or np.any(np.diff(steps) <= 0):
        raise ValueError("Provide at least four increasing saved frames.")
    order = np.argsort(inverse)

    def pose(index):
        current = torch.tensor(cloth[index, order], device="cuda")
        if owner:
            current = torch.cat([current, torch.tensor(body[index], device="cuda")[owner.surf_ids]])
        return current

    with torch.cuda.stream(stream), wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
        x = graph.x_curr if owner else graph.state.candidate
        out = torch.empty_like(x)
        flag = torch.empty(1, device="cuda", dtype=torch.int32)
        for i in sorted({1, len(steps) // 2, len(steps) - 2}):
            x.copy_(pose(i))
            y = torch.lerp(x, pose(i + 1), 1.0 / int(steps[i + 1] - steps[i]))
            ref_detect = _time_us(lambda: _unfused_refresh(graph, x), stream, ws)
            if graph.status[1].item():
                raise RuntimeError("Reference detector exceeded capacity.")
            expected = _pairs(graph)
            detect = _time_us(graph.refresh, stream, ws)
            if graph.status[6].item():
                raise RuntimeError("Warp detector exceeded capacity.")
            for a, b in zip(expected, _pairs(graph), strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

            def project(dat, proposal=y):
                dat.project(
                    graph.snapshot, proposal, x, pair_counts=graph.pair_counts, positions_out=out, refresh_out=flag
                )

            ref_time = _time_us(lambda: project(unfused), stream, ws)
            projected, refresh = out.clone(), flag.clone()
            elapsed = _time_us(lambda: project(projector), stream, ws)
            torch.testing.assert_close(refresh, flag)
            torch.testing.assert_close(projected, out, atol=1e-7, rtol=0)
            row = {
                "scene": args.config.stem,
                "step": int(steps[i]),
                "pair_counts": graph.pair_counts.tolist(),
                "same_pairs": True,
                "refresh_us": [ref_detect, detect],
                "project_us": [ref_time, elapsed],
                "max_abs_m": float((projected - out).abs().max()),
            }
            print(json.dumps(row, allow_nan=False), flush=True)

    scene.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "weights", "reference"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    eden.init(backend=gs.cuda)
    try:
        benchmark(parser.parse_args())
    finally:
        gs.destroy()
