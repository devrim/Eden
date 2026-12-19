"""Compare CUDA contact operators on identical poses from an original NeDO rollout.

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
from nedo.solver.deformable_body import _DeformableBodyGraph
from nedo.solver.graph import IterationGraph
from nedo.state import Control
from nedo.warp_utils import stream_from_torch

from eden.engine.solvers.nedo.standalone import _morton_order, load_example
from eden.engine.solvers.nedo.warp_garment import _build


def _time_us(launch, stream, warp_stream):
    launch()
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=stream):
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
    del warp_graph
    return float(np.median(samples))


def _pairs(graph):
    v, f, a, b = graph.pairs.tensors()
    nv, ne = graph.pair_counts.tolist()
    return [torch.sort(u[:n].long() * 2**32 + w[:n]).values for u, w, n in ((v, f, nv), (a, b, ne))]


@torch.no_grad()
def benchmark(args):
    example = load_example(args.config, args.assets)
    simulation, inverse = _morton_order(example)
    control = Control(*(torch.tensor(example.body_at(t), device="cuda", dtype=torch.float32) for t in (0, example.dt)))
    solver, owner, graph = _build(simulation, args.weights, control)
    projector = owner.joint.dat if owner else solver.dat
    base = _DeformableBodyGraph if owner else IterationGraph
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
            ref_detect = _time_us(lambda: base.refresh(graph), stream, ws)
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

            ref_time = _time_us(lambda: project(projector.workspace), stream, ws)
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
