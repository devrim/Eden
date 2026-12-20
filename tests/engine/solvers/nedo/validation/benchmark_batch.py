"""Compare heterogeneous NeDO stepping against one independent Genesis scene per environment."""

import argparse
import json
import statistics
import tempfile
import time
from contextlib import ExitStack, nullcontext
from functools import partial
from pathlib import Path

import eden  # isort: skip
import genesis as gs
import torch

from eden.engine.solvers.nedo import NedoBatch
from eden.engine.solvers.nedo.collision.self_contact import without_fast_math
from tests.engine.solvers.nedo.rigid_examples import build_rigid_example


def _scene(name, directory, network, count):
    return build_rigid_example(
        name, directory, n_envs=count, options={"precision": "fp32", "network_backend": network}
    )[0]


def _shift(scene, env, local=None):
    solver = scene.nedo_solver
    ids = None if local is None else [local]
    pos, _ = solver.get_bodies_pose(envs_idx=ids)
    # Shift the last body only. Each lane has a different initial condition.
    pos[..., -1, 0] += 0.0005 * (env % 17 - 8)
    solver.set_bodies_pose(pos=pos, envs_idx=ids)


def _time(step, count):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(count):
        step()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def _errors(x, ref):
    distances = torch.linalg.vector_norm(x.double() - ref.double(), dim=-1)
    return {"rms": distances.square().mean().sqrt().item(), "max": distances.max().item()}


def _accuracy(batch, singles, steps):
    # Time the simulation separately from these per-step reads.
    trajectories = []
    for i in range(steps + 1):
        if i:
            batch.step()
            for scene in singles:
                scene.step(update_visualizer=False)
        solvers = [scene.nedo_solver for scene in singles]
        poses = [solver.get_bodies_pose() for solver in solvers]
        trajectories.append(
            (
                batch.get_particles_pos(),
                *batch.get_bodies_pose(),
                torch.cat([solver.get_particles_pos() for solver in solvers]),
                torch.cat([p for p, _ in poses]),
                torch.cat([q for _, q in poses]),
            )
        )
    particles, bodies, q, p_ref, b_ref, q_ref = (torch.stack(column) for column in zip(*trajectories, strict=True))
    for actual, reference in ((particles, p_ref), (bodies, b_ref), (q, q_ref)):
        if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
            raise FloatingPointError("Non-finite trajectory")
        torch.testing.assert_close(actual[0], reference[0], atol=0, rtol=0)
    # Align quaternion signs so q and -q compare as the same orientation.
    q_ref = torch.where((q * q_ref).sum(-1, keepdim=True) < 0, -q_ref, q_ref)
    results = {}
    for env, key in enumerate(batch.layouts):
        p = slice(*batch.particle_offsets[env : env + 2])
        b = slice(*batch.body_offsets[env : env + 2])
        results[env] = {
            "layout": key,
            "particles_m": _errors(particles[:, p], p_ref[:, p]),
            "bodies_m": _errors(bodies[:, b], b_ref[:, b]),
            "quaternion_l2": _errors(q[:, b], q_ref[:, b]),
        }
    return results


def benchmark(directory, lanes, steps, repeats, network):
    factories = {key: partial(_scene, key, directory, network) for key in ("box_on_soft", "cloth_on_boxes")}
    layouts = tuple(factories) * lanes
    with ExitStack() as stack:
        batch = stack.enter_context(NedoBatch(layouts, factories))
        singles = []
        for env, name in enumerate(layouts):
            member, local = batch.locate(env)
            _shift(member, env, local)
            scene = factories[name](0)
            stack.callback(scene.destroy)
            _shift(scene, env)
            singles.append(scene)
        checkpoint = batch.get_state()
        starts = [scene.get_state() for scene in singles]

        def step_single():
            for scene in singles:
                scene.step(update_visualizer=False)

        def restore():
            batch.reset(state=checkpoint)
            for scene, state in zip(singles, starts, strict=True):
                scene.reset(state=state)

        for _ in range(5):
            step_single()
            batch.step()
        restore()
        errors = _accuracy(batch, singles, steps)
        print("accuracy", json.dumps(errors), flush=True)
        samples = {"batch": [], "independent": []}
        methods = (("batch", batch.step), ("independent", step_single))
        for i in range(repeats):
            restore()
            for name, advance in methods[:: 1 if i % 2 == 0 else -1]:
                elapsed = _time(advance, steps)
                samples[name].append(len(layouts) * steps / elapsed)
                print(name, i, samples[name][-1], flush=True)
        rates = {key: statistics.median(values) for key, values in samples.items()}
        return {
            "device": torch.cuda.get_device_name(),
            "layouts": layouts,
            "steps": steps,
            "dt": batch.dt,
            "particle_offsets": batch.particle_offsets,
            "body_offsets": batch.body_offsets,
            "errors": errors,
            "samples_env_steps_s": samples,
            "median_env_steps_s": rates,
            "speedup": rates["batch"] / rates["independent"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lanes", type=int, default=4, help="Number of instances of each layout")
    parser.add_argument("--network", choices=("triton", "quadrants"), default="quadrants")
    parser.add_argument("--strict", action="store_true", help="Compile Quadrants kernels without fast math")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if min(args.lanes, args.steps, args.repeats) < 1:
        parser.error("Use positive lanes, steps and repeats.")
    eden.init(backend=gs.cuda)
    try:
        with tempfile.TemporaryDirectory() as directory, without_fast_math() if args.strict else nullcontext():
            result = benchmark(Path(directory), args.lanes, args.steps, args.repeats, args.network)
            result.update(network=args.network, strict=args.strict, precision="fp32")
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        gs.destroy()
