"""Run one of the Newton PR 8 examples or its Eden counterpart. Five 300 Hz substeps per sample."""

import argparse
import importlib
import json
import time
from pathlib import Path

import eden
import numpy as np
import torch

FRAMES = {"cloth_hang": 120, "cloth_sphere": 180, "box_on_soft": 150}


def reference(name, precision):
    import warp as wp
    import newton.viewer

    wp.init()
    wp.set_device("cuda:0")
    example = importlib.import_module(f"newton_neural.examples.example_nedo_{name}")
    scene = example.Example(newton.viewer.ViewerNull(), argparse.Namespace())
    assert str(scene.solver.precision.value) == precision
    print("Solver precision", scene.solver.precision, "compile", scene.solver.compiled)
    assert scene.substeps == 5 and scene.frame == 1 and scene.graph is not None
    model = scene.model
    points = wp.to_torch(scene.state_0.particle_q)
    body = wp.to_torch(scene.state_0.body_q) if name == "box_on_soft" else None
    initial_body = model.body_q.numpy() if body is not None else None
    return scene.step, points, body, model.particle_q.numpy(), initial_body, model.tri_indices.numpy(), scene.test_final


def native(name, precision, root):
    import genesis as gs
    from genesis.utils.misc import qd_to_torch
    from tests.engine.solvers.nedo.recorded_scenes import build_scene, nedo_step_untracked
    from tests.engine.solvers.nedo.rigid_examples import build_rigid_example

    eden.init(backend=gs.cuda)
    opts = dict(
        checkpoint=str(root / "nedo_deformable.pt"),
        rigid_checkpoint=str(root / "nedo_rigid.pt"),
        network_backend="triton",
        precision=precision,
    )
    if name == "box_on_soft":
        opts["rigid_single_body_gemv"] = True
        scene, _, _ = build_rigid_example(name, Path.cwd(), options=opts)
    else:
        scene = build_scene(name, **opts)
    solver = scene.nedo_solver
    points = qd_to_torch(solver.nedo_state.particles.pos, copy=False)[:, 0]
    body = qd_to_torch(solver.nedo_bodies.q, copy=False)[:, 0] if name == "box_on_soft" else None
    initial = points.cpu().numpy().copy()
    initial_body = body.cpu().numpy().copy() if body is not None else None

    def frame():
        for _ in range(5):
            nedo_step_untracked(scene)

    def check():
        solver.update_errno()
        solver.check_errno()
        p = points.cpu().numpy()
        assert np.isfinite(solver.nedo_state.particles.vel.to_numpy()).all()
        if name == "box_on_soft":
            v = solver.nedo_bodies.vel.to_numpy()[0, 0]
            assert np.isfinite(v).all()
            height, speed = body[0, 2].item(), float(abs(v[:3]).max())
            assert 0.09 < height < 0.14 and speed < 0.1
            return dict(box_z=height, max_abs_linear_velocity=speed)
        if name == "cloth_sphere":
            radius = np.linalg.norm(p - [0, 0, 0.22], axis=1).min()
            z = float(p[len(p) // 2, 2])
            assert radius > 0.175 and p[:, 2].min() > -0.005 and z > 0.395
            return dict(min_radius=float(radius), middle_z=z, lowest=float(p[:, 2].min()))
        held = initial[:, 0] == 0
        reach = float(np.hypot(p[:, 0], p[:, 2] - 1.2).max())
        assert held.any() and np.array_equal(p[held], initial[held])
        assert reach < 1.1 * 0.64 and p[:, 2].min() < 0.88
        return dict(reach=reach, lowest=float(p[:, 2].min()), pins=int(held.sum()))

    frame()
    return frame, points, body, initial, initial_body, None, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=FRAMES)
    parser.add_argument("backend", choices=["reference", "native"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--precision", default="tf32")
    args = parser.parse_args()
    root = Path(importlib.util.find_spec("newton_neural").origin).parent / "_src/nedo/weights"
    if args.backend == "native":
        case = native(args.scene, args.precision, root)
    else:
        case = reference(args.scene, args.precision)
    step, points, body, initial, initial_body, faces, check = case
    n = FRAMES[args.scene]
    frames = torch.empty((n + 1, *points.shape), device=points.device)
    bodies = torch.empty((n + 1, 0 if body is None else len(body), 7), device=points.device)
    frames[0] = torch.as_tensor(initial, device=points.device)
    if body is not None:
        bodies[0] = torch.as_tensor(initial_body, device=points.device)
    times = []
    start = time.perf_counter()  # Replaced at the end of warmup.
    for i in range(1, n + 1):
        if i > 1:
            step()
        frames[i].copy_(points)
        if body is not None:
            bodies[i].copy_(body)
        if i % 15 == 0:
            torch.cuda.synchronize()
            end = time.perf_counter()
            if i > 15:
                times.append(end - start)
            start = end
    stats = dict(
        scene=args.scene,
        backend=args.backend,
        gpu=torch.cuda.get_device_name(),
        steps=n * 5,
        warmup=75,
        seconds_per_75_steps=times,
        steps_per_second=(n - 15) * 5 / sum(times),
    )
    print(json.dumps(stats))
    data = dict(positions=frames.cpu().numpy(), poses=bodies.cpu().numpy(), times=np.arange(n + 1) / 60)
    if faces is not None:
        data["faces"] = faces
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError("Nonfinite trajectory")
    np.savez(args.output.with_suffix(".npz"), **data)
    stats["final_check"] = check() or "passed"
    stats["precision"] = args.precision
    stats["rigid_gemv"] = args.backend == "native" and args.scene == "box_on_soft"
    args.output.with_suffix(".json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
