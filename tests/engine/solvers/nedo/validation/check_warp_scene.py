"""Exercise the normal Eden scene API on a released CUDA garment sequence."""

import argparse
from pathlib import Path

import eden  # isort: skip
import genesis as gs  # isort: skip
import torch

from eden.engine.solvers.nedo.standalone import load_example


def check_scene(config, weights, assets=None):
    example = load_example(config, assets)
    scene, entity, motion = example.build(weights, warp_contacts=True)
    try:
        solver = scene.nedo_solver
        backend = motion.warp
        initial = scene.get_state()
        start = entity.get_particles_pos().clone()
        torch.testing.assert_close(start, torch.as_tensor(example.start, device=start.device, dtype=start.dtype))
        example.advance(scene, motion, 1)
        state = scene.get_state()
        saved = [tensor.clone() for _, tensor in backend.state_arrays()]
        pos = entity.get_particles_pos().clone()
        vel = solver.get_particles_vel().clone()
        assert not torch.equal(start, pos)
        assert torch.isfinite(vel).all()
        example.advance(scene, motion, 2)
        next_pos = entity.get_particles_pos().clone()
        scene.reset(state)
        torch.testing.assert_close(entity.get_particles_pos(), pos, atol=0, rtol=0)
        torch.testing.assert_close(solver.get_particles_vel(), vel, atol=0, rtol=0)
        for (name, tensor), previous in zip(backend.state_arrays(), saved, strict=True):
            torch.testing.assert_close(tensor, previous, atol=0, rtol=0, equal_nan=True, msg=name)
        example.advance(scene, motion, 2)
        # State restoration above is exact. Floating-point atomics can vary
        # on the following solve, so check both RMS and worst vertex drift.
        drift = (entity.get_particles_pos() - next_pos).norm(dim=-1)
        rms, peak = drift.square().mean().sqrt().item(), drift.max().item()
        print(f"Replay error in metres, RMS {rms:.8g}, peak {peak:.8g}", flush=True)
        assert rms < 1e-5 and peak < 5e-4
        scene.reset()
        # A supplied state becomes the reset point in Genesis.
        torch.testing.assert_close(entity.get_particles_pos(), pos, atol=0, rtol=0)
        scene.reset(initial)
        torch.testing.assert_close(entity.get_particles_pos(), start, atol=0, rtol=0)
        solver.set_particles_pos(start + 0.0001)
        solver.set_particles_vel(torch.zeros_like(start))
        example.advance(scene, motion, 1)
        solver.check_errno()
        assert torch.isfinite(entity.get_particles_pos()).all()
        print("Passed scene stepping, checkpoint restore, reset and particle setters", flush=True)
    finally:
        scene.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    eden.init(backend=gs.cuda)
    try:
        check_scene(args.config, args.weights, args.assets)
    finally:
        gs.destroy()
